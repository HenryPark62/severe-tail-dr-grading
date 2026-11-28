"""Build the DeepDRiD confirmatory label files and manifest (protocol Section 7).

Source: official release github.com/deepdrdoc/DeepDRiD (CC-BY-SA-4.0), cloned
to a local folder (--root; default in scripts/release_paths.py). Regular fundus images only.

Rules fixed before any label is inspected (2026-10-31):
- Primary set: Set-A (regular-fundus-training, 300 patients) and Set-B
  (regular-fundus-validation, 100 patients). Secondary: Set-C (online
  challenge evaluation, 100 patients), whose labels are in
  Challenge1_labels.xlsx.
- Per-image label: Set-A/B rows fill exactly one of left_eye_DR_Level and
  right_eye_DR_Level; that value is the image's grade. Set-C uses DR_Levels.
- Grade 5 means "image quality too low to grade" and is not an ICDR grade;
  such images are excluded and only their number is recorded.
- Overall quality (0/1) is kept for the quality-filtered secondary analysis.
- Blinding: nothing here prints or stores a grade distribution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import openpyxl


from release_paths import DEEPDRID_SOURCE as DEFAULT_ROOT  # code release: see scripts/release_paths.py
from release_paths import DEEPDRID_EVAL as DEFAULT_OUT
UNGRADABLE = 5
SETS = (("A", "regular-fundus-training", 1200), ("B", "regular-fundus-validation", 400))
ONLINE = "Online-Challenge1&2-Evaluation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grade(value, where: str) -> int:
    text = str(value).strip()
    if text == "" or text.lower() == "none":
        raise ValueError(f"missing grade: {where}")
    level = int(float(text))
    if level not in range(UNGRADABLE + 1):
        raise ValueError(f"grade {level} outside 0-5: {where}")
    return level


def read_set(images: Path, set_name: str, folder: str, expected: int) -> list[dict]:
    with (images / folder / f"{folder}.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected:
        raise ValueError(f"Set-{set_name}: expected {expected} rows, found {len(rows)}")
    out = []
    for row in rows:
        image_id = row["image_id"].strip()
        left, right = row["left_eye_DR_Level"].strip(), row["right_eye_DR_Level"].strip()
        if (left == "") == (right == ""):
            raise ValueError(f"Set-{set_name} {image_id}: expected exactly one eye grade")
        filled_eye = "l" if left else "r"
        patient_folder = row["image_path"].replace("\\", "/").strip("/").split("/")[-2]
        relative = f"{folder}/Images/{patient_folder}/{image_id}"
        out.append({
            "id_code": relative,
            "diagnosis": grade(left or right, f"Set-{set_name} {image_id}"),
            "patient": f"{set_name}:{row['patient_id'].strip()}",
            "set": set_name,
            "eye": filled_eye,
            "eye_suffix_mismatch": int(image_id.split("_")[1][0] != filled_eye),
            "overall_quality": int(float(row["Overall quality"])),
        })
    return out


def read_xlsx(path: Path) -> list[dict]:
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = [str(name).strip() for name in next(rows)]
    return [dict(zip(header, values)) for values in rows if any(v is not None for v in values)]


def read_set_c(images: Path) -> list[dict]:
    labels = read_xlsx(images / ONLINE / "Challenge1_labels.xlsx")
    quality = {str(r["image_id"]).strip(): r["Overall quality"]
               for r in read_xlsx(images / ONLINE / "Challenge2_labels.xlsx")}
    if len(labels) != 400 or len(quality) != 400:
        raise ValueError("Set-C: expected 400 labelled images")
    out = []
    for row in labels:
        image_id = str(row["image_id"]).strip()
        patient = image_id.split("_")[0]
        out.append({
            "id_code": f"{ONLINE}/Images/{patient}/{image_id}",
            "diagnosis": grade(row["DR_Levels"], f"Set-C {image_id}"),
            "patient": f"C:{patient}",
            "set": "C",
            "eye": image_id.split("_")[1][0],
            "eye_suffix_mismatch": 0,
            "overall_quality": int(float(quality[image_id])),
        })
    return out


def write(rows: list[dict], images: Path, path: Path) -> dict:
    kept = [r for r in rows if r["diagnosis"] != UNGRADABLE]
    for row in kept:
        if not (images / f"{row['id_code']}.jpg").is_file():
            raise FileNotFoundError(row["id_code"])
    if len({r["id_code"] for r in kept}) != len(kept):
        raise ValueError(f"duplicate image ids in {path.name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    by_set = {}
    for name in sorted({r["set"] for r in rows}):
        group = [r for r in rows if r["set"] == name]
        by_set[name] = {
            "images_listed": len(group),
            "patients": len({r["patient"] for r in group}),
            "ungradable_excluded": sum(r["diagnosis"] == UNGRADABLE for r in group),
            "eye_suffix_mismatch": sum(r["eye_suffix_mismatch"] for r in group),
        }
    return {"csv": path.name, "csv_sha256": sha256(path), "images_kept": len(kept),
            "patients_kept": len({r["patient"] for r in kept}), "by_set": by_set}


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    images = root / "regular_fundus_images"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    primary = [row for set_name, folder, n in SETS for row in read_set(images, set_name, folder, n)]
    primary_record = write(primary, images, args.out_dir / "deepdrid_primary.csv")
    set_c_record = write(read_set_c(images), images, args.out_dir / "deepdrid_setc.csv")

    image_files = sorted(p for p in images.rglob("*.jpg"))
    with (args.out_dir / "deepdrid_image_sha256.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "sha256"])
        for path in image_files:
            writer.writerow([path.relative_to(images).as_posix(), sha256(path)])

    sources = [images / folder / f"{folder}.csv" for _, folder, _ in SETS]
    sources += [images / ONLINE / "Challenge1_labels.xlsx", images / ONLINE / "Challenge2_labels.xlsx"]
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    common = {"image_dir": str(images), "append_ext": ".jpg", "id_column": "id_code",
              "label_column": "diagnosis", "previously_seen": False}
    manifest = {
        "source": {"repository": "https://github.com/deepdrdoc/DeepDRiD", "commit": commit,
                   "license": "CC-BY-SA-4.0", "paper": "doi:10.1016/j.patter.2022.100512",
                   "local_root": str(root)},
        "rules": __doc__.split("Rules fixed", 1)[1].strip(),
        "datasets": [
            {"name": "deepdrid", "role": "confirmatory", "csv": str(args.out_dir / "deepdrid_primary.csv"),
             **common},
            {"name": "deepdrid_setc", "role": "secondary", "csv": str(args.out_dir / "deepdrid_setc.csv"),
             **common},
        ],
        "records": {"deepdrid": primary_record, "deepdrid_setc": set_c_record},
        "source_files_sha256": {str(p.relative_to(root)): sha256(p) for p in sources},
        "image_files": len(image_files),
        "image_hashes_sha256": sha256(args.out_dir / "deepdrid_image_sha256.csv"),
    }
    path = args.out_dir / "deepdrid_manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise FileExistsError(f"{path} exists with different content")
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("source", "records", "image_files")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
