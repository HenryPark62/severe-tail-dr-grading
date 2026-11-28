"""Build the external-test label file from the official IDRiD grading release.

Locked rules (2026-10-20):
- All 516 official disease-grading images (413 training + 103 testing) are
  external test images; none were used for training or selection.
- The label is the official ``Retinopathy grade`` column only.
- No image is excluded. The script fails instead of dropping a row.

The official training and testing folders reuse file names (IDRiD_001.jpg
appears in both), so ``id_code`` is the image path relative to the
``1. Original Images`` folder, without the extension.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


from release_paths import IDRID_GRADING_SOURCE as DEFAULT_ROOT  # code release: see scripts/release_paths.py
from release_paths import IDRID_OFFICIAL as DEFAULT_OUT
SPLITS = (
    ("train", "Training Labels.csv", "a. Training Set", 413),
    ("test", "Testing Labels.csv", "b. Testing Set", 103),
)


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


def find_one(root: Path, pattern: str, *, directory: bool = False) -> Path:
    matches = [
        path for path in root.rglob(pattern)
        if path.is_dir() == directory and "__MACOSX" not in path.parts
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one match for {pattern!r} under {root}, found {matches}")
    return matches[0]


def read_labels(path: Path) -> list[tuple[str, int]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {name.strip(): name for name in reader.fieldnames or [] if name}
        if "Image name" not in columns or "Retinopathy grade" not in columns:
            raise ValueError(f"unexpected columns in {path}: {reader.fieldnames}")
        rows = []
        for row in reader:
            name = row[columns["Image name"]].strip()
            if not name:
                continue
            grade = int(row[columns["Retinopathy grade"]].strip())
            if grade not in range(5):
                raise ValueError(f"grade {grade} outside 0-4 for {name} in {path}")
            rows.append((name, grade))
    return rows


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    images_root = find_one(root, "1. Original Images", directory=True)

    output_rows = []
    sources = {}
    for split, label_suffix, folder, expected in SPLITS:
        label_path = find_one(root, f"*{label_suffix}")
        image_dir = images_root / folder
        labels = read_labels(label_path)
        if len(labels) != expected or len({name for name, _ in labels}) != expected:
            raise ValueError(f"{split}: expected {expected} unique labels, found {len(labels)}")
        for name, grade in labels:
            image = image_dir / f"{name}.jpg"
            if not image.is_file():
                raise FileNotFoundError(image)
            output_rows.append({
                "id_code": f"{folder}/{name}",
                "diagnosis": grade,
                "official_split": split,
                "image_name": name,
            })
        sources[split] = {"label_csv": str(label_path), "label_csv_sha256": sha256(label_path)}

    if len(output_rows) != 516:
        raise ValueError(f"expected 516 images, found {len(output_rows)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "idrid_official_labels.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    counts = {split: [0] * 5 for split, *_ in SPLITS}
    for row in output_rows:
        counts[row["official_split"]][row["diagnosis"]] += 1
    manifest = {
        "rules": "all 516 official grading images; official Retinopathy grade; no exclusions",
        "images_root": str(images_root),
        "labels_csv": str(out_csv),
        "labels_csv_sha256": sha256(out_csv),
        "sources": sources,
        "grade_counts": {
            **counts,
            "all": [counts["train"][k] + counts["test"][k] for k in range(5)],
        },
    }
    (args.out_dir / "idrid_official_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
