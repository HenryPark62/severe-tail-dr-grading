"""Audit dataset provenance, labels, files, hashes, and cross-dataset overlap."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "dataset_provenance_v2.json"
DEFAULT_OUTPUT = ROOT / "experiments" / "reviewer_revision_v2" / "provenance"
REQUIRED_METADATA = (
    "source_url", "citation", "license", "download_date",
    "label_provenance", "exclusion_rule",
)
PLACEHOLDER_MARKERS = (
    "record-before-submission",
    "document ",
    "replace",
    "follow the provider terms",
    "yyyy-mm-dd",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hash-images", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(raw: str, data_root: Path, manifest: Path) -> Path:
    value = raw.replace("${DATA_ROOT}", str(data_root))
    path = Path(value)
    return path.resolve() if path.is_absolute() else (manifest.parent / path).resolve()


def audit_entry(
    entry: dict[str, Any], data_root: Path, manifest: Path, hash_images: bool
) -> tuple[dict[str, Any], set[str]]:
    csv_path = resolve(entry["csv"], data_root, manifest)
    image_dir = resolve(entry["image_dir"], data_root, manifest)
    issues = []
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)
    missing_metadata = [key for key in REQUIRED_METADATA if not str(entry.get(key, "")).strip()]
    if missing_metadata:
        issues.append(f"missing metadata: {', '.join(missing_metadata)}")
    unresolved_metadata = [
        key for key in REQUIRED_METADATA
        if any(marker in str(entry.get(key, "")).strip().lower() for marker in PLACEHOLDER_MARKERS)
    ]
    if unresolved_metadata:
        issues.append(f"unresolved metadata placeholders: {', '.join(unresolved_metadata)}")
    id_column = entry.get("id_column", "id_code")
    label_column = entry.get("label_column", "diagnosis")
    append_ext = entry.get("append_ext")
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if id_column not in (reader.fieldnames or []) or label_column not in (reader.fieldnames or []):
            raise ValueError(f"missing required columns in {csv_path}")
        for row in reader:
            raw_label = row.get(label_column, "").strip()
            if raw_label == "":
                continue
            rows.append((row[id_column].strip(), int(raw_label)))
    ids = [item[0] for item in rows]
    labels = [item[1] for item in rows]
    duplicates = sorted(key for key, count in Counter(ids).items() if count > 1)
    invalid_labels = sorted(set(labels) - set(range(5)))
    missing_images = []
    image_records = []
    for image_id in ids:
        filename = image_id if append_ext is None else f"{image_id}{append_ext}"
        path = image_dir / filename
        if not path.is_file():
            missing_images.append(image_id)
            continue
        record = f"{filename}\t{path.stat().st_size}"
        if hash_images:
            record += f"\t{sha256(path)}"
        image_records.append(record)
    if duplicates:
        issues.append(f"duplicate IDs: {len(duplicates)}")
    if invalid_labels:
        issues.append(f"labels outside 0..4: {invalid_labels}")
    if missing_images:
        issues.append(f"missing images: {len(missing_images)}")
    inventory_hash = hashlib.sha256("\n".join(sorted(image_records)).encode()).hexdigest()
    result = {
        "name": entry["name"],
        "role": entry["role"],
        "previously_seen": entry.get("previously_seen"),
        "csv": str(csv_path),
        "image_dir": str(image_dir),
        "csv_sha256": sha256(csv_path),
        "image_inventory_sha256": inventory_hash,
        "image_content_hashed": hash_images,
        "rows": len(rows),
        "unique_ids": len(set(ids)),
        "class_counts": {str(label): labels.count(label) for label in range(5)},
        "duplicate_ids": duplicates,
        "missing_image_ids": missing_images,
        "metadata": {key: entry.get(key) for key in REQUIRED_METADATA},
        "issues": issues,
        "status": "PASS" if not issues else "FAIL",
    }
    return result, set(ids)


def main() -> None:
    args = parse_args()
    manifest = args.manifest.resolve()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    results = []
    ids_by_dataset = {}
    for entry in payload.get("datasets", []):
        result, ids = audit_entry(entry, args.data_root.resolve(), manifest, args.hash_images)
        results.append(result)
        ids_by_dataset[result["name"]] = ids
    overlaps = []
    names = list(ids_by_dataset)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            shared = sorted(ids_by_dataset[left] & ids_by_dataset[right])
            overlaps.append({"left": left, "right": right, "count": len(shared),
                             "sample_ids": shared[:20]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "datasets": results,
        "id_overlaps": overlaps,
    }
    (args.output_dir / "provenance_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "dataset_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["name", "role", "previously_seen", "rows", "unique_ids",
                  "csv_sha256", "image_inventory_sha256", "status", "issues"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({key: "; ".join(result[key]) if key == "issues" else result[key]
                             for key in fields})
    print(args.output_dir / "provenance_audit.json")
    failures = [result["name"] for result in results if result["status"] != "PASS"]
    if args.strict and failures:
        raise SystemExit(f"provenance audit failed: {failures}")


if __name__ == "__main__":
    main()
