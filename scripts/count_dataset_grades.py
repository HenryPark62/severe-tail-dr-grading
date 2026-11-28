"""Grade composition of every dataset (Table "Dataset composition used in the study").

Added for the code release: the authors' table was filled from the label files directly, without a dedicated
script. This script counts the same label files that the training and evaluation code reads and prints the table
rows (count and percentage per grade). It reads labels only, no images.

  APTOS       <data_root>/APTOS/train_1.csv + valid.csv            (training + internal validation split)
  Messidor-2  <data_root>/messidor-2/messidor_data.csv              (adjudicated grades, 1744 gradable images)
  IDRiD       <data_root>/IDRiD_official/idrid_official_labels.csv  (scripts/build_idrid_official_labels.py)
  DDR         <data_root>/DDR/DR_grading.csv
  DeepDRiD    <data_root>/DeepDRiD_eval/deepdrid_primary.csv        (scripts/build_deepdrid_labels.py)

Usage: python scripts/count_dataset_grades.py [--data-root DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from release_paths import DATA_ROOT

FILES = {
    "APTOS": ("APTOS/train_1.csv", "APTOS/valid.csv"),
    "Messidor-2": ("messidor-2/messidor_data.csv",),
    "IDRiD": ("IDRiD_official/idrid_official_labels.csv",),
    "DDR": ("DDR/DR_grading.csv",),
    "DeepDRiD": ("DeepDRiD_eval/deepdrid_primary.csv",),
}


def grades(root: Path, files: tuple[str, ...]) -> pd.Series:
    frames = [pd.read_csv(root / name, dtype={"id_code": str}) for name in files]
    labels = pd.concat([f["diagnosis"] for f in frames], ignore_index=True)
    labels = pd.to_numeric(labels, errors="coerce").dropna().astype(int)  # Messidor-2: ungradable rows have no grade
    if not labels.isin(range(5)).all():
        raise ValueError(f"grades outside 0-4 in {files}")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    rows = []
    for name, files in FILES.items():
        labels = grades(args.data_root, files)
        counts = labels.value_counts().reindex(range(5), fill_value=0)
        rows.append({"dataset": name, "images": len(labels),
                     **{f"grade{k}": f"{counts[k]} ({100 * counts[k] / len(labels):.1f}%)" for k in range(5)}})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
