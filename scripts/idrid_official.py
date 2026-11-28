"""Route IDRiD results to the official 516-image re-evaluation.

The 30-epoch run folders keep their original 455-image IDRiD outputs. Since
2026-10-20 the analyses read IDRiD from ``revision_idrid_official_v1``
instead (see docs/idrid_official_reevaluation.md). Outputs there are keyed by
analysis group and the name of the source run folder.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "experiments" / "revision_idrid_official_v1"
DATASET = "idrid"


def run_folder(group: str, run_name: str) -> Path:
    folder = OFFICIAL / group / run_name
    if not folder.is_dir():
        raise FileNotFoundError(f"missing official IDRiD evaluation: {folder}")
    return folder


def prediction_file(group: str, run_name: str, method: str) -> Path:
    return run_folder(group, run_name) / "predictions" / f"{DATASET}_{method}_predictions.csv"


def summary_file(group: str, run_name: str) -> Path:
    return run_folder(group, run_name) / "summary.csv"


def replace_summary_row(frame: pd.DataFrame, group: str, run_name: str) -> pd.DataFrame:
    """Swap the IDRiD row of a run summary for the official-set row."""
    official = pd.read_csv(summary_file(group, run_name))
    if len(official) != 1 or official.dataset.iloc[0] != DATASET:
        raise ValueError(f"expected one IDRiD row in {summary_file(group, run_name)}")
    legacy = frame.loc[frame.dataset == DATASET]
    if len(legacy) != 1:
        raise ValueError("summary must contain exactly one IDRiD row to replace")
    if official.method.iloc[0] != legacy.method.iloc[0]:
        raise ValueError(f"method mismatch for {run_name}")
    if int(official.selected_epoch.iloc[0]) != int(float(legacy.selected_epoch.iloc[0])):
        raise ValueError(f"selected epoch mismatch for {run_name}")
    row = legacy.iloc[0].copy()
    for column in official.columns:
        if column in row.index:
            row[column] = official[column].iloc[0]
    result = frame.copy()
    result.loc[legacy.index[0]] = row
    return result
