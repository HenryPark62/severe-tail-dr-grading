"""Recompute the 30-epoch panel with the metrics used by published studies.

Adds accuracy, macro-F1, and referable-DR (grade >= 2) AUROC, AUPRC, Brier,
sensitivity, and specificity to the existing QWK/MAE/severe-error metrics so
that results can be placed next to published APTOS-trained external results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / "experiments" / "revision_30epoch_external_v1",
    ROOT / "experiments" / "revision_30epoch_baselines_v1",
)
OFFICIAL_IDRID = ROOT / "experiments" / "revision_idrid_official_v1" / "main_30epoch"
OUT = ROOT / "experiments" / "literature_comparison_20261020"


def run_metrics(path: Path) -> dict:
    frame = pd.read_csv(path)
    y = frame["label"].to_numpy()
    pred = frame["prediction"].to_numpy()
    probs = frame[[f"prob_{k}" for k in range(5)]].to_numpy()
    risk = probs[:, 2:].sum(axis=1)
    y_ref = (y >= 2).astype(int)
    pred_ref = (pred >= 2).astype(int)
    return {
        "dataset": frame["dataset"].iloc[0],
        "method": frame["method"].iloc[0],
        "seed": int(path.parents[1].name.split("_")[0].removeprefix("seed")),
        "n": len(frame),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=range(5), zero_division=0),
        "mae": np.abs(y - pred).mean(),
        "severe_error": (np.abs(y - pred) >= 2).mean(),
        "ref_auroc": roc_auc_score(y_ref, risk),
        "ref_auprc": average_precision_score(y_ref, risk),
        "ref_brier": ((risk - y_ref) ** 2).mean(),
        "ref_sensitivity": pred_ref[y_ref == 1].mean(),
        "ref_specificity": 1 - pred_ref[y_ref == 0].mean(),
    }


def main() -> None:
    files = sorted(
        path
        for source in SOURCES
        for path in source.glob("seed*/predictions/*_predictions.csv")
        if not path.name.startswith("idrid_")
    ) + sorted(OFFICIAL_IDRID.glob("seed*/predictions/idrid_*_predictions.csv"))
    seeds = pd.DataFrame(run_metrics(path) for path in files)
    seeds = seeds.drop_duplicates(["dataset", "method", "seed"])
    metrics = seeds.columns.drop(["dataset", "method", "seed", "n"])
    grouped = seeds.groupby(["dataset", "method"])
    summary = grouped[list(metrics)].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    summary.insert(1, "n", grouped["n"].first())

    OUT.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(OUT / "seed_metrics.csv", index=False)
    summary.round(4).to_csv(OUT / "method_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
