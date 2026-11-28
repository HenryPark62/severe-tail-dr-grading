"""C14 augmentation analysis (protocol: docs/advisor_experiments_protocol_20261027.md, Sec. 5).

Unaugmented CE and Tail-guarded (lambda 5) are the main-panel runs; augmented
runs (fundus_v1) come from experiments/revision_augmentation_v1. Analyses:
(1) TG_aug - CE_aug, seed-level and image-cluster bootstrap; (2) interaction
(TG_aug - CE_aug) - (TG - CE), paired by seed; (3) augmentation effect within
each loss. Outputs go to experiments/revision_augmentation_analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_advisor_revision import METRIC_COLUMNS, hard_metrics, markdown_table
from analyze_revision_30epoch_main import (
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    history_path,
    mean_ci,
    metrics_from_counts,
    prediction_path,
)


ROOT = Path(__file__).resolve().parents[1]
AUG = ROOT / "experiments" / "revision_augmentation_v1"
OUT = ROOT / "experiments" / "revision_augmentation_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
METHODS = ("mixed_ce", "tail_only")
AUGMENT = (False, True)
CONDITIONS = tuple((method, aug) for aug in AUGMENT for method in METHODS)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
EXTERNAL = ("messidor2", "idrid", "ddr")
REPORTED = ("qwk", "mae", "severe2", "severe3", "tail2")


def label(method: str, aug: bool) -> str:
    return ("TG" if method == "tail_only" else "CE") + ("_aug" if aug else "")


def prediction_file(seed: int, method: str, aug: bool, dataset: str) -> Path:
    if not aug:
        return prediction_path(seed, method, dataset)
    name = "idrid_official" if dataset == "idrid" else dataset
    return AUG / f"seed{seed}_{method}" / "predictions" / f"{name}_{method}_predictions.csv"


def history_file(seed: int, method: str, aug: bool) -> Path:
    if not aug:
        return history_path(seed, method)
    return AUG / f"seed{seed}_{method}" / method / "history.csv"


def load_all() -> dict[tuple[int, str, bool, str], pd.DataFrame]:
    cache = {}
    for dataset in DATASETS:
        reference = None
        for method, aug in CONDITIONS:
            for seed in SEEDS:
                frame = pd.read_csv(prediction_file(seed, method, aug, dataset), dtype={"image_id": str})
                if frame.image_id.duplicated().any():
                    raise ValueError(f"duplicate image IDs: {seed} {method} {aug} {dataset}")
                frame = add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))
                keys = frame[["image_id", "label"]].reset_index(drop=True)
                if reference is None:
                    reference = keys
                elif not keys.equals(reference):
                    raise ValueError(f"image/label mismatch: {seed} {method} {aug} {dataset}")
                cache[(seed, method, aug, dataset)] = frame
    return cache


def seed_metrics(cache) -> pd.DataFrame:
    rows = [{"seed": seed, "condition": label(method, aug), "dataset": dataset, **hard_metrics(frame)}
            for (seed, method, aug, dataset), frame in cache.items()]
    table = pd.DataFrame(rows)
    extra = []
    for (seed, condition), group in table.loc[table.dataset.isin(EXTERNAL)].groupby(["seed", "condition"]):
        weights = group.n.to_numpy(float)
        for scheme, w in (("external_mean", np.ones_like(weights)), ("external_weighted", weights)):
            row = {"seed": seed, "condition": condition, "dataset": scheme, "n": weights.sum()}
            for column in METRIC_COLUMNS:
                row[column] = float(np.average(group[column].to_numpy(float), weights=w))
            extra.append(row)
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, condition), group in table.groupby(["dataset", "condition"], sort=False):
        row = {"dataset": dataset, "condition": condition}
        for column in REPORTED:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sd"] = group[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


# Each contrast is a signed combination of condition labels.
CONTRASTS = {
    "TG_aug-minus-CE_aug": {"TG_aug": 1, "CE_aug": -1},
    "TG-minus-CE": {"TG": 1, "CE": -1},
    "interaction": {"TG_aug": 1, "CE_aug": -1, "TG": -1, "CE": 1},
    "CE_aug-minus-CE": {"CE_aug": 1, "CE": -1},
    "TG_aug-minus-TG": {"TG_aug": 1, "TG": -1},
}


def paired_seed(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in table.groupby("dataset", sort=False):
        by = {c: g.set_index("seed").sort_index() for c, g in group.groupby("condition")}
        for name, weights in CONTRASTS.items():
            for column in REPORTED:
                deltas = sum(w * by[c][column].to_numpy(float) for c, w in weights.items())
                avg, _, low, high = mean_ci(deltas)
                rows.append({"dataset": dataset, "contrast": name, "metric": column, "mean_delta": avg,
                             "ci_low": low, "ci_high": high, "sign_flip_p": exact_sign_flip_pvalue(deltas)})
    return pd.DataFrame(rows)


def paired_bootstrap(cache, n: int = 1000) -> pd.DataFrame:
    """Image-cluster bootstrap of pooled five-seed predictions, shared resamples."""
    labels = [label(m, a) for m, a in CONDITIONS]
    rows = []
    for index, dataset in enumerate(DATASETS):
        ids = cache[(SEEDS[0], *CONDITIONS[0], dataset)].image_id.to_numpy()
        counts = np.zeros((len(CONDITIONS), len(ids), 25), dtype=np.int16)
        for ci, (method, aug) in enumerate(CONDITIONS):
            for seed in SEEDS:
                frame = cache[(seed, method, aug, dataset)]
                if not np.array_equal(frame.image_id.to_numpy(), ids):
                    raise ValueError("bootstrap inputs are not aligned")
                cells = 5 * frame.label.to_numpy(int) + frame.prediction.to_numpy(int)
                counts[ci, np.arange(len(ids)), cells] += 1
        point = metrics_from_counts(counts.sum(axis=1))
        rng = np.random.default_rng(20261102 + index)
        samples = np.empty((n, len(CONDITIONS), 3))
        for it in range(n):
            weights = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
            samples[it] = metrics_from_counts(np.einsum("mij,i->mj", counts, weights))
        for name, weights in CONTRASTS.items():
            w = np.zeros(len(CONDITIONS))
            for c, v in weights.items():
                w[labels.index(c)] = v
            deltas = np.einsum("nmj,m->nj", samples, w)
            low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
            point_delta = w @ point
            for mi, metric in enumerate(("qwk", "mae", "severe2")):
                rows.append({"dataset": dataset, "contrast": name, "metric": metric,
                             "point": point_delta[mi], "ci_low": low[mi], "ci_high": high[mi]})
    return pd.DataFrame(rows)


def checkpoint_epochs() -> pd.DataFrame:
    rows = []
    for method, aug in CONDITIONS:
        for seed in SEEDS:
            history = pd.read_csv(history_file(seed, method, aug))
            best = history.validation_mae.min()
            tied = history.loc[np.isclose(history.validation_mae, best, atol=1e-12)]
            rows.append({"condition": label(method, aug), "seed": seed,
                         "earliest_epoch": int(tied.epoch.iloc[0]), "latest_epoch": int(tied.epoch.iloc[-1]),
                         "min_mae": best})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = load_all()
    table = seed_metrics(cache)
    table.to_csv(OUT / "seed_metrics.csv", index=False)
    summary = summarize(table)
    summary.to_csv(OUT / "summary_by_condition.csv", index=False)
    seed_deltas = paired_seed(table)
    seed_deltas.to_csv(OUT / "paired_seed_deltas.csv", index=False)
    boot = paired_bootstrap(cache)
    boot.to_csv(OUT / "bootstrap_deltas.csv", index=False)
    epochs = checkpoint_epochs()
    epochs.to_csv(OUT / "checkpoint_epochs.csv", index=False)

    lines = [
        "# C14 augmentation",
        "",
        "## Metrics by condition (five-seed means)",
        "",
        markdown_table(summary[["dataset", "condition"] + [f"{c}_mean" for c in REPORTED]]),
        "",
        "## Seed-level paired contrasts",
        "",
        markdown_table(seed_deltas.loc[seed_deltas.metric.isin(("qwk", "mae", "severe2", "tail2"))]),
        "",
        "## Image-cluster bootstrap (pooled seeds)",
        "",
        markdown_table(boot),
        "",
        "## Checkpoint epochs",
        "",
        markdown_table(epochs),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
