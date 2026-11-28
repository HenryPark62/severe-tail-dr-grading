"""N2/N9 missed-referral cost analysis (deviation log, 2026-11-03).

Tail-referral (lambda_tail 5, mu 2, chosen on seeds 101/202/303) against CE,
Tail-guarded (lambda_tail 5) and lambda_tail 2 over the five main seeds.
Exploratory datasets only; DeepDRiD is not evaluated. Outputs go to
experiments/revision_referral_analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_advisor_revision import METRIC_COLUMNS, hard_metrics, markdown_table, probs_of
from analyze_lambda_sweep import prediction_file
from analyze_revision_30epoch_main import add_prediction_metrics, exact_sign_flip_pvalue, mean_ci


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments" / "revision_referral_v1"
OUT = ROOT / "experiments" / "revision_referral_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
EXTERNAL = ("messidor2", "idrid", "ddr")
MODELS = ("referral", "ce", "tail5", "tail2")
LAMBDA = {"ce": 0.0, "tail5": 5.0, "tail2": 2.0}
COLUMNS = METRIC_COLUMNS + ("exp_missed_referable", "exp_false_referable")
REPORT = ("qwk", "mae", "severe2", "tail2", "missed_referable", "false_referable",
          "exp_missed_referable", "exp_false_referable", "missed_urgent", "false_urgent")


def mu() -> float:
    selection = json.loads((ROOT / "experiments" / "revision_referral_tuning_v1" / "selection.json").read_text())
    return float(selection["referral"]["selected"])


def path(seed: int, model: str, dataset: str) -> Path:
    if model == "referral":
        name = "idrid_official" if dataset == "idrid" else dataset
        return RUNS / f"seed{seed}_referral{mu():g}" / "predictions" / f"{name}_tail_referral_predictions.csv"
    return prediction_file(seed, LAMBDA[model], dataset)


def load_all() -> dict[tuple[int, str, str], pd.DataFrame]:
    cache = {}
    for dataset in DATASETS:
        reference = None
        for model in MODELS:
            for seed in SEEDS:
                frame = pd.read_csv(path(seed, model, dataset), dtype={"image_id": str})
                if frame.image_id.duplicated().any():
                    raise ValueError(f"duplicate image IDs: {seed} {model} {dataset}")
                frame = add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))
                keys = frame[["image_id", "label"]].reset_index(drop=True)
                if reference is None:
                    reference = keys
                elif not keys.equals(reference):
                    raise ValueError(f"image/label mismatch: {seed} {model} {dataset}")
                cache[(seed, model, dataset)] = frame
    return cache


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    probs = probs_of(frame)
    y = frame.label.to_numpy(int)
    below = probs[:, :2].sum(axis=1)
    return {**hard_metrics(frame),
            "exp_missed_referable": (below * (y >= 2)).mean(),
            "exp_false_referable": ((1 - below) * (y < 2)).mean()}


def seed_metrics(cache) -> pd.DataFrame:
    table = pd.DataFrame([{"seed": s, "model": m, "dataset": d, **metrics(f)} for (s, m, d), f in cache.items()])
    extra = []
    for (seed, model), group in table.loc[table.dataset.isin(EXTERNAL)].groupby(["seed", "model"]):
        weights = group.n.to_numpy(float)
        for scheme, w in (("external_mean", np.ones_like(weights)), ("external_weighted", weights)):
            row = {"seed": seed, "model": model, "dataset": scheme, "n": weights.sum()}
            for column in COLUMNS:
                row[column] = float(np.average(group[column].to_numpy(float), weights=w))
            extra.append(row)
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, model), group in table.groupby(["dataset", "model"], sort=False):
        row = {"dataset": dataset, "model": model}
        for column in COLUMNS:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sd"] = group[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in table.groupby("dataset", sort=False):
        a = group.loc[group.model == "referral"].set_index("seed").sort_index()
        for reference in ("ce", "tail5", "tail2"):
            b = group.loc[group.model == reference].set_index("seed").sort_index()
            for column in COLUMNS:
                deltas = a[column].to_numpy(float) - b[column].to_numpy(float)
                avg, _, low, high = mean_ci(deltas)
                rows.append({"dataset": dataset, "comparison": f"referral-minus-{reference}", "metric": column,
                             "mean_delta": avg, "ci_low": low, "ci_high": high,
                             "excludes_zero": bool(low > 0 or high < 0),
                             "sign_flip_p": exact_sign_flip_pvalue(deltas)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = seed_metrics(load_all())
    summary = summarize(table)
    paired = paired_seed(table)
    table.to_csv(OUT / "seed_metrics.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired.to_csv(OUT / "paired_seed.csv", index=False)
    view = summary[["dataset", "model"] + [f"{c}_mean" for c in REPORT]]
    lines = [f"# Missed-referral cost (mu {mu():g}), five seeds", "", markdown_table(view), "",
             markdown_table(paired.loc[paired.metric.isin(REPORT)])]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
