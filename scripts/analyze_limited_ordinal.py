"""Audit the locked five-seed CE + squared-CDF comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import idrid_official

from analyze_revision_30epoch_main import (
    DATASETS,
    SEEDS,
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    mean_ci,
    prediction_path,
    severe_ece,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "revision_ordinal_limited5"
OUT = ROOT / "experiments" / "revision_ordinal_limited5_analysis"
METHODS = ("mixed_ce", "tail_only", "ce_squared_emd")
METRICS = ("qwk", "mae", "actual_severe", "severe_tail", "forecast_q", "brier", "ece")


def paths(seed: int, method: str, dataset: str) -> tuple[Path, Path]:
    if method == "ce_squared_emd":
        base = EXPERIMENT / f"seed{seed}_ce_squared_emd"
        if dataset == "idrid":
            return (
                idrid_official.prediction_file("ordinal_limited", base.name, method),
                idrid_official.summary_file("ordinal_limited", base.name),
            )
        return base / "predictions" / f"{dataset}_{method}_predictions.csv", base / "summary.csv"
    prediction = prediction_path(seed, method, dataset)
    summary = (
        ROOT / "experiments" / "revision_30epoch_main_analysis" / "run_metrics.csv"
    )
    return prediction, summary


def run() -> None:
    metrics, audit = [], []
    config_audit = []
    protocol = json.loads((EXPERIMENT / "protocol.json").read_text(encoding="utf-8"))
    for seed in SEEDS:
        base = EXPERIMENT / f"seed{seed}_ce_squared_emd"
        config = json.loads((base / "ce_squared_emd" / "config.json").read_text(encoding="utf-8"))
        history = pd.read_csv(base / "ce_squared_emd" / "history.csv")
        summary = pd.read_csv(base / "summary.csv")
        expected = {
            "seed": seed, "method": "ce_squared_emd", "image_size": 224,
            "resolutions": [112, 168, 224], "batch_size": 16, "epochs": 30,
            "lr": 5e-5, "weight_decay": 0.001, "lambda_reg": 2.0,
            "backbone": "convnext_tiny", "pretrained": True,
            "freeze_backbone": False, "checkpoint_selection": "internal_mae",
            "num_workers": 0,
        }
        mismatches = [key for key, value in expected.items() if config.get(key) != value]
        if protocol["seeds"] != list(SEEDS) or protocol["new_runs"] != 5:
            mismatches.append("protocol")
        if history.epoch.tolist() != list(range(1, 31)):
            mismatches.append("history")
        selected = int(summary.selected_epoch.iloc[0])
        if len(summary) != len(DATASETS) or set(summary.dataset) != set(DATASETS):
            mismatches.append("summary datasets")
        if summary.selected_epoch.nunique() != 1 or selected != int(history.loc[history.validation_mae.idxmin(), "epoch"]):
            mismatches.append("checkpoint selection")
        config_audit.append({"seed": seed, "status": "PASS" if not mismatches else "FAIL",
                             "selected_epoch": selected, "issues": "; ".join(mismatches)})
    if any(row["status"] != "PASS" for row in config_audit):
        raise ValueError(f"config audit failed: {config_audit}")
    for dataset in DATASETS:
        reference = None
        for method in METHODS:
            for seed in SEEDS:
                path, summary_path = paths(seed, method, dataset)
                frame = pd.read_csv(path, dtype={"image_id": str}).sort_values("image_id")
                if frame.empty or frame.image_id.isna().any() or frame.image_id.duplicated().any():
                    raise ValueError(f"invalid image IDs: {path}")
                labels = frame.label.to_numpy()
                if not np.isin(labels, range(5)).all():
                    raise ValueError(f"invalid grades: {path}")
                alignment = list(zip(frame.image_id, labels))
                if reference is None:
                    reference = alignment
                if alignment != reference:
                    raise ValueError(f"image or label alignment mismatch: {path}")
                frame = add_prediction_metrics(frame)
                y = frame.label.to_numpy(int)
                pred = frame.prediction.to_numpy(int)
                severe = frame.actual_severe_error.to_numpy(float)
                forecast = frame.forecast_q.to_numpy(float)
                measured = {
                    "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(5)))),
                    "mae": float(np.abs(pred - y).mean()),
                    "actual_severe": float(severe.mean()),
                    "severe_tail": float(frame.severe_tail_prob.mean()),
                    "forecast_q": float(forecast.mean()),
                    "brier": float(np.square(forecast - severe).mean()),
                    "ece": severe_ece(frame),
                }
                if method == "ce_squared_emd":
                    summary = pd.read_csv(summary_path).set_index("dataset").loc[dataset]
                else:
                    summary = pd.read_csv(summary_path).query(
                        "dataset == @dataset and method == @method and seed == @seed"
                    ).iloc[0]
                for metric, column in (("qwk", "qwk_high"), ("mae", "mae_high"),
                                       ("severe_tail", "severe_r2_high")):
                    if not np.isclose(measured[metric], float(summary[column]), atol=1e-5):
                        raise ValueError(f"summary mismatch: {path} / {metric}")
                metrics.append({"dataset": dataset, "method": method, "seed": seed, **measured})
                audit.append({
                    "dataset": dataset, "method": method, "seed": seed,
                    "n_images": len(frame), "path": str(path.relative_to(ROOT)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
    seed_metrics = pd.DataFrame(metrics)
    summary_rows, paired_rows = [], []
    for dataset in DATASETS:
        for method in METHODS:
            block = seed_metrics.query("dataset == @dataset and method == @method")
            row = {"dataset": dataset, "method": method, "n_seeds": len(block)}
            for metric in METRICS:
                avg, sd, low, high = mean_ci(block[metric].to_numpy(float))
                row.update({f"{metric}_mean": avg, f"{metric}_sd": sd,
                            f"{metric}_ci95_low": low, f"{metric}_ci95_high": high})
            summary_rows.append(row)
        tail = seed_metrics.query("dataset == @dataset and method == 'tail_only'").set_index("seed").loc[list(SEEDS)]
        for method in ("mixed_ce", "ce_squared_emd"):
            other = seed_metrics.query("dataset == @dataset and method == @method").set_index("seed").loc[list(SEEDS)]
            for metric in METRICS:
                delta = (tail[metric] - other[metric]).to_numpy(float)
                avg, sd, low, high = mean_ci(delta)
                paired_rows.append({
                    "dataset": dataset, "comparison": f"tail_only-minus-{method}",
                    "metric": metric, "n_seeds": len(delta), "mean_delta": avg,
                    "sd_delta": sd, "ci95_low": low, "ci95_high": high,
                    "sign_flip_p": exact_sign_flip_pvalue(delta),
                    "tail_wins": int(np.sum(delta > 0 if metric == "qwk" else delta < 0)),
                })
    OUT.mkdir(parents=True, exist_ok=True)
    seed_metrics.to_csv(OUT / "seed_metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / "method_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / "paired_seed_intervals.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "prediction_audit.csv", index=False)
    pd.DataFrame(config_audit).to_csv(OUT / "config_audit.csv", index=False)
    (OUT / "metadata.json").write_text(json.dumps({
        "comparison": "CE + normalized squared-CDF EMD, not standalone EMD",
        "new_runs": 5, "seeds": list(SEEDS),
        "source_protocol": str((EXPERIMENT / "protocol.json").relative_to(ROOT)),
        "inference": "paired training-seed 95% t intervals; exact sign-flip; unadjusted exploratory",
        "ece": "10 equal-width bins on label-free severe-error forecast",
        "limitations": "external-development exposure, no patient IDs, one backbone",
    }, indent=2), encoding="utf-8")
    print(f"Audited {len(audit)} prediction files; wrote {OUT}")


if __name__ == "__main__":
    run()
