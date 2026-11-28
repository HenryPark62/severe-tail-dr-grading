"""Analyze the locked CORN / CDW-CE comparator runs against the main panel.

Protocol: docs/ordinal_comparator_protocol.md. Primary metrics are the actual
severe-error rate (|error| >= 2) and MAE; QWK and label-conditioned severe-tail
risk are secondary. IDRiD is the official 516-image release for every method.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

import idrid_official
from analyze_revision_30epoch_main import (
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    metrics_from_counts,
    prediction_path,
)


ROOT = Path(__file__).resolve().parents[1]
COMPARATORS = ROOT / "experiments" / "revision_ordinal_comparators_v1"
LIMITED = ROOT / "experiments" / "revision_ordinal_limited5"
# Coefficient 1, selected over seeds 101/202/303 (advisor C16); see
# experiments/revision_tuning_v2/selection.json.
TUNED = ROOT / "experiments" / "revision_tuning_v2" / "confirmation"
OUT = ROOT / "experiments" / "revision_ordinal_comparators_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
EXTERNAL = ("messidor2", "idrid", "ddr")
METHODS = ("tail_only", "mixed_ce", "ce_squared_emd", "ce_squared_emd_tuned", "corn", "cdw_ce_alpha")
LABELS = {
    "tail_only": "Tail-guarded (Ours)",
    "mixed_ce": "CE",
    "ce_squared_emd": "CE + squared-CDF (2)",
    "ce_squared_emd_tuned": "CE + squared-CDF (1)",
    "corn": "CORN",
    "cdw_ce_alpha": "CDW-CE",
}
METRICS = ("qwk", "mae", "actual_severe", "severe_tail", "accuracy", "macro_f1")
LOWER_IS_BETTER = {"mae", "actual_severe", "severe_tail"}


def path_for(seed: int, method: str, dataset: str) -> Path:
    if method in ("tail_only", "mixed_ce"):
        return prediction_path(seed, method, dataset)
    if method == "ce_squared_emd":
        base = LIMITED / f"seed{seed}_ce_squared_emd"
        if dataset == "idrid":
            return idrid_official.prediction_file("ordinal_limited", base.name, method)
        return base / "predictions" / f"{dataset}_{method}_predictions.csv"
    name = "idrid_official" if dataset == "idrid" else dataset
    if method == "ce_squared_emd_tuned":
        return TUNED / f"seed{seed}_squared_cdf_1" / "predictions" / f"{name}_ce_squared_emd_predictions.csv"
    folder = {"corn": "corn", "cdw_ce_alpha": "cdw_ce"}[method]
    return COMPARATORS / f"seed{seed}_{folder}" / "predictions" / f"{name}_{method}_predictions.csv"


def load(seed: int, method: str, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(path_for(seed, method, dataset), dtype={"image_id": str})
    if frame.image_id.duplicated().any():
        raise ValueError(f"duplicate image IDs: {seed} {method} {dataset}")
    return add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))


def seed_metrics(frame: pd.DataFrame, prediction: np.ndarray | None = None) -> dict[str, float]:
    y = frame.label.to_numpy(int)
    pred = frame.prediction.to_numpy(int) if prediction is None else prediction
    error = np.abs(pred - y)
    return {
        "qwk": cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(5))),
        "mae": error.mean(),
        "actual_severe": (error >= 2).mean(),
        "severe_tail": frame.severe_tail_prob.mean(),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=list(range(5)), zero_division=0),
    }


def corn_native_prediction(frame: pd.DataFrame) -> np.ndarray:
    probs = frame[[f"prob_{k}" for k in range(5)]].to_numpy(float)
    survival = np.cumsum(probs[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return (survival > 0.5).sum(axis=1)


def t_interval(values: np.ndarray) -> tuple[float, float, float, float]:
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return mean, sd, mean - half, mean + half


def bootstrap(frames: dict[str, list[pd.DataFrame]], dataset_index: int, n: int = 1000) -> list[dict]:
    reference = frames["tail_only"][0]
    image_index = pd.Index(reference.image_id)
    counts = np.zeros((len(METHODS), len(image_index), 25), dtype=np.int32)
    for method_index, method in enumerate(METHODS):
        for frame in frames[method]:
            positions = image_index.get_indexer(frame.image_id)
            cells = 5 * frame.label.to_numpy(int) + frame.prediction.to_numpy(int)
            np.add.at(counts[method_index], (positions, cells), 1)
    rng = np.random.default_rng(20261021 + dataset_index)
    samples = np.empty((n, len(METHODS), 3))
    for iteration in range(n):
        weights = np.bincount(rng.integers(0, len(image_index), len(image_index)), minlength=len(image_index))
        samples[iteration] = metrics_from_counts(np.einsum("mij,i->mj", counts, weights))
    point = metrics_from_counts(counts.sum(axis=1))
    rows = []
    for comparator_index, comparator in enumerate(METHODS[1:], start=1):
        deltas = samples[:, 0] - samples[:, comparator_index]
        low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
        for metric_index, metric in enumerate(("qwk", "mae", "actual_severe")):
            rows.append({
                "comparison": f"tail_only-minus-{comparator}", "metric": metric,
                "point": point[0, metric_index] - point[comparator_index, metric_index],
                "ci_low": low[metric_index], "ci_high": high[metric_index], "resamples": n,
            })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seed_rows, native_rows, boot_rows = [], [], []
    for dataset_index, dataset in enumerate(DATASETS):
        frames: dict[str, list[pd.DataFrame]] = {}
        reference = None
        for method in METHODS:
            frames[method] = []
            for seed in SEEDS:
                frame = load(seed, method, dataset)
                key = list(zip(frame.image_id, frame.label))
                if reference is None:
                    reference = key
                elif key != reference:
                    raise ValueError(f"unpaired images or labels: {seed} {method} {dataset}")
                frames[method].append(frame)
                seed_rows.append({"dataset": dataset, "method": method, "seed": seed,
                                  "n_images": len(frame), **seed_metrics(frame)})
                if method == "corn":
                    native = corn_native_prediction(frame)
                    native_rows.append({"dataset": dataset, "seed": seed,
                                        "agreement_with_argmax": float((native == frame.prediction).mean()),
                                        **seed_metrics(frame, native)})
        boot_rows += [{"dataset": dataset, **row} for row in bootstrap(frames, dataset_index)]

    seeds = pd.DataFrame(seed_rows)
    external = seeds[seeds.dataset.isin(EXTERNAL)]
    external_mean = (external.groupby(["method", "seed"], as_index=False)[list(METRICS)].mean()
                     .assign(dataset="external_mean"))
    weighted_rows = []
    for (method, seed), block in external.groupby(["method", "seed"]):
        weights = block.n_images.to_numpy(float)
        weighted_rows.append({"method": method, "seed": seed, "dataset": "external_weighted",
                              **{m: float(np.average(block[m], weights=weights)) for m in METRICS}})
    seeds_all = pd.concat([seeds, external_mean, pd.DataFrame(weighted_rows)], ignore_index=True)

    summary = []
    for (dataset, method), block in seeds_all.groupby(["dataset", "method"], sort=False):
        row = {"dataset": dataset, "method": method, "n_seeds": len(block)}
        for metric in METRICS:
            row[f"{metric}_mean"] = block[metric].mean()
            row[f"{metric}_sd"] = block[metric].std(ddof=1)
        summary.append(row)

    paired = []
    for dataset, block in seeds_all.groupby("dataset", sort=False):
        tail = block[block.method == "tail_only"].set_index("seed").loc[list(SEEDS)]
        for comparator in METHODS[1:]:
            other = block[block.method == comparator].set_index("seed").loc[list(SEEDS)]
            for metric in METRICS:
                delta = (tail[metric] - other[metric]).to_numpy(float)
                mean, sd, low, high = t_interval(delta)
                better = delta < 0 if metric in LOWER_IS_BETTER else delta > 0
                paired.append({"dataset": dataset, "comparison": f"tail_only-minus-{comparator}",
                               "metric": metric, "mean_delta": mean, "sd_delta": sd,
                               "ci95_low": low, "ci95_high": high,
                               "sign_flip_p": exact_sign_flip_pvalue(delta),
                               "tail_wins": int(better.sum())})
        # Coefficient sensitivity of the squared-CDF comparator (1 minus 2).
        tuned = block[block.method == "ce_squared_emd_tuned"].set_index("seed").loc[list(SEEDS)]
        old = block[block.method == "ce_squared_emd"].set_index("seed").loc[list(SEEDS)]
        for metric in METRICS:
            delta = (tuned[metric] - old[metric]).to_numpy(float)
            mean, sd, low, high = t_interval(delta)
            paired.append({"dataset": dataset, "comparison": "ce_squared_emd_tuned-minus-ce_squared_emd",
                           "metric": metric, "mean_delta": mean, "sd_delta": sd,
                           "ci95_low": low, "ci95_high": high,
                           "sign_flip_p": exact_sign_flip_pvalue(delta), "tail_wins": np.nan})

    seeds_all.to_csv(OUT / "seed_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "method_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_seed_intervals.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_paired_deltas.csv", index=False)
    pd.DataFrame(native_rows).to_csv(OUT / "corn_native_decoding.csv", index=False)

    table = pd.DataFrame(summary)
    table["method"] = table.method.map(LABELS)
    print(table[["dataset", "method", "qwk_mean", "mae_mean", "actual_severe_mean", "severe_tail_mean"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
