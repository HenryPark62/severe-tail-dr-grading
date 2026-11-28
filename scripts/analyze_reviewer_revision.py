"""Analyze the locked reviewer-revision protocol with hierarchical bootstrap."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "reviewer_revision_v2.json"
DEFAULT_ROOT = ROOT / "experiments" / "reviewer_revision_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--confirmatory-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def qwk_from_confusion(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=float).reshape(5, 5)
    total = matrix.sum()
    if total == 0:
        return float("nan")
    weights = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / total
    denominator = float((expected * weights).sum())
    return float(1.0 - (matrix * weights).sum() / denominator) if denominator else float("nan")


def metrics_from_arrays(labels: np.ndarray, predictions: np.ndarray, referral_threshold: int) -> dict[str, float]:
    for array in (labels, predictions):
        array = np.asarray(array)
        if array.size == 0 or not np.isin(array, np.arange(5)).all():
            raise ValueError("expected nonempty integer grades 0..4")
    if np.asarray(labels).size != np.asarray(predictions).size:
        raise ValueError("labels and predictions must align")
    labels = np.asarray(labels, dtype=int).ravel()
    predictions = np.asarray(predictions, dtype=int).ravel()
    matrix = np.zeros((5, 5), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    error = predictions - labels
    actual_referral = labels >= referral_threshold
    predicted_referral = predictions >= referral_threshold
    tp = np.logical_and(actual_referral, predicted_referral).sum()
    fn = np.logical_and(actual_referral, ~predicted_referral).sum()
    tn = np.logical_and(~actual_referral, ~predicted_referral).sum()
    fp = np.logical_and(~actual_referral, predicted_referral).sum()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {
        "qwk": qwk_from_confusion(matrix),
        "mae": float(np.abs(error).mean()),
        "actual_severe": float((np.abs(error) >= 2).mean()),
        "severe_undergrade": float((error <= -2).mean()),
        "severe_overgrade": float((error >= 2).mean()),
        "referral_sensitivity": float(sensitivity),
        "referral_specificity": float(specificity),
        "referral_ppv": float(ppv),
        "referral_npv": float(npv),
        "referral_balanced_accuracy": float((sensitivity + specificity) / 2),
    }


def exact_sign_flip(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        return float("nan")
    observed = abs(float(values.mean()))
    extreme = sum(
        abs(float(np.mean(values * np.asarray(signs)))) >= observed - 1e-15
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    )
    return extreme / (2 ** len(values))


def load_predictions(root: Path, methods: list[str], seeds: list[int]) -> dict[tuple[str, int, str], pd.DataFrame]:
    cache = {}
    datasets = None
    for method in methods:
        for seed in seeds:
            run = root / "confirmation" / method / f"seed{seed}"
            summary_path = run / "summary.csv"
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            current = set(pd.read_csv(summary_path).dataset)
            datasets = current if datasets is None else datasets
            if current != datasets:
                raise ValueError("confirmation runs do not contain identical datasets")
            for dataset in sorted(current):
                path = run / "predictions" / f"{dataset}_{method}_predictions.csv"
                frame = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)
                if frame.image_id.duplicated().any():
                    raise ValueError(f"duplicate image IDs in {path}")
                cache[(method, seed, dataset)] = frame
    return cache


def paired_arrays(
    cache: dict[tuple[str, int, str], pd.DataFrame],
    methods: list[str], seeds: list[int], dataset: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    reference = cache[(methods[0], seeds[0], dataset)]
    image_ids = reference.image_id.astype(str).tolist()
    labels = reference.label.to_numpy(int)
    predictions = np.empty((len(methods), len(seeds), len(image_ids)), dtype=np.int8)
    for method_index, method in enumerate(methods):
        for seed_index, seed in enumerate(seeds):
            frame = cache[(method, seed, dataset)]
            if frame.image_id.astype(str).tolist() != image_ids or not np.array_equal(frame.label, labels):
                raise ValueError(f"unpaired predictions for {dataset}, {method}, seed {seed}")
            predictions[method_index, seed_index] = frame.prediction.to_numpy(np.int8)
    return labels, predictions, image_ids


def hierarchical_bootstrap(
    labels: np.ndarray,
    predictions: np.ndarray,
    n: int,
    random_seed: int,
    referral_threshold: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    metric_names = list(metrics_from_arrays(labels, predictions[0, 0], referral_threshold))
    point = np.empty((predictions.shape[0], len(metric_names)))
    def mean_seed_metrics(y, pred):
        rows = [metrics_from_arrays(y, row, referral_threshold) for row in pred]
        return np.mean([[row[name] for name in metric_names] for row in rows], axis=0)
    for method in range(predictions.shape[0]):
        point[method] = mean_seed_metrics(labels, predictions[method])
    rng = np.random.default_rng(random_seed)
    samples = np.empty((n, predictions.shape[0], len(metric_names)))
    for iteration in range(n):
        seed_indices = rng.integers(0, predictions.shape[1], predictions.shape[1])
        image_indices = rng.integers(0, predictions.shape[2], predictions.shape[2])
        sampled_labels = labels[image_indices]
        for method in range(predictions.shape[0]):
            sampled_predictions = predictions[method][seed_indices][:, image_indices]
            samples[iteration, method] = mean_seed_metrics(sampled_labels, sampled_predictions)
    return metric_names, point, samples


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    methods = list(cfg["confirmation_methods"])
    seeds = list(cfg["confirmation_seeds"])
    out = args.output_dir or (args.experiment_root / "analysis")
    cache = load_predictions(args.experiment_root, methods, seeds)
    datasets = sorted({key[2] for key in cache})
    referral_threshold = int(cfg["clinical"]["referable_grade_threshold"])
    bootstrap_n = int(cfg["bootstrap"]["resamples"])
    bootstrap_seed = int(cfg["bootstrap"]["random_seed"])
    seed_rows = []
    method_ci_rows = []
    delta_rows = []
    for dataset_index, dataset in enumerate(datasets):
        labels, predictions, _ = paired_arrays(cache, methods, seeds, dataset)
        for method_index, method in enumerate(methods):
            for seed_index, seed in enumerate(seeds):
                values = metrics_from_arrays(labels, predictions[method_index, seed_index], referral_threshold)
                seed_rows.append({"dataset": dataset, "method": method, "seed": seed, **values})
        names, point, samples = hierarchical_bootstrap(
            labels, predictions, bootstrap_n, bootstrap_seed + dataset_index, referral_threshold
        )
        low, high = np.nanquantile(samples, [0.025, 0.975], axis=0)
        for method_index, method in enumerate(methods):
            for metric_index, metric in enumerate(names):
                method_ci_rows.append({"dataset": dataset, "method": method, "metric": metric,
                                       "point": point[method_index, metric_index],
                                       "ci_low": low[method_index, metric_index],
                                       "ci_high": high[method_index, metric_index],
                                       "finite_resamples": int(np.isfinite(samples[:, method_index, metric_index]).sum()),
                                       "resamples": bootstrap_n})
        tail_index = methods.index("tail_only")
        for comparator_index, comparator in enumerate(methods):
            if comparator == "tail_only":
                continue
            deltas = samples[:, tail_index] - samples[:, comparator_index]
            delta_low, delta_high = np.nanquantile(deltas, [0.025, 0.975], axis=0)
            for metric_index, metric in enumerate(names):
                delta_rows.append({"dataset": dataset, "comparison": f"tail_only-minus-{comparator}",
                                   "metric": metric,
                                   "point": point[tail_index, metric_index] - point[comparator_index, metric_index],
                                   "ci_low": delta_low[metric_index], "ci_high": delta_high[metric_index],
                                   "finite_resamples": int(np.isfinite(deltas[:, metric_index]).sum()),
                                   "resamples": bootstrap_n})
    seed_frame = pd.DataFrame(seed_rows)
    paired_rows = []
    for dataset in datasets:
        block = seed_frame.loc[seed_frame.dataset == dataset]
        tail = block.loc[block.method == "tail_only"].set_index("seed")
        for comparator in methods:
            if comparator == "tail_only":
                continue
            other = block.loc[block.method == comparator].set_index("seed")
            for metric in [column for column in seed_frame if column not in {"dataset", "method", "seed"}]:
                values = (tail[metric] - other[metric]).to_numpy(float)
                mean = float(values.mean())
                sd = float(values.std(ddof=1))
                half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
                paired_rows.append({"dataset": dataset, "comparison": f"tail_only-minus-{comparator}",
                                    "metric": metric, "mean_delta": mean,
                                    "ci_low": mean - half, "ci_high": mean + half,
                                    "exact_sign_flip_p": exact_sign_flip(values)})
    out.mkdir(parents=True, exist_ok=True)
    seed_frame.to_csv(out / "seed_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "seed_paired_intervals.csv", index=False)
    pd.DataFrame(method_ci_rows).to_csv(out / "hierarchical_method_intervals.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(out / "hierarchical_paired_deltas.csv", index=False)
    metadata = {
        "bootstrap_unit": "paired resampling of training seeds and image IDs",
        "design": "crossed seed/image bootstrap, not patient bootstrap",
        "estimand": "mean per-seed metric, including QWK",
        "multiplicity": "unadjusted exploratory intervals and p-values; no familywise significance claim",
        "resamples": bootstrap_n,
        "referral_grade_threshold": referral_threshold,
        "exploratory_datasets": cfg.get("exploratory_datasets", []),
        "confirmatory_manifest": str(args.confirmatory_manifest) if args.confirmatory_manifest else None,
    }
    (out / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
