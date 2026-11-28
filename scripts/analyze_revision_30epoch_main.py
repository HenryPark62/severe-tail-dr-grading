"""Build the locked five-seed, 30-epoch manuscript analysis."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, mean_absolute_error

import idrid_official


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "experiments" / "revision_30epoch_external_v1"
BASELINES = ROOT / "experiments" / "revision_30epoch_baselines_v1"
OUT = ROOT / "experiments" / "revision_30epoch_main_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
METHODS = (
    "mixed_ce",
    "tail_only",
    "edo_tail_split",
    "balanced_softmax",
    "weighted_focal",
)
DATASET_LABELS = {
    "aptos_valid": "APTOS",
    "messidor2": "Messidor-2",
    "idrid": "IDRiD",
    "ddr": "DDR",
}
METHOD_LABELS = {
    "mixed_ce": "CE",
    "tail_only": "Tail-guarded",
    "edo_tail_split": "Split EDO",
    "balanced_softmax": "Balanced softmax",
    "weighted_focal": "Weighted focal",
}
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
METRICS = {
    "qwk_high": "QWK",
    "mae_high": "MAE",
    "severe_r2_high": "Severe-tail",
}
LOCKED_CONFIG = {
    "image_size": 224,
    "resolutions": [112, 168, 224],
    "batch_size": 16,
    "epochs": 30,
    "lr": 5e-5,
    "backbone": "convnext_tiny",
    "pretrained": True,
    "freeze_backbone": False,
    "checkpoint_selection": "internal_mae",
}


def source_condition(method: str) -> str:
    return {
        "mixed_ce": "multi_ce",
        "tail_only": "multi_tail",
        "edo_tail_split": "multi_split_batch",
    }[method]


def convergence_run(seed: int, method: str) -> Path:
    condition = source_condition(method)
    if seed == 7:
        experiment = (
            "revision_convergence_v1"
            if method == "mixed_ce"
            else "revision_convergence_recovery_v1"
        )
    else:
        experiment = "revision_convergence_remaining4_v1"
    return ROOT / "experiments" / experiment / f"seed{seed}_{condition}"


def run_dir(seed: int, method: str) -> Path:
    if method in {"mixed_ce", "tail_only", "edo_tail_split"}:
        return EXTERNAL / f"seed{seed}_{method}"
    return BASELINES / f"seed{seed}_{method}"


def training_dir(seed: int, method: str) -> Path:
    if method in {"mixed_ce", "tail_only", "edo_tail_split"}:
        return convergence_run(seed, method)
    return run_dir(seed, method)


def prediction_path(seed: int, method: str, dataset: str) -> Path:
    if dataset == "idrid":
        return idrid_official.prediction_file("main_30epoch", training_dir(seed, method).name, method)
    if method in {"mixed_ce", "tail_only", "edo_tail_split"}:
        base = convergence_run(seed, method) if dataset == "aptos_valid" else run_dir(seed, method)
    else:
        base = run_dir(seed, method)
    return base / "predictions" / f"{dataset}_{method}_predictions.csv"


def config_path(seed: int, method: str) -> Path:
    return training_dir(seed, method) / method / "config.json"


def history_path(seed: int, method: str) -> Path:
    return training_dir(seed, method) / method / "history.csv"


def exact_sign_flip_pvalue(deltas: np.ndarray) -> float:
    observed = abs(float(deltas.mean()))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(deltas)):
        statistic = abs(float(np.mean(np.asarray(signs) * deltas)))
        extreme += statistic >= observed - 1e-15
    return extreme / (2 ** len(deltas))


def mean_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    n = len(values)
    avg = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return avg, sd, avg - half, avg + half


def severe_ece(frame: pd.DataFrame, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (frame.forecast_q >= low) & (
            frame.forecast_q <= high if index == bins - 1 else frame.forecast_q < high
        )
        if mask.any():
            group = frame.loc[mask]
            value += len(group) / len(frame) * abs(
                group.actual_severe_error.mean() - group.forecast_q.mean()
            )
    return float(value)


def add_prediction_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    probs = frame[[f"prob_{grade}" for grade in range(5)]].to_numpy(float)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("invalid probabilities")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probabilities do not sum to one")
    labels = frame.label.to_numpy(int)
    predictions = frame.prediction.to_numpy(int)
    if not np.array_equal(predictions, probs.argmax(axis=1)):
        raise ValueError("prediction is not probability argmax")
    classes = np.arange(5)[None, :]
    label_tail = (probs * (np.abs(classes - labels[:, None]) >= 2)).sum(axis=1)
    if not np.allclose(label_tail, frame.severe_tail_prob, atol=1e-5):
        raise ValueError("exported severe tail is inconsistent")
    frame["actual_severe_error"] = (np.abs(predictions - labels) >= 2).astype(float)
    frame["forecast_q"] = (
        probs * (np.abs(classes - predictions[:, None]) >= 2)
    ).sum(axis=1)
    return frame


def load_run_metrics() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        for method in METHODS:
            path = run_dir(seed, method) / "summary.csv"
            frame = pd.read_csv(path)
            if set(frame.dataset) != set(DATASETS) or len(frame) != len(DATASETS):
                raise ValueError(f"incomplete summary: {path}")
            if set(frame.method) != {method}:
                raise ValueError(f"method mismatch: {path}")
            frame = idrid_official.replace_summary_row(
                frame, "main_30epoch", training_dir(seed, method).name
            )
            frame["seed"] = seed
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["seed", "method", "dataset"]).any() or len(result) != 100:
        raise ValueError("expected 100 unique run metric rows")
    return result


def validate_configs(run_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for method in METHODS:
            path = config_path(seed, method)
            config = json.loads(path.read_text(encoding="utf-8"))
            mismatches = []
            for key, expected in LOCKED_CONFIG.items():
                if config.get(key) != expected:
                    mismatches.append(f"{key}={config.get(key)!r}, expected {expected!r}")
            worker_note = f"num_workers={config.get('num_workers')}"
            if config.get("num_workers") not in {0, 4}:
                mismatches.append(f"unexpected {worker_note}")
            history = pd.read_csv(history_path(seed, method))
            if len(history) != 30 or history.epoch.tolist() != list(range(1, 31)):
                mismatches.append("history is not exactly epochs 1..30")
            earliest_best = int(history.loc[history.validation_mae.idxmin(), "epoch"])
            selected = int(
                run_metrics.loc[
                    (run_metrics.seed == seed)
                    & (run_metrics.method == method)
                    & (run_metrics.dataset == "aptos_valid"),
                    "selected_epoch",
                ].iloc[0]
            )
            if selected != earliest_best:
                mismatches.append(
                    f"selected_epoch={selected}, earliest minimum MAE epoch={earliest_best}"
                )
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "config_path": str(path),
                    "selected_epoch": selected,
                    "earliest_minimum_mae_epoch": earliest_best,
                    "status": "PASS" if not mismatches else "FAIL",
                    "operational_note": worker_note,
                    "details": "; ".join(mismatches),
                }
            )
    result = pd.DataFrame(rows)
    if set(result.status) != {"PASS"}:
        raise ValueError(result.loc[result.status == "FAIL"].to_string(index=False))
    return result


def summarize_runs(run_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, method), group in run_metrics.groupby(["dataset", "method"], sort=False):
        row = {"dataset": dataset, "method": method, "n_seeds": group.seed.nunique()}
        for metric in METRICS:
            avg, sd, low, high = mean_ci(group[metric].to_numpy(float))
            row.update(
                {
                    f"{metric}_mean": avg,
                    f"{metric}_sd": sd,
                    f"{metric}_ci_low": low,
                    f"{metric}_ci_high": high,
                }
            )
        row["selected_epoch_mean"] = group.selected_epoch.mean()
        row["selected_epoch_sd"] = group.selected_epoch.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed_tests(run_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary = "tail_only"
    for dataset in DATASETS:
        dataset_rows = run_metrics.loc[run_metrics.dataset == dataset]
        primary_rows = dataset_rows.loc[dataset_rows.method == primary].set_index("seed")
        for comparator in METHODS:
            if comparator == primary:
                continue
            other = dataset_rows.loc[dataset_rows.method == comparator].set_index("seed")
            if not primary_rows.index.equals(other.index):
                raise ValueError("unpaired seed rows")
            for metric in METRICS:
                deltas = primary_rows[metric].to_numpy(float) - other[metric].to_numpy(float)
                avg, sd, low, high = mean_ci(deltas)
                lower_is_better = metric != "qwk_high"
                wins = int(np.sum(deltas < 0 if lower_is_better else deltas > 0))
                rows.append(
                    {
                        "dataset": dataset,
                        "comparison": f"tail_only-minus-{comparator}",
                        "metric": metric,
                        "n": len(deltas),
                        "mean_delta": avg,
                        "sd_delta": sd,
                        "ci95_low": low,
                        "ci95_high": high,
                        "paired_t_p": float(stats.ttest_rel(primary_rows[metric], other[metric]).pvalue),
                        "exact_sign_flip_p": exact_sign_flip_pvalue(deltas),
                        "tail_only_wins": wins,
                    }
                )
    return pd.DataFrame(rows)


def load_predictions(method: str, dataset: str) -> pd.DataFrame:
    frames = []
    reference_ids = None
    reference_labels = None
    for seed in SEEDS:
        path = prediction_path(seed, method, dataset)
        frame = pd.read_csv(path, dtype={"image_id": str})
        frame["seed"] = seed
        if len(frame) != frame.image_id.nunique():
            raise ValueError(f"duplicate image IDs: {path}")
        indexed = frame.set_index("image_id").sort_index()
        if reference_ids is None:
            reference_ids = indexed.index
            reference_labels = indexed.label
        elif not indexed.index.equals(reference_ids) or not indexed.label.equals(reference_labels):
            raise ValueError(f"seed image/label mismatch: {path}")
        frames.append(add_prediction_metrics(frame))
    return pd.concat(frames, ignore_index=True)


def prediction_metric_row(frame: pd.DataFrame, dataset: str, method: str, seed: int | str) -> dict:
    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "rows": len(frame),
        "qwk": cohen_kappa_score(frame.label, frame.prediction, weights="quadratic"),
        "mae": mean_absolute_error(frame.label, frame.prediction),
        "actual_severe_error_rate": frame.actual_severe_error.mean(),
        "label_conditioned_tail": frame.severe_tail_prob.mean(),
        "forecast_q": frame.forecast_q.mean(),
        "severe_brier": np.mean((frame.forecast_q - frame.actual_severe_error) ** 2),
        "severe_ece_10bin": severe_ece(frame),
    }


def analyze_predictions() -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    seed_rows = []
    pooled_rows = []
    cache = {}
    for dataset in DATASETS:
        reference = None
        for method in METHODS:
            frame = load_predictions(method, dataset)
            keys = frame[["image_id", "seed", "label"]].sort_values(["image_id", "seed"]).reset_index(drop=True)
            if reference is None:
                reference = keys
            elif not keys.equals(reference):
                raise ValueError(f"methods have different image/seed/label keys for {dataset}")
            cache[(dataset, method)] = frame
            for seed, group in frame.groupby("seed"):
                seed_rows.append(prediction_metric_row(group, dataset, method, int(seed)))
            pooled_rows.append(prediction_metric_row(frame, dataset, method, "pooled"))
    return pd.DataFrame(seed_rows), pd.DataFrame(pooled_rows), cache


def metrics_from_counts(counts: np.ndarray) -> np.ndarray:
    matrices = np.asarray(counts, dtype=float).reshape(-1, 5, 5)
    distance = np.abs(np.arange(5)[:, None] - np.arange(5)[None, :])
    total = matrices.sum(axis=(1, 2))
    expected = (
        matrices.sum(axis=2)[:, :, None]
        * matrices.sum(axis=1)[:, None, :]
        / total[:, None, None]
    )
    numerator = (matrices * distance**2).sum(axis=(1, 2))
    denominator = (expected * distance**2).sum(axis=(1, 2))
    if (denominator == 0).any():
        raise ValueError("degenerate bootstrap resample")
    return np.column_stack(
        (
            1 - numerator / denominator,
            (matrices * distance).sum(axis=(1, 2)) / total,
            (matrices * (distance >= 2)).sum(axis=(1, 2)) / total,
        )
    )


def bootstrap_analysis(cache: dict[tuple[str, str], pd.DataFrame], n: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_names = ("qwk", "mae", "actual_severe_error")
    method_rows = []
    delta_rows = []
    for dataset_index, dataset in enumerate(DATASETS):
        frames = []
        reference = None
        for method in METHODS:
            frame = cache[(dataset, method)].set_index(["image_id", "seed"]).sort_index()
            if reference is None:
                reference = frame
            elif not frame.index.equals(reference.index) or not frame.label.equals(reference.label):
                raise ValueError("bootstrap inputs are not paired")
            frames.append(frame)
        image_ids = reference.index.get_level_values("image_id").unique()
        image_index = pd.Index(image_ids)
        counts = np.zeros((len(METHODS), len(image_ids), 25), dtype=np.int16)
        for method_index, frame in enumerate(frames):
            labels = frame.label.to_numpy(int)
            predictions = frame.prediction.to_numpy(int)
            positions = image_index.get_indexer(frame.index.get_level_values("image_id"))
            np.add.at(counts[method_index], (positions, 5 * labels + predictions), 1)
        point = metrics_from_counts(counts.sum(axis=1))
        rng = np.random.default_rng(20261008 + dataset_index)
        samples = np.empty((n, len(METHODS), len(metric_names)))
        for iteration in range(n):
            weights = np.bincount(
                rng.integers(0, len(image_ids), len(image_ids)), minlength=len(image_ids)
            )
            samples[iteration] = metrics_from_counts(np.einsum("mij,i->mj", counts, weights))
        low, high = np.quantile(samples, [0.025, 0.975], axis=0)
        for method_index, method in enumerate(METHODS):
            row = {
                "dataset": dataset,
                "method": method,
                "n_images": len(image_ids),
                "n_seeds": len(SEEDS),
                "resamples": n,
            }
            for metric_index, metric in enumerate(metric_names):
                row.update(
                    {
                        f"{metric}_point": point[method_index, metric_index],
                        f"{metric}_ci_low": low[method_index, metric_index],
                        f"{metric}_ci_high": high[method_index, metric_index],
                    }
                )
            method_rows.append(row)
        primary_index = METHODS.index("tail_only")
        for comparator in METHODS:
            if comparator == "tail_only":
                continue
            comparator_index = METHODS.index(comparator)
            deltas = samples[:, primary_index] - samples[:, comparator_index]
            delta_low, delta_high = np.quantile(deltas, [0.025, 0.975], axis=0)
            for metric_index, metric in enumerate(metric_names):
                delta_rows.append(
                    {
                        "dataset": dataset,
                        "comparison": f"tail_only-minus-{comparator}",
                        "metric": metric,
                        "point": point[primary_index, metric_index] - point[comparator_index, metric_index],
                        "ci_low": delta_low[metric_index],
                        "ci_high": delta_high[metric_index],
                        "resamples": n,
                    }
                )
    return pd.DataFrame(method_rows), pd.DataFrame(delta_rows)


def calibration_rows(cache: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    rows = []
    edges = np.linspace(0.0, 1.0, 11)
    for dataset in ("idrid", "ddr"):
        for method in METHODS:
            frame = cache[(dataset, method)]
            for bin_index in range(10):
                low, high = edges[bin_index], edges[bin_index + 1]
                mask = (frame.forecast_q >= low) & (
                    frame.forecast_q <= high if bin_index == 9 else frame.forecast_q < high
                )
                group = frame.loc[mask]
                if not group.empty:
                    rows.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "bin": bin_index,
                            "count": len(group),
                            "forecast_q": group.forecast_q.mean(),
                            "actual_severe_error_rate": group.actual_severe_error.mean(),
                        }
                    )
    return pd.DataFrame(rows)


METHOD_COLORS = {
    "mixed_ce": "#343a40",
    "tail_only": "#0077b6",
    "edo_tail_split": "#d1495b",
    "balanced_softmax": "#008300",
    "weighted_focal": "#e9a03b",
}


def legend_label(method: str) -> str:
    """Method name for figure legends; marks the proposed loss."""
    return METHOD_LABELS[method] + (" (Ours)" if method == "tail_only" else "")


def apply_paper_style() -> None:
    """Shared plain style for manuscript result figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "normal",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "grid.color": "#e3e3e3",
            "grid.linewidth": 0.6,
        }
    )


def jpeg_options(extension: str) -> dict:
    """Pillow defaults (quality 75, 4:2:0 chroma) blur text; keep JPGs near-lossless."""
    return {"pil_kwargs": {"quality": 95, "subsampling": 0}} if extension == "jpg" else {}


def ours_last(methods: tuple[str, ...]) -> tuple[str, ...]:
    """Figure order with Tail-guarded (Ours) at the end of legends and groups."""
    return tuple(m for m in methods if m != "tail_only") + tuple(m for m in methods if m == "tail_only")


def plot_convergence() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for method in ours_last(METHODS):
        values = []
        for seed in SEEDS:
            history = pd.read_csv(history_path(seed, method)).sort_values("epoch")
            values.append(history.validation_mae.to_numpy(float))
        array = np.vstack(values)
        avg, sd = array.mean(axis=0), array.std(axis=0, ddof=1)
        epochs = np.arange(1, 31)
        ax.plot(epochs, avg, linewidth=1.6, color=METHOD_COLORS[method], label=legend_label(method))
        ax.fill_between(epochs, avg - sd, avg + sd, color=METHOD_COLORS[method], alpha=0.08, linewidth=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE")
    ax.set_xlim(1, 30)
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for extension in ("png", "jpg", "pdf"):
        fig.savefig(OUT / f"convergence_30epoch.{extension}", dpi=300, **jpeg_options(extension))
    plt.close(fig)


def plot_calibration(rows: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)
    for ax, dataset in zip(axes, ("idrid", "ddr")):
        max_count = rows.loc[rows.dataset == dataset, "count"].max()
        for method, color in METHOD_COLORS.items():
            group = rows.loc[(rows.dataset == dataset) & (rows.method == method)]
            ax.plot(
                group.forecast_q,
                group.actual_severe_error_rate,
                linewidth=1.1,
                color=color,
                label=METHOD_LABELS[method],
            )
            ax.scatter(
                group.forecast_q,
                group.actual_severe_error_rate,
                s=6 + 60 * np.sqrt(group["count"] / max_count),
                color=color,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.9, color="#555555")
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("Mean forecast $q$")
        ax.set_xlim(-0.02, 1.0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed severe-error rate")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    for extension in ("png", "jpg", "pdf"):
        fig.savefig(OUT / f"calibration_30epoch.{extension}", dpi=300, **jpeg_options(extension))
    plt.close(fig)


def plot_paired_deltas(paired: pd.DataFrame) -> None:
    comparators = ("mixed_ce", "edo_tail_split", "balanced_softmax")
    datasets = ("messidor2", "idrid", "ddr")
    metric_order = ("qwk_high", "mae_high", "severe_r2_high")
    raw = np.zeros((len(datasets) * len(comparators), len(metric_order)))
    labels = []
    row_index = 0
    for dataset in datasets:
        for comparator in comparators:
            labels.append(f"{DATASET_LABELS[dataset]} vs {METHOD_LABELS[comparator]}")
            for metric_index, metric in enumerate(metric_order):
                row = paired.loc[
                    (paired.dataset == dataset)
                    & (paired.comparison == f"tail_only-minus-{comparator}")
                    & (paired.metric == metric)
                ].iloc[0]
                raw[row_index, metric_index] = row.mean_delta
            row_index += 1
    favorable = raw.copy()
    favorable[:, 1:] *= -1
    scales = np.max(np.abs(favorable), axis=0)
    display = favorable / scales
    fig, ax = plt.subplots(figsize=(4.4, 5.4))
    # pcolormesh keeps the cells as vector patches, so they stay sharp in the PDF.
    image = ax.pcolormesh(
        np.arange(display.shape[1] + 1) - 0.5, np.arange(display.shape[0] + 1) - 0.5, display,
        cmap="RdBu", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), edgecolors="none",
    )
    ax.set_xlim(-0.5, display.shape[1] - 0.5)
    ax.set_ylim(display.shape[0] - 0.5, -0.5)
    ax.set_aspect("equal")
    for row in range(raw.shape[0]):
        for column in range(raw.shape[1]):
            ink = "white" if abs(display[row, column]) > 0.6 else "black"
            ax.text(column, row, f"{raw[row, column]:+.3f}", ha="center", va="center", fontsize=8, color=ink)
    ax.set_xticks(range(3), [r"$\Delta$QWK", r"$\Delta$MAE", r"$\Delta$tail"])
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = make_axes_locatable(ax).append_axes("right", size=0.18, pad=0.12)
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("Scaled effect")
    bar.outline.set_visible(False)
    fig.tight_layout()
    for extension in ("png", "jpg", "pdf"):
        fig.savefig(OUT / f"paired_delta_30epoch.{extension}", dpi=300, bbox_inches="tight", **jpeg_options(extension))
    plt.close(fig)


def plot_per_grade(run_metrics: pd.DataFrame) -> None:
    methods = ("mixed_ce", "edo_tail_split", "balanced_softmax", "tail_only")
    colors = tuple(METHOD_COLORS[method] for method in methods)
    datasets = ("messidor2", "idrid", "ddr")
    grades = np.arange(5)
    width = 0.19
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, dataset in zip(axes, datasets):
        for method_index, (method, color) in enumerate(zip(methods, colors)):
            group = run_metrics.loc[
                (run_metrics.dataset == dataset) & (run_metrics.method == method)
            ]
            values = np.array(
                [group[f"severe_r2_high_grade{grade}"].mean() for grade in grades]
            )
            errors = np.array(
                [group[f"severe_r2_high_grade{grade}"].std(ddof=1) for grade in grades]
            )
            positions = grades + (method_index - 1.5) * width
            ax.bar(
                positions,
                values,
                width,
                yerr=errors,
                color=color,
                error_kw={"elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7},
                label=legend_label(method),
            )
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xlabel("True grade")
        ax.set_xticks(grades)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"Severe-tail risk $T_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for extension in ("png", "jpg", "pdf"):
        fig.savefig(OUT / f"per_grade_tail_30epoch.{extension}", dpi=300, **jpeg_options(extension))
    plt.close(fig)


def write_summary(
    method_summary: pd.DataFrame,
    paired: pd.DataFrame,
    prediction_pooled: pd.DataFrame,
) -> None:
    lines = [
        "# Locked 30-Epoch Main Analysis",
        "",
        "All methods use five seeds and checkpoints selected by the earliest minimum "
        "APTOS internal-validation MAE. External datasets are evaluation-only.",
        "",
        "## Method Summary",
        "",
        "| Dataset | Method | QWK | MAE | Severe-tail | Selected epoch |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for method in METHODS:
            row = method_summary.loc[
                (method_summary.dataset == dataset) & (method_summary.method == method)
            ].iloc[0]
            lines.append(
                f"| {dataset} | {METHOD_LABELS[method]} | "
                f"{row.qwk_high_mean:.3f} +/- {row.qwk_high_sd:.3f} | "
                f"{row.mae_high_mean:.3f} +/- {row.mae_high_sd:.3f} | "
                f"{row.severe_r2_high_mean:.3f} +/- {row.severe_r2_high_sd:.3f} | "
                f"{row.selected_epoch_mean:.1f} +/- {row.selected_epoch_sd:.1f} |"
            )
    lines.extend(
        [
            "",
            "## Tail-guarded Paired Comparisons",
            "",
            "Delta is Tail-guarded minus comparator. Positive favors Tail-guarded for QWK; "
            "negative favors Tail-guarded for MAE and severe-tail.",
            "",
            "| Dataset | Comparator | Metric | Delta [95% t CI] | Wins | t p | Sign-flip p |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in paired.iterrows():
        comparator = row.comparison.removeprefix("tail_only-minus-")
        lines.append(
            f"| {row.dataset} | {METHOD_LABELS[comparator]} | {METRICS[row.metric]} | "
            f"{row.mean_delta:.4f} [{row.ci95_low:.4f}, {row.ci95_high:.4f}] | "
            f"{int(row.tail_only_wins)}/5 | {row.paired_t_p:.4f} | "
            f"{row.exact_sign_flip_p:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Pooled Prediction Metrics",
            "",
            "| Dataset | Method | QWK | MAE | Actual severe | Tail | Forecast q | Brier | ECE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in prediction_pooled.iterrows():
        lines.append(
            f"| {row.dataset} | {METHOD_LABELS[row.method]} | {row.qwk:.3f} | "
            f"{row.mae:.3f} | {row.actual_severe_error_rate:.3f} | "
            f"{row.label_conditioned_tail:.3f} | {row.forecast_q:.3f} | "
            f"{row.severe_brier:.3f} | {row.severe_ece_10bin:.3f} |"
        )
    lines.extend(
        [
            "",
            "With five seed pairs, the minimum attainable two-sided exact sign-flip "
            "p-value is 0.0625. Seed-level inference is exploratory.",
        ]
    )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run_metrics = load_run_metrics()
    config_audit = validate_configs(run_metrics)
    method_summary = summarize_runs(run_metrics)
    paired = paired_seed_tests(run_metrics)
    prediction_seed, prediction_pooled, cache = analyze_predictions()
    bootstrap_methods, bootstrap_deltas = bootstrap_analysis(cache)
    calibration = calibration_rows(cache)

    run_metrics.to_csv(OUT / "run_metrics.csv", index=False)
    config_audit.to_csv(OUT / "config_audit.csv", index=False)
    method_summary.to_csv(OUT / "method_summary.csv", index=False)
    paired.to_csv(OUT / "paired_seed_tests.csv", index=False)
    prediction_seed.to_csv(OUT / "prediction_seed_metrics.csv", index=False)
    prediction_pooled.to_csv(OUT / "prediction_pooled_metrics.csv", index=False)
    bootstrap_methods.to_csv(OUT / "bootstrap_method_ci.csv", index=False)
    bootstrap_deltas.to_csv(OUT / "bootstrap_paired_deltas.csv", index=False)
    calibration.to_csv(OUT / "calibration_bins.csv", index=False)
    plot_convergence()
    plot_calibration(calibration)
    plot_paired_deltas(paired)
    plot_per_grade(run_metrics)
    write_summary(method_summary, paired, prediction_pooled)
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
