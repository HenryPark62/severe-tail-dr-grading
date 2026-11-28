"""Post hoc analyses requested in the advisor review of 2026-10-27.

Uses only saved predictions and training histories; no model is retrained or
re-evaluated. Sections:

  C3   three-grade error threshold and clinical boundary crossings
  C10  empirical tightness of the Proposition 2 sandwich bounds
  C15  ties in internal validation MAE (earliest versus latest minimum)
  C18  dataset-size-weighted external means
  C19  label-free severe forecast gap and temperature scaling
  C21  direction of severe errors for true grade 2
  C23  adjacent-ambiguity share of predictive distributions
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import cohen_kappa_score

from analyze_ordinal_comparators import COMPARATORS, LIMITED, path_for
from analyze_revision_30epoch_main import (
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    history_path,
    mean_ci,
    prediction_path,
    severe_ece,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_advisor_analysis_20261027"
SINGLE = ROOT / "experiments" / "revision_single_resolution_30epoch_v1"
SEEDS = (7, 42, 123, 2024, 2025)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
EXTERNAL = ("messidor2", "idrid", "ddr")
METHODS = (
    "tail_only",
    "mixed_ce",
    "edo_tail_split",
    "balanced_softmax",
    "weighted_focal",
    "corn",
    "cdw_ce_alpha",
    "ce_squared_emd",
)
LABELS = {
    "tail_only": "Tail-guarded",
    "mixed_ce": "CE",
    "edo_tail_split": "Split EDO",
    "balanced_softmax": "Balanced softmax",
    "weighted_focal": "Weighted focal",
    "corn": "CORN",
    "cdw_ce_alpha": "CDW-CE",
    "ce_squared_emd": "CE + squared-CDF",
}
GRADES = np.arange(5)
EPS = 1e-12


def load(seed: int, method: str, dataset: str) -> pd.DataFrame:
    if method in {"edo_tail_split", "balanced_softmax", "weighted_focal"}:
        path = prediction_path(seed, method, dataset)
    else:
        path = path_for(seed, method, dataset)
    frame = pd.read_csv(path, dtype={"image_id": str})
    if frame.image_id.duplicated().any():
        raise ValueError(f"duplicate image IDs: {path}")
    frame = add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))
    frame["seed"] = seed
    return frame


def probs_of(frame: pd.DataFrame) -> np.ndarray:
    return frame[[f"prob_{k}" for k in GRADES]].to_numpy(float)


def load_all() -> dict[tuple[int, str, str], pd.DataFrame]:
    cache = {}
    for dataset in DATASETS:
        reference = None
        for method in METHODS:
            for seed in SEEDS:
                frame = load(seed, method, dataset)
                keys = frame[["image_id", "label"]].reset_index(drop=True)
                if reference is None:
                    reference = keys
                elif not keys.equals(reference):
                    raise ValueError(f"image/label mismatch: {seed} {method} {dataset}")
                cache[(seed, method, dataset)] = frame
    return cache


# ---------------------------------------------------------------- metrics


def hard_metrics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame.label.to_numpy(int)
    pred = frame.prediction.to_numpy(int)
    probs = probs_of(frame)
    distance = np.abs(GRADES[None, :] - y[:, None])
    error = pred - y
    referable_true = y >= 2
    referable_pred = pred >= 2
    urgent_true = y >= 3
    urgent_pred = pred >= 3
    return {
        "n": len(y),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic", labels=list(GRADES)),
        "mae": np.abs(error).mean(),
        "severe2": (np.abs(error) >= 2).mean(),
        "severe3": (np.abs(error) >= 3).mean(),
        "tail2": (probs * (distance >= 2)).sum(axis=1).mean(),
        "tail3": (probs * (distance >= 3)).sum(axis=1).mean(),
        "under2": (error <= -2).mean(),
        "over2": (error >= 2).mean(),
        # clinical boundaries: referable (grade >= 2), urgent (grade >= 3)
        "boundary_cross": ((referable_true != referable_pred) | (urgent_true != urgent_pred)).mean(),
        "missed_referable": (referable_true & ~referable_pred).mean(),
        "false_referable": (~referable_true & referable_pred).mean(),
        "missed_urgent": (urgent_true & ~urgent_pred).mean(),
        "false_urgent": (~urgent_true & urgent_pred).mean(),
    }


def per_seed_table(cache) -> pd.DataFrame:
    rows = []
    for (seed, method, dataset), frame in cache.items():
        rows.append({"seed": seed, "method": method, "dataset": dataset, **hard_metrics(frame)})
    return pd.DataFrame(rows)


METRIC_COLUMNS = (
    "qwk", "mae", "severe2", "severe3", "tail2", "tail3", "under2", "over2",
    "boundary_cross", "missed_referable", "false_referable", "missed_urgent", "false_urgent",
)


def external_means(seed_table: pd.DataFrame) -> pd.DataFrame:
    """Unweighted and image-count-weighted external means per seed and method."""
    rows = []
    external = seed_table.loc[seed_table.dataset.isin(EXTERNAL)]
    for (seed, method), group in external.groupby(["seed", "method"]):
        weights = group.n.to_numpy(float)
        for scheme, w in (("external_mean", np.ones_like(weights)), ("external_weighted", weights)):
            row = {"seed": seed, "method": method, "dataset": scheme, "n": weights.sum()}
            for column in METRIC_COLUMNS:
                row[column] = float(np.average(group[column].to_numpy(float), weights=w))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(seed_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, method), group in seed_table.groupby(["dataset", "method"], sort=False):
        row = {"dataset": dataset, "method": method}
        for column in METRIC_COLUMNS:
            values = group[column].to_numpy(float)
            row[f"{column}_mean"] = values.mean()
            row[f"{column}_sd"] = values.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired(seed_table: pd.DataFrame, columns, primary: str = "tail_only") -> pd.DataFrame:
    rows = []
    for dataset, group in seed_table.groupby("dataset", sort=False):
        base = group.loc[group.method == primary].set_index("seed").sort_index()
        for comparator in METHODS:
            if comparator == primary:
                continue
            other = group.loc[group.method == comparator].set_index("seed").sort_index()
            for column in columns:
                deltas = base[column].to_numpy(float) - other[column].to_numpy(float)
                avg, sd, low, high = mean_ci(deltas)
                rows.append(
                    {
                        "dataset": dataset,
                        "comparator": comparator,
                        "metric": column,
                        "mean_delta": avg,
                        "ci_low": low,
                        "ci_high": high,
                        "sign_flip_p": exact_sign_flip_pvalue(deltas),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C10


def sandwich_tightness(cache) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            frames = [cache[(seed, method, dataset)] for seed in SEEDS]
            y = np.concatenate([f.label.to_numpy(int) for f in frames])
            pred = np.concatenate([f.prediction.to_numpy(int) for f in frames])
            probs = np.concatenate([probs_of(f) for f in frames])
            d_hard = np.abs(pred - y)
            distance = np.abs(GRADES[None, :] - y[:, None])
            hard = {
                "t1": (d_hard >= 1).mean(),
                "t2": (d_hard >= 2).mean(),
                "ed": d_hard.mean(),
                "ed2": (d_hard**2).mean(),
            }
            soft = {
                "t1": (probs * (distance >= 1)).sum(axis=1).mean(),
                "t2": (probs * (distance >= 2)).sum(axis=1).mean(),
                "ed": (probs * distance).sum(axis=1).mean(),
                "ed2": (probs * distance**2).sum(axis=1).mean(),
            }
            for kind, v in (("hard", hard), ("predictive", soft)):
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "kind": kind,
                        "T1": v["t1"],
                        "T2": v["t2"],
                        "abs_ratio": (v["ed"] - v["t1"]) / v["t2"],  # in [1, 3]
                        "sq_ratio": (v["ed2"] - v["t1"]) / v["t2"],  # in [3, 15]
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C15


def history_files() -> dict[tuple[str, int], Path]:
    files = {}
    for seed in SEEDS:
        for method in ("tail_only", "mixed_ce", "edo_tail_split", "balanced_softmax", "weighted_focal"):
            files[(method, seed)] = history_path(seed, method)
        files[("ce_squared_emd", seed)] = next((LIMITED / f"seed{seed}_ce_squared_emd").rglob("history.csv"))
        files[("corn", seed)] = next((COMPARATORS / f"seed{seed}_corn").rglob("history.csv"))
        files[("cdw_ce_alpha", seed)] = next((COMPARATORS / f"seed{seed}_cdw_ce").rglob("history.csv"))
        for condition in ("single_ce", "single_tail"):
            files[(condition, seed)] = next((SINGLE / f"seed{seed}_{condition}").rglob("history.csv"))
    return files


def checkpoint_ties() -> pd.DataFrame:
    rows = []
    for (method, seed), path in history_files().items():
        history = pd.read_csv(path)
        best = history.validation_mae.min()
        tied = history.loc[np.isclose(history.validation_mae, best, atol=1e-12)]
        earliest, latest = tied.iloc[0], tied.iloc[-1]
        rows.append(
            {
                "method": method,
                "seed": seed,
                "n_tied_epochs": len(tied),
                "tied_epochs": " ".join(str(int(e)) for e in tied.epoch),
                "min_mae": best,
                "earliest_epoch": int(earliest.epoch),
                "latest_epoch": int(latest.epoch),
                "earliest_qwk": earliest.validation_qwk,
                "latest_qwk": latest.validation_qwk,
                "earliest_tail": earliest.validation_tail,
                "latest_tail": latest.validation_tail,
                "epoch30_mae": history.validation_mae.iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def tie_rule_internal_deltas(ties: pd.DataFrame) -> pd.DataFrame:
    """Internal Tail-guarded minus CE under the earliest and latest tie-break."""
    rows = []
    for rule in ("earliest", "latest"):
        for metric, lower_is_better in (("tail", True), ("qwk", False)):
            tg = ties.loc[ties.method == "tail_only"].sort_values("seed")[f"{rule}_{metric}"].to_numpy()
            ce = ties.loc[ties.method == "mixed_ce"].sort_values("seed")[f"{rule}_{metric}"].to_numpy()
            deltas = tg - ce
            avg, _, low, high = mean_ci(deltas)
            rows.append(
                {
                    "rule": rule,
                    "metric": f"aptos_{metric}",
                    "mean_delta": avg,
                    "ci_low": low,
                    "ci_high": high,
                    "tail_guarded_wins": int(np.sum(deltas < 0 if lower_is_better else deltas > 0)),
                    "paired_t_p": float(stats.ttest_1samp(deltas, 0.0).pvalue),
                    "sign_flip_p": exact_sign_flip_pvalue(deltas),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C19


def temperature_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, EPS, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        scaled = temperature_probs(probs, float(np.exp(log_t)))
        return -np.log(np.clip(scaled[np.arange(len(labels)), labels], EPS, 1.0)).mean()

    result = optimize.minimize_scalar(nll, bounds=(np.log(0.05), np.log(50.0)), method="bounded")
    return float(np.exp(result.x))


def forecast_frame(frame: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    pred = frame.prediction.to_numpy(int)
    q = (probs * (np.abs(GRADES[None, :] - pred[:, None]) >= 2)).sum(axis=1)
    return pd.DataFrame({"forecast_q": q, "actual_severe_error": frame.actual_severe_error.to_numpy(float)})


def calibration_scores(f: pd.DataFrame) -> dict[str, float]:
    return {
        "actual": f.actual_severe_error.mean(),
        "mean_q": f.forecast_q.mean(),
        "brier": float(np.mean((f.forecast_q - f.actual_severe_error) ** 2)),
        "ece": severe_ece(f),
    }


def temperature_analysis(cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_rows = []
    pooled = {}
    for method in METHODS:
        for seed in SEEDS:
            internal = cache[(seed, method, "aptos_valid")]
            t_internal = fit_temperature(probs_of(internal), internal.label.to_numpy(int))
            for dataset in DATASETS:
                frame = cache[(seed, method, dataset)]
                probs = probs_of(frame)
                t_oracle = fit_temperature(probs, frame.label.to_numpy(int))
                variants = {
                    "none": (1.0, probs),
                    "internal_T": (t_internal, temperature_probs(probs, t_internal)),
                    "oracle_T": (t_oracle, temperature_probs(probs, t_oracle)),
                }
                for variant, (temperature, scaled) in variants.items():
                    f = forecast_frame(frame, scaled)
                    pooled.setdefault((dataset, method, variant), []).append(f)
                    seed_rows.append(
                        {
                            "seed": seed,
                            "method": method,
                            "dataset": dataset,
                            "variant": variant,
                            "temperature": temperature,
                            **calibration_scores(f),
                        }
                    )
    pooled_rows = []
    seed_table = pd.DataFrame(seed_rows)
    for (dataset, method, variant), frames in pooled.items():
        temps = seed_table.loc[
            (seed_table.dataset == dataset) & (seed_table.method == method) & (seed_table.variant == variant),
            "temperature",
        ]
        pooled_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "variant": variant,
                "temperature_mean": temps.mean(),
                **calibration_scores(pd.concat(frames, ignore_index=True)),
            }
        )
    return seed_table, pd.DataFrame(pooled_rows)


# ---------------------------------------------------------------- C21, C23


def grade2_direction(cache) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for method in ("mixed_ce", "tail_only"):
            frames = pd.concat([cache[(seed, method, dataset)] for seed in SEEDS], ignore_index=True)
            group = frames.loc[frames.label == 2]
            probs = probs_of(group)
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n_grade2_predictions": len(group),
                    "pred_0": (group.prediction == 0).mean(),
                    "pred_1": (group.prediction == 1).mean(),
                    "pred_2": (group.prediction == 2).mean(),
                    "pred_3": (group.prediction == 3).mean(),
                    "pred_4": (group.prediction == 4).mean(),
                    "tail_mass_grade0": probs[:, 0].mean(),
                    "tail_mass_grade4": probs[:, 4].mean(),
                }
            )
    return pd.DataFrame(rows)


def ambiguity_regime(cache, epsilon: float = 0.05) -> pd.DataFrame:
    """Share of predictive distributions with mass >= 1 - eps on two adjacent grades.

    The CE distribution, before and after internal temperature scaling, stands
    in for the unknown posterior eta. a_bar is evaluated on the same plug-in;
    Theorem 1(iii) bounds KL(eta || p*) by lambda * a_bar.
    """
    rows = []
    severe = (np.abs(GRADES[:, None] - GRADES[None, :]) >= 2).astype(float)
    for dataset in DATASETS:
        for method in ("mixed_ce", "tail_only"):
            for scaling in ("none", "internal_T"):
                parts, actual = [], []
                for seed in SEEDS:
                    frame = cache[(seed, method, dataset)]
                    probs = probs_of(frame)
                    if scaling == "internal_T":
                        internal = cache[(seed, method, "aptos_valid")]
                        probs = temperature_probs(
                            probs, fit_temperature(probs_of(internal), internal.label.to_numpy(int))
                        )
                    parts.append(probs)
                    actual.append(frame.actual_severe_error.to_numpy(float))
                probs, actual = np.concatenate(parts), np.concatenate(actual)
                adjacent_mass = (probs[:, :-1] + probs[:, 1:]).max(axis=1)
                a = probs @ severe  # a_k = sum_y p_y 1{|k-y|>=2}
                a_bar = (probs * a).sum(axis=1)
                adjacent = adjacent_mass >= 1 - epsilon
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "scaling": scaling,
                        "epsilon": epsilon,
                        "adjacent_share": adjacent.mean(),
                        "mean_a_bar": a_bar.mean(),
                        "severe_rate_adjacent": actual[adjacent].mean(),
                        "severe_rate_nonadjacent": actual[~adjacent].mean() if (~adjacent).any() else np.nan,
                        "share_of_severe_in_adjacent": actual[adjacent].sum() / max(actual.sum(), 1),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- output


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        cells = [fmt(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = load_all()

    seed_table = per_seed_table(cache)
    seed_table = pd.concat([seed_table, external_means(seed_table)], ignore_index=True)
    seed_table.to_csv(OUT / "seed_metrics.csv", index=False)
    summary = summarize(seed_table)
    summary.to_csv(OUT / "method_summary.csv", index=False)
    deltas = paired(seed_table, METRIC_COLUMNS)
    deltas.to_csv(OUT / "paired_seed_deltas.csv", index=False)

    tightness = sandwich_tightness(cache)
    tightness.to_csv(OUT / "sandwich_tightness.csv", index=False)
    ties = checkpoint_ties()
    ties.to_csv(OUT / "checkpoint_ties.csv", index=False)
    tie_deltas = tie_rule_internal_deltas(ties)
    tie_deltas.to_csv(OUT / "tie_rule_internal_deltas.csv", index=False)
    temp_seed, temp_pooled = temperature_analysis(cache)
    temp_seed.to_csv(OUT / "temperature_seed.csv", index=False)
    temp_pooled.to_csv(OUT / "temperature_pooled.csv", index=False)
    grade2 = grade2_direction(cache)
    grade2.to_csv(OUT / "grade2_direction.csv", index=False)
    regime = ambiguity_regime(cache)
    regime.to_csv(OUT / "ambiguity_regime.csv", index=False)

    view = lambda cols: summary[["dataset", "method"] + [f"{c}_mean" for c in cols]]
    tied = ties.loc[ties.n_tied_epochs > 1]
    lines = [
        "# Advisor-review post hoc analyses (2026-10-27)",
        "",
        "Saved predictions and histories only; no retraining.",
        "",
        "## C3: two- and three-grade thresholds, clinical boundaries",
        "",
        markdown_table(view(("severe2", "severe3", "tail3", "boundary_cross", "missed_referable",
                             "false_referable", "missed_urgent", "false_urgent"))),
        "",
        "## C18: external means (unweighted vs image-weighted)",
        "",
        markdown_table(view(("qwk", "mae", "severe2")).loc[
            summary.dataset.isin(["external_mean", "external_weighted"])
        ]),
        "",
        "## Paired seed deltas, Tail-guarded minus comparator (selected)",
        "",
        markdown_table(deltas.loc[deltas.metric.isin(["severe3", "qwk", "mae", "severe2", "false_urgent", "false_referable"])
                                  & deltas.dataset.isin(list(EXTERNAL) + ["external_weighted"])]),
        "",
        "## C10: Proposition 2 ratios (abs in [1,3], sq in [3,15])",
        "",
        markdown_table(tightness),
        "",
        f"## C15: validation-MAE ties ({len(tied)} of {len(ties)} runs)",
        "",
        markdown_table(tied),
        "",
        "Internal Tail-guarded minus CE under each tie-break:",
        "",
        markdown_table(tie_deltas),
        "",
        "## C19: temperature scaling (pooled over seeds)",
        "",
        markdown_table(temp_pooled),
        "",
        "## C21: true grade 2 predictions (pooled)",
        "",
        markdown_table(grade2),
        "",
        "## C23: adjacent-ambiguity regime (plug-in posterior)",
        "",
        markdown_table(regime),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
