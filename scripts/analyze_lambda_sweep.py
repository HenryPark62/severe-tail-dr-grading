"""C5 penalty-weight sweep analysis (protocol: docs/advisor_experiments_protocol_20261027.md).

lambda in {0, 2, 5, 10}: lambda 0 is the main-panel CE run and lambda 5 the
main-panel Tail-guarded run for the same seeds; lambda 2 and 10 come from
experiments/revision_lambda_sweep_v1. Outputs go to
experiments/revision_lambda_sweep_analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_advisor_revision import (
    METRIC_COLUMNS,
    fit_temperature,
    hard_metrics,
    markdown_table,
    probs_of,
)
from analyze_revision_30epoch_main import (
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    history_path,
    mean_ci,
    metrics_from_counts,
    prediction_path,
)


ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "experiments" / "revision_lambda_sweep_v1"
OUT = ROOT / "experiments" / "revision_lambda_sweep_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
LAMBDAS = (0.0, 2.0, 5.0, 10.0)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
EXTERNAL = ("messidor2", "idrid", "ddr")
# Predicted direction of each internal quantity as lambda grows (Theorem 1).
THEORY = {"tail2": -1, "nll": +1, "temperature": +1, "adjacent_share": +1}
GRADES = np.arange(5)


def run_name(lam: float) -> str:
    return f"tail_lambda{lam:g}"


def prediction_file(seed: int, lam: float, dataset: str) -> Path:
    if lam == 0.0:
        return prediction_path(seed, "mixed_ce", dataset)
    if lam == 5.0:
        return prediction_path(seed, "tail_only", dataset)
    name = "idrid_official" if dataset == "idrid" else dataset
    return SWEEP / f"seed{seed}_{run_name(lam)}" / "predictions" / f"{name}_tail_only_predictions.csv"


def history_file(seed: int, lam: float) -> Path:
    if lam == 0.0:
        return history_path(seed, "mixed_ce")
    if lam == 5.0:
        return history_path(seed, "tail_only")
    return SWEEP / f"seed{seed}_{run_name(lam)}" / "tail_only" / "history.csv"


def load(seed: int, lam: float, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(prediction_file(seed, lam, dataset), dtype={"image_id": str})
    if frame.image_id.duplicated().any():
        raise ValueError(f"duplicate image IDs: {seed} {lam} {dataset}")
    return add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))


def load_all() -> dict[tuple[int, float, str], pd.DataFrame]:
    cache = {}
    for dataset in DATASETS:
        reference = None
        for lam in LAMBDAS:
            for seed in SEEDS:
                frame = load(seed, lam, dataset)
                keys = frame[["image_id", "label"]].reset_index(drop=True)
                if reference is None:
                    reference = keys
                elif not keys.equals(reference):
                    raise ValueError(f"image/label mismatch: {seed} {lam} {dataset}")
                cache[(seed, lam, dataset)] = frame
    return cache


def internal_quantities(frame: pd.DataFrame) -> dict[str, float]:
    probs = probs_of(frame)
    labels = frame.label.to_numpy(int)
    distance = np.abs(GRADES[None, :] - labels[:, None])
    t1 = (probs * (distance >= 1)).sum(axis=1)
    t2 = (probs * (distance >= 2)).sum(axis=1)
    return {
        "tail2": t2.mean(),
        "nll": -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean(),
        "temperature": fit_temperature(probs, labels),
        "adjacent_share": (t1 - t2).sum() / t1.sum(),
    }


def theory_trends(internal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for quantity, sign in THEORY.items():
        rhos = []
        for seed in SEEDS:
            group = internal.loc[internal.seed == seed].sort_values("lam")
            rhos.append(stats.spearmanr(group.lam, group[quantity]).statistic)
        rhos = np.asarray(rhos, float)
        all_predicted = bool(np.all(np.sign(rhos) == sign))
        rows.append(
            {
                "quantity": quantity,
                "predicted_sign": sign,
                "rho_per_seed": " ".join(f"{r:+.2f}" for r in rhos),
                "mean_rho": rhos.mean(),
                "t_p": float(stats.ttest_1samp(rhos, 0.0).pvalue),
                "sign_flip_p": exact_sign_flip_pvalue(rhos),
                "verdict": "supported" if all_predicted else "not resolved",
            }
        )
    return pd.DataFrame(rows)


def checkpoint_epochs() -> pd.DataFrame:
    rows = []
    for lam in LAMBDAS:
        for seed in SEEDS:
            history = pd.read_csv(history_file(seed, lam))
            best = history.validation_mae.min()
            tied = history.loc[np.isclose(history.validation_mae, best, atol=1e-12)]
            rows.append(
                {
                    "lam": lam,
                    "seed": seed,
                    "earliest_epoch": int(tied.epoch.iloc[0]),
                    "latest_epoch": int(tied.epoch.iloc[-1]),
                    "min_mae": best,
                    "earliest_tail": tied.validation_tail.iloc[0],
                    "latest_tail": tied.validation_tail.iloc[-1],
                }
            )
    return pd.DataFrame(rows)


def seed_metrics(cache) -> pd.DataFrame:
    rows = []
    for (seed, lam, dataset), frame in cache.items():
        rows.append({"seed": seed, "lam": lam, "dataset": dataset, **hard_metrics(frame)})
    table = pd.DataFrame(rows)
    external = table.loc[table.dataset.isin(EXTERNAL)]
    extra = []
    for (seed, lam), group in external.groupby(["seed", "lam"]):
        weights = group.n.to_numpy(float)
        for scheme, w in (("external_mean", np.ones_like(weights)), ("external_weighted", weights)):
            row = {"seed": seed, "lam": lam, "dataset": scheme, "n": weights.sum()}
            for column in METRIC_COLUMNS:
                row[column] = float(np.average(group[column].to_numpy(float), weights=w))
            extra.append(row)
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, lam), group in table.groupby(["dataset", "lam"], sort=False):
        row = {"dataset": dataset, "lam": lam}
        for column in METRIC_COLUMNS:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sd"] = group[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in table.groupby("dataset", sort=False):
        for lam in (2.0, 10.0):
            for reference in (5.0, 0.0):
                a = group.loc[group.lam == lam].set_index("seed").sort_index()
                b = group.loc[group.lam == reference].set_index("seed").sort_index()
                for column in ("qwk", "mae", "severe2", "severe3", "tail2"):
                    deltas = a[column].to_numpy(float) - b[column].to_numpy(float)
                    avg, _, low, high = mean_ci(deltas)
                    rows.append({"dataset": dataset, "comparison": f"lambda{lam:g}-minus-lambda{reference:g}",
                                 "metric": column, "mean_delta": avg, "ci_low": low, "ci_high": high,
                                 "sign_flip_p": exact_sign_flip_pvalue(deltas)})
    return pd.DataFrame(rows)


def paired_bootstrap(cache, n: int = 1000) -> pd.DataFrame:
    """Image-cluster bootstrap of pooled five-seed predictions, shared resamples."""
    rows = []
    for index, dataset in enumerate(DATASETS):
        ids = cache[(SEEDS[0], LAMBDAS[0], dataset)].image_id.to_numpy()
        counts = np.zeros((len(LAMBDAS), len(ids), 25), dtype=np.int16)
        for li, lam in enumerate(LAMBDAS):
            for seed in SEEDS:
                frame = cache[(seed, lam, dataset)]
                if not np.array_equal(frame.image_id.to_numpy(), ids):
                    raise ValueError("bootstrap inputs are not aligned")
                cells = 5 * frame.label.to_numpy(int) + frame.prediction.to_numpy(int)
                counts[li, np.arange(len(ids)), cells] += 1
        point = metrics_from_counts(counts.sum(axis=1))
        rng = np.random.default_rng(20261027 + index)
        samples = np.empty((n, len(LAMBDAS), 3))
        for it in range(n):
            weights = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
            samples[it] = metrics_from_counts(np.einsum("mij,i->mj", counts, weights))
        for lam in (2.0, 10.0):
            for reference in (5.0, 0.0):
                a, b = LAMBDAS.index(lam), LAMBDAS.index(reference)
                deltas = samples[:, a] - samples[:, b]
                low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
                for mi, metric in enumerate(("qwk", "mae", "severe2")):
                    rows.append({"dataset": dataset, "comparison": f"lambda{lam:g}-minus-lambda{reference:g}",
                                 "metric": metric, "point": point[a, mi] - point[b, mi],
                                 "ci_low": low[mi], "ci_high": high[mi]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = load_all()
    internal = pd.DataFrame(
        [{"seed": seed, "lam": lam, **internal_quantities(cache[(seed, lam, "aptos_valid")])}
         for lam in LAMBDAS for seed in SEEDS]
    )
    internal.to_csv(OUT / "internal_quantities.csv", index=False)
    trends = theory_trends(internal)
    trends.to_csv(OUT / "theory_trends.csv", index=False)
    epochs = checkpoint_epochs()
    epochs.to_csv(OUT / "checkpoint_epochs.csv", index=False)
    table = seed_metrics(cache)
    table.to_csv(OUT / "seed_metrics.csv", index=False)
    summary = summarize(table)
    summary.to_csv(OUT / "summary_by_lambda.csv", index=False)
    seed_deltas = paired_seed(table)
    seed_deltas.to_csv(OUT / "paired_seed_deltas.csv", index=False)
    boot = paired_bootstrap(cache)
    boot.to_csv(OUT / "bootstrap_deltas.csv", index=False)

    means = internal.groupby("lam")[list(THEORY)].mean().reset_index()
    lines = [
        "# C5 penalty-weight sweep",
        "",
        "## Internal quantities (five-seed means)",
        "",
        markdown_table(means),
        "",
        "## Theory trends (Spearman per seed over lambda 0, 2, 5, 10)",
        "",
        markdown_table(trends),
        "",
        "## External and internal metrics by lambda (means)",
        "",
        markdown_table(summary[["dataset", "lam", "qwk_mean", "mae_mean", "severe2_mean",
                                "severe3_mean", "tail2_mean"]]),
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
