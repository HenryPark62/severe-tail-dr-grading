"""Exact de-tilting of saved Tail-guarded predictions (Theorem on identifiability).

Uses only saved predictions; no model is retrained or re-evaluated. For each
Tail-guarded prediction p of the 224 branch, N = diag(1/p) - lambda * A with the
two-grade cost A and lambda = 3 * lambda_tail = 15 (the single-view coefficient
of the idealized population analysis). When N is positive definite, the
de-tilted distribution is N^{-1} 1 / (1' N^{-1} 1); otherwise p is kept.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import analyze_advisor_revision as ar
from analyze_revision_30epoch_main import mean_ci, severe_ece


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_detilt_20261111"
K = 5
GRADES = np.arange(K)
COST = (np.abs(GRADES[:, None] - GRADES[None, :]) >= 2).astype(float)
LAMBDA = 15.0
EPS = 1e-12


def detilt(probs: np.ndarray, lam: float = LAMBDA) -> tuple[np.ndarray, np.ndarray]:
    out = probs.copy()
    defined = np.zeros(len(probs), dtype=bool)
    for i, p in enumerate(np.clip(probs, EPS, 1.0)):
        n = np.diag(1.0 / p) - lam * COST
        if np.linalg.eigvalsh(n).min() > 0:
            x = np.linalg.solve(n, np.ones(K))
            out[i] = x / x.sum()
            defined[i] = True
    return out, defined


def scores(frame: pd.DataFrame, probs: np.ndarray) -> dict[str, float]:
    y = frame.label.to_numpy(int)
    pred = probs.argmax(axis=1)
    q = (probs * (np.abs(GRADES[None, :] - pred[:, None]) >= 2)).sum(axis=1)
    e = (np.abs(pred - y) >= 2).astype(float)
    f = pd.DataFrame({"forecast_q": q, "actual_severe_error": e})
    return {
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0)).mean()),
        "tail2": float((probs * (np.abs(GRADES[None, :] - y[:, None]) >= 2)).sum(axis=1).mean()),
        "severe": float(e.mean()),
        "accuracy": float((pred == y).mean()),
        "mae": float(np.abs(pred - y).mean()),
        "mean_q": float(q.mean()),
        "severe_brier": float(((q - e) ** 2).mean()),
        "severe_ece": severe_ece(f),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ar.DATASETS:
        for seed in ar.SEEDS:
            tg = ar.load(seed, "tail_only", dataset)
            ce = ar.load(seed, "mixed_ce", dataset)
            p_tg, p_ce = ar.probs_of(tg), ar.probs_of(ce)
            p_dt, defined = detilt(p_tg)
            common = {
                "dataset": dataset,
                "seed": seed,
                "defined_share": defined.mean(),
                "argmax_changed_share": float((p_dt.argmax(1) != p_tg.argmax(1)).mean()),
            }
            for variant, probs, frame in (("CE", p_ce, ce), ("Tail-guarded", p_tg, tg), ("De-tilted", p_dt, tg)):
                rows.append({**common, "variant": variant, **scores(frame, probs)})
    seed_table = pd.DataFrame(rows)
    seed_table.to_csv(OUT / "detilt_seed.csv", index=False)

    metrics = ["nll", "tail2", "severe", "accuracy", "mae", "mean_q", "severe_brier", "severe_ece"]
    means = seed_table.groupby(["dataset", "variant"])[["defined_share", "argmax_changed_share", *metrics]].mean()
    means.to_csv(OUT / "detilt_means.csv")

    # share of the Tail-guarded minus CE gap that de-tilting removes, and paired seed intervals
    summary = []
    for dataset in ar.DATASETS:
        w = seed_table[seed_table.dataset.eq(dataset)].pivot(index="seed", columns="variant", values=["nll", "severe"])
        for metric in ("nll", "severe"):
            gap = w[(metric, "Tail-guarded")] - w[(metric, "CE")]
            removed = w[(metric, "Tail-guarded")] - w[(metric, "De-tilted")]
            _, _, low, high = mean_ci(removed.to_numpy())
            summary.append({
                "dataset": dataset, "metric": metric,
                "tail_guarded_minus_ce": gap.mean(), "removed_by_detilt": removed.mean(),
                "removed_ci95_low": low, "removed_ci95_high": high,
                "share_of_gap_removed": removed.mean() / gap.mean(),
            })
    pd.DataFrame(summary).to_csv(OUT / "detilt_gap_summary.csv", index=False)

    # Theorem decision (ii) predicts lower exact-grade accuracy at the tilted optimum: Tail-guarded minus CE
    accuracy = []
    for dataset in ar.DATASETS:
        w = seed_table[seed_table.dataset.eq(dataset)].pivot(index="seed", columns="variant", values="accuracy")
        mean, _, low, high = mean_ci((w["Tail-guarded"] - w["CE"]).to_numpy())
        accuracy.append({"dataset": dataset, "ce": w["CE"].mean(), "tail_guarded": w["Tail-guarded"].mean(),
                         "difference": mean, "ci95_low": low, "ci95_high": high})
    pd.DataFrame(accuracy).to_csv(OUT / "accuracy_tail_minus_ce.csv", index=False)
    print(pd.DataFrame(accuracy).to_string())
    print(means.round(4).to_string())
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
