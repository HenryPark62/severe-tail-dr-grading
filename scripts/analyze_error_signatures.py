"""Adjacent share of ordinal errors, CE versus Tail-guarded (Supplementary Table "Adjacent share of ordinal errors").

Added for the code release. The authors' original script for this table was not kept; this script recomputes the
stored result (experiments/revision_theory_signatures/{seed_metrics,paired_summary}.csv, written 2026-10-20) from
the saved main-panel predictions and was checked against it (every value equal to floating-point rounding).
Saved predictions only; IDRiD is the official 516-image release (loader of analyze_advisor_revision).

Per run (dataset, method, seed), with T1 = P(|C - y| >= 1) and T2 = P(|C - y| >= 2) of the 224 output and
e = arg-max error:
  prob_adjacent                 mean (T1 - T2)
  prob_severe                   mean T2
  adjacent_share_of_error_mass  sum (T1 - T2) / sum T1            ("Mass" row of the table)
  hard_adjacent                 share of images with |e| = 1
  hard_severe                   share of images with |e| >= 2
  hard_adjacent_share           hard_adjacent / (hard_adjacent + hard_severe)   ("Hard" row)
  reversal_regime               share of images with T2 > 1/15 (lambda = 5 on one view of three: 1/(3 * 5))
paired_summary.csv: five-seed means, Tail-guarded minus CE with a paired 95% t-interval, and the number of seeds in
which Tail-guarded is higher. Post hoc and unadjusted.

Usage: python scripts/analyze_error_signatures.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_advisor_revision import DATASETS, GRADES, SEEDS, load, probs_of
from analyze_revision_30epoch_main import mean_ci

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("mixed_ce", "tail_only")
METRICS = ("prob_adjacent", "prob_severe", "adjacent_share_of_error_mass", "hard_adjacent", "hard_severe",
           "hard_adjacent_share", "reversal_regime")


def signature_row(frame: pd.DataFrame) -> dict[str, float]:
    probs = probs_of(frame)
    labels = frame.label.to_numpy(int)
    distance = np.abs(GRADES[None, :] - labels[:, None])
    t1 = (probs * (distance >= 1)).sum(axis=1)
    t2 = (probs * (distance >= 2)).sum(axis=1)
    error = np.abs(frame.prediction.to_numpy(int) - labels)
    hard_adjacent = float((error == 1).mean())
    hard_severe = float((error >= 2).mean())
    return {
        "prob_adjacent": float((t1 - t2).mean()),
        "prob_severe": float(t2.mean()),
        "adjacent_share_of_error_mass": float((t1 - t2).sum() / t1.sum()),
        "hard_adjacent": hard_adjacent,
        "hard_severe": hard_severe,
        "hard_adjacent_share": hard_adjacent / (hard_adjacent + hard_severe),
        "reversal_regime": float((t2 > 1.0 / 15.0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "revision_theory_signatures")
    args = parser.parse_args()
    rows = [{"dataset": d, "method": m, "seed": s, **signature_row(load(s, m, d))}
            for d in DATASETS for m in METHODS for s in SEEDS]
    seed_metrics = pd.DataFrame(rows)
    summary = []
    for dataset in DATASETS:
        block = seed_metrics[seed_metrics.dataset == dataset]
        ce = block[block.method == "mixed_ce"].set_index("seed").loc[list(SEEDS)]
        tg = block[block.method == "tail_only"].set_index("seed").loc[list(SEEDS)]
        for metric in METRICS:
            delta = (tg[metric] - ce[metric]).to_numpy(float)
            mean, _, low, high = mean_ci(delta)
            summary.append({"dataset": dataset, "metric": metric, "ce_mean": ce[metric].mean(),
                            "tail_mean": tg[metric].mean(), "delta_mean": mean, "ci95_low": low,
                            "ci95_high": high, "tail_higher_seeds": int((delta > 0).sum())})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_metrics.to_csv(args.output_dir / "seed_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output_dir / "paired_summary.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
