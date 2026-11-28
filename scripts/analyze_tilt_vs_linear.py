"""Tilt arg-max vs linear cost-sensitive plug-in rule on SAVED predictions (2026-11-24).

Prompted by the prior-art check: with calibrated p, the decision rule that maximizes
accuracy subject to a severe-error-rate constraint is the linear plug-in
    k(x) = argmax_k ( p_k - mu * a_k ),  a = A' p  (A = two-grade cost),
not the arg-max of the tilt p_k / (nu + lam a_k). Here both rules are swept over fine
grids on the saved CE predictions of each external set and seed, and their trade-off
curves are compared at matched severe-error rates (linear interpolation of accuracy,
QWK and MAE against the severe-error rate, on the range both rules cover).
Exploratory; no training or inference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_advisor_revision as ar  # noqa: E402
from analyze_posthoc_tilt import A, tilt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_tilt_vs_linear_20261124"
G = np.arange(5)
LAMS = np.concatenate([[0], np.geomspace(0.1, 1000, 60)])
MUS = np.concatenate([[0], np.geomspace(0.001, 1e4, 90)])  # first run used 5 as the upper end; too small to reach the low-severe region


def curve(y, decisions):
    out = []
    for pred in decisions:
        err = np.abs(pred - y)
        out.append((float((err >= 2).mean()), float((err == 0).mean()), float(err.mean()),
                    float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(G)))))
    c = np.array(out)
    return c[np.argsort(c[:, 0])]


def at(c, s):
    # monotone envelope is not imposed; interpolate each metric against severe rate
    xs, idx = np.unique(c[:, 0], return_index=True)
    return [float(np.interp(s, xs, c[idx, j])) for j in (1, 2, 3)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in ar.EXTERNAL:
        for seed in ar.SEEDS:
            fr = ar.load(seed, "mixed_ce", d)
            y = fr.label.to_numpy(int)
            P = ar.probs_of(fr)
            a = P @ A
            c_tilt = curve(y, [tilt(P, l).argmax(1) for l in LAMS])
            c_lin = curve(y, [(P - m * a).argmax(1) for m in MUS])
            lo = max(c_tilt[:, 0].min(), c_lin[:, 0].min())
            hi = min(c_tilt[:, 0].max(), c_lin[:, 0].max())
            for s in np.linspace(lo, hi, 9)[1:-1]:
                t, l = at(c_tilt, s), at(c_lin, s)
                rows.append({"dataset": d, "seed": seed, "severe": s,
                             "acc_tilt": t[0], "acc_lin": l[0], "mae_tilt": t[1], "mae_lin": l[1],
                             "qwk_tilt": t[2], "qwk_lin": l[2]})
            rows.append({"dataset": d, "seed": seed, "severe": np.nan,
                         "min_severe_tilt": float(c_tilt[:, 0].min()), "min_severe_lin": float(c_lin[:, 0].min())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tilt_vs_linear.csv", index=False)
    m = df.dropna(subset=["severe"])
    seedwise = m.groupby(["dataset", "seed"])[["acc_tilt", "acc_lin", "mae_tilt", "mae_lin", "qwk_tilt", "qwk_lin"]].mean()
    res = []
    for d in ar.EXTERNAL:
        g = seedwise.loc[d]
        for met in ("acc", "mae", "qwk"):
            diff = (g[f"{met}_lin"] - g[f"{met}_tilt"]).to_numpy()
            h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            res.append({"dataset": d, "metric": met, "linear_minus_tilt": diff.mean(),
                        "low": diff.mean() - h, "high": diff.mean() + h})
    res = pd.DataFrame(res)
    res.to_csv(OUT / "tilt_vs_linear_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print("Averaged over matched severe-error levels inside the common range; seed-level 95% t-interval")
    print(res.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    ms = df[df.severe.isna()].groupby("dataset")[["min_severe_tilt", "min_severe_lin"]].mean()
    print("lowest reachable severe-error rate (mean over seeds)")
    print(ms.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
