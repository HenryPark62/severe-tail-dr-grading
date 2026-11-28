"""Post-hoc tilt and severe-error risk control on SAVED predictions (2026-11-24).

No model is trained and no inference is run. Predictions are loaded with the loader
of the manuscript analyses (analyze_advisor_revision.load), so IDRiD is the official
516-image release.

Part 1 - post-hoc tilt. For predicted probabilities p of any trained model, the
population optimum of CE + lam * expected two-grade cost is
    tilt(p)_k = p_k / (nu + lam a_k),  a = A' p,
with nu the normalizer. lam = 15 corresponds to lambda_tail = 5 of the trained
Tail-guarded model (224 branch, CE weight 1/3). We compare CE+tilt with the trained
Tail-guarded model and with CE, using the manuscript's seed-level paired t-interval
(5 seeds) on each external dataset and on the equal-weight and image-weighted
external means. The tilt is also applied to every other saved model.

Part 2 - severe-error risk control (Learn-then-Test, fixed sequence). Each external
dataset is split at random into calibration and test halves (200 splits per seed).
On the calibration half, for lam on a grid tested from the largest value downward,
H_lam: R(lam) > alpha is rejected when the exact binomial p-value
P(Bin(n, alpha) <= #severe errors) is <= delta. The selected lam is the smallest
lam rejected before the first non-rejection; if the largest lam is not rejected the
split is recorded as infeasible. Under exchangeability, P(R(lam_hat) <= alpha) >= 1 - delta.
Test-half severe-error rates are reported against alpha. A shift check calibrates on
one dataset and tests on another, where the guarantee does not apply.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_advisor_revision as ar  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_posthoc_tilt_20261124"
K = 5
G = np.arange(K)
A = (np.abs(G[:, None] - G[None, :]) >= 2).astype(float)
DIST = np.abs(G[:, None] - G[None, :])
LAM_MAIN = 15.0
LAM_GRID = np.array([0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200], float)
ALPHAS = np.round(np.arange(0.04, 0.301, 0.02), 2)
DELTA = 0.10
N_SPLITS = 200
RNG = np.random.default_rng(20261124)


def tilt(P: np.ndarray, lam: float) -> np.ndarray:
    """Row-wise tilt by vectorized bisection on nu in (-lam a_min, 1]."""
    if lam == 0:
        return P.copy()
    P = np.clip(P, 1e-12, None)
    P = P / P.sum(1, keepdims=True)
    a = P @ A  # a_k = sum_y p_y A_yk  (A symmetric)
    lo = -lam * a.min(1) + 1e-15
    hi = np.ones(len(P))  # f(1) = sum p/(1+lam a) - 1 <= 0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = (P / (mid[:, None] + lam * a)).sum(1) - 1.0
        lo = np.where(f > 0, mid, lo)
        hi = np.where(f > 0, hi, mid)
    nu = 0.5 * (lo + hi)
    Q = P / (nu[:, None] + lam * a)
    return Q / Q.sum(1, keepdims=True)


def metrics(y: np.ndarray, P: np.ndarray) -> dict:
    pred = P.argmax(1)
    err = np.abs(pred - y)
    return {
        "severe2": float((err >= 2).mean()),
        "acc": float((err == 0).mean()),
        "mae": float(err.mean()),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(G))),
        "nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()),
        "tail2": float((P * (DIST[y] >= 2)).sum(1).mean()),
        "missed_referable": float(((y >= 2) & (pred < 2)).mean()),
    }


COLS = ["severe2", "acc", "mae", "qwk", "nll", "tail2", "missed_referable"]


def seed_interval(d: np.ndarray) -> tuple[float, float, float]:
    m = d.mean()
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return float(m), float(m - h), float(m + h)


def part1(cache) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for seed in ar.SEEDS:
        for d in ar.EXTERNAL:
            ce = cache[(seed, "mixed_ce", d)]
            y = ce.label.to_numpy(int)
            for m in ar.METHODS:
                P = ar.probs_of(cache[(seed, m, d)])
                lams = [0, 2, 5, 15, 30, 50] if m == "mixed_ce" else [0, LAM_MAIN]
                for lam in lams:
                    rows.append({"seed": seed, "dataset": d, "base": m, "lam": lam, "n": len(y),
                                 **metrics(y, tilt(P, lam))})
    per = pd.DataFrame(rows)
    # external means per seed
    ext = []
    for (seed, base, lam), g in per.groupby(["seed", "base", "lam"]):
        w = g.n.to_numpy(float)
        for scheme, ww in (("external_mean", np.ones_like(w)), ("external_weighted", w)):
            ext.append({"seed": seed, "dataset": scheme, "base": base, "lam": lam, "n": w.sum(),
                        **{c: float(np.average(g[c], weights=ww)) for c in COLS}})
    per = pd.concat([per, pd.DataFrame(ext)], ignore_index=True)
    summary = per.groupby(["dataset", "base", "lam"])[COLS].mean().reset_index()
    # paired comparisons
    comps = [
        ("CE+tilt15 - TG", ("mixed_ce", LAM_MAIN), ("tail_only", 0.0)),
        ("CE+tilt15 - CE", ("mixed_ce", LAM_MAIN), ("mixed_ce", 0.0)),
        ("TG - CE", ("tail_only", 0.0), ("mixed_ce", 0.0)),
        ("CE+tilt30 - TG", ("mixed_ce", 30.0), ("tail_only", 0.0)),
    ]
    prow = []
    for name, (b1, l1), (b2, l2) in comps:
        for d in list(ar.EXTERNAL) + ["external_mean", "external_weighted"]:
            g1 = per[(per.dataset == d) & (per.base == b1) & (per.lam == l1)].set_index("seed")
            g2 = per[(per.dataset == d) & (per.base == b2) & (per.lam == l2)].set_index("seed")
            for c in COLS:
                m, lo, hi = seed_interval((g1[c] - g2.loc[g1.index, c]).to_numpy(float))
                prow.append({"comparison": name, "dataset": d, "metric": c, "mean": m, "low": lo, "high": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0)})
    return per, summary, pd.DataFrame(prow)


def ltt_select(errs_by_lam: np.ndarray, alpha: float) -> float | None:
    """errs_by_lam: (n_lam, n) severe-error indicators on the calibration half."""
    n = errs_by_lam.shape[1]
    chosen = None
    for j in range(len(LAM_GRID) - 1, -1, -1):
        s = int(errs_by_lam[j].sum())
        p = stats.binom.cdf(s, n, alpha)
        if p <= DELTA:
            chosen = LAM_GRID[j]
        else:
            break
    return chosen


def part2(cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, shift = [], []
    pre = {}
    for seed in ar.SEEDS:
        for d in ar.EXTERNAL:
            fr = cache[(seed, "mixed_ce", d)]
            y = fr.label.to_numpy(int)
            P = ar.probs_of(fr)
            Ps = np.stack([tilt(P, lam) for lam in LAM_GRID])  # (L, n, K)
            pred = Ps.argmax(2)
            errs = (np.abs(pred - y[None, :]) >= 2)
            pre[(seed, d)] = (y, Ps, errs)
    for (seed, d), (y, Ps, errs) in pre.items():
        n = len(y)
        for split in range(N_SPLITS):
            idx = RNG.permutation(n)
            cal, test = idx[: n // 2], idx[n // 2:]
            base = metrics(y[test], Ps[0][test])
            for alpha in ALPHAS:
                lam = ltt_select(errs[:, cal], float(alpha))
                if lam is None:
                    rows.append({"seed": seed, "dataset": d, "split": split, "alpha": alpha, "feasible": False})
                    continue
                j = int(np.where(LAM_GRID == lam)[0][0])
                m = metrics(y[test], Ps[j][test])
                rows.append({"seed": seed, "dataset": d, "split": split, "alpha": alpha, "feasible": True,
                             "lam": lam, "pop_severe2": float(errs[j].mean()),
                             **{f"test_{c}": m[c] for c in COLS},
                             **{f"ce_{c}": base[c] for c in COLS}})
    # shift: calibrate on the whole of one dataset, test on the whole of another
    for seed in ar.SEEDS:
        for dc in ar.EXTERNAL:
            for dt in ar.EXTERNAL:
                if dc == dt:
                    continue
                yc, _, ec = pre[(seed, dc)]
                yt, Pt, et = pre[(seed, dt)]
                for alpha in ALPHAS:
                    lam = ltt_select(ec, float(alpha))
                    if lam is None:
                        continue
                    j = int(np.where(LAM_GRID == lam)[0][0])
                    shift.append({"seed": seed, "calibrate": dc, "test": dt, "alpha": alpha, "lam": lam,
                                  "test_severe2": float(et[j].mean())})
    return pd.DataFrame(rows), pd.DataFrame(shift)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    for d in ar.EXTERNAL:
        ref = None
        for m in ar.METHODS:
            for s in ar.SEEDS:
                fr = ar.load(s, m, d)
                keys = fr[["image_id", "label"]].reset_index(drop=True)
                if ref is None:
                    ref = keys
                elif not keys.equals(ref):
                    raise ValueError(f"image/label mismatch {s} {m} {d}")
                cache[(s, m, d)] = fr
    sizes = {d: len(cache[(7, "mixed_ce", d)]) for d in ar.EXTERNAL}
    per, summary, paired = part1(cache)
    per.to_csv(OUT / "posthoc_per_seed.csv", index=False)
    summary.to_csv(OUT / "posthoc_summary.csv", index=False)
    paired.to_csv(OUT / "posthoc_paired.csv", index=False)
    rc, shift = part2(cache)
    rc.to_csv(OUT / "risk_control_splits.csv", index=False)
    shift.to_csv(OUT / "risk_control_shift.csv", index=False)

    # concise report
    feas = rc[rc.feasible]
    rep = (feas.assign(viol=feas.test_severe2 > feas.alpha)
           .groupby(["dataset", "alpha"])
           .agg(feasible_share=("lam", lambda s: len(s)),
                lam_median=("lam", "median"), test_severe_mean=("test_severe2", "mean"),
                violation_share=("viol", "mean"), d_acc=("test_acc", "mean"), ce_acc=("ce_acc", "mean"),
                d_qwk=("test_qwk", "mean"), ce_qwk=("ce_qwk", "mean"), ce_severe=("ce_severe2", "mean"))
           .reset_index())
    tot = rc.groupby(["dataset", "alpha"]).size().rename("total").reset_index()
    rep = rep.merge(tot, on=["dataset", "alpha"])
    rep["feasible_share"] = rep.feasible_share / rep.total
    # Guarantee check. The finite dataset is the population; the calibration half is a
    # sample without replacement (the binomial test is then conservative). A violation is
    # a selected lam whose population risk exceeds alpha; infeasible splits abstain and do
    # not violate. Unconditional rate per (dataset, alpha) must be <= delta.
    rc2 = rc.assign(pop_viol=rc.feasible & (rc.pop_severe2 > rc.alpha),
                    test_viol=rc.feasible & (rc.test_severe2 > rc.alpha))
    unc = (rc2.groupby(["dataset", "alpha"])
           .agg(pop_violation_uncond=("pop_viol", "mean"), test_violation_uncond=("test_viol", "mean"))
           .reset_index())
    rep = rep.merge(unc, on=["dataset", "alpha"])
    rep.to_csv(OUT / "risk_control_summary.csv", index=False)
    max_pop_viol = float(unc.pop_violation_uncond.max())
    sh = shift.assign(viol=shift.test_severe2 > shift.alpha).groupby(["calibrate", "test"]).viol.mean()
    report = {
        "dataset_sizes": sizes,
        "lam_main": LAM_MAIN, "delta": DELTA, "n_splits": N_SPLITS,
        "max_unconditional_population_violation_rate": max_pop_viol,
        "max_unconditional_test_half_exceedance_rate": float(unc.test_violation_uncond.max()),
        "note": "test-half exceedance includes sampling noise of the test half and is not the guaranteed quantity",
        "shift_violation_share": {f"{a}->{b}": float(v) for (a, b), v in sh.items()},
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("sizes", sizes)
    key = summary[summary.dataset.isin(["external_mean"]) &
                  (((summary.base == "mixed_ce")) | ((summary.base == "tail_only") & (summary.lam == 0)))]
    print(key.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(paired[paired.dataset.isin(["external_mean", "external_weighted"]) &
                 paired.metric.isin(["severe2", "acc", "qwk", "mae", "nll"])]
          .to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
