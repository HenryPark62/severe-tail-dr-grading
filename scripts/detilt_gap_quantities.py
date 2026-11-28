"""De-tilting quantities quoted in Section 3.7, the Discussion and Table 9 that were computed on 2026-11-28 for the
audit fixes (logic audit E2, W3), saved so that every number has a stored source.

From the saved predictions (analyze_advisor_revision.load: official 516-image IDRiD), five main seeds, lambda = 15,
two-grade cost (analyze_detilting.detilt):
  nll_ce, nll_tg, nll_dt_tg, nll_dt_ce   five-seed mean NLL of CE, Tail-guarded, de-tilted Tail-guarded and
                                         de-tilted CE outputs (Table 9; de-tilt applied where N_15(p) is positive
                                         definite, other predictions unchanged)
  ce_nll_reduction                       nll_ce - nll_dt_ce (the "0.03, 0.32, 0.17, 0.45" of Section 3.7)
  remaining_gap_share                    (nll_dt_tg - nll_dt_ce) / (nll_tg - nll_ce) (the "72-96%")
  nonpositive_share                      share of Tail-guarded predictions whose exact inverse (Equation 19 without
                                         the positive-definiteness check) has an entry <= 0 (the "3.4-9.1%")
  kl_reduction                           1 - mean_s KL(p_CE || de-tilted TG) / mean_s KL(p_CE || TG), the ratio of
                                         five-seed mean divergences (the "7-11%")
  q_ce, q_tg, q_dt, q_gap_closed         label-free severe forecast q (five-seed means) and the share of the gap in q
                                         between Tail-guarded and CE closed by de-tilting (the "18-39%")
Output: experiments/revision_detilt_20261111/detilt_gap_quantities_20261128.csv
Usage: python -X utf8 scripts/detilt_gap_quantities.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_advisor_revision as ar  # noqa: E402
import analyze_detilting as dt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_detilt_20261111" / "detilt_gap_quantities_20261128.csv"
K, EPS, LAM = 5, 1e-12, 15.0
G = np.arange(K)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def nonpositive_share(probs):
    bad = 0
    for p in np.clip(probs, EPS, 1):
        x = np.linalg.solve(np.diag(1 / p) - LAM * dt.COST, np.ones(K))
        bad += bool(((x / x.sum()) <= 0).any())
    return bad / len(probs)


def kl(p, q):
    p, q = np.clip(p, EPS, 1), np.clip(q, EPS, 1)
    return float((p * np.log(p / q)).sum(1).mean())


def forecast(p):
    pred = p.argmax(1)
    return float((p * (np.abs(G[None, :] - pred[:, None]) >= 2)).sum(1).mean())


def main():
    rows = []
    for ds in ar.DATASETS:
        per = []
        for seed in ar.SEEDS:
            tgf, cef = ar.load(seed, "tail_only", ds), ar.load(seed, "mixed_ce", ds)
            y = tgf.label.to_numpy(int)
            tg, ce = ar.probs_of(tgf), ar.probs_of(cef)
            dtg, _ = dt.detilt(tg)
            dce, _ = dt.detilt(ce)
            per.append({"nll_ce": nll(ce, y), "nll_tg": nll(tg, y), "nll_dt_tg": nll(dtg, y), "nll_dt_ce": nll(dce, y),
                        "nonpositive_share": nonpositive_share(tg), "kl_tg": kl(ce, tg), "kl_dt": kl(ce, dtg),
                        "q_ce": forecast(ce), "q_tg": forecast(tg), "q_dt": forecast(dtg)})
        m = pd.DataFrame(per).mean()
        rows.append({"dataset": ds, **{k: m[k] for k in ("nll_ce", "nll_tg", "nll_dt_tg", "nll_dt_ce")},
                     "ce_nll_reduction": m.nll_ce - m.nll_dt_ce,
                     "remaining_gap_share": (m.nll_dt_tg - m.nll_dt_ce) / (m.nll_tg - m.nll_ce),
                     "nonpositive_share": m.nonpositive_share, "kl_reduction": 1 - m.kl_dt / m.kl_tg,
                     "q_ce": m.q_ce, "q_tg": m.q_tg, "q_dt": m.q_dt,
                     "q_gap_closed": (m.q_dt - m.q_tg) / (m.q_ce - m.q_tg)})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.round(4).to_string(index=False))
    print("written", OUT)


if __name__ == "__main__":
    main()
