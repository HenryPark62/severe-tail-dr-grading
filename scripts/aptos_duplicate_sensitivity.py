"""Sensitivity of every internal-validation quantity to APTOS train/validation near-duplicates, 2026-11-28.

scripts/check_aptos_near_duplicates.py found validation images whose 64-bit DCT perceptual hash is within Hamming
distance 2 of a training image (45 images; 24 at distance 0). This script recomputes, from the SAVED per-image
APTOS-validation predictions (no training, no GPU, no inference), each internal quantity that the manuscript
reports or relies on, on three sets: all 366 images, without the 24 distance-0 images, and without the 45
distance-<=2 images. It reports whether each selection and each internal conclusion changes.

Not recomputable from saved files (reported as such in summary.md):
  - the selected epoch of each run (history.csv stores only the aggregate validation MAE per epoch; per-epoch,
    per-image predictions were not saved; only best_internal_mae.pt and last.pt are kept), hence also the
    tie counts and the earliest/latest tie-break comparison;
  - the frozen-feature penalty-weight screen (Supplementary Table S1; only its summary.csv was saved).
All coefficient selections below use the predictions of the checkpoints that were selected on all 366 images.

Output: experiments/aptos_duplicate_sensitivity_20261128/ (CSV files and summary.md).
Usage: python -X utf8 scripts/aptos_duplicate_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_advisor_revision as ar  # noqa: E402
import analyze_detilting as dt  # noqa: E402
import analyze_lambda_sweep as ls  # noqa: E402
from analyze_revision_30epoch_main import add_prediction_metrics, mean_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = EXP / "aptos_duplicate_sensitivity_20261128"
PAIRS = EXP / "aptos_near_duplicates_20261128" / "cross_split_pairs.csv"
SEEDS = (7, 42, 123, 2024, 2025)
G = np.arange(5)


def excluded_sets() -> dict[str, set[str]]:
    p = pd.read_csv(PAIRS, dtype={"image_a": str, "image_b": str})
    tv = p[(p.split_a == "train") & (p.split_b == "validation")]
    return {"all": set(), "excl_d0": set(tv.loc[tv.hamming == 0, "image_b"]),
            "excl_d2": set(tv.loc[tv.hamming <= 2, "image_b"])}


SETS = excluded_sets()


def subset(frame: pd.DataFrame, which: str) -> pd.DataFrame:
    return frame.loc[~frame.image_id.isin(SETS[which])].reset_index(drop=True)


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    m = ar.hard_metrics(frame)
    probs, y = ar.probs_of(frame), frame.label.to_numpy(int)
    m["accuracy"] = float((frame.prediction.to_numpy(int) == y).mean())
    m["nll"] = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())
    m["forecast_q"] = float(frame.forecast_q.mean()) if "forecast_q" in frame else np.nan
    return m


def read_pred(path: Path) -> pd.DataFrame:
    f = pd.read_csv(path, dtype={"image_id": str})
    assert not f.image_id.duplicated().any() and len(f) == 366, (path, len(f))
    return add_prediction_metrics(f.sort_values("image_id").reset_index(drop=True))


# ------------------------------------------------------------------ 1. main panel and ordinal comparators
def eight_losses(cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for which in SETS:
        for (seed, method, ds), frame in cache.items():
            if ds == "aptos_valid":
                rows.append({"set": which, "seed": seed, "method": method, **metrics(subset(frame, which))})
    per = pd.DataFrame(rows)
    comps = []
    for which in SETS:
        g = per[per.set == which]
        tg = g[g.method == "tail_only"].set_index("seed").sort_index()
        for other in ar.METHODS:
            if other == "tail_only":
                continue
            o = g[g.method == other].set_index("seed").sort_index()
            for met in ("qwk", "mae", "accuracy", "severe2", "tail2", "nll", "missed_referable"):
                d = tg[met].to_numpy(float) - o[met].to_numpy(float)
                avg, _, lo, hi = mean_ci(d)
                comps.append({"set": which, "comparison": f"Tail-guarded - {ar.LABELS[other]}", "metric": met,
                              "mean": avg, "low": lo, "high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                              "t_p": float(stats.ttest_1samp(d, 0).pvalue)})
    return per, pd.DataFrame(comps)


# ------------------------------------------------------------------ 2. coefficient selections (three-seed rule)
SELECTIONS = [(EXP / "revision_tuning_v2" / "selection.json", "squared_cdf", "c"),
              (EXP / "revision_tuning_v2" / "selection.json", "cdw", "alpha"),
              (EXP / "revision_tail_tuning_v1" / "selection.json", "tail", "lambda_tail"),
              (EXP / "revision_referral_tuning_v1" / "selection.json", "referral", "lambda_ref")]


def selections() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, picks = [], []
    for path, family, name in SELECTIONS:
        sel = json.loads(path.read_text(encoding="utf-8"))[family]
        for cand in sel["candidates"]:
            for k, run in enumerate(cand["runs"]):
                run = Path(run)
                f = read_pred(run / "predictions" / f"aptos_valid_{sel['method']}_predictions.csv")
                full_mae = float(np.abs(f.prediction - f.label).mean())
                assert abs(full_mae - cand["maes"][k]) < 1e-9, (run, full_mae, cand["maes"][k])
                for which in SETS:
                    s = subset(f, which)
                    rows.append({"family": name, "coefficient": cand["coefficient"], "run": run.parent.name + "/" +
                                 run.name, "set": which, "n": len(s),
                                 "mae": float(np.abs(s.prediction - s.label).mean())})
        t = pd.DataFrame([r for r in rows if r["family"] == name])
        for which in SETS:
            means = t[t.set == which].groupby("coefficient").mae.mean()
            picks.append({"family": name, "set": which, "selected": float(means.idxmin()),
                          "recorded_selection": float(sel["selected"]),
                          "means": " ".join(f"{c:g}:{v:.4f}" for c, v in means.items()),
                          "margin_to_next": float(np.sort(means.to_numpy())[1] - means.min())})
    return pd.DataFrame(rows), pd.DataFrame(picks)


# ------------------------------------------------------------------ 3. temperatures and the label-free forecast
def temperatures(cache) -> pd.DataFrame:
    rows = []
    for which in SETS:
        c = {k: (subset(v, which) if k[2] == "aptos_valid" else v) for k, v in cache.items()}
        seed_table, pooled = ar.temperature_analysis(c)
        for method in ar.METHODS:
            t = seed_table[(seed_table.method == method) & (seed_table.dataset == "aptos_valid") &
                           (seed_table.variant == "internal_T")].temperature
            row = {"set": which, "method": method, "temperature_mean": t.mean()}
            for ds in ar.DATASETS:
                for variant in ("none", "internal_T"):
                    r = pooled[(pooled.method == method) & (pooled.dataset == ds) & (pooled.variant == variant)]
                    row[f"{ds}_{variant}_mean_q"] = float(r.mean_q.iloc[0])
                    row[f"{ds}_{variant}_actual"] = float(r.actual.iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. penalty-weight sweep (registered directions)
def sweep() -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = {}
    for seed in SEEDS:
        for lam in ls.LAMBDAS:
            cache[(seed, lam)] = ls.load(seed, lam, "aptos_valid")
    rows, trends = [], []
    for which in SETS:
        internal = pd.DataFrame([{"seed": s, "lam": l, **ls.internal_quantities(subset(f, which)),
                                  **{k: v for k, v in metrics(subset(f, which)).items()
                                     if k in ("mae", "qwk", "severe2", "accuracy")}}
                                 for (s, l), f in cache.items()])
        internal["set"] = which
        rows.append(internal)
        tr = ls.theory_trends(internal)
        tr["set"] = which
        trends.append(tr)
    return pd.concat(rows), pd.concat(trends)


# ------------------------------------------------------------------ 5. secondary families (Tail-guarded minus CE)
def family_files(name: str, method: str, seed: int) -> Path:
    base = {"single_resolution": EXP / "revision_single_resolution_30epoch_v1",
            "augmentation": EXP / "revision_augmentation_v1"}[name]
    run = {"single_resolution": {"mixed_ce": f"seed{seed}_single_ce", "tail_only": f"seed{seed}_single_tail"},
           "augmentation": {"mixed_ce": f"seed{seed}_mixed_ce", "tail_only": f"seed{seed}_tail_only"}}[name][method]
    return base / run / "predictions" / f"aptos_valid_{method}_predictions.csv"


def secondary(cache) -> pd.DataFrame:
    sets = {}
    for name in ("single_resolution", "augmentation"):
        for seed in SEEDS:
            for method in ("mixed_ce", "tail_only"):
                sets[(name, seed, method)] = read_pred(family_files(name, method, seed))
    for seed in SEEDS:  # Tail-referral and CE + squared-CDF at c = 2 against the main-panel runs
        sets[("referral", seed, "tail_referral")] = read_pred(
            EXP / "revision_referral_v1" / f"seed{seed}_referral2" / "predictions" /
            "aptos_valid_tail_referral_predictions.csv")
        sets[("sqcdf_c2", seed, "ce_squared_emd")] = read_pred(
            EXP / "revision_ordinal_limited5" / f"seed{seed}_ce_squared_emd" / "predictions" /
            "aptos_valid_ce_squared_emd_predictions.csv")
        for method in ("mixed_ce", "tail_only"):
            for name in ("referral", "sqcdf_c2"):
                sets[(name, seed, method)] = cache[(seed, method, "aptos_valid")]
    comps = {"single_resolution": ("tail_only", "mixed_ce"), "augmentation": ("tail_only", "mixed_ce"),
             "referral": ("tail_referral", "mixed_ce"), "sqcdf_c2": ("tail_only", "ce_squared_emd")}
    out = []
    for which in SETS:
        for name, (a, b) in comps.items():
            for met in ("qwk", "mae", "severe2", "tail2", "nll", "missed_referable"):
                d = np.array([metrics(subset(sets[(name, s, a)], which))[met] -
                              metrics(subset(sets[(name, s, b)], which))[met] for s in SEEDS])
                avg, _, lo, hi = mean_ci(d)
                out.append({"set": which, "family": name, "comparison": f"{a} - {b}", "metric": met, "mean": avg,
                            "low": lo, "high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
        for s in SEEDS:  # Tail-referral minus Tail-guarded, missed referable
            pass
        d = np.array([metrics(subset(sets[("referral", s, "tail_referral")], which))["missed_referable"] -
                      metrics(subset(sets[("referral", s, "tail_only")], which))["missed_referable"] for s in SEEDS])
        avg, _, lo, hi = mean_ci(d)
        out.append({"set": which, "family": "referral", "comparison": "tail_referral - tail_only",
                    "metric": "missed_referable", "mean": avg, "low": lo, "high": hi,
                    "excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 6. de-tilting, APTOS validation column
def detilting(cache) -> pd.DataFrame:
    rows = []
    for which in SETS:
        acc = []
        for seed in SEEDS:
            tg, ce = subset(cache[(seed, "tail_only", "aptos_valid")], which), \
                subset(cache[(seed, "mixed_ce", "aptos_valid")], which)
            p_tg, p_ce = ar.probs_of(tg), ar.probs_of(ce)
            q_tg, ok_tg = dt.detilt(p_tg)
            q_ce, _ = dt.detilt(p_ce)
            y = tg.label.to_numpy(int)
            nll = lambda p: float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
            sev = lambda p: float((np.abs(p.argmax(1) - y) >= 2).mean())
            acc.append({"defined": float(np.mean(ok_tg)), "nll_ce": nll(p_ce), "nll_tg": nll(p_tg),
                        "nll_dt_tg": nll(q_tg), "nll_dt_ce": nll(q_ce), "e_ce": sev(p_ce), "e_tg": sev(p_tg),
                        "e_dt": sev(q_tg)})
        a = pd.DataFrame(acc)
        gap = a.nll_tg - a.nll_ce
        rows.append({"set": which, **a.mean().to_dict(), "delta_nll": float((a.nll_tg - a.nll_dt_tg).mean()),
                     "share_of_gap": float((a.nll_tg - a.nll_dt_tg).mean() / gap.mean()),
                     "returned_share_of_e_reduction": float((a.e_dt - a.e_tg).mean() / (a.e_ce - a.e_tg).mean()),
                     "ce_nll_reduction": float((a.nll_ce - a.nll_dt_ce).mean()),
                     "remaining_gap_share": float((a.nll_dt_tg - a.nll_dt_ce).mean() / gap.mean())})
    return pd.DataFrame(rows)


def adjacent_share_difference(cache) -> dict[str, tuple[float, float, float]]:
    out = {}
    for which in SETS:
        d = []
        for seed in SEEDS:
            v = {}
            for m in ("mixed_ce", "tail_only"):
                f = subset(cache[(seed, m, "aptos_valid")], which)
                p, y = ar.probs_of(f), f.label.to_numpy(int)
                dist = np.abs(G[None, :] - y[:, None])
                t1, t2 = (p * (dist >= 1)).sum(1), (p * (dist >= 2)).sum(1)
                v[m] = (t1 - t2).sum() / t1.sum()
            d.append(v["tail_only"] - v["mixed_ce"])
        avg, _, lo, hi = mean_ci(np.array(d))
        out[which] = (avg, lo, hi)
    return out


def table_rows(picks, comps, temps, trends, sec, det, adj) -> pd.DataFrame:
    """Formatted rows of the supplementary table (one column per image set)."""
    num = lambda v, d=3: ("−" if v < -1e-12 else "") + f"{abs(v):.{d}f}"
    ci = lambda r, f=1, d=3: f"{num(r['mean'] * f, d)} [{num(r['low'] * f, d)}, {num(r['high'] * f, d)}]"
    rows = []
    for fam, label in (("c", "Selected c (CE + squared-CDF)"), ("alpha", "Selected alpha (CDW-CE)"),
                       ("lambda_tail", "Selected lambda_tail (three-seed rule)"),
                       ("lambda_ref", "Selected lambda_ref (Tail-referral)")):
        r = {"row": label}
        for which in SETS:
            p = picks[(picks.family == fam) & (picks.set == which)].iloc[0]
            means = dict(x.split(":") for x in p.means.split())
            r[which] = f"{p.selected:g} ({float(means[f'{p.selected:g}']):.3f}; +{p.margin_to_next:.3f})"
        rows.append(r)
    r = {"row": "Temperature, CE / Tail-guarded"}
    for which in SETS:
        t = temps[temps.set == which].set_index("method").temperature_mean
        r[which] = f"{t['mixed_ce']:.2f} / {t['tail_only']:.2f}"
    rows.append(r)
    for met, label, f, d in (("qwk", "Tail-guarded minus CE, QWK", 1, 3), ("mae", "Tail-guarded minus CE, MAE", 1, 3),
                             ("severe2", "Tail-guarded minus CE, e (points)", 100, 2),  # 0.01 points (verification R3)
                             ("tail2", "Tail-guarded minus CE, T2", 1, 3)):
        r = {"row": label}
        for which in SETS:
            c = comps[(comps.set == which) & (comps.comparison == "Tail-guarded - CE") & (comps.metric == met)].iloc[0]
            r[which] = ci(c, f, d)
        rows.append(r)
    r = {"row": "Same, with augmentation, e (points)"}
    for which in SETS:
        c = sec[(sec.set == which) & (sec.family == "augmentation") & (sec.metric == "severe2")].iloc[0]
        r[which] = ci(c, 100, 2)
    rows.append(r)
    r = {"row": "Tail-guarded minus CE, adjacent share of tail mass"}
    for which in SETS:
        avg, lo, hi = adj[which]
        r[which] = f"{num(avg)} [{num(lo)}, {num(hi)}]"
    rows.append(r)
    r = {"row": "Seeds with T2 decreasing in lambda_tail"}
    for which in SETS:
        t = trends[(trends.set == which) & (trends.quantity == "tail2")].iloc[0]
        r[which] = f"{sum(float(x) < 0 for x in t.rho_per_seed.split())} of 5"
    rows.append(r)
    for col, label in (("share_of_gap", "De-tilting: share of the NLL gap to CE removed"),
                       ("returned_share_of_e_reduction", "De-tilting: share of the e reduction returned")):
        r = {"row": label}
        for which in SETS:
            r[which] = f"{100 * det.set_index('set').loc[which, col]:.0f}%"
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print({k: len(v) for k, v in SETS.items()})
    cache = ar.load_all()
    per, comps = eight_losses(cache)
    per.to_csv(OUT / "eight_losses_per_seed.csv", index=False)
    comps.to_csv(OUT / "eight_losses_paired.csv", index=False)
    runs, picks = selections()
    runs.to_csv(OUT / "selection_runs.csv", index=False)
    picks.to_csv(OUT / "selections.csv", index=False)
    temps = temperatures(cache)
    temps.to_csv(OUT / "temperatures.csv", index=False)
    internal, trends = sweep()
    internal.to_csv(OUT / "sweep_internal.csv", index=False)
    trends.to_csv(OUT / "sweep_trends.csv", index=False)
    sec = secondary(cache)
    sec.to_csv(OUT / "secondary_paired.csv", index=False)
    det = detilting(cache)
    det.to_csv(OUT / "detilting_aptos.csv", index=False)
    adj = adjacent_share_difference(cache)
    table = table_rows(picks, comps, temps, trends, sec, det, adj)
    table.to_csv(OUT / "table_rows.csv", index=False)
    # what changed: selections, signs, and intervals that start or stop excluding zero
    changed_sel = picks[picks.selected != picks.recorded_selection]
    flips = []
    for name, frame, keys in (("eight losses", comps, ["comparison", "metric"]),
                              ("secondary", sec, ["family", "comparison", "metric"])):
        w = frame.pivot_table(index=keys, columns="set", values=["mean", "excludes_zero"], aggfunc="first")
        for idx, r in w.iterrows():
            for which in ("excl_d0", "excl_d2"):
                if bool(r[("excludes_zero", "all")]) != bool(r[("excludes_zero", which)]) or \
                        np.sign(r[("mean", "all")]) * np.sign(r[("mean", which)]) < 0:
                    flips.append(f"- {name}: {idx} ({which}): mean {r[('mean', 'all')]:+.4f} -> "
                                 f"{r[('mean', which)]:+.4f}; interval excludes zero "
                                 f"{bool(r[('excludes_zero', 'all')])} -> {bool(r[('excludes_zero', which)])}")
    lines = ["# APTOS near-duplicate sensitivity (2026-11-28)", "",
             f"Excluded validation images: distance 0: {len(SETS['excl_d0'])}; distance <= 2: "
             f"{len(SETS['excl_d2'])} (of 366).", "",
             "## Not recomputable from saved files",
             "- Selected epoch per run, tie counts, earliest/latest tie-break: history.csv holds only the aggregate "
             "validation MAE per epoch; per-epoch per-image predictions were not saved.",
             "- Frozen-feature penalty-weight screen (Supplementary Table S1): only summary.csv was saved.", "",
             "## Coefficient selections (three-seed rule)",
             picks.to_string(index=False), "",
             f"Selections that change: {len(changed_sel)}", "",
             "## Table rows", table.to_string(index=False), "",
             "## Signs or zero-exclusion that change", *(flips or ["- none"])]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-(len(flips) + 2):]))
    print("written", OUT)


if __name__ == "__main__":
    main()
