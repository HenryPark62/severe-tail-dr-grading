"""Confirmatory DeepDRiD analysis (protocol Section 7, hypotheses H1-H4).

Reads the predictions written by scripts/evaluate_deepdrid.py and the label
files of data/DeepDRiD_eval. Outputs go to experiments/revision_deepdrid_analysis.

Primary (family of four, Holm-adjusted, two-sided), Tail-guarded at lambda 5:
  H1 e(TG) < e(CE)
  H2 MAE(TG) < MAE(CE)
  H3 e(TG) < e(CDW-CE, final alpha)
  H4 e(TG) < e(CE + squared-CDF, final coefficient)
Inference: paired patient-cluster bootstrap (2000 resamples) of the pooled
five-seed predictions, all methods sharing the resamples. A hypothesis is
confirmed if its Holm-adjusted interval excludes zero in the predicted
direction; exclusion in the other direction is a reversal. Seed-level paired
t-intervals and exact sign-flip tests are reported for every hypothesis.

Secondary, unadjusted: Tail-guarded against every other model (QWK, e3,
referral-boundary errors, under- and overgrading), the quality-filtered and
Set-C analyses, calibration before and after the APTOS-fitted temperature, the
lambda curve, the augmentation contrasts with their interaction, and
latest- minus earliest-minimum checkpoints of the new runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_advisor_revision import (
    calibration_scores,
    fit_temperature,
    forecast_frame,
    hard_metrics,
    markdown_table,
    probs_of,
    temperature_probs,
)
from analyze_revision_30epoch_main import (
    add_prediction_metrics,
    exact_sign_flip_pvalue,
    mean_ci,
    metrics_from_counts,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
EVAL = EXPERIMENTS / "revision_deepdrid_v1"
OUT = EXPERIMENTS / "revision_deepdrid_analysis"
from release_paths import DEEPDRID_MANIFEST as MANIFEST  # code release: see scripts/release_paths.py
SELECTION = EXPERIMENTS / "revision_tuning_v2" / "selection.json"
SEEDS = (7, 42, 123, 2024, 2025)
N_BOOT = 2000
ALPHA = 0.05
BOOT_SEED = 20261031
TG = "Tail-guarded"
MAIN_NAMES = {"mixed_ce": "CE", "tail_only": TG, "edo_tail_split": "Split EDO",
              "balanced_softmax": "Balanced softmax", "weighted_focal": "Weighted focal"}
# Per-image error indicators; a pooled rate is their mean over images and seeds.
RATES = ("mae", "severe2", "severe3", "under2", "over2", "missed_referable",
         "false_referable", "missed_urgent", "false_urgent")


def coef(value: float) -> str:
    return f"{value:g}"


def model_name(item: dict) -> str:
    run, method, group = Path(item["run"]).name, item["method"], item["group"]
    if group == "main_30epoch":
        name = MAIN_NAMES[method]
    elif group == "single_resolution":
        name = f"Single-resolution {MAIN_NAMES[method]}"
    elif group == "ordinal_limited":
        name = "CE + squared-CDF (2)"
    elif group == "ordinal_comparators":
        name = "CORN" if method == "corn" else "CDW-CE (1)"
    elif group == "c5":
        weight = re.search(r"lambda([\d.]+)$", run).group(1)
        name = f"{TG} (lambda {weight})"
    elif group == "conditional":
        family, value = re.search(r"_(squared_cdf|cdw)_([\d.]+)$", run).groups()
        name = f"{'CE + squared-CDF' if family == 'squared_cdf' else 'CDW-CE'} ({value})"
    elif group == "c14":
        name = f"{MAIN_NAMES[method]} + augmentation"
    else:
        raise ValueError(f"unknown group {group}")
    return name + (" [latest]" if item["rule"] == "latest" else "")


def final_comparators() -> dict[str, str]:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    cdw = coef(selection["cdw"]["selected"])
    sq = coef(selection["squared_cdf"]["selected"])
    return {"CDW-CE": f"CDW-CE ({cdw})", "CE + squared-CDF": f"CE + squared-CDF ({sq})"}


def hypotheses() -> list[dict]:
    final = final_comparators()
    return [
        {"id": "H1", "metric": "severe2", "comparator": "CE"},
        {"id": "H2", "metric": "mae", "comparator": "CE"},
        {"id": "H3", "metric": "severe2", "comparator": final["CDW-CE"]},
        {"id": "H4", "metric": "severe2", "comparator": final["CE + squared-CDF"]},
    ]


# ------------------------------------------------------------------ loading


def load_labels() -> pd.DataFrame:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frames = []
    for entry in manifest["datasets"]:
        frame = pd.read_csv(entry["csv"], dtype={"id_code": str, "patient": str})
        frame["dataset"] = entry["name"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).set_index(["dataset", "id_code"])


def per_image(frame: pd.DataFrame) -> pd.DataFrame:
    y = frame.label.to_numpy(int)
    pred = frame.prediction.to_numpy(int)
    error = pred - y
    return pd.DataFrame({
        "mae": np.abs(error),
        "severe2": np.abs(error) >= 2,
        "severe3": np.abs(error) >= 3,
        "under2": error <= -2,
        "over2": error >= 2,
        "missed_referable": (y >= 2) & (pred < 2),
        "false_referable": (y < 2) & (pred >= 2),
        "missed_urgent": (y >= 3) & (pred < 3),
        "false_urgent": (y < 3) & (pred >= 3),
    }).astype(float)


def load_predictions(plan: list[dict], labels: pd.DataFrame) -> dict:
    """{(model, dataset): {seed: frame sorted by image id}}, with patient and quality."""
    cache: dict[tuple[str, str], dict[int, pd.DataFrame]] = {}
    for item in plan:
        model = model_name(item)
        seed = int(re.search(r"seed(\d+)", Path(item["run"]).name).group(1))
        for dataset in labels.index.get_level_values("dataset").unique():
            path = Path(item["output"]) / "predictions" / f"{dataset}_{item['method']}_predictions.csv"
            frame = pd.read_csv(path, dtype={"image_id": str}).sort_values("image_id")
            frame = add_prediction_metrics(frame.reset_index(drop=True))
            meta = labels.loc[dataset].loc[frame.image_id]
            if not np.array_equal(meta.diagnosis.to_numpy(int), frame.label.to_numpy(int)):
                raise ValueError(f"label mismatch: {path}")
            frame["patient"] = meta.patient.to_numpy()
            frame["overall_quality"] = meta.overall_quality.to_numpy(int)
            frame["aptos_run"] = item["run"]
            frame["rule"] = item["rule"]
            cache.setdefault((model, dataset), {})[seed] = frame
    for key, seeds in cache.items():
        if sorted(seeds) != sorted(SEEDS):
            raise ValueError(f"{key}: expected seeds {SEEDS}, found {sorted(seeds)}")
        ids = [tuple(f.image_id) for f in seeds.values()]
        if len(set(ids)) != 1:
            raise ValueError(f"{key}: image sets differ across seeds")
    return cache


# ---------------------------------------------------------------- bootstrap


def patient_weights(patients: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Image weights (n x images): how often each image's patient is drawn."""
    codes, index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(n, len(codes)))
    counts = np.zeros((n, len(codes)))
    for row in range(n):
        counts[row] = np.bincount(draws[row], minlength=len(codes))
    return counts[:, index]


class Pooled:
    """Five-seed pooled per-image errors and confusion cells of one model."""

    def __init__(self, seeds: dict[int, pd.DataFrame]):
        frames = [seeds[s] for s in SEEDS]
        self.rates = {m: np.mean([per_image(f)[m].to_numpy() for f in frames], axis=0) for m in RATES}
        self.cells = np.zeros((len(frames[0]), 25))
        for f in frames:
            self.cells[np.arange(len(f)), 5 * f.label.to_numpy(int) + f.prediction.to_numpy(int)] += 1

    def metric(self, name: str, weights: np.ndarray) -> np.ndarray:
        """weights: (n, images) -> (n,) values."""
        if name == "qwk":
            return metrics_from_counts(weights @ self.cells)[:, 0]
        return weights @ self.rates[name] / weights.sum(axis=1)


def bootstrap_p(deltas: np.ndarray) -> float:
    above = (np.sum(deltas >= 0) + 1) / (len(deltas) + 1)
    below = (np.sum(deltas <= 0) + 1) / (len(deltas) + 1)
    return float(min(1.0, 2 * min(above, below)))


def holm(rows: list[dict], samples: dict[str, np.ndarray]) -> list[dict]:
    """Holm step-down on bootstrap p-values; intervals at each step's level."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["boot_p"])
    m, still = len(rows), True
    adjusted = 0.0
    for rank, i in enumerate(order):
        row = rows[i]
        level = ALPHA / (m - rank)
        low, high = np.quantile(samples[row["id"]], [level / 2, 1 - level / 2])
        adjusted = max(adjusted, min(1.0, (m - rank) * row["boot_p"]))
        excludes = low > 0 or high < 0
        still = still and excludes
        row.update(holm_level=level, holm_low=float(low), holm_high=float(high), holm_p=adjusted)
        if still and high < 0:
            row["verdict"] = "confirmed"
        elif still and low > 0:
            row["verdict"] = "reversal"
        else:
            row["verdict"] = "not confirmed"
    return rows


def seed_level(cache, model: str, comparator: str, dataset: str, metric: str,
               subset=None) -> dict:
    deltas = []
    for seed in SEEDS:
        a, b = cache[(model, dataset)][seed], cache[(comparator, dataset)][seed]
        if subset is not None:
            a, b = a.loc[subset(a)], b.loc[subset(b)]
        deltas.append(hard_metrics(a)[metric] - hard_metrics(b)[metric])
    deltas = np.asarray(deltas, float)
    avg, _, low, high = mean_ci(deltas)
    return {"seed_mean": avg, "seed_low": low, "seed_high": high,
            "seed_t_p": float(stats.ttest_1samp(deltas, 0.0).pvalue),
            "seed_sign_flip_p": exact_sign_flip_pvalue(deltas)}


def contrast(pooled: dict[str, Pooled], weights: np.ndarray, mask: np.ndarray,
             model: str, comparator: str, metric: str) -> tuple[dict, np.ndarray]:
    ones = mask[None, :].astype(float)
    point = float((pooled[model].metric(metric, ones) - pooled[comparator].metric(metric, ones))[0])
    w = weights * mask[None, :]
    deltas = pooled[model].metric(metric, w) - pooled[comparator].metric(metric, w)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {"point": point, "low": float(low), "high": float(high), "boot_p": bootstrap_p(deltas)}, deltas


# ------------------------------------------------------------------ analyses


SUBSETS = {
    "primary": ("deepdrid", None),
    "quality_ok": ("deepdrid", lambda f: f.overall_quality.to_numpy() == 1),
    "setc": ("deepdrid_setc", None),
}


def subset_mask(frame: pd.DataFrame, rule) -> np.ndarray:
    return np.ones(len(frame), bool) if rule is None else rule(frame)


def run_hypotheses(cache, pooled_by_set, weights_by_set, name: str, adjust: bool) -> pd.DataFrame:
    dataset, rule = SUBSETS[name]
    reference = cache[(TG, dataset)][SEEDS[0]]
    mask = subset_mask(reference, rule)
    rows, samples = [], {}
    for h in hypotheses():
        result, deltas = contrast(pooled_by_set[dataset], weights_by_set[dataset], mask,
                                  TG, h["comparator"], h["metric"])
        samples[h["id"]] = deltas
        rows.append({"set": name, **h, **result,
                     **seed_level(cache, TG, h["comparator"], dataset, h["metric"], rule)})
    if adjust:
        rows = holm(rows, samples)
    return pd.DataFrame(rows)


def secondary(cache, pooled_by_set, weights_by_set) -> pd.DataFrame:
    rows = []
    for name, (dataset, rule) in SUBSETS.items():
        mask = subset_mask(cache[(TG, dataset)][SEEDS[0]], rule)
        # Latest-minimum checkpoints exist only for new runs; they are compared
        # with their own earliest checkpoint in checkpoint_rule(), not with TG.
        models = sorted({m for m, d in cache if d == dataset and m != TG
                         and not m.endswith("[latest]")})
        for comparator in models:
            for metric in ("qwk",) + RATES:
                result, _ = contrast(pooled_by_set[dataset], weights_by_set[dataset], mask,
                                     TG, comparator, metric)
                rows.append({"set": name, "comparator": comparator, "metric": metric, **result})
    return pd.DataFrame(rows)


def augmentation_contrasts(cache, pooled_by_set, weights_by_set) -> pd.DataFrame:
    """Protocol Section 5: TG_aug - CE_aug, the interaction with the unaugmented
    difference, and the augmentation effect within each loss."""
    tg_aug, ce_aug = f"{TG} + augmentation", "CE + augmentation"
    dataset = "deepdrid"
    if (tg_aug, dataset) not in cache:
        return pd.DataFrame()
    pooled, weights = pooled_by_set[dataset], weights_by_set[dataset]
    mask = np.ones(len(cache[(TG, dataset)][SEEDS[0]]), bool)
    rows = []
    for model, comparator in ((tg_aug, ce_aug), (tg_aug, TG), (ce_aug, "CE")):
        for metric in ("qwk", "mae", "severe2"):
            result, _ = contrast(pooled, weights, mask, model, comparator, metric)
            rows.append({"contrast": f"{model} minus {comparator}", "metric": metric, **result,
                         **seed_level(cache, model, comparator, dataset, metric)})
    for metric in ("qwk", "mae", "severe2"):
        ones = mask[None, :].astype(float)
        values = {m: (pooled[m].metric(metric, ones)[0], pooled[m].metric(metric, weights))
                  for m in (tg_aug, ce_aug, TG, "CE")}
        point = (values[tg_aug][0] - values[ce_aug][0]) - (values[TG][0] - values["CE"][0])
        deltas = (values[tg_aug][1] - values[ce_aug][1]) - (values[TG][1] - values["CE"][1])
        per_seed = np.asarray([
            (hard_metrics(cache[(tg_aug, dataset)][s])[metric] - hard_metrics(cache[(ce_aug, dataset)][s])[metric])
            - (hard_metrics(cache[(TG, dataset)][s])[metric] - hard_metrics(cache[("CE", dataset)][s])[metric])
            for s in SEEDS], float)
        avg, _, low, high = mean_ci(per_seed)
        boot_low, boot_high = np.quantile(deltas, [0.025, 0.975])
        rows.append({"contrast": "interaction (TG_aug - CE_aug) - (TG - CE)", "metric": metric,
                     "point": float(point), "low": float(boot_low), "high": float(boot_high),
                     "boot_p": bootstrap_p(deltas), "seed_mean": avg, "seed_low": low,
                     "seed_high": high, "seed_t_p": float(stats.ttest_1samp(per_seed, 0.0).pvalue),
                     "seed_sign_flip_p": exact_sign_flip_pvalue(per_seed)})
    return pd.DataFrame(rows)


def checkpoint_rule(cache, pooled_by_set, weights_by_set) -> pd.DataFrame:
    """Advisor C15: latest-minimum minus earliest-minimum checkpoint of the same runs."""
    dataset = "deepdrid"
    mask = np.ones(len(cache[(TG, dataset)][SEEDS[0]]), bool)
    rows = []
    for latest in sorted(m for m, d in cache if d == dataset and m.endswith(" [latest]")):
        earliest = latest.removesuffix(" [latest]")
        for metric in ("qwk", "mae", "severe2"):
            result, _ = contrast(pooled_by_set[dataset], weights_by_set[dataset], mask,
                                 latest, earliest, metric)
            rows.append({"model": earliest, "metric": metric, **result,
                         **seed_level(cache, latest, earliest, dataset, metric)})
    return pd.DataFrame(rows)


def lambda_curve(summary: pd.DataFrame) -> pd.DataFrame:
    names = {0: "CE", 2: f"{TG} (lambda 2)", 5: TG, 10: f"{TG} (lambda 10)"}
    rows = []
    for weight, model in names.items():
        match = summary.loc[(summary.set == "primary") & (summary.model == model)]
        if len(match) == 1:
            rows.append({"lambda": weight, **match.iloc[0].drop(["set", "model"]).to_dict()})
    return pd.DataFrame(rows)


def model_summary(cache) -> pd.DataFrame:
    rows = []
    for (model, dataset), seeds in sorted(cache.items()):
        for name, (subset_dataset, rule) in SUBSETS.items():
            if subset_dataset != dataset:
                continue
            values = [hard_metrics(f.loc[subset_mask(f, rule)]) for f in seeds.values()]
            row = {"set": name, "model": model, "n_images": int(subset_mask(seeds[SEEDS[0]], rule).sum())}
            for metric in ("qwk",) + RATES + ("tail2",):
                column = np.asarray([v[metric] for v in values], float)
                row[f"{metric}_mean"], row[f"{metric}_sd"] = column.mean(), column.std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def calibration(cache) -> pd.DataFrame:
    """Pooled q, Brier, ECE before and after the per-run APTOS temperature (earliest checkpoints)."""
    rows = []
    for (model, dataset), seeds in sorted(cache.items()):
        if model.endswith("[latest]"):
            continue
        before, after = [], []
        for frame in seeds.values():
            method = frame.method.iloc[0]
            aptos = pd.read_csv(Path(frame.aptos_run.iloc[0]) / "predictions"
                                / f"aptos_valid_{method}_predictions.csv")
            tau = fit_temperature(probs_of(aptos), aptos.label.to_numpy(int))
            probs = probs_of(frame)
            before.append(forecast_frame(frame, probs))
            after.append(forecast_frame(frame, temperature_probs(probs, tau)))
        rows.append({"dataset": dataset, "model": model,
                     **{f"{k}": v for k, v in calibration_scores(pd.concat(before)).items()},
                     **{f"{k}_tau": v for k, v in calibration_scores(pd.concat(after)).items()}})
    return pd.DataFrame(rows)


def main() -> None:
    plan = json.loads((EVAL / "evaluation_plan.json").read_text(encoding="utf-8"))
    labels = load_labels()
    cache = load_predictions(plan, labels)
    OUT.mkdir(parents=True, exist_ok=True)

    pooled_by_set, weights_by_set = {}, {}
    for dataset in ("deepdrid", "deepdrid_setc"):
        models = {m: Pooled(s) for (m, d), s in cache.items() if d == dataset}
        pooled_by_set[dataset] = models
        patients = cache[(TG, dataset)][SEEDS[0]].patient.to_numpy()
        weights_by_set[dataset] = patient_weights(patients, N_BOOT, BOOT_SEED)

    primary = run_hypotheses(cache, pooled_by_set, weights_by_set, "primary", adjust=True)
    primary.to_csv(OUT / "primary_hypotheses.csv", index=False)
    sensitivity = pd.concat([run_hypotheses(cache, pooled_by_set, weights_by_set, name, adjust=False)
                             for name in ("quality_ok", "setc")], ignore_index=True)
    sensitivity.to_csv(OUT / "hypotheses_quality_and_setc.csv", index=False)
    secondary(cache, pooled_by_set, weights_by_set).to_csv(OUT / "secondary_contrasts.csv", index=False)
    augmentation = augmentation_contrasts(cache, pooled_by_set, weights_by_set)
    augmentation.to_csv(OUT / "augmentation_contrasts.csv", index=False)
    checkpoint_rule(cache, pooled_by_set, weights_by_set).to_csv(OUT / "checkpoint_rule.csv", index=False)
    summary = model_summary(cache)
    summary.to_csv(OUT / "model_summary.csv", index=False)
    lambda_curve(summary).to_csv(OUT / "lambda_curve.csv", index=False)
    calib = calibration(cache)
    calib.to_csv(OUT / "calibration.csv", index=False)

    lines = [
        "# DeepDRiD confirmatory analysis",
        "",
        f"Patient-cluster bootstrap, {N_BOOT} shared resamples; Holm over H1-H4.",
        "Confirmed hypotheses describe the five trained models; claims about retraining",
        "rest on the seed-level columns. No 'Tail-guarded (tuned)' row: the tail-guard",
        "tuning runs were not run (deviation log, 2026-10-28 and 2026-10-30).",
        "",
        "## Primary hypotheses (Set-A + Set-B)",
        "",
        markdown_table(primary[["id", "metric", "comparator", "point", "holm_low", "holm_high",
                                "holm_p", "verdict", "seed_mean", "seed_low", "seed_high",
                                "seed_sign_flip_p"]]),
        "",
        "## Same hypotheses, quality-filtered and Set-C (unadjusted)",
        "",
        markdown_table(sensitivity[["set", "id", "comparator", "point", "low", "high",
                                    "seed_mean", "seed_low", "seed_high"]]),
        "",
        "## Model means (primary set)",
        "",
        markdown_table(summary.loc[summary.set == "primary",
                                   ["model", "qwk_mean", "mae_mean", "severe2_mean",
                                    "missed_referable_mean", "tail2_mean"]]),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
