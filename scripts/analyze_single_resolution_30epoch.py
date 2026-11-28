"""Analyze the matched single- versus multi-resolution 30-epoch ablation."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import idrid_official


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "experiments" / "revision_single_resolution_30epoch_v1"
MULTI = ROOT / "experiments" / "revision_30epoch_main_analysis" / "run_metrics.csv"
OUT = ROOT / "experiments" / "revision_single_resolution_30epoch_analysis"
SEEDS = (7, 42, 123, 2024, 2025)
DATASETS = ("aptos_valid", "messidor2", "idrid", "ddr")
METRICS = ("qwk_high", "mae_high", "severe_r2_high")
CONDITIONS = {
    "single_ce": "mixed_ce",
    "single_tail": "tail_only",
}
COMPARISONS = (
    ("single_tail", "single_ce"),
    ("multi_tail", "multi_ce"),
    ("multi_ce", "single_ce"),
    ("multi_tail", "single_tail"),
)


def mean_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    avg = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return avg, sd, avg - half, avg + half


def sign_flip_pvalue(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    outcomes = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        outcomes.append(abs(float((values * np.asarray(signs)).mean())))
    return float(np.mean(np.asarray(outcomes) >= observed - 1e-12))


def single_paths(seed: int, condition: str) -> tuple[Path, Path, Path]:
    method = CONDITIONS[condition]
    base = SINGLE / f"seed{seed}_{condition}"
    return base / "summary.csv", base / method / "history.csv", base / method / "config.json"


def load_single() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    audit = []
    for seed in SEEDS:
        for condition, method in CONDITIONS.items():
            summary_path, history_path, config_path = single_paths(seed, condition)
            frame = pd.read_csv(summary_path)
            frame = idrid_official.replace_summary_row(
                frame, "single_resolution", summary_path.parent.name
            )
            history = pd.read_csv(history_path)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            errors = []
            if len(frame) != 4 or set(frame.dataset) != set(DATASETS):
                errors.append("incomplete summary")
            if len(history) != 30 or history.epoch.tolist() != list(range(1, 31)):
                errors.append("history is not epochs 1..30")
            if config.get("resolutions") != [224]:
                errors.append(f"resolutions={config.get('resolutions')}")
            if config.get("checkpoint_selection") != "internal_mae":
                errors.append("checkpoint rule mismatch")
            earliest = int(history.loc[history.validation_mae.idxmin(), "epoch"])
            selected = int(frame.loc[frame.dataset == "aptos_valid", "selected_epoch"].iloc[0])
            if earliest != selected:
                errors.append(f"selected={selected}, earliest={earliest}")
            frame["seed"] = seed
            frame["condition"] = condition
            frames.append(frame)
            audit.append({
                "seed": seed,
                "condition": condition,
                "selected_epoch": selected,
                "earliest_minimum_mae_epoch": earliest,
                "status": "PASS" if not errors else "FAIL",
                "details": "; ".join(errors),
            })
    metrics = pd.concat(frames, ignore_index=True)
    audit_frame = pd.DataFrame(audit)
    if len(metrics) != 40 or metrics.duplicated(["seed", "condition", "dataset"]).any():
        raise ValueError("expected 40 unique single-resolution rows")
    if set(audit_frame.status) != {"PASS"}:
        raise ValueError(audit_frame.to_string(index=False))
    return metrics, audit_frame


def load_multi() -> pd.DataFrame:
    frame = pd.read_csv(MULTI)
    frame = frame.loc[frame.method.isin(["mixed_ce", "tail_only"])].copy()
    frame["condition"] = frame.method.map({"mixed_ce": "multi_ce", "tail_only": "multi_tail"})
    if len(frame) != 40 or frame.duplicated(["seed", "condition", "dataset"]).any():
        raise ValueError("expected 40 unique multi-resolution rows")
    return frame


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, condition), group in metrics.groupby(["dataset", "condition"], sort=False):
        row = {"dataset": dataset, "condition": condition, "n_seeds": group.seed.nunique()}
        for metric in METRICS:
            avg, sd, low, high = mean_ci(group[metric].to_numpy(float))
            row.update({
                f"{metric}_mean": avg,
                f"{metric}_sd": sd,
                f"{metric}_ci_low": low,
                f"{metric}_ci_high": high,
            })
        row["selected_epoch_mean"] = group.selected_epoch.mean()
        row["selected_epoch_sd"] = group.selected_epoch.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        subset = metrics.loc[metrics.dataset == dataset]
        for left, right in COMPARISONS:
            left_rows = subset.loc[subset.condition == left].set_index("seed").sort_index()
            right_rows = subset.loc[subset.condition == right].set_index("seed").sort_index()
            if not left_rows.index.equals(right_rows.index):
                raise ValueError(f"unpaired rows: {dataset}, {left}, {right}")
            for metric in METRICS:
                values = left_rows[metric].to_numpy(float) - right_rows[metric].to_numpy(float)
                avg, sd, low, high = mean_ci(values)
                rows.append({
                    "dataset": dataset,
                    "comparison": f"{left}-minus-{right}",
                    "metric": metric,
                    "n": len(values),
                    "mean_delta": avg,
                    "sd_delta": sd,
                    "ci95_low": low,
                    "ci95_high": high,
                    "paired_t_p": float(stats.ttest_rel(left_rows[metric], right_rows[metric]).pvalue),
                    "exact_sign_flip_p": sign_flip_pvalue(values),
                })
    return pd.DataFrame(rows)


def write_markdown(summary: pd.DataFrame, paired: pd.DataFrame) -> None:
    labels = {
        "single_ce": "Single CE",
        "single_tail": "Single Tail-guarded",
        "multi_ce": "Multi CE",
        "multi_tail": "Multi Tail-guarded",
    }
    lines = ["# Single-Resolution Ablation", "", "## Five-Seed Summary", ""]
    lines.append("| Dataset | Condition | QWK | MAE | Severe tail | Selected epoch |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {labels[row.condition]} | "
            f"{row.qwk_high_mean:.3f} +/- {row.qwk_high_sd:.3f} | "
            f"{row.mae_high_mean:.3f} +/- {row.mae_high_sd:.3f} | "
            f"{row.severe_r2_high_mean:.3f} +/- {row.severe_r2_high_sd:.3f} | "
            f"{row.selected_epoch_mean:.1f} +/- {row.selected_epoch_sd:.1f} |"
        )
    lines.extend(["", "## Paired Differences", ""])
    lines.append("Left condition minus right condition; positive favors the left only for QWK.")
    lines.append("")
    lines.append("| Dataset | Comparison | Metric | Delta | 95% CI | t p | Sign-flip p |")
    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: |")
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.comparison} | {row.metric} | {row.mean_delta:+.3f} | "
            f"[{row.ci95_low:+.3f}, {row.ci95_high:+.3f}] | "
            f"{row.paired_t_p:.4f} | {row.exact_sign_flip_p:.4f} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tex_table(summary: pd.DataFrame) -> None:
    labels = {
        "single_ce": r"Single-resolution CE \citep{goodfellow2016deep}",
        "single_tail": "Single-resolution Tail-guarded (Ours)",
        "multi_tail": "Multi-resolution Tail-guarded (Ours)",
    }
    dataset_labels = {
        "messidor2": r"Messidor-2 \citep{decenciere2014messidor}",
        "idrid": r"IDRiD \citep{porwal2020idrid}",
        "ddr": r"DDR \citep{li2019diagnostic}",
    }
    conditions = ("single_ce", "single_tail", "multi_tail")
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Configuration & QWK & MAE & Severe-tail risk \\",
        r"\midrule",
    ]
    for dataset_index, dataset in enumerate(("messidor2", "idrid", "ddr")):
        block = summary.loc[
            (summary.dataset == dataset) & summary.condition.isin(conditions)
        ].set_index("condition")
        rounded = {
            metric: {condition: round(float(block.loc[condition, f"{metric}_mean"]), 3)
                     for condition in conditions}
            for metric in METRICS
        }
        ranks = {
            "qwk_high": {value: rank + 1 for rank, value in enumerate(sorted(set(rounded["qwk_high"].values()), reverse=True))},
            "mae_high": {value: rank + 1 for rank, value in enumerate(sorted(set(rounded["mae_high"].values())))},
            "severe_r2_high": {value: rank + 1 for rank, value in enumerate(sorted(set(rounded["severe_r2_high"].values())))},
        }
        for condition_index, condition in enumerate(conditions):
            cells = []
            for metric in METRICS:
                avg = float(block.loc[condition, f"{metric}_mean"])
                sd = float(block.loc[condition, f"{metric}_sd"])
                cell = f"{avg:.3f}$\\pm${sd:.3f}"
                rank = ranks[metric][round(avg, 3)]
                if rank == 1:
                    cell = rf"\textbf{{{cell}}}"
                elif rank == 2:
                    cell = rf"\underline{{{cell}}}"
                cells.append(cell)
            dataset_cell = dataset_labels[dataset] if condition_index == 0 else ""
            lines.append(
                f"{dataset_cell} & {labels[condition]} & " + " & ".join(cells) + r" \\" 
            )
        if dataset_index < 2:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "single_resolution_ablation.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    single, audit = load_single()
    multi = load_multi()
    metrics = pd.concat([single, multi], ignore_index=True, sort=False)
    summary = summarize(metrics)
    paired = paired_differences(metrics)
    metrics.to_csv(OUT / "run_metrics.csv", index=False)
    audit.to_csv(OUT / "config_audit.csv", index=False)
    summary.to_csv(OUT / "method_summary.csv", index=False)
    paired.to_csv(OUT / "paired_differences.csv", index=False)
    write_markdown(summary, paired)
    write_tex_table(summary)
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
