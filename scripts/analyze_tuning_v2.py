"""Comparator tuning analysis (advisor comment C16; protocol Section 4).

Reads experiments/revision_tuning_v2/selection.json, which lists the seed-101
and seed-202/303 runs of every candidate, and reports APTOS validation metrics
per run and per candidate. Outputs go to experiments/revision_tuning_v2_analysis.
Only APTOS validation predictions exist for these runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_advisor_revision import hard_metrics, markdown_table
from analyze_revision_30epoch_main import add_prediction_metrics


ROOT = Path(__file__).resolve().parents[1]
TUNING = ROOT / "experiments" / "revision_tuning_v2"
OUT = ROOT / "experiments" / "revision_tuning_v2_analysis"
N_VALID = 366  # one grade step of total error moves the mean absolute error by 1/366
COLUMNS = ("mae", "qwk", "severe2", "severe3", "tail2", "missed_referable", "missed_urgent")


def run_rows(selection: dict) -> pd.DataFrame:
    rows = []
    for family in ("squared_cdf", "cdw"):
        method = selection[family]["method"]
        for candidate in selection[family]["candidates"]:
            for run in candidate["runs"]:
                run = Path(run)
                frame = pd.read_csv(run / "predictions" / f"aptos_valid_{method}_predictions.csv",
                                    dtype={"image_id": str})
                frame = add_prediction_metrics(frame.sort_values("image_id").reset_index(drop=True))
                history = pd.read_csv(run / method / "history.csv")
                best = history.validation_mae.min()
                tied = history.loc[np.isclose(history.validation_mae, best, atol=1e-12)]
                rows.append({"family": family, "coefficient": candidate["coefficient"],
                             "seed": int(run.name.removeprefix("seed")), **hard_metrics(frame),
                             "earliest_epoch": int(tied.epoch.iloc[0]),
                             "latest_epoch": int(tied.epoch.iloc[-1])})
    table = pd.DataFrame(rows)
    # summary.csv feeds the selection; the recomputed MAE must agree with it.
    for family in ("squared_cdf", "cdw"):
        for candidate in selection[family]["candidates"]:
            got = table.loc[(table.family == family) & (table.coefficient == candidate["coefficient"]),
                            "mae"].to_numpy()
            if not np.allclose(got, candidate["maes"]):
                raise ValueError(f"MAE mismatch with selection.json: {family} {candidate['coefficient']}")
    return table


def candidate_summary(table: pd.DataFrame, selection: dict) -> pd.DataFrame:
    rows = []
    for (family, coefficient), group in table.groupby(["family", "coefficient"], sort=False):
        row = {"family": family, "coefficient": coefficient,
               "selected": coefficient == selection[family]["selected"],
               "paper": coefficient == selection[family]["paper"]}
        for column in COLUMNS:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sd"] = group[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def margins(table: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Selected candidate against every other candidate, in grade steps on APTOS validation."""
    rows = []
    for family in ("squared_cdf", "cdw"):
        group = table.loc[table.family == family]
        chosen = group.loc[group.coefficient == selection[family]["selected"]].set_index("seed").mae
        for coefficient, other in group.groupby("coefficient"):
            if coefficient == selection[family]["selected"]:
                continue
            other = other.set_index("seed").mae
            delta = (other - chosen).sort_index() * N_VALID
            rows.append({"family": family, "selected": selection[family]["selected"],
                         "other": coefficient, "mean_steps": delta.mean(),
                         "steps_by_seed": " ".join(f"{seed}:{value:+.0f}" for seed, value in delta.items()),
                         "seeds_selected_better": int((delta > 0).sum()),
                         "seeds_tied": int((delta == 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    selection = json.loads((TUNING / "selection.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    table = run_rows(selection)
    table.to_csv(OUT / "run_metrics.csv", index=False)
    summary = candidate_summary(table, selection)
    summary.to_csv(OUT / "candidate_summary.csv", index=False)
    margin = margins(table, selection)
    margin.to_csv(OUT / "selection_margins.csv", index=False)
    within = table.groupby(["family", "coefficient"]).mae.std(ddof=1).mean() * N_VALID

    lines = [
        "# Comparator tuning (seeds 101, 202, 303; APTOS validation)",
        "",
        f"Rule: {selection['rule']}.",
        f"Selected: squared-CDF {selection['squared_cdf']['selected']:g} "
        f"(paper {selection['squared_cdf']['paper']:g}), "
        f"CDW-CE {selection['cdw']['selected']:g} (paper {selection['cdw']['paper']:g}).",
        "",
        "## Candidates (mean and SD over three seeds)",
        "",
        markdown_table(summary[["family", "coefficient", "selected", "paper", "mae_mean", "mae_sd",
                                "qwk_mean", "severe2_mean", "tail2_mean", "missed_referable_mean"]]),
        "",
        "## Selected minus other candidates, MAE in grade steps over 366 images",
        "",
        "Positive = the selected coefficient has lower error.",
        f"Mean within-candidate seed SD: {within:.1f} grade steps.",
        "",
        markdown_table(margin),
        "",
        "## Runs",
        "",
        markdown_table(table[["family", "coefficient", "seed", "mae", "qwk", "severe2", "tail2",
                              "earliest_epoch", "latest_epoch"]]),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
