"""Advisor-review training runs, one at a time.

Protocol: docs/advisor_experiments_protocol_20261027.md. Stages run in the
protocol order and each stage requires the earlier ones to be complete:

  c5           lambda sweep, tail_only lambda 2 and 10, five seeds
  tuning       squared-CDF / CDW-CE candidates, tuning seeds 202 and 303
  conditional  five-seed confirmation of selections that differ from the paper
  c14          mixed_ce and tail_only with training augmentation, five seeds
  tail_tuning  tail_only lambda 1, 2, 5, 10 with tuning seed 303 (advisor N1/N4)
  referral_tuning  tail_referral weight 1, 2, 5 with tuning seeds 101, 202, 303 (N2/N9)
  referral     tail_referral at the selected weight, five seeds

Usage: python scripts/run_advisor_experiments.py --stage c5 [--execute]
Without --execute the plans are written and locked but nothing is trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from reviewer_revision_pipeline import immutable_json, shared_command, validate_completed


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
from release_paths import DATA_ROOT  # code release: see scripts/release_paths.py
PROTOCOL = ROOT / "docs" / "advisor_experiments_protocol_20261027.md"
DEVIATIONS = ROOT / "docs" / "advisor_experiments_deviations.md"
CONFIG = ROOT / "configs" / "reviewer_revision_v2.json"
SEEDS = [7, 42, 123, 2024, 2025]
TUNING_SEEDS = [202, 303]
EXTERNAL = ["messidor2", "idrid_official", "ddr"]
MAX_PARALLEL = 1  # serial since the C5 out-of-memory failure (deviation log)
STAGES = ["c5", "tuning", "conditional", "c14", "tail_tuning", "referral_tuning", "referral"]
OUT = {
    "c5": EXPERIMENTS / "revision_lambda_sweep_v1",
    "tuning": EXPERIMENTS / "revision_tuning_v2",
    "conditional": EXPERIMENTS / "revision_tuning_v2" / "confirmation",
    "c14": EXPERIMENTS / "revision_augmentation_v1",
    "tail_tuning": EXPERIMENTS / "revision_tail_tuning_v1",
    "referral_tuning": EXPERIMENTS / "revision_referral_tuning_v1",
    "referral": EXPERIMENTS / "revision_referral_v1",
}
# Missed-referral cost added to the tail guard at lambda_tail = 5 (advisor N2/N9).
REFERRAL_METHOD = "tail_referral"
REFERRAL_WEIGHTS = [1.0, 2.0, 5.0]
REFERRAL_TUNING_SEEDS = [101, 202, 303]
# Seeds 101 and 202 of the tail guard were run in reviewer_revision_v2 (FAMILIES["tail"]).
TAIL_TUNING_SEEDS = [303]
TAIL_SEED202 = EXPERIMENTS / "reviewer_revision_v2" / "tuning" / "tail_lambda_{c}" / "seed202"
SWEEP_LAMBDAS = [2.0, 10.0]

# family -> (method, coefficient flag, candidates, coefficient used in the paper,
#            seed-101 run folder pattern)
FAMILIES = {
    "tail": ("tail_only", "--tail-lambda", [1.0, 2.0, 5.0, 10.0], 5.0,
             EXPERIMENTS / "reviewer_revision_v2" / "tuning" / "tail_lambda_{c}" / "seed101"),
    "squared_cdf": ("ce_squared_emd", "--lambda-reg", [0.25, 0.5, 1.0, 2.0], 2.0,
                    EXPERIMENTS / "reviewer_revision_v2" / "tuning" / "emd_lambda_{c}" / "seed101"),
    "cdw": ("cdw_ce_alpha", "--lambda-reg", [1.0, 2.0, 3.0, 5.0], 1.0,
            EXPERIMENTS / "revision_ordinal_comparators_v1" / "tuning" / "cdw_alpha_{c}" / "seed101"),
}
# Tail-guarded selections already covered by five-seed runs (C5 sweep or main panel).
TAIL_COVERED = {2.0, 5.0, 10.0}
# Families tuned in stage 'tuning': the C16 comparators. The tail guard is covered
# by the C5 sweep (docs/advisor_experiments_deviations.md, 2026-10-28).
TUNED_FAMILIES = ["squared_cdf", "cdw"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coef_name(value: float) -> str:
    return f"{value:g}"


def job(args, cfg, stage: str, method: str, seed: int, output: Path,
        extra: list[str], external: bool) -> dict:
    command = shared_command(args, cfg, seed, output) + ["--methods", method] + extra
    if external:
        command += ["--external-datasets", *EXTERNAL]
    return dict(stage=stage, method=method, seed=seed, output=str(output), command=command)


def c5_plans(args, cfg) -> list[dict]:
    return [
        job(args, cfg, "confirmation", "tail_only", seed,
            OUT["c5"] / f"seed{seed}_tail_lambda{coef_name(lam)}",
            ["--tail-lambda", str(lam)], external=True)
        for lam in SWEEP_LAMBDAS for seed in SEEDS
    ]


def tuning_plans(args, cfg) -> list[dict]:
    plans = []
    for family in TUNED_FAMILIES:
        method, flag, candidates, _, _ = FAMILIES[family]
        for value in candidates:
            for seed in TUNING_SEEDS:
                plan = job(args, cfg, "tuning", method, seed,
                           OUT["tuning"] / f"{family}_{coef_name(value)}" / f"seed{seed}",
                           [flag, str(value)], external=False)
                plan.update(family=family, coefficient=value)
                plans.append(plan)
    return plans


def c14_plans(args, cfg) -> list[dict]:
    return [
        job(args, cfg, "confirmation", method, seed, OUT["c14"] / f"seed{seed}_{method}",
            ["--tail-lambda", "5.0", "--train-augment", "fundus_v1"], external=True)
        for method in ["mixed_ce", "tail_only"] for seed in SEEDS
    ]


def tail_tuning_plans(args, cfg) -> list[dict]:
    method, flag, candidates, _, _ = FAMILIES["tail"]
    plans = []
    for value in candidates:
        for seed in TAIL_TUNING_SEEDS:
            plan = job(args, cfg, "tuning", method, seed,
                       OUT["tail_tuning"] / f"tail_{coef_name(value)}" / f"seed{seed}",
                       [flag, str(value)], external=False)
            plan.update(family="tail", coefficient=value)
            plans.append(plan)
    return plans


def select_tail(plans: list[dict]) -> dict:
    """Same rule as select(): lowest mean APTOS validation MAE over seeds 101, 202, 303."""
    method, _, candidates, paper_value, seed101 = FAMILIES["tail"]
    rows = []
    for value in candidates:
        outputs = [Path(str(seed101).format(c=coef_name(value))),
                   Path(str(TAIL_SEED202).format(c=coef_name(value)))]
        outputs += [Path(p["output"]) for p in plans if p["coefficient"] == value]
        maes = [tuning_mae(path) for path in outputs]
        rows.append(dict(coefficient=value, mean_mae=sum(maes) / len(maes), maes=maes,
                         runs=[str(path) for path in outputs]))
    chosen = min(rows, key=lambda row: (row["mean_mae"], row["coefficient"]))
    return dict(tail=dict(method=method, candidates=rows, selected=chosen["coefficient"],
                          paper=paper_value),
                rule="lowest mean APTOS validation MAE over seeds 101, 202, 303; ties to smaller")


def referral_tuning_plans(args, cfg) -> list[dict]:
    plans = []
    for value in REFERRAL_WEIGHTS:
        for seed in REFERRAL_TUNING_SEEDS:
            plan = job(args, cfg, "tuning", REFERRAL_METHOD, seed,
                       OUT["referral_tuning"] / f"referral_{coef_name(value)}" / f"seed{seed}",
                       ["--tail-lambda", "5.0", "--lambda-reg", str(value)], external=False)
            plan.update(family="referral", coefficient=value)
            plans.append(plan)
    return plans


def select_referral(plans: list[dict]) -> dict:
    """Same rule as select(): lowest mean APTOS validation MAE over seeds 101, 202, 303."""
    rows = []
    for value in REFERRAL_WEIGHTS:
        outputs = [Path(p["output"]) for p in plans if p["coefficient"] == value]
        maes = [tuning_mae(path) for path in outputs]
        rows.append(dict(coefficient=value, mean_mae=sum(maes) / len(maes), maes=maes,
                         runs=[str(path) for path in outputs]))
    chosen = min(rows, key=lambda row: (row["mean_mae"], row["coefficient"]))
    return dict(referral=dict(method=REFERRAL_METHOD, tail_lambda=5.0, candidates=rows,
                              selected=chosen["coefficient"]),
                rule="lowest mean APTOS validation MAE over seeds 101, 202, 303; ties to smaller")


def referral_plans(args, cfg) -> list[dict]:
    selection = json.loads((OUT["referral_tuning"] / "selection.json").read_text(encoding="utf-8"))
    value = selection["referral"]["selected"]
    return [
        job(args, cfg, "confirmation", REFERRAL_METHOD, seed,
            OUT["referral"] / f"seed{seed}_referral{coef_name(value)}",
            ["--tail-lambda", "5.0", "--lambda-reg", str(value)], external=True)
        for seed in SEEDS
    ]


def tuning_mae(output: Path) -> float:
    frame = pd.read_csv(output / "summary.csv")
    rows = frame.loc[frame.dataset == "aptos_valid", "mae_high"]
    if len(rows) != 1:
        raise ValueError(f"expected one APTOS row: {output}")
    return float(rows.iloc[0])


def select(tuning: list[dict]) -> dict:
    """Lowest mean APTOS validation MAE over seeds 101, 202, 303; ties to the smaller value."""
    result = {}
    for family in TUNED_FAMILIES:
        method, _, candidates, paper_value, seed101 = FAMILIES[family]
        rows = []
        for value in candidates:
            outputs = [Path(str(seed101).format(c=coef_name(value)))]
            outputs += [Path(p["output"]) for p in tuning
                        if p["family"] == family and p["coefficient"] == value]
            if len(outputs) != 1 + len(TUNING_SEEDS):
                raise ValueError(f"missing tuning runs for {family} {value}")
            maes = [tuning_mae(path) for path in outputs]
            rows.append(dict(coefficient=value, mean_mae=sum(maes) / len(maes), maes=maes,
                             runs=[str(path) for path in outputs]))
        chosen = min(rows, key=lambda row: (row["mean_mae"], row["coefficient"]))
        result[family] = dict(method=method, candidates=rows, selected=chosen["coefficient"],
                              paper=paper_value)
    result["rule"] = "lowest mean APTOS validation MAE over seeds 101, 202, 303; ties to smaller"
    return result


def conditional_plans(args, cfg, selection: dict) -> list[dict]:
    plans = []
    for family in TUNED_FAMILIES:
        method, flag, _, _, _ = FAMILIES[family]
        value = selection[family]["selected"]
        if value == selection[family]["paper"]:
            continue
        if family == "tail" and value in TAIL_COVERED:
            continue
        for seed in SEEDS:
            plans.append(job(args, cfg, "confirmation", method, seed,
                             OUT["conditional"] / f"seed{seed}_{family}_{coef_name(value)}",
                             [flag, str(value)], external=True))
    return plans


def complete(plans: list[dict]) -> bool:
    return all((Path(p["output"]) / "summary.csv").exists() for p in plans)


def run_queue(plans: list[dict], stop_file: Path) -> None:
    pending = []
    for plan in plans:
        if (Path(plan["output"]) / "summary.csv").exists():
            validate_completed(plan)
        else:
            pending.append(plan)
    running: list[tuple[dict, subprocess.Popen, object]] = []
    while pending or running:
        for item in list(running):
            plan, process, log = item
            if process.poll() is not None:
                log.close()
                running.remove(item)
                if process.returncode != 0:
                    raise RuntimeError(f"run failed ({process.returncode}): {plan['output']}")
                validate_completed(plan)
                print(f"DONE {plan['method']} seed={plan['seed']} {plan['output']}", flush=True)
        if stop_file.exists():
            pending.clear()
            if not running:
                print("Stopped before next run", flush=True)
                return
        while pending and len(running) < MAX_PARALLEL:
            plan = pending.pop(0)
            output = Path(plan["output"])
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f"incomplete run requires audit, not overwrite: {output}")
            output.mkdir(parents=True, exist_ok=True)
            log = (output / "run.log").open("w", encoding="utf-8")
            process = subprocess.Popen(plan["command"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            running.append((plan, process, log))
            print(f"START {plan['method']} seed={plan['seed']} {plan['output']}", flush=True)
        time.sleep(20)
    print(f"COMPLETE: {len(plans)} runs", flush=True)


def main() -> None:
    args = parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    builders = {"c5": c5_plans, "tuning": tuning_plans, "c14": c14_plans,
                "tail_tuning": tail_tuning_plans, "referral_tuning": referral_tuning_plans,
                "referral": referral_plans}
    order = STAGES.index(args.stage)
    for earlier in STAGES[:order]:
        if earlier == "conditional":
            path = OUT["tuning"] / "selection.json"
            selection = json.loads(path.read_text(encoding="utf-8"))
            prior = conditional_plans(args, cfg, selection)
        else:
            prior = builders[earlier](args, cfg)
        if not complete(prior):
            raise RuntimeError(f"stage {earlier} must be complete before {args.stage}")

    if args.stage == "conditional":
        tuning = tuning_plans(args, cfg)
        selection = select(tuning)
        immutable_json(OUT["tuning"] / "selection.json", selection)
        plans = conditional_plans(args, cfg, selection)
        print(json.dumps({f: selection[f]["selected"] for f in TUNED_FAMILIES}), flush=True)
    else:
        plans = builders[args.stage](args, cfg)

    sources = [Path(__file__), ROOT / "scripts/run_phase0_aptos.py", ROOT / "src/rmor_losses.py",
               ROOT / "scripts/reviewer_revision_pipeline.py", CONFIG, PROTOCOL, DEVIATIONS,
               args.data_root / "APTOS/train_1.csv", args.data_root / "APTOS/valid.csv",
               args.data_root / "IDRiD_official/idrid_official_labels.csv"]
    out = OUT[args.stage]
    tuning_seeds = {"tail_tuning": TAIL_TUNING_SEEDS,
                    "referral_tuning": REFERRAL_TUNING_SEEDS}.get(args.stage, TUNING_SEEDS)
    lock = dict(protocol=str(PROTOCOL.relative_to(ROOT)), stage=args.stage, runs=len(plans),
                seeds=SEEDS, tuning_seeds=tuning_seeds, external=EXTERNAL,
                max_parallel=MAX_PARALLEL, training=cfg["training"],
                hashes={str(p.resolve()): sha256(p) for p in sources}, plans=plans)
    immutable_json(out / "protocol.json", lock)
    print(f"{args.stage}: {len(plans)} runs locked in {out / 'protocol.json'}", flush=True)
    if not args.execute or not plans:
        return
    import torch
    if not torch.cuda.is_available() or shutil.disk_usage(out).free < 20_000_000_000:
        raise RuntimeError("CUDA and 20GB free disk required")
    for name, digest in lock["hashes"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"registered input changed: {name}")
    run_queue(plans, out / "STOP_AFTER_CURRENT")
    if args.stage == "tail_tuning" and complete(plans):
        selection = select_tail(plans)
        immutable_json(out / "selection.json", selection)
        print(json.dumps({"tail": selection["tail"]["selected"]}), flush=True)
    if args.stage == "referral_tuning" and complete(plans):
        selection = select_referral(plans)
        immutable_json(out / "selection.json", selection)
        print(json.dumps({"referral": selection["referral"]["selected"]}), flush=True)


if __name__ == "__main__":
    main()
