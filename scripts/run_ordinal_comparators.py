"""Locked CORN and CDW-CE comparator runs, at most two at a time.

Protocol: docs/ordinal_comparator_protocol.md. CDW-CE alpha is tuned on APTOS
validation (seed 101) before the five confirmation seeds start.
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
import torch

from reviewer_revision_pipeline import immutable_json, shared_command, validate_completed


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_ordinal_comparators_v1"
from release_paths import DATA_ROOT  # code release: see scripts/release_paths.py
SEEDS = [7, 42, 123, 2024, 2025]
TUNING_SEED = 101
ALPHAS = [1.0, 2.0, 3.0, 5.0]
EXTERNAL = ["messidor2", "idrid_official", "ddr"]
MAX_PARALLEL = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job(args, cfg, stage: str, method: str, seed: int, output: Path, coefficient: float | None) -> dict:
    command = shared_command(args, cfg, seed, output) + ["--methods", method]
    if coefficient is not None:
        command += ["--lambda-reg", str(coefficient)]
    if stage == "confirmation":
        command += ["--external-datasets", *EXTERNAL]
    return dict(stage=stage, method=method, seed=seed, coefficient=coefficient,
                output=str(output), command=command)


def select_alpha(tuning: list[dict]) -> dict:
    candidates = []
    for plan in tuning:
        frame = validate_completed(plan)
        candidates.append(dict(alpha=plan["coefficient"], mae=float(frame.iloc[0].mae_high),
                               qwk=float(frame.iloc[0].qwk_high),
                               selected_epoch=int(frame.iloc[0].selected_epoch)))
    chosen = min(candidates, key=lambda row: (row["mae"], row["alpha"]))
    return dict(rule="lowest APTOS validation MAE, ties to smaller alpha",
                candidates=candidates, alpha=chosen["alpha"])


def run_queue(plans: list[dict], waiting_for_selection: list[dict], args, cfg, tuning: list[dict]) -> None:
    pending = [plan for plan in plans if not (Path(plan["output"]) / "summary.csv").exists()]
    for plan in plans:
        if plan not in pending:
            validate_completed(plan)
    running: list[tuple[dict, subprocess.Popen, object]] = []
    selection_done = (OUT / "selection.json").exists()
    if selection_done:
        alpha = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["alpha"]
        for plan in waiting_for_selection:
            plan["coefficient"] = alpha
            plan["command"] += ["--lambda-reg", str(alpha)]
            if (Path(plan["output"]) / "summary.csv").exists():
                validate_completed(plan)
            else:
                pending.append(plan)
    while pending or running or not selection_done:
        for item in list(running):
            plan, process, log = item
            if process.poll() is not None:
                log.close()
                running.remove(item)
                if process.returncode != 0:
                    raise RuntimeError(f"run failed ({process.returncode}): {plan['output']}")
                validate_completed(plan)
                print(f"DONE {plan['stage']} {plan['method']} seed={plan['seed']}", flush=True)
        if not selection_done and all((Path(p["output"]) / "summary.csv").exists() for p in tuning):
            selection = select_alpha(tuning)
            immutable_json(OUT / "selection.json", selection)
            for plan in waiting_for_selection:
                plan["coefficient"] = selection["alpha"]
                plan["command"] += ["--lambda-reg", str(selection["alpha"])]
            immutable_json(OUT / "cdw_confirmation_plans.json", {"plans": waiting_for_selection})
            pending += [p for p in waiting_for_selection if not (Path(p["output"]) / "summary.csv").exists()]
            selection_done = True
            print(f"SELECTED alpha={selection['alpha']}", flush=True)
        if (OUT / "STOP_AFTER_CURRENT").exists():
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
            print(f"START {plan['stage']} {plan['method']} seed={plan['seed']} coef={plan['coefficient']}", flush=True)
        if not pending and not running and not selection_done:
            raise RuntimeError("tuning finished without a selection")
        time.sleep(20)
    print("COMPLETE: 14 runs; no follow-on training", flush=True)


def main() -> None:
    args = parse_args()
    cfg = json.loads((ROOT / "configs/reviewer_revision_v2.json").read_text(encoding="utf-8"))
    tuning = [job(args, cfg, "tuning", "cdw_ce_alpha", TUNING_SEED,
                  OUT / "tuning" / f"cdw_alpha_{alpha:g}" / f"seed{TUNING_SEED}", alpha)
              for alpha in ALPHAS]
    corn = [job(args, cfg, "confirmation", "corn", seed, OUT / f"seed{seed}_corn", None) for seed in SEEDS]
    cdw = [job(args, cfg, "confirmation", "cdw_ce_alpha", seed, OUT / f"seed{seed}_cdw_ce", None)
           for seed in SEEDS]
    sources = [Path(__file__), ROOT / "scripts/run_phase0_aptos.py", ROOT / "src/rmor_losses.py",
               ROOT / "scripts/reviewer_revision_pipeline.py", ROOT / "configs/reviewer_revision_v2.json",
               ROOT / "docs/ordinal_comparator_protocol.md",
               args.data_root / "APTOS/train_1.csv", args.data_root / "APTOS/valid.csv",
               args.data_root / "IDRiD_official/idrid_official_labels.csv"]
    lock = dict(protocol="docs/ordinal_comparator_protocol.md", new_runs=14, tuning_runs=4,
                seeds=SEEDS, tuning_seed=TUNING_SEED, cdw_alpha_candidates=ALPHAS,
                external=EXTERNAL, max_parallel=MAX_PARALLEL, training=cfg["training"],
                hashes={str(p.resolve()): sha256(p) for p in sources},
                plans=tuning + corn, cdw_confirmation="seeds above; alpha from selection.json")
    OUT.mkdir(parents=True, exist_ok=True)
    immutable_json(OUT / "protocol.json", lock)
    print(f"{len(tuning)} tuning + {len(corn)} CORN + {len(cdw)} CDW-CE runs locked", flush=True)
    if not args.execute:
        return
    if not torch.cuda.is_available() or shutil.disk_usage(OUT).free < 10_000_000_000:
        raise RuntimeError("CUDA and 10GB free disk required")
    for name, digest in lock["hashes"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"registered input changed: {name}")
    # Tuning first so the CDW-CE confirmation runs are unblocked as early as possible.
    run_queue(tuning + corn, cdw, args, cfg, tuning)


if __name__ == "__main__":
    main()
