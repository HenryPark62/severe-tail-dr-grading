"""Run the matched five-seed single-resolution CE and tail ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 42, 123, 2024, 2025)
CONDITIONS = {
    "single_ce": "mixed_ce",
    "single_tail": "tail_only",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "revision_single_resolution_30epoch_v1",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=tuple(CONDITIONS),
        default=list(CONDITIONS),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def command(
    args: argparse.Namespace,
    seed: int,
    condition: str,
    output: Path,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "run_phase0_aptos.py"),
        "--data-root", str(args.data_root),
        "--output-dir", str(output),
        "--seed", str(seed),
        "--methods", CONDITIONS[condition],
        "--external-datasets", "messidor2", "idrid", "ddr",
        "--backbone", "convnext_tiny",
        "--pretrained",
        "--image-size", "224",
        "--resolutions", "224",
        "--batch-size", "16",
        "--epochs", "30",
        "--lr", "5e-5",
        "--max-train", "0",
        "--max-val", "0",
        "--num-workers", str(args.num_workers),
        "--lambda-reg", "2",
        "--tail-lambda", "5",
        "--track-convergence",
        "--checkpoint-selection", "internal_mae",
        "--save-predictions",
    ]


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")
    for filename in ("train_1.csv", "valid.csv"):
        path = args.data_root / "APTOS" / filename
        if not path.is_file():
            raise FileNotFoundError(path)

    plans = []
    for seed in args.seeds:
        for condition in args.conditions:
            output = args.output_root / f"seed{seed}_{condition}"
            plans.append({
                "seed": seed,
                "condition": condition,
                "method": CONDITIONS[condition],
                "resolutions": [224],
                "output": str(output),
                "checkpoint_rule": "earliest minimum internal APTOS MAE",
                "external_role": "evaluation only after checkpoint selection",
                "command": command(args, seed, condition, output),
            })

    print(json.dumps(plans, indent=2, ensure_ascii=True), flush=True)
    if not args.execute:
        return
    if any(Path(plan["output"]).exists() for plan in plans):
        raise FileExistsError("fresh output root required; existing runs are never overwritten")

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "plan.json").write_text(
        json.dumps(plans, indent=2), encoding="utf-8"
    )
    for plan in plans:
        print(
            f"starting seed={plan['seed']} condition={plan['condition']}",
            flush=True,
        )
        subprocess.run(plan["command"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
