"""Run matched 30-epoch balanced-softmax and weighted-focal baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
from release_paths import DATA_ROOT as DEFAULT_DATA_ROOT  # code release: see scripts/release_paths.py
SEEDS = (7, 42, 123, 2024, 2025)
METHODS = ("balanced_softmax", "weighted_focal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "revision_30epoch_baselines_v1",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def command(args: argparse.Namespace, seed: int, method: str, output: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "run_phase0_aptos.py"),
        "--data-root", str(args.data_root),
        "--output-dir", str(output),
        "--seed", str(seed),
        "--methods", method,
        "--external-datasets", "messidor2", "idrid", "ddr",
        "--backbone", "convnext_tiny",
        "--pretrained",
        "--image-size", "224",
        "--resolutions", "112", "168", "224",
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
    plans = []
    for seed in args.seeds:
        for method in args.methods:
            output = args.output_root / f"seed{seed}_{method}"
            plans.append({
                "seed": seed,
                "method": method,
                "output": str(output),
                "selection_data": "APTOS internal validation only",
                "external_role": "evaluation only after checkpoint selection",
                "command": command(args, seed, method, output),
            })
    print(json.dumps(plans, indent=2, ensure_ascii=True), flush=True)
    if not args.execute:
        return
    if any(Path(plan["output"]).exists() for plan in plans):
        raise FileExistsError("fresh output root required; existing runs are never overwritten")
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "plan.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    for plan in plans:
        print(f"starting seed={plan['seed']} method={plan['method']}", flush=True)
        subprocess.run(plan["command"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
