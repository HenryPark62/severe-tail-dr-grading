"""Run cached split-tail EDO lambda sensitivity grids."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from release_paths import DATA_ROOT  # code release: see scripts/release_paths.py


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "cached_lambda_sensitivity_seed42",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "feature_cache",
    )
    parser.add_argument("--edo-lambdas", type=float, nargs="+", default=[0.5, 1, 2, 5])
    parser.add_argument("--tail-lambdas", type=float, nargs="+", default=[2, 5, 10])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--external-datasets",
        nargs="*",
        default=["messidor2", "idrid", "ddr"],
        choices=["messidor2", "idrid", "ddr"],
    )
    return parser.parse_args()


def format_float(value: float) -> str:
    return str(value).replace(".", "p")


def main() -> None:
    args = parse_args()
    for tail_lambda in args.tail_lambdas:
        output_dir = args.output_root / f"tail{format_float(tail_lambda)}"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_phase0_cached_features.py"),
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(output_dir),
            "--cache-dir",
            str(args.cache_dir),
            "--methods",
            "edo_tail_split",
            "--lambdas",
            *[str(value) for value in args.edo_lambdas],
            "--tail-lambda",
            str(tail_lambda),
            "--external-datasets",
            *args.external_datasets,
            "--epochs",
            str(args.epochs),
            "--max-train",
            "0",
            "--max-val",
            "0",
            "--batch-size-train",
            "128",
            "--num-workers",
            "0",
            "--seed",
            str(args.seed),
            "--cache-seed",
            str(args.seed),
        ]
        print("running", " ".join(command), flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
