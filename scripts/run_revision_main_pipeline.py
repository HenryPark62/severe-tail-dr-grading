"""Run fixed-checkpoint external evaluation, then matched baseline training."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
from release_paths import DATA_ROOT as DEFAULT_DATA_ROOT  # code release: see scripts/release_paths.py


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    external_root = ROOT / "experiments" / "revision_30epoch_external_v1"
    baseline_root = ROOT / "experiments" / "revision_30epoch_baselines_v1"
    if external_root.exists() or baseline_root.exists():
        raise FileExistsError("fresh revision output roots are required")

    subprocess.run([
        sys.executable,
        str(ROOT / "scripts" / "evaluate_revision_checkpoints.py"),
        "--data-root", str(args.data_root),
        "--output-root", str(external_root),
        "--num-workers", "0",
    ], cwd=ROOT, check=True)
    subprocess.run([
        sys.executable,
        str(ROOT / "scripts" / "run_revision_main_baselines.py"),
        "--data-root", str(args.data_root),
        "--output-root", str(baseline_root),
        "--num-workers", "0",
        "--execute",
    ], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
