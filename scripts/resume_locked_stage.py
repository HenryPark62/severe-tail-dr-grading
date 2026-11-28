"""Resume a locked advisor stage one run at a time.

Reads the stage's protocol.json, checks the registered hashes, and runs every
plan without summary.csv using its locked command, one after another. A partial
run folder is moved aside only when named with --archive; any other partial
folder stops the script. Used after the C5 seed-2025 lambda-2 run hit CUDA out
of memory (see docs/advisor_experiments_deviations.md).

Usage: python scripts/resume_locked_stage.py STAGE_DIR [--wait-pid PID] [--archive NAME ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from reviewer_revision_pipeline import validate_completed


ROOT = Path(__file__).resolve().parents[1]


def log(stage_dir: Path, message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with (stage_dir / "operations.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def pid_alive(pid: int) -> bool:
    result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in result.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage_dir", type=Path)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--archive", nargs="*", default=[])
    args = parser.parse_args()
    stage_dir = args.stage_dir.resolve()
    lock = json.loads((stage_dir / "protocol.json").read_text(encoding="utf-8"))

    if args.wait_pid:
        log(stage_dir, f"waiting for PID {args.wait_pid}")
        while pid_alive(args.wait_pid):
            time.sleep(60)
    for name, digest in lock["hashes"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"registered input changed: {name}")

    pending = []
    for plan in lock["plans"]:
        output = Path(plan["output"])
        if (output / "summary.csv").exists():
            validate_completed(plan)
            continue
        if output.exists() and any(output.iterdir()):
            if output.name not in args.archive:
                raise FileExistsError(f"incomplete run requires audit, not overwrite: {output}")
            target = stage_dir.parent / f"{stage_dir.name}_failed" / f"{output.name}_{datetime.now():%Y%m%d_%H%M}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(output), str(target))
            log(stage_dir, f"ARCHIVED {output.name} -> {target}")
        pending.append(plan)

    log(stage_dir, f"{len(pending)} runs pending, running one at a time")
    for plan in pending:
        output = Path(plan["output"])
        output.mkdir(parents=True, exist_ok=True)
        log(stage_dir, f"START {plan['method']} seed={plan['seed']} {output.name}")
        with (output / "run.log").open("w", encoding="utf-8") as run_log:
            code = subprocess.run(plan["command"], cwd=ROOT, stdout=run_log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            log(stage_dir, f"FAILED ({code}) {output.name}")
            sys.exit(1)
        validate_completed(plan)
        log(stage_dir, f"DONE {output.name}")
    log(stage_dir, f"COMPLETE: {len(lock['plans'])} runs")


if __name__ == "__main__":
    main()
