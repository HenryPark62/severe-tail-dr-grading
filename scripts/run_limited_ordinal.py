"""Exactly five new runs; no search or automatic expansion."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import shutil

import pandas as pd
import torch
from reviewer_revision_pipeline import shared_command, immutable_json, validate_completed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/revision_ordinal_limited5"
SEEDS = [7, 42, 123, 2024, 2025]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/reviewer_revision_v2.json").read_text())
    sources = [Path(__file__), ROOT / "scripts/run_phase0_aptos.py",
               ROOT / "scripts/reviewer_revision_pipeline.py", ROOT / "src/rmor_losses.py",
               ROOT / "configs/reviewer_revision_v2.json"]
    candidates = []
    for value in [.25, .5, 1., 2.]:
        path = ROOT / f"experiments/reviewer_revision_v2/tuning/emd_lambda_{value:g}/seed101/summary.csv"
        frame = pd.read_csv(path)
        if len(frame) != 1 or frame.dataset.tolist() != ["aptos_valid"]:
            raise ValueError("only APTOS tuning allowed")
        mae = float(frame.iloc[0].mae_high)
        if not 0 <= mae <= 4:
            raise ValueError("invalid tuning MAE")
        candidates.append(dict(coefficient=value, mae=mae))
        sources.append(path)
    selected = min(candidates, key=lambda row: (row["mae"], row["coefficient"]))["coefficient"]
    if selected != 2.:
        raise ValueError("tuning evidence changed; manual review required")
    for name in ["train_1.csv", "valid.csv"]:
        sources.append(args.data_root / "APTOS" / name)
    plans = []
    for seed in SEEDS:
        output = OUT / f"seed{seed}_ce_squared_emd"
        command = shared_command(args, cfg, seed, output) + [
            "--methods", "ce_squared_emd", "--lambda-reg", str(selected),
            "--external-datasets", "messidor2", "idrid", "ddr"]
        plans.append(dict(stage="limited_comparison", method="ce_squared_emd",
                          seed=seed, output=str(output), command=command))
    lock = dict(new_runs=5, new_tuning_runs=0, seeds=SEEDS, lambda_emd=selected,
                selection="lowest APTOS MAE among all four completed seed101 EMD candidates; single-seed post-hoc selection",
                candidates=candidates, training=cfg["training"],
                loss="mean_views(CE + 2 * mean_classes((CDF(p)-CDF(onehot(y)))**2))",
                reference="https://arxiv.org/html/1611.05916v4 equation 10; normalized by K=5; CE combination, not full reproduction",
                external_role="exploratory; historical exposure unchanged",
                hashes={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                plans=plans)
    OUT.mkdir(parents=True, exist_ok=True)
    immutable_json(OUT / "protocol.json", lock)
    print(json.dumps(lock, indent=2), flush=True)
    if not args.execute:
        return
    if not torch.cuda.is_available() or shutil.disk_usage(OUT).free < 2_000_000_000:
        raise RuntimeError("CUDA and 2GB free disk required")
    for plan in plans:
        if (OUT / "STOP_AFTER_CURRENT").exists():
            print("Stopped before next run", flush=True)
            return
        for name, digest in lock["hashes"].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"registered input changed: {name}")
        output = Path(plan["output"])
        if (output / "summary.csv").exists():
            validate_completed(plan)
            continue
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"incomplete run requires audit, not overwrite: {output}")
        print(f"START seed={plan['seed']}", flush=True)
        subprocess.run(plan["command"], cwd=ROOT, check=True)
        result = validate_completed(plan)
        if set(result.dataset) != {"aptos_valid", "messidor2", "idrid", "ddr"}:
            raise ValueError("missing evaluation dataset")
    print("COMPLETE: five runs only; no follow-on training", flush=True)


if __name__ == "__main__":
    main()
