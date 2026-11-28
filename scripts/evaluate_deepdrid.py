"""Confirmatory DeepDRiD evaluation of every confirmation checkpoint (protocol Section 7).

Runs once, after every checkpoint is final (protocol Section 6, step 5).
Checkpoints: the 50 existing confirmation runs (main panel 25, single
resolution 10, CE + squared-CDF 5, CORN 5, CDW-CE 5) and every run of the new
stages C5, conditional, and C14, at the earliest-minimum checkpoint; the new
runs also at the latest-minimum checkpoint (secondary). Datasets and labels
come from deepdrid_manifest.json (scripts/build_deepdrid_labels.py), whose
label hashes are checked first. The saved run configuration is authoritative;
only the evaluation data change. Outputs never overwrite earlier results.

--dry-run lists the plan and missing checkpoints without reading any label.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluate_idrid_official import internal_epoch, load_config, planned_runs, sha256
from run_phase0_aptos import CsvMultiResolutionDataset, build_model, evaluate, write_results


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
from release_paths import DEEPDRID_MANIFEST as DEFAULT_MANIFEST  # code release: see scripts/release_paths.py
SEEDS = (7, 42, 123, 2024, 2025)
NEW_STAGES = {
    "c5": EXPERIMENTS / "revision_lambda_sweep_v1",
    "conditional": EXPERIMENTS / "revision_tuning_v2" / "confirmation",
    "c14": EXPERIMENTS / "revision_augmentation_v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENTS / "revision_deepdrid_v1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def existing_runs() -> list[tuple[str, Path, str]]:
    runs = list(planned_runs())
    for seed in SEEDS:
        for name, method in (("corn", "corn"), ("cdw_ce", "cdw_ce_alpha")):
            runs.append(("ordinal_comparators",
                         EXPERIMENTS / "revision_ordinal_comparators_v1" / f"seed{seed}_{name}", method))
    return runs


def new_runs(missing: list[str]) -> list[tuple[str, Path, str]]:
    runs = []
    for stage, folder in NEW_STAGES.items():
        protocol = folder / "protocol.json"
        if not protocol.is_file():
            missing.append(f"stage {stage}: {protocol} not locked yet")
            continue
        for plan in json.loads(protocol.read_text(encoding="utf-8"))["plans"]:
            run = Path(plan["output"])
            if not (run / "summary.csv").is_file():
                missing.append(f"stage {stage}: {run} not complete")
            runs.append((stage, run, plan["method"]))
    return runs


def latest_tied_epoch(run_dir: Path, method: str) -> int:
    with (run_dir / method / "history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    best = min(float(row["validation_mae"]) for row in rows)
    return max(int(row["epoch"]) for row in rows if abs(float(row["validation_mae"]) - best) < 1e-12)


def build_plan(output_root: Path) -> tuple[list[dict], list[str]]:
    missing: list[str] = []
    plan = []
    candidates = [(group, run, method, "earliest") for group, run, method in existing_runs()]
    for group, run, method in new_runs(missing):
        candidates += [(group, run, method, "earliest"), (group, run, method, "latest")]
    for group, run, method, rule in candidates:
        name = "best_internal_mae.pt" if rule == "earliest" else "best_internal_mae_latest.pt"
        checkpoint = run / method / name
        if not checkpoint.is_file():
            missing.append(str(checkpoint))
        output = output_root / group / (run.name if rule == "earliest" else f"{run.name}_latest")
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        plan.append({"group": group, "method": method, "rule": rule, "run": str(run),
                     "checkpoint": str(checkpoint), "output": str(output)})
    return plan, missing


def main() -> None:
    args = parse_args()
    plan, missing = build_plan(args.output_root)
    print(f"{len(plan)} checkpoint evaluations planned; {len(missing)} items missing", flush=True)
    if args.dry_run:
        for item in missing:
            print("MISSING", item)
        return
    if missing:
        raise RuntimeError("every checkpoint must be final before the DeepDRiD evaluation")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    datasets = []
    for entry in manifest["datasets"]:
        csv_path = Path(entry["csv"])
        if sha256(csv_path) != manifest["records"][entry["name"]]["csv_sha256"]:
            raise ValueError(f"{csv_path} does not match its manifest")
        datasets.append((entry["name"], csv_path, Path(entry["image_dir"])))

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "evaluation_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for item in plan:
        run_dir, method, output = Path(item["run"]), item["method"], Path(item["output"])
        cfg = load_config(run_dir, method, output, args.batch_size)
        checkpoint_path = Path(item["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        expected = internal_epoch(run_dir) if item["rule"] == "earliest" else latest_tied_epoch(run_dir, method)
        if int(checkpoint["epoch"]) != expected:
            raise ValueError(f"checkpoint epoch mismatch for {checkpoint_path}")
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)

        results = []
        for name, csv_path, image_dir in datasets:
            dataset = CsvMultiResolutionDataset(csv_path, image_dir, cfg.resolutions, cfg.image_size,
                                                append_ext=".jpg", return_id=True)
            loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=0, pin_memory=torch.cuda.is_available())
            with torch.no_grad():
                result = evaluate(method, model, loader, device, dataset_name=name, cfg=cfg)
            result["selected_epoch"] = int(checkpoint["epoch"])
            results.append(result)
        write_results(results, cfg)
        metadata = {
            "datasets": [name for name, _, _ in datasets],
            "selection_data": "APTOS internal validation only",
            "checkpoint_rule": item["rule"],
            "group": item["group"],
            "method": method,
            "seed": cfg.seed,
            "selected_epoch": int(checkpoint["epoch"]),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "labels_csv_sha256": {k: v["csv_sha256"] for k, v in manifest["records"].items()},
        }
        (output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"{item['group']} {run_dir.name} {item['rule']} done", flush=True)
        del model, checkpoint
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
