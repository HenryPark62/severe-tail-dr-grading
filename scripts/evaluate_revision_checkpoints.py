"""Evaluate fixed 30-epoch checkpoints on external DR datasets only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from run_phase0_aptos import (
    RunConfig,
    build_model,
    evaluate,
    make_external_loader,
    write_results,
)


ROOT = Path(__file__).resolve().parents[1]
from release_paths import DATA_ROOT as DEFAULT_DATA_ROOT  # code release: see scripts/release_paths.py
SEEDS = (7, 42, 123, 2024, 2025)
METHODS = ("mixed_ce", "tail_only", "edo_tail_split")
DATASETS = ("messidor2", "idrid", "ddr")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "revision_30epoch_external_v1",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def source_run(seed: int, method: str) -> Path:
    condition = {
        "mixed_ce": "multi_ce",
        "tail_only": "multi_tail",
        "edo_tail_split": "multi_split_batch",
    }[method]
    if seed == 7:
        experiment = (
            "revision_convergence_v1"
            if method == "mixed_ce"
            else "revision_convergence_recovery_v1"
        )
    else:
        experiment = "revision_convergence_remaining4_v1"
    return ROOT / "experiments" / experiment / f"seed{seed}_{condition}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_internal_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0]["dataset"] != "aptos_valid":
        raise ValueError(f"expected one APTOS validation row in {path}")
    return rows[0]


def config_for(args: argparse.Namespace, seed: int, output_dir: Path) -> RunConfig:
    return RunConfig(
        seed=seed,
        data_root=args.data_root,
        output_dir=output_dir,
        image_size=224,
        resolutions=(112, 168, 224),
        max_train=None,
        max_val=None,
        batch_size=args.batch_size,
        epochs=30,
        lr=5e-5,
        lambda_reg=2.0,
        lambda_by_method={},
        tail_lambda=5.0,
        num_workers=args.num_workers,
        backbone="convnext_tiny",
        pretrained=False,
        freeze_backbone=False,
        save_predictions=True,
        track_convergence=True,
        checkpoint_selection="internal_mae",
    )


def validate_plan(args: argparse.Namespace) -> list[dict[str, str | int]]:
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")
    plan = []
    for seed in args.seeds:
        for method in args.methods:
            source = source_run(seed, method)
            checkpoint = source / method / "best_internal_mae.pt"
            summary = source / "summary.csv"
            output = args.output_root / f"seed{seed}_{method}"
            if not checkpoint.is_file() or not summary.is_file():
                raise FileNotFoundError(checkpoint if not checkpoint.is_file() else summary)
            if output.exists():
                raise FileExistsError(f"refusing to overwrite {output}")
            plan.append({
                "seed": seed,
                "method": method,
                "checkpoint": str(checkpoint),
                "internal_summary": str(summary),
                "output": str(output),
            })
    return plan


def main() -> None:
    args = parse_args()
    plan = validate_plan(args)
    print(json.dumps(plan, indent=2, ensure_ascii=True), flush=True)
    if args.dry_run:
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "evaluation_plan.json").write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for item in plan:
        seed = int(item["seed"])
        method = str(item["method"])
        checkpoint_path = Path(str(item["checkpoint"]))
        internal_path = Path(str(item["internal_summary"]))
        output_dir = Path(str(item["output"]))
        output_dir.mkdir(parents=True)
        cfg = config_for(args, seed, output_dir)

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        selected_epoch = int(checkpoint["epoch"])
        internal_row = read_internal_row(internal_path)
        if int(float(internal_row["selected_epoch"])) != selected_epoch:
            raise ValueError(f"checkpoint epoch mismatch for {checkpoint_path}")

        rows: list[dict[str, str | float]] = [dict(internal_row)]
        for dataset in args.datasets:
            loader = make_external_loader(cfg, dataset)
            result = evaluate(method, model, loader, device, dataset_name=dataset, cfg=cfg)
            result["lambda_reg"] = 2.0
            result["selected_epoch"] = selected_epoch
            rows.append(result)
            print(
                f"seed={seed} method={method} dataset={dataset} "
                f"qwk={result['qwk_high']:.3f} mae={result['mae_high']:.3f} "
                f"tail={result['severe_r2_high']:.3f}",
                flush=True,
            )
        write_results(rows, cfg)
        metadata = {
            "selection_data": "APTOS internal validation only",
            "external_role": "evaluation only after checkpoint selection",
            "seed": seed,
            "method": method,
            "selected_epoch": selected_epoch,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "internal_summary": str(internal_path),
            "datasets": list(args.datasets),
            "dataset_csv_sha256": {
                "messidor2": sha256(args.data_root / "messidor-2" / "messidor_data.csv"),
                "idrid": sha256(args.data_root / "IDRiD" / "idrid_labels.csv"),
                "ddr": sha256(args.data_root / "DDR" / "DR_grading.csv"),
            },
        }
        (output_dir / "evaluation_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
