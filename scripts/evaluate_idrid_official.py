"""Re-evaluate every saved 30-epoch checkpoint on the official IDRiD grading set.

Covers the 25 main-panel runs, the 10 single-resolution runs, and the five
CE + squared-CDF runs. The saved run configuration is authoritative; only the
external dataset changes. Images are resized directly from the official JPEGs,
as for the earlier 455-image IDRiD file. Outputs go to a new folder and never
overwrite earlier results.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from run_phase0_aptos import (
    CsvMultiResolutionDataset,
    RunConfig,
    build_model,
    evaluate,
    write_results,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
from release_paths import IDRID_OFFICIAL as DEFAULT_IDRID  # code release: see scripts/release_paths.py
SEEDS = (7, 42, 123, 2024, 2025)
DATASET = "idrid"


def main_panel_run(seed: int, method: str) -> Path:
    if method in ("balanced_softmax", "weighted_focal"):
        return EXPERIMENTS / "revision_30epoch_baselines_v1" / f"seed{seed}_{method}"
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
    return EXPERIMENTS / experiment / f"seed{seed}_{condition}"


def planned_runs() -> list[tuple[str, Path, str]]:
    runs = []
    for seed in SEEDS:
        for method in ("mixed_ce", "tail_only", "edo_tail_split", "balanced_softmax", "weighted_focal"):
            runs.append(("main_30epoch", main_panel_run(seed, method), method))
        for condition, method in (("single_ce", "mixed_ce"), ("single_tail", "tail_only")):
            run = EXPERIMENTS / "revision_single_resolution_30epoch_v1" / f"seed{seed}_{condition}"
            runs.append(("single_resolution", run, method))
        run = EXPERIMENTS / "revision_ordinal_limited5" / f"seed{seed}_ce_squared_emd"
        runs.append(("ordinal_limited", run, "ce_squared_emd"))
    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idrid-root", type=Path, default=DEFAULT_IDRID)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=EXPERIMENTS / "revision_idrid_official_v1",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(run_dir: Path, method: str, output_dir: Path, batch_size: int) -> RunConfig:
    raw = json.loads((run_dir / method / "config.json").read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(RunConfig)}
    values = {key: value for key, value in raw.items() if key in allowed}
    values["data_root"] = Path(values["data_root"])
    values["output_dir"] = output_dir
    values["resolutions"] = tuple(values["resolutions"])
    values["batch_size"] = batch_size
    values["num_workers"] = 0
    values["save_predictions"] = True
    values["pretrained"] = False
    cfg = RunConfig(**values)
    if cfg.epochs != 30 or cfg.lr != 5e-5 or cfg.checkpoint_selection != "internal_mae":
        raise ValueError(f"{run_dir} does not match the locked 30-epoch protocol")
    return cfg


def internal_epoch(run_dir: Path) -> int:
    with (run_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == "aptos_valid"]
    if len(rows) != 1:
        raise ValueError(f"expected one APTOS validation row in {run_dir}")
    return int(float(rows[0]["selected_epoch"]))


def main() -> None:
    args = parse_args()
    labels = args.idrid_root / "idrid_official_labels.csv"
    manifest = json.loads((args.idrid_root / "idrid_official_manifest.json").read_text(encoding="utf-8"))
    if sha256(labels) != manifest["labels_csv_sha256"]:
        raise ValueError("label file does not match its manifest")
    images_root = Path(manifest["images_root"])

    plan = []
    for group, run_dir, method in planned_runs():
        checkpoint = run_dir / method / "best_internal_mae.pt"
        output = args.output_root / group / run_dir.name
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        plan.append({"group": group, "method": method, "run": str(run_dir),
                     "checkpoint": str(checkpoint), "output": str(output)})
    print(f"{len(plan)} checkpoints planned", flush=True)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "evaluation_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for item in plan:
        run_dir, method, output = Path(item["run"]), item["method"], Path(item["output"])
        cfg = load_config(run_dir, method, output, args.batch_size)
        checkpoint_path = Path(item["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if int(checkpoint["epoch"]) != internal_epoch(run_dir):
            raise ValueError(f"checkpoint epoch mismatch for {checkpoint_path}")
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)

        dataset = CsvMultiResolutionDataset(
            labels, images_root, cfg.resolutions, cfg.image_size,
            append_ext=".jpg", return_id=True,
        )
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=0, pin_memory=torch.cuda.is_available())
        with torch.no_grad():
            result = evaluate(method, model, loader, device, dataset_name=DATASET, cfg=cfg)
        result["selected_epoch"] = int(checkpoint["epoch"])
        write_results([result], cfg)
        metadata = {
            "dataset": "IDRiD official disease-grading set, all 516 images",
            "selection_data": "APTOS internal validation only",
            "group": item["group"],
            "method": method,
            "seed": cfg.seed,
            "resolutions": list(cfg.resolutions),
            "selected_epoch": int(checkpoint["epoch"]),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "labels_csv_sha256": manifest["labels_csv_sha256"],
        }
        (output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"{item['group']} seed={cfg.seed} method={method} n={len(dataset)} "
              f"qwk={result['qwk_high']:.3f} mae={result['mae_high']:.3f} "
              f"tail={result['severe_r2_high']:.3f}", flush=True)
        del model, checkpoint
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
