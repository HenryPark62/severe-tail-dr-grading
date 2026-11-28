"""Plan and run the reviewer-driven locked revision protocol.

Hyperparameters are selected from APTOS validation only. The three datasets
used during earlier development remain explicitly exploratory. A dataset can
be called confirmatory only through a manifest entry that declares
``previously_seen=false``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "reviewer_revision_v2.json"
DEFAULT_OUTPUT = ROOT / "experiments" / "reviewer_revision_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "tune", "select", "confirm", "all"])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confirmatory-manifest", type=Path)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    tuning = set(cfg["tuning_seeds"])
    confirmation = set(cfg["confirmation_seeds"])
    if len(tuning) != len(cfg["tuning_seeds"]) or len(confirmation) != len(cfg["confirmation_seeds"]):
        raise ValueError("duplicate seeds are not allowed")
    if tuning & confirmation:
        raise ValueError("tuning and confirmation seeds must be disjoint")
    if len(confirmation) < 10:
        raise ValueError("at least 10 confirmation seeds are required")
    return cfg


def immutable_json(path: Path, value: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"frozen protocol differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)


def register_protocol(args: argparse.Namespace) -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing silent CPU training")
    paths = [args.config, ROOT / "scripts/run_phase0_aptos.py",
             ROOT / "src/rmor_losses.py", Path(__file__)]
    train = pd.read_csv(args.data_root / "APTOS/train_1.csv")
    valid = pd.read_csv(args.data_root / "APTOS/valid.csv")
    for frame, folder in [(train, "train_images"), (valid, "val_images")]:
        if frame.id_code.isna().any() or frame.id_code.duplicated().any() or not frame.diagnosis.isin(range(5)).all():
            raise ValueError("invalid APTOS IDs or labels")
        if any(not (args.data_root / "APTOS" / folder / f"{name}.png").is_file() for name in frame.id_code):
            raise ValueError("missing APTOS images")
    if set(train.id_code) & set(valid.id_code):
        raise ValueError("APTOS train/validation overlap")
    if train.diagnosis.value_counts().reindex(range(5), fill_value=0).tolist() != [1434, 300, 808, 154, 234]:
        raise ValueError("training counts differ from fixed baseline weights")
    paths += [args.data_root / "APTOS" / name for name in ["train_1.csv", "valid.csv"]]
    immutable_json(args.output_root / "registered_protocol.json", {
        "sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "data_root": str(args.data_root.resolve()),
        "external_role": "historically exposed; exploratory",
        "patient_independence": "not established",
    })


def validate_completed(plan: dict) -> pd.DataFrame:
    output = Path(plan["output"])
    method = plan.get("method", plan.get("family"))
    frame = pd.read_csv(output / "summary.csv")
    metadata = json.loads((output / method / "config.json").read_text(encoding="utf-8"))
    command = plan["command"]
    epochs = int(command[command.index("--epochs") + 1])
    history = pd.read_csv(output / method / "history.csv")
    if metadata["seed"] != plan["seed"] or metadata["method"] != method or history.epoch.tolist() != list(range(1, epochs + 1)):
        raise ValueError(f"incomplete or mismatched run: {output}")
    if not (frame.method == method).all() or frame.dataset.duplicated().any():
        raise ValueError(f"invalid summary: {output}")
    if plan["stage"] == "tuning" and frame.dataset.tolist() != ["aptos_valid"]:
        raise ValueError("external results forbidden in tuning summaries")
    for column in ["mae_high", "qwk_high", "severe_r2_high"]:
        if not all(math.isfinite(v) for v in frame[column]):
            raise ValueError(f"nonfinite tuning/evaluation metric: {column}")
    return frame


def shared_command(args: argparse.Namespace, cfg: dict[str, Any], seed: int, output: Path) -> list[str]:
    if args.data_root is None:
        raise ValueError("--data-root is required for executable actions")
    training = cfg["training"]
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_phase0_aptos.py"),
        "--data-root", str(args.data_root),
        "--output-dir", str(output),
        "--seed", str(seed),
        "--backbone", training["backbone"],
        "--image-size", str(training["image_size"]),
        "--resolutions", *[str(value) for value in training["resolutions"]],
        "--batch-size", str(training["batch_size"]),
        "--epochs", str(training["epochs"]),
        "--lr", str(training["learning_rate"]),
        "--num-workers", str(training["num_workers"]),
        "--max-train", "0",
        "--max-val", "0",
        "--checkpoint-selection", training["checkpoint_selection"],
        "--track-convergence",
        "--save-predictions",
    ]
    if training.get("pretrained", False):
        command.append("--pretrained")
    return command


def tuning_plans(args: argparse.Namespace, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    plans = []
    for seed in cfg["tuning_seeds"]:
        output = args.output_root / "tuning" / "mixed_ce" / f"seed{seed}"
        command = shared_command(args, cfg, seed, output) + ["--methods", "mixed_ce"]
        plans.append({"stage": "tuning", "family": "mixed_ce", "value": 0.0,
                      "seed": seed, "output": str(output), "command": command})
        for value in cfg["tail_lambdas"]:
            output = args.output_root / "tuning" / f"tail_lambda_{value:g}" / f"seed{seed}"
            command = shared_command(args, cfg, seed, output) + [
                "--methods", "tail_only", "--tail-lambda", str(value)
            ]
            plans.append({"stage": "tuning", "family": "tail_only", "value": value,
                          "seed": seed, "output": str(output), "command": command})
        for value in cfg["emd_lambdas"]:
            output = args.output_root / "tuning" / f"emd_lambda_{value:g}" / f"seed{seed}"
            command = shared_command(args, cfg, seed, output) + [
                "--methods", "ce_squared_emd", "--lambda-reg", str(value)
            ]
            plans.append({"stage": "tuning", "family": "ce_squared_emd", "value": value,
                          "seed": seed, "output": str(output), "command": command})
    return plans


def select_hyperparameters(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for plan in tuning_plans(args, cfg):
        path = Path(plan["output"]) / "summary.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing tuning result: {path}")
        frame = validate_completed(plan)
        frame = frame.loc[frame.dataset == "aptos_valid"]
        if len(frame) != 1:
            raise ValueError(f"expected one APTOS row in {path}")
        row = frame.iloc[0]
        rows.append({**{key: plan[key] for key in ("family", "value", "seed")},
                     "mae": float(row.mae_high), "qwk": float(row.qwk_high),
                     "tail": float(row.severe_r2_high)})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["family", "value"], as_index=False).agg(
        mean_mae=("mae", "mean"), mean_qwk=("qwk", "mean"), mean_tail=("tail", "mean")
    )
    ce_mae = float(summary.loc[summary.family == "mixed_ce", "mean_mae"].iloc[0])
    margin = float(cfg["mae_noninferiority_margin"])
    selected = {}
    for family in ("tail_only", "ce_squared_emd"):
        candidates = summary.loc[summary.family == family].copy()
        eligible = candidates.loc[candidates.mean_mae <= ce_mae + margin]
        if eligible.empty:
            eligible = candidates.loc[candidates.mean_mae == candidates.mean_mae.min()]
        choice = eligible.sort_values(
            ["mean_tail", "mean_mae", "mean_qwk", "value"],
            ascending=[True, True, False, True],
        ).iloc[0]
        selected[family] = float(choice.value)
    args.output_root.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output_root / "aptos_only_tuning_runs.csv", index=False)
    summary.to_csv(args.output_root / "aptos_only_tuning_summary.csv", index=False)
    lock = {
        "protocol": cfg["protocol_name"],
        "selection_data": "APTOS internal validation only",
        "selection_rule": (
            f"lowest severe-tail risk among candidates with mean MAE <= CE mean MAE + {margin:g}; "
            "fallback to minimum-MAE candidate; ties use MAE, QWK, then smaller coefficient"
        ),
        "selected_tail_lambda": selected["tail_only"],
        "selected_emd_lambda": selected["ce_squared_emd"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "external_results_used_for_selection": False,
    }
    immutable_json(args.output_root / "locked_protocol.json", lock)
    return lock


def confirmation_plans(
    args: argparse, cfg: dict[str, Any], lock: dict[str, Any]
) -> list[dict[str, Any]]:
    if lock["config_sha256"] != hashlib.sha256(args.config.read_bytes()).hexdigest():
        raise ValueError("configuration changed after coefficient lock")
    plans = []
    for seed in cfg["confirmation_seeds"]:
        for method in cfg["confirmation_methods"]:
            output = args.output_root / "confirmation" / method / f"seed{seed}"
            command = shared_command(args, cfg, seed, output) + ["--methods", method]
            if method == "tail_only":
                command += ["--tail-lambda", str(lock["selected_tail_lambda"])]
            elif method == "ce_squared_emd":
                command += ["--lambda-reg", str(lock["selected_emd_lambda"])]
            exploratory = cfg.get("exploratory_datasets", [])
            if exploratory:
                command += ["--external-datasets", *exploratory]
            if args.confirmatory_manifest is not None:
                command += ["--external-manifest", str(args.confirmatory_manifest)]
            plans.append({"stage": "confirmation", "method": method, "seed": seed,
                          "output": str(output), "command": command})
    return plans


def execute_plans(plans: list[dict[str, Any]], execute: bool) -> None:
    print(json.dumps(plans, indent=2, ensure_ascii=True), flush=True)
    if not execute:
        return
    for plan in plans:
        output = Path(plan["output"])
        summary = output / "summary.csv"
        if summary.is_file():
            validate_completed(plan)
            print(f"skip completed: {summary}", flush=True)
            continue
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"incomplete non-empty run requires manual audit: {output}")
        print(f"starting {plan['stage']} seed={plan['seed']} output={output}", flush=True)
        subprocess.run(plan["command"], cwd=ROOT, check=True)
        validate_completed(plan)


def write_plan(args: argparse, cfg: dict[str, Any]) -> None:
    tune_count = len(cfg["tuning_seeds"]) * (
        1 + len(cfg["tail_lambdas"]) + len(cfg["emd_lambdas"])
    )
    confirmation_count = len(cfg["confirmation_seeds"]) * len(cfg["confirmation_methods"])
    plan = {
        "tuning_runs": tune_count,
        "confirmation_runs": confirmation_count,
        "total_runs": tune_count + confirmation_count,
        "epochs_per_run": cfg["training"]["epochs"],
        "tuning_uses_external_data": False,
        "historical_external_role": "exploratory",
        "confirmatory_manifest": str(args.confirmatory_manifest) if args.confirmatory_manifest else None,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "experiment_volume.json").write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )
    print(json.dumps(plan, indent=2))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.execute:
        if args.data_root is None:
            raise ValueError("--data-root required")
        register_protocol(args)
    if args.action == "all" and not args.execute:
        write_plan(args, cfg)
        execute_plans(tuning_plans(args, cfg), False)
        return
    if args.action == "plan":
        write_plan(args, cfg)
        return
    if args.action in {"tune", "all"}:
        execute_plans(tuning_plans(args, cfg), args.execute)
    if args.action in {"select", "all"}:
        lock = select_hyperparameters(args, cfg)
        print(json.dumps(lock, indent=2))
    else:
        lock_path = args.output_root / "locked_protocol.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else None
    if args.action in {"confirm", "all"}:
        if lock is None:
            raise FileNotFoundError("run the select stage before confirmation")
        execute_plans(confirmation_plans(args, cfg, lock), args.execute)


if __name__ == "__main__":
    main()
