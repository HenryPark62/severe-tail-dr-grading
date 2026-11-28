"""Prepare or execute internal-only convergence and component-ablation runs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = [
    ("multi_ce", "mixed_ce", [112, 168, 224]),
    ("multi_edo", "edo", [112, 168, 224]),
    ("multi_tail", "tail_only", [112, 168, 224]),
    ("multi_split_batch", "edo_tail_split", [112, 168, 224]),
    ("multi_split_sample", "edo_samplewise_tail_split", [112, 168, 224]),
    ("single_ce", "mixed_ce", [224]),
    ("single_tail", "tail_only", [224]),
    ("balanced_softmax", "balanced_softmax", [112, 168, 224]),
    ("cdw_ce", "cdw_ce", [112, 168, 224]),
    ("ce_emd", "ce_emd", [112, 168, 224]),
]


def command(data_root, out_dir, seed, method, resolutions, epochs, workers):
    # EDO component weights are matched, not separately optimized on external sets.
    weight = 1 if method == "ce_emd" else 2
    return [sys.executable, str(ROOT / "scripts" / "run_phase0_aptos.py"),
            "--data-root", str(data_root), "--output-dir", str(out_dir),
            "--seed", str(seed), "--backbone", "convnext_tiny", "--pretrained",
            "--image-size", "224", "--resolutions", *map(str, resolutions),
            "--batch-size", "16", "--epochs", str(epochs), "--lr", "5e-5",
            "--max-train", "0", "--max-val", "0", "--num-workers", str(workers),
            "--methods", method, "--lambda-reg", str(weight), "--tail-lambda", "5",
            "--track-convergence", "--checkpoint-selection", "internal_mae",
            "--save-predictions"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments" / "revision_convergence_v1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 42, 123])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--conditions", nargs="+", choices=[c[0] for c in CONDITIONS],
                        default=[c[0] for c in CONDITIONS])
    parser.add_argument("--execute", action="store_true", help="Without this flag, print the plan only.")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive epochs and unique seeds required")
    plans = []
    for seed in args.seeds:
        for name, method, resolutions in CONDITIONS:
            if name not in args.conditions:
                continue
            out = args.output_root / f"seed{seed}_{name}"
            plans.append(dict(condition=name, seed=seed, output=str(out),
                              command=command(args.data_root, out, seed, method, resolutions,
                                              args.epochs, args.num_workers)))
    print(json.dumps(plans, indent=2, ensure_ascii=True))
    if not args.execute:
        return
    for name in ["train_1.csv", "valid.csv"]:
        if not (args.data_root / "APTOS" / name).is_file():
            raise FileNotFoundError(args.data_root / "APTOS" / name)
    if any(Path(plan["output"]).exists() for plan in plans):
        raise FileExistsError("use a fresh output root; existing experiments are never overwritten")
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "plan.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    for plan in plans:
        subprocess.run(plan["command"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
