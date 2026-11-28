"""Phase 0 sweeps on cached ConvNeXt features.

The frozen ConvNeXt feature extractor is the slow part of early experiments.
This script caches multi-resolution embeddings once, then trains a shared linear
head many times for fair loss/lambda comparisons.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rmor_losses import (
    aptos_class_counts,
    balanced_softmax_ce_loss,
    class_balanced_edo_loss,
    class_balanced_rmor_loss,
    cdw_ce_loss,
    ce_plus_emd_loss,
    expected_distance_ordering_loss,
    focal_ce_loss,
    generalized_ce_loss,
    high_resolution_severe_tail_loss,
    label_smoothing_ce_loss,
    logit_adjusted_ce_loss,
    mixed_resolution_ce,
    ordinal_error_tails,
    ordinal_mse_loss,
    poly1_ce_loss,
    rahman_scale_consistency_loss,
    qu_lite_loss,
    rmor_loss,
    samplewise_rmor_loss,
    symmetric_ce_loss,
    tail_diagnostics,
    weighted_samplewise_rmor_loss,
    weighted_ce_loss,
)


from release_paths import DATA_ROOT as DEFAULT_DATA_ROOT  # code release: see scripts/release_paths.py
METHODS = (
    "mixed_ce",
    "weighted_ce",
    "label_smoothing_ce",
    "focal",
    "weighted_focal",
    "class_balanced_focal",
    "balanced_softmax",
    "logit_adjusted_ce",
    "poly1_ce",
    "generalized_ce",
    "symmetric_ce",
    "ordinal_mse",
    "edo",
    "edo_class_balanced",
    "edo_guarded",
    "edo_cb_guarded",
    "edo_tail_split",
    "edo_cb_tail_split",
    "rahman_sc",
    "cdw_ce",
    "ce_emd",
    "qu_lite",
    "expected_distance",
    "rmor",
    "rmor_samplewise",
    "rmor_samplewise_weighted",
    "rmor_samplewise_severe",
    "rmor_class_balanced",
)


@dataclass(frozen=True)
class RunConfig:
    seed: int
    cache_seed: int
    data_root: Path
    output_dir: Path
    cache_dir: Path
    image_size: int
    resolutions: tuple[int, ...]
    max_train: int | None
    max_val: int | None
    batch_size_extract: int
    batch_size_train: int
    epochs: int
    lr: float
    lambdas: tuple[float, ...]
    tail_lambda: float
    num_workers: int


class AptosImageDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        image_dir: Path,
        resolutions: tuple[int, ...],
        image_size: int,
        *,
        append_ext: str | None = ".png",
    ) -> None:
        self.image_dir = image_dir
        self.resolutions = resolutions
        self.append_ext = append_ext
        self.transform_by_resolution = [
            transforms.Compose(
                [
                    transforms.Resize((resolution, resolution)),
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )
            for resolution in resolutions
        ]
        self.rows = self._read_rows(csv_path)

    @staticmethod
    def _read_rows(csv_path: Path) -> list[tuple[str, int]]:
        rows = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append((row["id_code"], int(row["diagnosis"])))
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_id, label = self.rows[index]
        filename = image_id if self.append_ext is None else f"{image_id}{self.append_ext}"
        image = Image.open(self.image_dir / filename).convert("RGB")
        views = [transform(image) for transform in self.transform_by_resolution]
        return torch.stack(views, dim=0), torch.tensor(label, dtype=torch.long)


class ConvNeXtFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.features = model.features
        self.avgpool = model.avgpool
        self.norm = model.classifier[0]

    def forward(self, images: Tensor) -> Tensor:
        x = self.features(images)
        x = self.avgpool(x)
        x = self.norm(x)
        return torch.flatten(x, 1)


class SharedLinearHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int = 5) -> None:
        super().__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: Tensor) -> list[Tensor]:
        batch, num_views, feature_dim = features.shape
        logits = self.classifier(features.reshape(batch * num_views, feature_dim))
        logits = logits.reshape(batch, num_views, -1)
        return [logits[:, idx] for idx in range(num_views)]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subset_dataset(dataset: Dataset, max_items: int | None, seed: int) -> Dataset:
    if max_items is None or max_items >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_items].tolist()
    return Subset(dataset, indices)


def cache_path(cfg: RunConfig, split: str) -> Path:
    max_items = cfg.max_train if split == "train" else cfg.max_val
    count = "all" if max_items is None else str(max_items)
    res = "-".join(str(value) for value in cfg.resolutions)
    name = (
        f"aptos_{split}_convnext_tiny_{count}_img{cfg.image_size}_res{res}"
        f"_seed{cfg.cache_seed}.pt"
    )
    return cfg.cache_dir / name


def external_cache_path(cfg: RunConfig, name: str) -> Path:
    res = "-".join(str(value) for value in cfg.resolutions)
    filename = (
        f"{name}_convnext_tiny_all_img{cfg.image_size}_res{res}"
        f"_seed{cfg.cache_seed}.pt"
    )
    return cfg.cache_dir / filename


def make_dataset(cfg: RunConfig, split: str) -> Dataset:
    aptos_root = cfg.data_root / "APTOS"
    if split == "train":
        dataset = AptosImageDataset(
            aptos_root / "train_1.csv",
            aptos_root / "train_images",
            cfg.resolutions,
            cfg.image_size,
            append_ext=".png",
        )
        return subset_dataset(dataset, cfg.max_train, cfg.cache_seed)
    dataset = AptosImageDataset(
        aptos_root / "valid.csv",
        aptos_root / "val_images",
        cfg.resolutions,
        cfg.image_size,
        append_ext=".png",
    )
    return subset_dataset(dataset, cfg.max_val, cfg.cache_seed + 1)


def make_external_dataset(cfg: RunConfig, name: str) -> Dataset:
    root = cfg.data_root
    if name == "messidor2":
        return AptosImageDataset(
            root / "messidor-2" / "messidor_data.csv",
            root / "messidor-2" / "messidor-2" / "preprocess",
            cfg.resolutions,
            cfg.image_size,
            append_ext=None,
        )
    if name == "idrid":
        return AptosImageDataset(
            root / "IDRiD" / "idrid_labels.csv",
            root / "IDRiD" / "Imagenes",
            cfg.resolutions,
            cfg.image_size,
            append_ext=".jpg",
        )
    if name == "ddr":
        return AptosImageDataset(
            root / "DDR" / "DR_grading.csv",
            root / "DDR" / "DR_grading" / "DR_grading",
            cfg.resolutions,
            cfg.image_size,
            append_ext=None,
        )
    raise ValueError(f"unknown external dataset: {name}")


@torch.no_grad()
def build_or_load_cache(cfg: RunConfig, split: str, device: torch.device) -> TensorDataset:
    path = cache_path(cfg, split)
    if path.exists():
        cached = torch.load(path, map_location="cpu")
        return TensorDataset(cached["features"], cached["targets"])

    print(f"building cache {path}", flush=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = make_dataset(cfg, split)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size_extract,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    extractor = ConvNeXtFeatureExtractor().to(device).eval()
    feature_parts = []
    target_parts = []
    for batch_idx, (views, targets) in enumerate(loader, start=1):
        views = views.to(device, non_blocking=True)
        batch, num_views, channels, height, width = views.shape
        flat_views = views.reshape(batch * num_views, channels, height, width)
        features = extractor(flat_views).cpu().reshape(batch, num_views, -1)
        feature_parts.append(features)
        target_parts.append(targets)
        if batch_idx % 20 == 0:
            print(f"  cached {split} batches={batch_idx}/{len(loader)}", flush=True)

    features = torch.cat(feature_parts, dim=0)
    targets = torch.cat(target_parts, dim=0)
    torch.save({"features": features, "targets": targets}, path)
    print(f"wrote cache {path}", flush=True)
    return TensorDataset(features, targets)


@torch.no_grad()
def build_or_load_external_cache(
    cfg: RunConfig,
    name: str,
    device: torch.device,
) -> TensorDataset:
    path = external_cache_path(cfg, name)
    if path.exists():
        cached = torch.load(path, map_location="cpu")
        return TensorDataset(cached["features"], cached["targets"])

    print(f"building external cache {path}", flush=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = make_external_dataset(cfg, name)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size_extract,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    extractor = ConvNeXtFeatureExtractor().to(device).eval()
    feature_parts = []
    target_parts = []
    for batch_idx, (views, targets) in enumerate(loader, start=1):
        views = views.to(device, non_blocking=True)
        batch, num_views, channels, height, width = views.shape
        flat_views = views.reshape(batch * num_views, channels, height, width)
        features = extractor(flat_views).cpu().reshape(batch, num_views, -1)
        feature_parts.append(features)
        target_parts.append(targets)
        if batch_idx % 20 == 0:
            print(f"  cached {name} batches={batch_idx}/{len(loader)}", flush=True)

    features = torch.cat(feature_parts, dim=0)
    targets = torch.cat(target_parts, dim=0)
    torch.save({"features": features, "targets": targets}, path)
    print(f"wrote external cache {path}", flush=True)
    return TensorDataset(features, targets)


def compute_loss(
    name: str,
    logits: list[Tensor],
    targets: Tensor,
    lambda_reg: float,
    tail_lambda: float,
) -> Tensor:
    ce = mixed_resolution_ce(logits, targets)
    class_counts = aptos_class_counts(targets.device)
    if name == "mixed_ce":
        return ce
    if name == "weighted_ce":
        return weighted_ce_loss(logits, targets, class_counts)
    if name == "label_smoothing_ce":
        return label_smoothing_ce_loss(logits, targets, smoothing=0.1)
    if name == "focal":
        return focal_ce_loss(logits, targets, gamma=2.0)
    if name == "weighted_focal":
        return focal_ce_loss(logits, targets, gamma=2.0, class_counts=class_counts)
    if name == "class_balanced_focal":
        return focal_ce_loss(
            logits,
            targets,
            gamma=2.0,
            class_counts=class_counts,
            effective_number=True,
        )
    if name == "balanced_softmax":
        return balanced_softmax_ce_loss(logits, targets, class_counts)
    if name == "logit_adjusted_ce":
        return logit_adjusted_ce_loss(logits, targets, tau=1.0, class_counts=class_counts)
    if name == "poly1_ce":
        return poly1_ce_loss(logits, targets, epsilon=1.0)
    if name == "generalized_ce":
        return generalized_ce_loss(logits, targets, q=0.7)
    if name == "symmetric_ce":
        return symmetric_ce_loss(logits, targets, alpha=1.0, beta=0.1)
    if name == "ordinal_mse":
        return ordinal_mse_loss(logits, targets)
    if name == "edo":
        return ce + lambda_reg * expected_distance_ordering_loss(logits, targets)
    if name == "edo_class_balanced":
        return ce + lambda_reg * class_balanced_edo_loss(logits, targets)
    if name == "edo_guarded":
        return ce + lambda_reg * (
            expected_distance_ordering_loss(logits, targets)
            + high_resolution_severe_tail_loss(logits, targets)
        )
    if name == "edo_cb_guarded":
        return ce + lambda_reg * (
            expected_distance_ordering_loss(logits, targets)
            + high_resolution_severe_tail_loss(logits, targets, class_balanced=True)
        )
    if name == "edo_tail_split":
        return (
            ce
            + lambda_reg * expected_distance_ordering_loss(logits, targets)
            + tail_lambda * high_resolution_severe_tail_loss(logits, targets)
        )
    if name == "edo_cb_tail_split":
        return (
            ce
            + lambda_reg * expected_distance_ordering_loss(logits, targets)
            + tail_lambda
            * high_resolution_severe_tail_loss(logits, targets, class_balanced=True)
        )
    if name == "rahman_sc":
        return ce + lambda_reg * rahman_scale_consistency_loss(logits, targets)
    if name == "cdw_ce":
        return cdw_ce_loss(logits, targets)
    if name == "ce_emd":
        return ce_plus_emd_loss(logits, targets, lambda_reg)
    if name == "qu_lite":
        return ce + lambda_reg * qu_lite_loss(logits, targets)
    if name == "expected_distance":
        return ce + lambda_reg * expected_distance_ordering_loss(logits, targets)
    if name == "rmor":
        return ce + lambda_reg * rmor_loss(logits, targets)
    if name == "rmor_samplewise":
        return ce + lambda_reg * samplewise_rmor_loss(logits, targets)
    if name == "rmor_samplewise_weighted":
        return ce + lambda_reg * weighted_samplewise_rmor_loss(logits, targets)
    if name == "rmor_samplewise_severe":
        return ce + lambda_reg * weighted_samplewise_rmor_loss(
            logits,
            targets,
            severe_only=True,
        )
    if name == "rmor_class_balanced":
        return ce + lambda_reg * class_balanced_rmor_loss(logits, targets)
    raise ValueError(f"unknown method: {name}")


def train_one(
    method: str,
    lambda_reg: float,
    cfg: RunConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    external_loaders: dict[str, DataLoader],
    feature_dim: int,
    device: torch.device,
) -> list[dict[str, float | str]]:
    set_seed(cfg.seed)
    model = SharedLinearHead(feature_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-3)

    for _ in range(cfg.epochs):
        model.train()
        for features, targets in train_loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = compute_loss(method, logits, targets, lambda_reg, cfg.tail_lambda)
            loss.backward()
            optimizer.step()

    result = evaluate(method, lambda_reg, model, val_loader, device, dataset_name="aptos_valid")
    print(
        "finished {method} lambda={lambda_reg:.3g} qwk={qwk_high:.3f} "
        "mae={mae_high:.3f} r2={severe_r2_high:.3f}".format(**result),
        flush=True,
    )
    rows = [result]
    for dataset_name, loader in external_loaders.items():
        external_result = evaluate(
            method,
            lambda_reg,
            model,
            loader,
            device,
            dataset_name=dataset_name,
        )
        print(
            "external {dataset} {method} lambda={lambda_reg:.3g} "
            "qwk={qwk_high:.3f} mae={mae_high:.3f} r2={severe_r2_high:.3f}".format(
                **external_result
            ),
            flush=True,
        )
        rows.append(external_result)
    return rows


@torch.no_grad()
def evaluate(
    method: str,
    lambda_reg: float,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
) -> dict[str, float | str]:
    model.eval()
    targets_all = []
    logits_by_res: list[list[Tensor]] | None = None
    preds_by_res: list[list[Tensor]] | None = None
    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        logits = model(features)
        if logits_by_res is None or preds_by_res is None:
            logits_by_res = [[] for _ in logits]
            preds_by_res = [[] for _ in logits]
        targets_all.append(targets)
        for idx, branch_logits in enumerate(logits):
            cpu_logits = branch_logits.cpu()
            logits_by_res[idx].append(cpu_logits)
            preds_by_res[idx].append(cpu_logits.argmax(dim=1))

    if logits_by_res is None or preds_by_res is None:
        raise ValueError("validation loader produced no batches")

    targets = torch.cat(targets_all)
    logits_full = [torch.cat(parts, dim=0) for parts in logits_by_res]
    preds_full = [torch.cat(parts, dim=0) for parts in preds_by_res]
    diag = tail_diagnostics(logits_full, targets)
    risks = diag["tail_risks"]
    high_tails = ordinal_error_tails(logits_full[-1], targets)
    severe_tail_by_class = {}
    for class_id in range(5):
        mask = targets == class_id
        severe_tail_by_class[f"severe_r2_high_grade{class_id}"] = (
            high_tails[mask, 1].mean().item() if mask.any() and high_tails.shape[1] > 1 else 0.0
        )
        severe_tail_by_class[f"count_grade{class_id}"] = int(mask.sum().item())
    high_pred = preds_full[-1]
    low_pred = preds_full[0]
    high_low_violation = torch.relu(risks[-1] - risks[0]).mean().item()
    adjacent_violation = torch.relu(risks[1:] - risks[:-1]).mean().item()

    row = {
        "dataset": dataset_name,
        "method": method,
        "lambda_reg": lambda_reg,
        "accuracy_low": accuracy_score(targets.numpy(), low_pred.numpy()),
        "accuracy_high": accuracy_score(targets.numpy(), high_pred.numpy()),
        "mae_high": mean_absolute_error(targets.numpy(), high_pred.numpy()),
        "qwk_high": cohen_kappa_score(
            targets.numpy(),
            high_pred.numpy(),
            weights="quadratic",
        ),
        "severe_r2_high": diag["severe_tail_r2"][-1].item(),
        "tail_violation_high_vs_low": high_low_violation,
        "tail_violation_adjacent": adjacent_violation,
        "expected_abs_high": diag["expected_abs_error_from_tails"][-1].item(),
        "expected_sq_high": diag["expected_sq_error_from_tails"][-1].item(),
    }
    row.update(severe_tail_by_class)
    return row


def write_results(rows: list[dict[str, float | str]], cfg: RunConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with (cfg.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (cfg.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/aptos_cached_sweep"))
    parser.add_argument("--cache-dir", type=Path, default=Path("experiments/feature_cache"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[112, 168, 224])
    parser.add_argument("--max-train", type=int, default=1024)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--batch-size-extract", type=int, default=8)
    parser.add_argument("--batch-size-train", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument(
        "--tail-lambda",
        type=float,
        default=5.0,
        help="Severe-tail penalty weight for *_tail_split methods.",
    )
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument(
        "--external-datasets",
        nargs="*",
        default=[],
        choices=["messidor2", "idrid", "ddr"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_train = None if args.max_train is not None and args.max_train <= 0 else args.max_train
    max_val = None if args.max_val is not None and args.max_val <= 0 else args.max_val
    cfg = RunConfig(
        seed=args.seed,
        cache_seed=args.cache_seed,
        data_root=args.data_root,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        image_size=args.image_size,
        resolutions=tuple(args.resolutions),
        max_train=max_train,
        max_val=max_val,
        batch_size_extract=args.batch_size_extract,
        batch_size_train=args.batch_size_train,
        epochs=args.epochs,
        lr=args.lr,
        lambdas=tuple(args.lambdas),
        tail_lambda=args.tail_lambda,
        num_workers=args.num_workers,
    )
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = build_or_load_cache(cfg, "train", device)
    val_data = build_or_load_cache(cfg, "val", device)
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size_train, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size_train, shuffle=False)
    external_loaders = {
        name: DataLoader(
            build_or_load_external_cache(cfg, name, device),
            batch_size=cfg.batch_size_train,
            shuffle=False,
        )
        for name in args.external_datasets
    }
    feature_dim = train_data.tensors[0].shape[-1]

    rows = []
    for method in args.methods:
        lambda_values = [0.0] if method == "mixed_ce" else cfg.lambdas
        for lambda_reg in lambda_values:
            print(f"starting {method} lambda={lambda_reg:g}", flush=True)
            rows.extend(
                train_one(
                    method,
                    lambda_reg,
                    cfg,
                    train_loader,
                    val_loader,
                    external_loaders,
                    feature_dim,
                    device,
                )
            )
    write_results(rows, cfg)
    print(f"device={device}")
    print(f"train_items={len(train_data)} val_items={len(val_data)} feature_dim={feature_dim}")
    print(f"wrote {cfg.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
