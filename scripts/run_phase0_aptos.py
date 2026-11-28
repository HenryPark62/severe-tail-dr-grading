"""Run Phase 0 RMOR comparisons on the local APTOS dataset.

This runner intentionally starts with a compact CNN and configurable subsets so
the experiment loop can be validated quickly before moving to ConvNeXt-scale
runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rmor_losses import (
    aptos_class_counts,
    balanced_softmax_ce_loss,
    class_balanced_edo_loss,
    cdw_ce_loss,
    ce_plus_emd_loss,
    ce_plus_squared_emd_loss,
    corn_class_log_probs,
    corn_loss,
    expected_distance_ordering_loss,
    focal_ce_loss,
    generalized_ce_loss,
    high_resolution_missed_referral_loss,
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
    samplewise_expected_distance_ordering_loss,
    symmetric_ce_loss,
    tail_diagnostics,
    weighted_samplewise_rmor_loss,
    weighted_ce_loss,
)


try:  # code release: local paths come from scripts/release_paths.py
    from release_paths import DATA_ROOT as DEFAULT_DATA_ROOT
except ModuleNotFoundError:  # imported as scripts.run_phase0_aptos (tests)
    from scripts.release_paths import DATA_ROOT as DEFAULT_DATA_ROOT


@dataclass(frozen=True)
class RunConfig:
    seed: int
    data_root: Path
    output_dir: Path
    image_size: int
    resolutions: tuple[int, ...]
    max_train: int | None
    max_val: int | None
    batch_size: int
    epochs: int
    lr: float
    lambda_reg: float
    lambda_by_method: dict[str, float]
    tail_lambda: float
    num_workers: int
    backbone: str
    pretrained: bool
    freeze_backbone: bool
    save_predictions: bool
    track_convergence: bool = False
    checkpoint_selection: str = "final"
    external_manifest: Path | None = None
    train_augment: str = "none"


TRAIN_AUGMENTS = ("none", "fundus_v1")


def make_train_augment(name: str) -> transforms.Compose | None:
    """Training-only augmentation, applied once per image before the views are formed."""
    if name == "none":
        return None
    if name == "fundus_v1":
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15, fill=0),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    raise ValueError(f"unknown train augmentation: {name}")


def minimum_flags(value: float, best: float) -> tuple[bool, bool]:
    """Return (new strict minimum, ties or improves the minimum) for checkpoint saving."""
    return value < best, value <= best


class AptosMultiResolutionDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        image_dir: Path,
        resolutions: tuple[int, ...],
        image_size: int,
        *,
        return_id: bool = False,
        augment: transforms.Compose | None = None,
    ) -> None:
        self.image_dir = image_dir
        self.resolutions = resolutions
        self.image_size = image_size
        self.return_id = return_id
        self.augment = augment
        self.rows = self._read_rows(csv_path)
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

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
        path = self.image_dir / f"{image_id}.png"
        image = Image.open(path).convert("RGB")
        if self.augment is not None:
            image = self.augment(image)
        views = []
        for resolution in self.resolutions:
            transform = transforms.Compose(
                [
                    transforms.Resize((resolution, resolution)),
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                    self.normalize,
                ]
            )
            views.append(transform(image))
        result = (torch.stack(views, dim=0), torch.tensor(label, dtype=torch.long))
        if self.return_id:
            return result[0], result[1], image_id
        return result


class CsvMultiResolutionDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        image_dir: Path,
        resolutions: tuple[int, ...],
        image_size: int,
        *,
        append_ext: str | None = None,
        return_id: bool = False,
        id_column: str = "id_code",
        label_column: str = "diagnosis",
    ) -> None:
        self.image_dir = image_dir
        self.resolutions = resolutions
        self.image_size = image_size
        self.append_ext = append_ext
        self.return_id = return_id
        self.rows = self._read_rows(csv_path, id_column, label_column)
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

    @staticmethod
    def _read_rows(
        csv_path: Path,
        id_column: str = "id_code",
        label_column: str = "diagnosis",
    ) -> list[tuple[str, int]]:
        rows = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                diagnosis = row.get(label_column, "").strip()
                if diagnosis == "":
                    continue
                rows.append((row[id_column].strip(), int(diagnosis)))
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_id, label = self.rows[index]
        filename = image_id if self.append_ext is None else f"{image_id}{self.append_ext}"
        image = Image.open(self.image_dir / filename).convert("RGB")
        views = []
        for resolution in self.resolutions:
            transform = transforms.Compose(
                [
                    transforms.Resize((resolution, resolution)),
                    transforms.Resize((self.image_size, self.image_size)),
                    transforms.ToTensor(),
                    self.normalize,
                ]
            )
            views.append(transform(image))
        result = (torch.stack(views, dim=0), torch.tensor(label, dtype=torch.long))
        if self.return_id:
            return result[0], result[1], image_id
        return result


class CompactRetinaNet(nn.Module):
    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, views: Tensor) -> list[Tensor]:
        batch, num_views, channels, height, width = views.shape
        flat_views = views.reshape(batch * num_views, channels, height, width)
        features = self.features(flat_views).flatten(1)
        logits = self.classifier(features).reshape(batch, num_views, -1)
        return [logits[:, i] for i in range(num_views)]


class ConvNeXtMultiResolutionNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        *,
        pretrained: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.model = convnext_tiny(weights=weights)
        self.model.classifier[2] = nn.Linear(
            self.model.classifier[2].in_features,
            num_classes,
        )
        if freeze_backbone:
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad = name.startswith("classifier.2")

    def forward(self, views: Tensor) -> list[Tensor]:
        batch, num_views, channels, height, width = views.shape
        flat_views = views.reshape(batch * num_views, channels, height, width)
        logits = self.model(flat_views).reshape(batch, num_views, -1)
        return [logits[:, i] for i in range(num_views)]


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


def make_loaders(cfg: RunConfig) -> tuple[DataLoader, DataLoader]:
    aptos_root = cfg.data_root / "APTOS"
    train_data = AptosMultiResolutionDataset(
        aptos_root / "train_1.csv",
        aptos_root / "train_images",
        cfg.resolutions,
        cfg.image_size,
        augment=make_train_augment(cfg.train_augment),
    )
    val_data = AptosMultiResolutionDataset(
        aptos_root / "valid.csv",
        aptos_root / "val_images",
        cfg.resolutions,
        cfg.image_size,
        return_id=cfg.save_predictions,
    )
    train_data = subset_dataset(train_data, cfg.max_train, cfg.seed)
    val_data = subset_dataset(val_data, cfg.max_val, cfg.seed + 1)
    train_loader = DataLoader(
        train_data,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def make_external_loader(cfg: RunConfig, name: str) -> DataLoader:
    root = cfg.data_root
    if name == "messidor2":
        dataset = CsvMultiResolutionDataset(
            root / "messidor-2" / "messidor_data.csv",
            root / "messidor-2" / "messidor-2" / "preprocess",
            cfg.resolutions,
            cfg.image_size,
            return_id=cfg.save_predictions,
        )
    elif name == "idrid":
        dataset = CsvMultiResolutionDataset(
            root / "IDRiD" / "idrid_labels.csv",
            root / "IDRiD" / "Imagenes",
            cfg.resolutions,
            cfg.image_size,
            append_ext=".jpg",
            return_id=cfg.save_predictions,
        )
    elif name == "idrid_official":
        official = root / "IDRiD_official"
        manifest = json.loads((official / "idrid_official_manifest.json").read_text(encoding="utf-8"))
        dataset = CsvMultiResolutionDataset(
            official / "idrid_official_labels.csv",
            Path(manifest["images_root"]),
            cfg.resolutions,
            cfg.image_size,
            append_ext=".jpg",
            return_id=cfg.save_predictions,
        )
    elif name == "ddr":
        dataset = CsvMultiResolutionDataset(
            root / "DDR" / "DR_grading.csv",
            root / "DDR" / "DR_grading" / "DR_grading",
            cfg.resolutions,
            cfg.image_size,
            return_id=cfg.save_predictions,
        )
    else:
        raise ValueError(f"unknown external dataset: {name}")

    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_manifest_external_loaders(cfg: RunConfig) -> dict[str, DataLoader]:
    if cfg.external_manifest is None:
        return {}
    manifest_path = cfg.external_manifest.resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = payload.get("datasets", [])
    if not entries:
        raise ValueError("external manifest must contain a non-empty datasets list")
    loaders = {}
    for entry in entries:
        name = str(entry["name"])
        if name in loaders or name in {"aptos_valid", "messidor2", "idrid", "ddr"}:
            raise ValueError(f"duplicate or reserved dataset name: {name}")
        if entry.get("role") == "confirmatory" and entry.get("previously_seen") is not False:
            raise ValueError(
                f"confirmatory dataset {name} must explicitly set previously_seen=false"
            )
        csv_path = Path(entry["csv"])
        image_dir = Path(entry["image_dir"])
        if not csv_path.is_absolute():
            csv_path = manifest_path.parent / csv_path
        if not image_dir.is_absolute():
            image_dir = manifest_path.parent / image_dir
        dataset = CsvMultiResolutionDataset(
            csv_path.resolve(),
            image_dir.resolve(),
            cfg.resolutions,
            cfg.image_size,
            append_ext=entry.get("append_ext"),
            return_id=cfg.save_predictions,
            id_column=entry.get("id_column", "id_code"),
            label_column=entry.get("label_column", "diagnosis"),
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def compute_loss(name: str, logits: list[Tensor], targets: Tensor, cfg: RunConfig) -> Tensor:
    ce = mixed_resolution_ce(logits, targets)
    lambda_reg = cfg.lambda_by_method.get(name, cfg.lambda_reg)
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
            + cfg.tail_lambda * high_resolution_severe_tail_loss(logits, targets)
        )
    if name == "tail_only":
        return ce + cfg.tail_lambda * high_resolution_severe_tail_loss(logits, targets)
    if name == "tail_referral":
        return (ce + cfg.tail_lambda * high_resolution_severe_tail_loss(logits, targets)
                + lambda_reg * high_resolution_missed_referral_loss(logits, targets))
    if name == "edo_samplewise_tail_split":
        return (ce + lambda_reg * samplewise_expected_distance_ordering_loss(logits, targets)
                + cfg.tail_lambda * high_resolution_severe_tail_loss(logits, targets))
    if name == "edo_cb_tail_split":
        return (
            ce
            + lambda_reg * expected_distance_ordering_loss(logits, targets)
            + cfg.tail_lambda
            * high_resolution_severe_tail_loss(logits, targets, class_balanced=True)
        )
    if name == "rahman_sc":
        return ce + lambda_reg * rahman_scale_consistency_loss(logits, targets)
    if name == "cdw_ce":
        return cdw_ce_loss(logits, targets)
    if name == "cdw_ce_alpha":
        return cdw_ce_loss(logits, targets, alpha=lambda_reg)
    if name == "corn":
        return corn_loss(logits, targets)
    if name == "ce_emd":
        return ce_plus_emd_loss(logits, targets, lambda_reg)
    if name == "ce_squared_emd":
        return ce_plus_squared_emd_loss(logits, targets, lambda_reg)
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
    raise ValueError(f"unknown method: {name}")


def build_model(cfg: RunConfig) -> nn.Module:
    if cfg.backbone == "compact":
        return CompactRetinaNet()
    if cfg.backbone == "convnext_tiny":
        return ConvNeXtMultiResolutionNet(
            pretrained=cfg.pretrained,
            freeze_backbone=cfg.freeze_backbone,
        )
    raise ValueError(f"unknown backbone: {cfg.backbone}")


def train_one(
    method: str,
    cfg: RunConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    external_loaders: dict[str, DataLoader],
    device: torch.device,
) -> list[dict[str, float | str]]:
    lambda_reg = cfg.lambda_by_method.get(method, cfg.lambda_reg)
    print(f"starting {method} lambda={lambda_reg:g}", flush=True)
    set_seed(cfg.seed)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=cfg.lr,
        weight_decay=1e-3,
    )

    track = cfg.track_convergence or cfg.checkpoint_selection != "final"
    run_dir = cfg.output_dir / method
    if track:
        run_dir.mkdir(parents=True, exist_ok=True)
        history_path = run_dir / "history.csv"
        if history_path.exists():
            raise FileExistsError(f"refusing to overwrite convergence run: {run_dir}")
        metadata = asdict(cfg)
        metadata.update(method=method, effective_lambda_reg=lambda_reg,
                        weight_decay=1e-3, checkpoint_rule=cfg.checkpoint_selection,
                        torch_version=torch.__version__)
        metadata["source_sha256"] = {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), PROJECT_ROOT / "src" / "rmor_losses.py"]
        }
        metadata["split_sha256"] = {
            name: hashlib.sha256((cfg.data_root / "APTOS" / name).read_bytes()).hexdigest()
            for name in ["train_1.csv", "valid.csv"]
            if (cfg.data_root / "APTOS" / name).exists()
        }
        (run_dir / "config.json").write_text(json.dumps(metadata, default=str, indent=2), encoding="utf-8")
        # Isolate validation iterator RNG use from training shuffle order.
        if isinstance(train_loader.sampler, torch.utils.data.RandomSampler):
            train_loader.sampler.generator = torch.Generator().manual_seed(cfg.seed)
        val_loader.generator = torch.Generator().manual_seed(cfg.seed + 1)
    best_mae = float("inf")
    selected_epoch = cfg.epochs
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sum, sample_count = 0.0, 0
        for batch in train_loader:
            views, targets = batch[:2]
            views = views.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(views)
            loss = compute_loss(method, logits, targets, cfg)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(targets)
            sample_count += len(targets)
        if track:
            # Never use external data for checkpoint selection or learning curves.
            validation = evaluate(method, model, val_loader, device,
                                  dataset_name="aptos_valid", cfg=replace(cfg, save_predictions=False))
            if not math.isfinite(validation["mae_high"]):
                raise ValueError("non-finite validation MAE")
            history.append({"epoch": epoch, "train_loss": loss_sum / sample_count,
                            "validation_qwk": validation["qwk_high"],
                            "validation_mae": validation["mae_high"],
                            "validation_tail": validation["severe_r2_high"],
                            "lr": optimizer.param_groups[0]["lr"]})
            with history_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
            is_new_minimum, is_at_minimum = minimum_flags(validation["mae_high"], best_mae)
            if is_new_minimum:
                best_mae = validation["mae_high"]
                selected_epoch = epoch
                torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best_internal_mae.pt")
            if is_at_minimum:
                # Latest epoch at the minimum, for the latest tie-break sensitivity analysis.
                torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best_internal_mae_latest.pt")
            torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "last.pt")
            print(f"epoch={epoch} internal_mae={validation['mae_high']:.4f}", flush=True)

    if track and cfg.checkpoint_selection == "internal_mae":
        checkpoint = torch.load(run_dir / "best_internal_mae.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
    else:
        selected_epoch = cfg.epochs

    result = evaluate(
        method,
        model,
        val_loader,
        device,
        dataset_name="aptos_valid",
        cfg=cfg,
    )
    result["lambda_reg"] = lambda_reg
    if track:
        result["selected_epoch"] = selected_epoch
    print(
        "finished {method} qwk={qwk_high:.3f} mae={mae_high:.3f} "
        "r2={severe_r2_high:.3f}".format(**result),
        flush=True,
    )
    rows = [result]
    for dataset_name, loader in external_loaders.items():
        external_result = evaluate(
            method,
            model,
            loader,
            device,
            dataset_name=dataset_name,
            cfg=cfg,
        )
        external_result["lambda_reg"] = lambda_reg
        if track:
            external_result["selected_epoch"] = selected_epoch
        print(
            "external {dataset} {method} qwk={qwk_high:.3f} mae={mae_high:.3f} "
            "r2={severe_r2_high:.3f}".format(**external_result),
            flush=True,
        )
        rows.append(external_result)
    return rows


@torch.no_grad()
def evaluate(
    method: str,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
    cfg: RunConfig,
) -> dict[str, float | str]:
    model.eval()
    targets_all = []
    ids_all: list[str] = []
    preds_by_res: list[list[Tensor]] | None = None
    logits_by_res: list[list[Tensor]] | None = None

    running_index = 0
    for batch in loader:
        views, targets = batch[:2]
        if len(batch) >= 3:
            ids_all.extend(str(value) for value in batch[2])
        else:
            ids_all.extend(str(index) for index in range(running_index, running_index + len(targets)))
        running_index += len(targets)
        views = views.to(device, non_blocking=True)
        logits = model(views)
        if method == "corn":
            # Evaluate CORN through its implied class distribution (argmax rule).
            logits = [corn_class_log_probs(branch) for branch in logits]
        if preds_by_res is None or logits_by_res is None:
            preds_by_res = [[] for _ in logits]
            logits_by_res = [[] for _ in logits]
        targets_all.append(targets)
        for idx, branch_logits in enumerate(logits):
            cpu_logits = branch_logits.cpu()
            logits_by_res[idx].append(cpu_logits)
            preds_by_res[idx].append(cpu_logits.argmax(dim=1))

    if preds_by_res is None or logits_by_res is None:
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

    row = {
        "dataset": dataset_name,
        "method": method,
        "accuracy_low": accuracy_score(targets.numpy(), low_pred.numpy()),
        "accuracy_high": accuracy_score(targets.numpy(), high_pred.numpy()),
        "mae_high": mean_absolute_error(targets.numpy(), high_pred.numpy()),
        "qwk_high": cohen_kappa_score(
            targets.numpy(),
            high_pred.numpy(),
            weights="quadratic",
        ),
        "severe_r2_high": diag["severe_tail_r2"][-1].item(),
        "tail_violation_high_vs_low": torch.relu(risks[-1] - risks[0]).mean().item(),
        "expected_abs_high": diag["expected_abs_error_from_tails"][-1].item(),
        "expected_sq_high": diag["expected_sq_error_from_tails"][-1].item(),
    }
    row.update(severe_tail_by_class)
    if cfg.save_predictions:
        write_predictions(
            cfg.output_dir,
            method,
            dataset_name,
            ids_all,
            targets,
            high_pred,
            logits_full[-1],
            high_tails,
        )
    return row


def write_predictions(
    output_dir: Path,
    method: str,
    dataset_name: str,
    image_ids: list[str],
    targets: Tensor,
    preds: Tensor,
    logits: Tensor,
    high_tails: Tensor,
) -> None:
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / f"{dataset_name}_{method}_predictions.csv"
    probs = torch.softmax(logits, dim=1)
    expected_abs = high_tails.sum(dim=1)
    severe_tail = (
        high_tails[:, 1]
        if high_tails.shape[1] > 1
        else torch.zeros_like(expected_abs)
    )
    fields = [
        "dataset",
        "method",
        "image_id",
        "label",
        "prediction",
        "expected_abs_error",
        "severe_tail_prob",
        "prob_0",
        "prob_1",
        "prob_2",
        "prob_3",
        "prob_4",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for idx, image_id in enumerate(image_ids):
            writer.writerow(
                {
                    "dataset": dataset_name,
                    "method": method,
                    "image_id": image_id,
                    "label": int(targets[idx].item()),
                    "prediction": int(preds[idx].item()),
                    "expected_abs_error": float(expected_abs[idx].item()),
                    "severe_tail_prob": float(severe_tail[idx].item()),
                    "prob_0": float(probs[idx, 0].item()),
                    "prob_1": float(probs[idx, 1].item()),
                    "prob_2": float(probs[idx, 2].item()),
                    "prob_3": float(probs[idx, 3].item()),
                    "prob_4": float(probs[idx, 4].item()),
                }
            )


def write_results(rows: list[dict[str, float | str]], cfg: RunConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.output_dir / "summary.csv"
    json_path = cfg.output_dir / "summary.json"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/aptos_phase0_smoke"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--track-convergence", action="store_true")
    parser.add_argument("--checkpoint-selection", choices=["final", "internal_mae"], default="final")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[64, 96, 128])
    parser.add_argument("--max-train", type=int, default=256)
    parser.add_argument("--max-val", type=int, default=128)
    parser.add_argument("--lambda-reg", type=float, default=0.25)
    parser.add_argument(
        "--tail-lambda",
        type=float,
        default=5.0,
        help="Severe-tail penalty weight for *_tail_split methods.",
    )
    parser.add_argument(
        "--method-lambdas",
        nargs="*",
        default=[],
        help="Optional per-method lambda overrides, e.g. rahman_sc=5 rmor_samplewise_weighted=10",
    )
    parser.add_argument(
        "--train-augment",
        choices=TRAIN_AUGMENTS,
        default="none",
        help="Training-only augmentation applied before the multi-resolution views.",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--backbone", choices=["compact", "convnext_tiny"], default="compact")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save per-sample high-resolution predictions and probabilities.",
    )
    parser.add_argument(
        "--external-datasets",
        nargs="*",
        default=[],
        choices=["messidor2", "idrid", "idrid_official", "ddr"],
    )
    parser.add_argument(
        "--external-manifest",
        type=Path,
        help="JSON manifest for additional exploratory or untouched confirmatory datasets.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["mixed_ce", "rahman_sc", "expected_distance", "rmor"],
        choices=[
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
            "tail_only",
            "tail_referral",
            "edo_samplewise_tail_split",
            "edo_cb_tail_split",
            "rahman_sc",
            "cdw_ce",
            "cdw_ce_alpha",
            "corn",
            "ce_emd",
            "ce_squared_emd",
            "qu_lite",
            "expected_distance",
            "rmor",
            "rmor_samplewise",
            "rmor_samplewise_weighted",
            "rmor_samplewise_severe",
        ],
    )
    return parser.parse_args()


def parse_method_lambdas(values: list[str]) -> dict[str, float]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected method=value, got {value}")
        method, raw_lambda = value.split("=", 1)
        result[method] = float(raw_lambda)
    return result


def main() -> None:
    args = parse_args()
    max_train = None if args.max_train is not None and args.max_train <= 0 else args.max_train
    max_val = None if args.max_val is not None and args.max_val <= 0 else args.max_val
    cfg = RunConfig(
        seed=args.seed,
        data_root=args.data_root,
        output_dir=args.output_dir,
        image_size=args.image_size,
        resolutions=tuple(args.resolutions),
        max_train=max_train,
        max_val=max_val,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        lambda_reg=args.lambda_reg,
        lambda_by_method=parse_method_lambdas(args.method_lambdas),
        tail_lambda=args.tail_lambda,
        num_workers=args.num_workers,
        backbone=args.backbone,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        save_predictions=args.save_predictions,
        track_convergence=args.track_convergence,
        checkpoint_selection=args.checkpoint_selection,
        external_manifest=args.external_manifest,
        train_augment=args.train_augment,
    )
    if cfg.epochs < 1 or not cfg.resolutions or any(s <= 0 for s in cfg.resolutions):
        raise ValueError("positive epochs and resolutions are required")
    if tuple(sorted(set(cfg.resolutions))) != cfg.resolutions:
        raise ValueError("resolutions must be unique and increasing")
    if len(cfg.resolutions) == 1 and any(m not in {"mixed_ce", "tail_only", "balanced_softmax", "cdw_ce", "ce_emd", "ce_squared_emd"} for m in args.methods):
        raise ValueError("selected ordering method requires multiple resolutions")

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(cfg)
    external_loaders = {
        name: make_external_loader(cfg, name) for name in args.external_datasets
    }
    manifest_loaders = make_manifest_external_loaders(cfg)
    overlap = set(external_loaders) & set(manifest_loaders)
    if overlap:
        raise ValueError(f"duplicate external dataset names: {sorted(overlap)}")
    external_loaders.update(manifest_loaders)
    methods = args.methods
    rows = []
    for method in methods:
        rows.extend(train_one(method, cfg, train_loader, val_loader, external_loaders, device))
    write_results(rows, cfg)

    print(f"device={device}")
    print(
        f"backbone={cfg.backbone} pretrained={cfg.pretrained} "
        f"freeze_backbone={cfg.freeze_backbone}"
    )
    print(f"train_batches={len(train_loader)} val_batches={len(val_loader)}")
    print(f"wrote {cfg.output_dir / 'summary.csv'}")
    for row in rows:
        print(
            "{method:18s} qwk={qwk_high:.3f} mae={mae_high:.3f} "
            "r2={severe_r2_high:.3f} viol={tail_violation_high_vs_low:.4f}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
