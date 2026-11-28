from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 13,
    }
)


ROOT = Path(__file__).resolve().parents[1]
from release_paths import DATA_ROOT  # code release: see scripts/release_paths.py
FIG_DIR = ROOT / "figures" / "earlier_manuscript"  # code release: was the earlier manuscript folder
PRED_PATH = ROOT / "experiments" / "prediction_risk_analysis" / "pooled_predictions.csv"

DATASET_NAMES = {
    "aptos_valid": "APTOS",
    "messidor2": "Messidor-2",
    "idrid": "IDRiD",
    "ddr": "DDR",
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    csv_path: Path
    image_dir: Path
    append_ext: str | None = None


SPECS = {
    "aptos_valid": DatasetSpec(
        "APTOS valid",
        DATA_ROOT / "APTOS" / "valid.csv",
        DATA_ROOT / "APTOS" / "val_images",
        ".png",
    ),
    "messidor2": DatasetSpec(
        "Messidor-2",
        DATA_ROOT / "messidor-2" / "messidor_data.csv",
        DATA_ROOT / "messidor-2" / "messidor-2" / "preprocess",
        None,
    ),
    "idrid": DatasetSpec(
        "IDRiD",
        DATA_ROOT / "IDRiD" / "idrid_labels.csv",
        DATA_ROOT / "IDRiD" / "Imagenes",
        ".jpg",
    ),
    "ddr": DatasetSpec(
        "DDR",
        DATA_ROOT / "DDR" / "DR_grading.csv",
        DATA_ROOT / "DDR" / "DR_grading" / "DR_grading",
        None,
    ),
}


def save_dual(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png", "jpg"):
        (FIG_DIR / ext).mkdir(parents=True, exist_ok=True)
    # Embedded photos are resampled at the save dpi, so the PDF needs it too.
    fig.savefig(FIG_DIR / "pdf" / f"{name}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "png" / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "jpg" / f"{name}.jpg", dpi=300, bbox_inches="tight",
                pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


def load_labels(spec: DatasetSpec) -> pd.DataFrame:
    df = pd.read_csv(spec.csv_path)
    df = df[["id_code", "diagnosis"]].copy()
    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    df = df.dropna(subset=["diagnosis"])
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["image_id"] = df["id_code"].astype(str).str.strip()
    return df


def image_path(dataset: str, image_id: str) -> Path:
    spec = SPECS[dataset]
    filename = image_id if spec.append_ext is None else f"{image_id}{spec.append_ext}"
    return spec.image_dir / filename


def trim_black_border(image: Image.Image, threshold: int = 12) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    mask = arr.max(axis=2) > threshold
    if not mask.any():
        return rgb
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    return rgb.crop((left, top, right, bottom))


def prepare_thumb(path: Path, size: int = 224) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = trim_black_border(img)
    img = ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    return img


def pick_existing(df: pd.DataFrame, dataset: str, grade: int) -> tuple[str, Path] | None:
    subset = df[df["diagnosis"] == grade].sort_values("image_id")
    if subset.empty:
        return None
    midpoint = len(subset) // 2
    ordered = pd.concat([subset.iloc[midpoint:], subset.iloc[:midpoint]])
    for _, row in ordered.iterrows():
        image_id = str(row["image_id"])
        path = image_path(dataset, image_id)
        if path.exists():
            return image_id, path
    return None


def plot_representative_grid() -> None:
    datasets = ["aptos_valid", "messidor2", "idrid", "ddr"]
    grades = [0, 1, 2, 3, 4]
    fig, axes = plt.subplots(len(datasets), len(grades), figsize=(13.5, 10.0))

    for row_idx, dataset in enumerate(datasets):
        df = load_labels(SPECS[dataset])
        for col_idx, grade in enumerate(grades):
            ax = axes[row_idx, col_idx]
            picked = pick_existing(df, dataset, grade)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("#333333")
            if picked is None:
                ax.text(0.5, 0.5, "No sample", ha="center", va="center", fontsize=12)
                continue
            _, path = picked
            ax.imshow(prepare_thumb(path, 720))
            if row_idx == 0:
                ax.set_title(f"Grade {grade}", fontsize=14, pad=8)
            if col_idx == 0:
                ax.set_ylabel(DATASET_NAMES[dataset], fontsize=14, rotation=90, labelpad=14)

    fig.tight_layout()
    save_dual(fig, "fig3_dataset_examples")


def make_multi_resolution_views(path: Path, output_size: int = 224) -> list[Image.Image]:
    base = trim_black_border(Image.open(path).convert("RGB"))
    views = []
    for resolution in [112, 168, 224]:
        low = ImageOps.fit(base, (resolution, resolution), method=Image.Resampling.LANCZOS)
        up = low.resize((output_size, output_size), Image.Resampling.LANCZOS)
        views.append(up)
    return views


def plot_multi_resolution_example() -> None:
    df = load_labels(SPECS["aptos_valid"])
    picked = pick_existing(df, "aptos_valid", 4) or pick_existing(df, "aptos_valid", 2)
    if picked is None:
        raise FileNotFoundError("No APTOS example found for multi-resolution figure")
    image_id, path = picked
    original = prepare_thumb(path, 224)
    views = make_multi_resolution_views(path)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.0))
    titles = ["Trimmed fundus", "112 -> 224", "168 -> 224", "224 -> 224"]
    for ax, img, title in zip(axes, [original] + views, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#333333")
    fig.suptitle(
        f"Actual APTOS validation image transformed into the three model input views (grade 4)",
        fontsize=17,
        y=1.02,
    )
    fig.tight_layout()
    save_dual(fig, "fig8_actual_multiresolution_views")


def plot_prediction_case_panel() -> None:
    preds = pd.read_csv(PRED_PATH)
    preds = preds[(preds["method"] == "edo_tail_split") & (preds["seed"] == 7)].copy()
    datasets = ["aptos_valid", "messidor2", "idrid", "ddr"]
    cases = []
    for dataset in datasets:
        subset = preds[preds["dataset"] == dataset].sort_values(
            ["actual_severe_error", "severe_tail_prob", "expected_abs_error"],
            ascending=[False, False, False],
        )
        for _, row in subset.iterrows():
            path = image_path(dataset, str(row["image_id"]))
            if path.exists():
                cases.append(row)
                break

    fig = plt.figure(figsize=(13.8, 12.4))
    outer = fig.add_gridspec(len(cases), 2, width_ratios=[1.28, 1.55], hspace=0.74, wspace=0.14)
    grade_colors = ["#415a77", "#6c757d", "#2a9d8f", "#e9c46a", "#e76f51"]

    for idx, row in enumerate(cases):
        dataset = str(row["dataset"])
        image_id = str(row["image_id"])
        label = int(row["label"])
        pred = int(row["prediction"])
        risk = float(row["severe_tail_prob"])
        probs = [float(row[f"prob_{k}"]) for k in range(5)]

        ax_img = fig.add_subplot(outer[idx, 0])
        ax_img.imshow(prepare_thumb(image_path(dataset, image_id), 224))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_ylabel(DATASET_NAMES[dataset], fontsize=17, rotation=90, labelpad=18, fontweight="bold")
        ax_img.set_title(f"True {label}, pred {pred}, severe-risk {risk:.3f}", fontsize=15, fontweight="bold", pad=8)

        ax_bar = fig.add_subplot(outer[idx, 1])
        x = np.arange(5)
        ax_bar.bar(x, probs, color=grade_colors, edgecolor="#333333", linewidth=0.55)
        true_line = ax_bar.axvline(label, color="#111111", linestyle="--", linewidth=1.25, label="true grade")
        ax_bar.set_ylim(0, 1.0)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([str(k) for k in range(5)])
        ax_bar.set_ylabel("Probability", fontsize=16)
        if idx == len(cases) - 1:
            ax_bar.set_xlabel("Predicted DR grade", fontsize=16)
        else:
            ax_bar.set_xlabel("")
        ax_bar.grid(axis="y", color="#dddddd", linewidth=0.85)
        ax_bar.tick_params(axis="both", labelsize=14)

    fig.suptitle(
        "Actual validation images with split tail EDO (Ours) prediction probabilities",
        fontsize=24,
        fontweight="bold",
        y=0.985,
    )
    fig.legend([true_line], ["true grade"], loc="upper right", bbox_to_anchor=(0.94, 0.95), frameon=False, fontsize=15)
    fig.subplots_adjust(top=0.88, bottom=0.075, left=0.095, right=0.95)
    save_dual(fig, "fig9_actual_prediction_case_panel")


def main() -> None:
    plot_representative_grid()
    plot_multi_resolution_example()
    plot_prediction_case_panel()


if __name__ == "__main__":
    main()
