"""Profile model complexity for the ConvNeXt multi-resolution protocol."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from run_phase0_aptos import ConvNeXtMultiResolutionNet


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "experiments" / "model_complexity"


def count_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def benchmark(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    batch_size = 8
    views = torch.randn(batch_size, 3, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(views)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        iterations = 30
        for _ in range(iterations):
            model(views)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    images_per_second = (batch_size * iterations) / elapsed
    milliseconds_per_image = 1000.0 / images_per_second
    return {
        "batch_size": batch_size,
        "iterations": iterations,
        "seconds": elapsed,
        "images_per_second": images_per_second,
        "milliseconds_per_image": milliseconds_per_image,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvNeXtMultiResolutionNet(pretrained=False, freeze_backbone=False).to(device)
    total, trainable = count_params(model)
    timing = benchmark(model, device)
    lines = [
        "# Model Complexity",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| Backbone | ConvNeXt-Tiny |",
        f"| Multi-resolution branches | 3 shared-backbone views |",
        f"| Total parameters | {total:,} |",
        f"| Trainable parameters | {trainable:,} |",
        f"| Input per view | 224 x 224 |",
        f"| Timing device | {device} |",
        f"| Batch size for timing | {timing['batch_size']:.0f} |",
        f"| Throughput | {timing['images_per_second']:.2f} images/s |",
        f"| Latency | {timing['milliseconds_per_image']:.2f} ms/image |",
        "",
        "Timing is measured for one sample containing three 224 x 224 views.",
    ]
    (OUT_DIR / "complexity.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
