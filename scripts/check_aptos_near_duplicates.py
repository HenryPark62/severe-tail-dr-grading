"""Perceptual-hash near-duplicate check across the APTOS train / validation / unused third split, 2026-11-28.

Reviewer point (logic audit W9): the splits share no image identifiers, but image content was never compared.
For every image the black border is trimmed (as for the figures), the grayscale image is resized to 32 x 32, and a
64-bit DCT perceptual hash is formed from the 8 x 8 lowest frequencies (bit = coefficient above the median of the
63 non-DC coefficients). Pairs from different splits are compared by Hamming distance. CPU only.

Output: experiments/aptos_near_duplicates_20261128/{hashes.csv, cross_split_pairs.csv, summary.json} and a
contact sheet of the closest cross-split pairs (closest_pairs.png) for visual confirmation.
Usage: python -X utf8 scripts/check_aptos_near_duplicates.py
Code release: the APTOS folder is <data_root>/APTOS (scripts/release_paths.py); the unused third split
(test_images/) is compared only if present.
"""
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_paths import DATA_ROOT  # noqa: E402  code release: see scripts/release_paths.py

ROOT = Path(__file__).resolve().parents[1]
DATA = DATA_ROOT / "APTOS"
OUT = ROOT / "experiments" / "aptos_near_duplicates_20261128"
SPLITS = {"train": DATA / "train_images", "validation": DATA / "val_images", "third_unused": DATA / "test_images"}
SPLITS = {k: v for k, v in SPLITS.items() if k != "third_unused" or v.is_dir()}
THRESHOLDS = (0, 2, 4, 6, 8, 10)


def trim_black_border(img, threshold=12):
    arr = np.asarray(img.convert("RGB"))
    mask = arr.max(axis=2) > threshold
    if not mask.any():
        return img
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    return img.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def phash(path):
    img = trim_black_border(Image.open(path)).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    c = dctn(np.asarray(img, dtype=float), norm="ortho")[:8, :8].ravel()
    bits = c > np.median(c[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount64(x):
    return np.bitwise_count(x.astype(np.uint64)).astype(np.int64)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "hashes.csv"
    files = [(split, p) for split, folder in SPLITS.items() for p in sorted(folder.glob("*.png"))]
    if cache.exists() and len(pd.read_csv(cache)) == len(files):  # hashing takes minutes; reuse a complete run
        df = pd.read_csv(cache, dtype={"phash": str})
        df["phash"] = df.phash.map(lambda h: int(h, 16))
    else:
        df = pd.DataFrame([{"split": split, "image_id": p.stem, "phash": phash(p)} for split, p in files])
        df.assign(phash=lambda d: d.phash.map(lambda h: f"{h:016x}")).to_csv(cache, index=False)
    pairs = []
    names = list(SPLITS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ha = np.array(df[df.split == a].phash.tolist(), dtype=np.uint64)
            hb = np.array(df[df.split == b].phash.tolist(), dtype=np.uint64)
            dist = popcount64(ha[:, None] ^ hb[None, :])
            ia, ib = np.where(dist <= max(THRESHOLDS))
            ida, idb = df[df.split == a].image_id.to_numpy(), df[df.split == b].image_id.to_numpy()
            for x, y in zip(ia, ib):
                pairs.append({"split_a": a, "image_a": ida[x], "split_b": b, "image_b": idb[y],
                              "hamming": int(dist[x, y])})
            print(f"{a} x {b}: {dist.size} pairs, min distance {dist.min()}")
    pairs = pd.DataFrame(pairs).sort_values("hamming")
    pairs.to_csv(OUT / "cross_split_pairs.csv", index=False)
    counts = {f"<= {t}": int((pairs.hamming <= t).sum()) if len(pairs) else 0 for t in THRESHOLDS}
    by_split = {f"{a} x {b}": {f"<= {t}": int(((pairs.split_a == a) & (pairs.split_b == b) & (pairs.hamming <= t)).sum())
                               for t in THRESHOLDS} for i, a in enumerate(names) for b in names[i + 1:]}
    summary = {"images": {s: int((df.split == s).sum()) for s in names}, "cross_split_pairs": counts,
               "by_split_pair": by_split}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    # contact sheet of the 12 closest cross-split pairs
    top = pairs.head(12)
    if len(top):
        tiles = []
        for _, r in top.iterrows():
            pa = SPLITS[r.split_a] / f"{r.image_a}.png"
            pb = SPLITS[r.split_b] / f"{r.image_b}.png"
            ta = trim_black_border(Image.open(pa)).convert("RGB").resize((160, 160))
            tb = trim_black_border(Image.open(pb)).convert("RGB").resize((160, 160))
            tile = Image.new("RGB", (330, 170), "white")
            tile.paste(ta, (0, 5))
            tile.paste(tb, (170, 5))
            tiles.append(tile)
        sheet = Image.new("RGB", (330 * 3, 170 * ((len(tiles) + 2) // 3)), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 3) * 330, (k // 3) * 170))
        sheet.save(OUT / "closest_pairs.png")
        print(top.to_string(index=False))


if __name__ == "__main__":
    main()
