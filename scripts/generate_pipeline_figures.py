"""Publication schematics for the loss and the implemented shared classifier.

Both figures are drawn at print size (7 in wide) with coordinates in inches,
so font sizes below are the sizes that appear on the page.
Probability examples are illustrative, not exported model predictions.
Run: python scripts/generate_pipeline_figures.py
"""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "earlier_manuscript"  # code release: was the earlier manuscript folder
INK = "#243038"
GRAY = "#69747b"
LINE = "#cbd2d5"
BLUE = "#387aa3"
TEAL = "#258678"
RED = "#bb5360"
GOLD = "#bb923c"
SHADE = "#f8e4e7"
COLORS = [BLUE, GOLD, TEAL]
WIDTH = 7.0
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "svg.fonttype": "none"}


def text(ax, x, y, value, size=8, color=INK, ha="center", weight="normal", **kw):
    return ax.text(x, y, value, fontsize=size, color=color, ha=ha,
                   va="center", fontweight=weight, linespacing=1.25, **kw)


def rect(ax, x, y, w, h, face="white", edge=INK, lw=0.7, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face,
                           edgecolor=edge, linewidth=lw, **kw))


def arrow(ax, points, color=INK, dashed=False, lw=0.9):
    style = "--" if dashed else "-"
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, lw=lw, ls=style, zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                 mutation_scale=7, color=color, lw=lw, linestyle=style,
                 shrinkA=0, shrinkB=0, zorder=2))


def section(ax, x, y, tag, label):
    text(ax, x, y, f"({tag})", size=9.5, weight="bold", ha="left")
    text(ax, x + .27, y, label, size=9.5, ha="left")


def canvas(height):
    fig = plt.figure(figsize=(WIDTH, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def sample_image():
    # Preserve an actual APTOS validation image locally for reproducible rendering.
    asset = OUT / "assets" / "aptos_000c1434d8d7.png"
    if not asset.exists():
        from release_paths import DATA_ROOT  # code release: was a fixed local folder
        source = DATA_ROOT / "APTOS" / "val_images" / "000c1434d8d7.png"
        asset.parent.mkdir(parents=True, exist_ok=True)
        Image.open(source).convert("RGB").resize((448, 448),
            Image.Resampling.BILINEAR).save(asset)
    return Image.open(asset).convert("RGB")


def thumbnail(ax, im, x, y, side, resolution=224):
    view = im.resize((resolution, resolution), Image.Resampling.BILINEAR)
    view = view.resize((224, 224), Image.Resampling.BILINEAR)
    ax.imshow(view, extent=(x, x + side, y, y + side), aspect="auto", zorder=3)
    rect(ax, x, y, side, side, face="none", lw=.5, zorder=4)


def tensor(ax, x, y, w, h, color, label):
    for j in [2, 1, 0]:
        rect(ax, x + j * .035, y + j * .03, w, h,
             face=matplotlib.colors.to_rgba(color, .18 + .08 * (2 - j)),
             edge=color, lw=.7, zorder=3)
    text(ax, x + w / 2, y + h / 2, label, size=8.5, zorder=4)


def export(fig, name):
    for ext in ("pdf", "svg", "png", "jpg"):
        (OUT / ext).mkdir(parents=True, exist_ok=True)
    # Embedded thumbnails are resampled at the save dpi, so the PDF needs it too.
    fig.savefig(OUT / "pdf" / f"{name}.pdf", dpi=400, facecolor="white")
    fig.savefig(OUT / "svg" / f"{name}.svg", facecolor="white")
    fig.savefig(OUT / "png" / f"{name}.png", dpi=400, facecolor="white")
    fig.savefig(OUT / "jpg" / f"{name}.jpg", dpi=400, facecolor="white",
                pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)
    print(name)


def make_loss_schematic():
    with plt.rc_context(STYLE):
        fig, ax = canvas(3.75)
        section(ax, .05, 3.6, "a", "Predictions")
        section(ax, 2.5, 3.6, "b", "Ordinal error tails")
        section(ax, 4.82, 3.6, "c", "Loss terms")

        # Schematic distributions deliberately independent of the fundus example.
        probs = np.array([[.12, .45, .20, .15, .08], [.10, .56, .18, .11, .05],
                          [.08, .65, .15, .08, .04]])
        grade = 1
        tails = np.array([[p[np.abs(np.arange(5) - grade) >= d].sum()
                           for d in range(1, 5)] for p in probs])
        assert np.allclose(probs.sum(1), 1)
        assert np.all(np.diff(tails, axis=1) <= 0)

        # (a) class distributions at three resolutions
        text(ax, 1.2, 3.27, r"$p_i^{(s)}=\mathrm{softmax}(z_i^{(s)})$", size=10)
        x0, step, bar = .78, .3, .2
        for (yb, p, col, res) in zip([2.42, 1.72, 1.02], probs, COLORS, [112, 168, 224]):
            text(ax, .05, yb + .28, f"s = {res}", size=8.5, color=col, ha="left")
            for k, value in enumerate(p):
                x = x0 + k * step
                if k >= 3:
                    rect(ax, x - .05, yb, step, .62, SHADE, edge="none", zorder=0)
                rect(ax, x, yb, bar, value * .9, col, edge=col, lw=.5)
            ax.plot([x0 - .08, x0 + 5 * step - .02], [yb, yb], color=GRAY, lw=.6)
            ax.plot([x0 + step + bar / 2] * 2, [yb, yb + .62], ls=":", color=GRAY, lw=.7)
        for k in range(5):
            text(ax, x0 + k * step + bar / 2, .9, str(k), size=8)
        text(ax, x0 + 2 * step + bar / 2, .7, "Grade $k$", size=8.5)
        rect(ax, .07, .3, .13, .13, SHADE, edge=RED, lw=.6)
        text(ax, .27, .365, r"Severe error, $|k-y|\geq2$", size=8, ha="left")
        arrow(ax, [(2.28, 1.95), (2.48, 1.95)])

        # (b) error-tail table
        text(ax, 3.62, 3.2, r"$T_{i,d}^{(s)}$, Equation (2)", size=10)
        cx0, cstep, cw, ch = 3.0, .43, .39, .38
        rows = [2.25, 1.8, 1.35]
        for j in range(4):
            text(ax, cx0 + j * cstep + cw / 2, 2.78, f"$d={j + 1}$", size=8.5)
        for idx, (yb, col) in enumerate(zip(rows, COLORS)):
            text(ax, 2.55, yb + ch / 2, str([112, 168, 224][idx]), size=8.5, color=col, ha="left")
            for j in range(4):
                x = cx0 + j * cstep
                rect(ax, x, yb, cw, ch, plt.cm.GnBu(.10 + tails[idx, j] * .90), edge="white")
                text(ax, x + cw / 2, yb + ch / 2, f"{tails[idx, j]:.2f}", size=8.5)
        rect(ax, cx0 + cstep - .03, rows[-1] - .04, cw + .06, 3 * .45 - .04 + .06,
             "none", RED, 1.1)
        text(ax, 3.62, .78, r"Row sum $=\mathbb{E}[D_i^{(s)}]$, Equation (3)", size=9)

        # (c) loss terms; EDO is used only by the Split EDO ablation.
        bx, bw = 4.88, 2.07
        rect(ax, bx, 2.85, bw, .58)
        text(ax, bx + .08, 3.29, "Cross-entropy, all resolutions", size=8.5, ha="left")
        text(ax, bx + bw / 2, 3.03, r"$\overline{\mathcal{L}}_{\mathrm{CE}}=\frac{1}{3}\sum_s\mathcal{L}_{\mathrm{CE}}^{(s)}$", size=10)

        rect(ax, bx, 1.55, bw, 1.13, linestyle="--")
        text(ax, bx + .08, 2.54, "Ordering (Split EDO only)", size=8.5, ha="left")
        text(ax, bx + .2, 2.17, r"$\mu_B^{(l)}$", size=10)
        arrow(ax, [(bx + .38, 2.17), (bx + .52, 2.17)], dashed=True)
        rect(ax, bx + .54, 2.04, .3, .26)
        text(ax, bx + .69, 2.17, "sg", size=8.5)
        arrow(ax, [(bx + .86, 2.17), (bx + 1.0, 2.17)], dashed=True)
        rect(ax, bx + 1.02, 2.03, .62, .28)
        text(ax, bx + 1.33, 2.17, "compare", size=8)
        text(ax, bx + 1.92, 2.18, r"$\mu_B^{(h)}$", size=10)
        arrow(ax, [(bx + 1.76, 2.17), (bx + 1.66, 2.17)])
        text(ax, bx + bw / 2, 1.77, r"$\mu_B^{(s)}=|B|^{-1}\sum_i\mathbb{E}[D_i^{(s)}]$", size=8.5)

        rect(ax, bx, .55, bw, .85)
        text(ax, bx + .08, 1.26, "Severe-tail penalty, 224 view", size=8.5, ha="left")
        text(ax, bx + bw / 2, .9, r"$\mathcal{L}_{\mathrm{tail}}=\frac{1}{|B|}\sum_{i\in B}T_{i,2}^{(224)}$", size=10)

        arrow(ax, [(cx0 + 4 * cstep - .02, 2.0), (4.7, 2.0), (4.7, 2.1), (bx - .02, 2.1)], color=TEAL)
        arrow(ax, [(cx0 + cstep + cw / 2, rows[-1] - .04), (cx0 + cstep + cw / 2, 1.18),
                   (4.7, 1.18), (4.7, .98), (bx - .02, .98)], color=RED)

        # Objectives
        text(ax, 1.95, .12, r"$\mathcal{L}_{\mathrm{TG}}=\overline{\mathcal{L}}_{\mathrm{CE}}+5\,\mathcal{L}_{\mathrm{tail}}$", size=11)
        text(ax, 5.25, .12, r"$\mathcal{L}_{\mathrm{split}}=\mathcal{L}_{\mathrm{TG}}+2\,\mathcal{L}_{\mathrm{EDO}}$", size=11)
        export(fig, "fig1_loss_schematic")


def plot_architecture_schematic():
    with plt.rc_context(STYLE):
        fig, ax = canvas(4.25)
        im = sample_image()

        # (a) forward pass
        section(ax, .05, 4.1, "a", "Multi-resolution forward pass")
        thumbnail(ax, im, .05, 2.72, .78)
        text(ax, .44, 3.66, "Fundus image", size=8.5)
        text(ax, .44, 2.56, r"$x_i$", size=10)
        ax.plot([.83, .95], [3.11, 3.11], color=INK, lw=.9)
        ys = [3.42, 2.92, 2.42]
        ax.plot([.95, .95], [ys[-1] + .21, ys[0] + .21], color=INK, lw=.9)
        for y, res, col in zip(ys, [112, 168, 224], COLORS):
            arrow(ax, [(.95, y + .21), (1.04, y + .21)], col)
            thumbnail(ax, im, 1.06, y, .42, res)
            text(ax, 1.54, y + .21, f"{res}$\\times${res}", size=8, ha="left", color=col)
            arrow(ax, [(2.12, y + .21), (2.26, y + .21)], col)
        ax.plot([2.28, 2.28], [ys[-1] + .21, ys[0] + .21], color=INK, lw=.9)
        arrow(ax, [(2.28, 3.13), (2.4, 3.13)])

        rect(ax, 2.42, 2.22, 3.2, 1.72, "none", GRAY, .7, linestyle="--")
        text(ax, 4.02, 3.79, r"Shared ConvNeXt-Tiny $f_\theta$", size=9)
        rect(ax, 2.5, 2.85, .2, .56, "#e8edf0", BLUE)
        text(ax, 2.6, 3.13, "Stem", size=7.5, rotation=90)
        text(ax, 2.6, 2.6, "4$\\times$4\ns=4", size=7.5)
        configs = [(2.88, .3, .6, 96, 56, 3), (3.52, .33, .52, 192, 28, 3),
                   (4.18, .37, .44, 384, 14, 9), (4.86, .4, .36, 768, 7, 3)]
        prev = 2.72
        for idx, (x, w, h, c, sp, n) in enumerate(configs):
            tensor(ax, x, 3.13 - h / 2, w, h, [BLUE, TEAL, GOLD, RED][idx], f"S{idx + 1}")
            text(ax, x + w / 2 + .03, 3.6, f"$\\times${n}", size=8)
            text(ax, x + w / 2 + .03, 2.5, f"{sp}$\\times${sp}\n$C$={c}", size=7.5)
            arrow(ax, [(prev, 3.13), (x - .02, 3.13)])
            prev = x + w + .09
        arrow(ax, [(prev, 3.13), (5.42, 3.13)])
        rect(ax, 5.43, 2.78, .14, .7, "#edf0f2", GRAY)
        text(ax, 5.5, 3.13, "GAP+LN+FC", size=6.5, rotation=90)

        ax.plot([5.62, 5.72], [3.13, 3.13], color=INK, lw=.9)
        ly = [3.52, 3.04, 2.56]
        ax.plot([5.72, 5.72], [ly[-1] + .09, ly[0] + .09], color=INK, lw=.9)
        text(ax, 6.17, 3.84, "Logits", size=8.5)
        for y, col, res in zip(ly, COLORS, [112, 168, 224]):
            arrow(ax, [(5.72, y + .09), (5.8, y + .09)], col)
            for j in range(5):
                rect(ax, 5.82 + j * .115, y, .1, .18,
                     matplotlib.colors.to_rgba(col, .25 + .15 * j), edge="white", lw=.3)
            text(ax, 6.42, y + .09, rf"$z^{{({res})}}$", size=8.5, ha="left")

        # (b) ConvNeXt block
        section(ax, .05, 1.92, "b", "ConvNeXt block")
        nodes = ["DWConv\n7$\\times$7", "Layer\nNorm", "Linear\n$C\\to4C$", "GELU",
                 "Linear\n$4C\\to C$", "Layer scale\n+ DropPath"]
        widths = [.52, .48, .52, .44, .52, .7]
        x, yb, h = .17, .52, .5
        lefts = []
        for label, w in zip(nodes, widths):
            rect(ax, x, yb, w, h)
            text(ax, x + w / 2, yb + h / 2, label, size=7.5)
            lefts.append((x, w))
            x += w + .13
        for (xa, wa), (xb, _) in zip(lefts[:-1], lefts[1:]):
            arrow(ax, [(xa + wa + .01, yb + h / 2), (xb - .01, yb + h / 2)])
        arrow(ax, [(.05, yb + h / 2), (.16, yb + h / 2)])
        cx = lefts[-1][0] + lefts[-1][1] + .17
        ax.add_patch(Circle((cx, yb + h / 2), .08, facecolor="white", edgecolor=INK, lw=.7))
        text(ax, cx, yb + h / 2 + .005, "+", size=9)
        arrow(ax, [(lefts[-1][0] + lefts[-1][1] + .01, yb + h / 2), (cx - .085, yb + h / 2)])
        arrow(ax, [(.1, yb + h / 2), (.1, 1.3), (cx, 1.3), (cx, yb + h / 2 + .085)])

        # (c) training and inference
        section(ax, 4.55, 1.92, "c", "Training and inference")
        rect(ax, 4.6, .98, 2.35, .7)
        text(ax, 4.68, 1.54, "Training: all three outputs", size=8, ha="left")
        text(ax, 5.77, 1.2, r"$\overline{\mathcal{L}}_{\mathrm{CE}}+5\,\mathcal{L}_{\mathrm{tail}}$", size=10)
        rect(ax, 4.6, .1, 2.35, .72)
        text(ax, 4.68, .67, "Inference: 224 output only", size=8, ha="left")
        text(ax, 5.77, .32, r"$\hat{y}=\arg\max_k\,p_k^{(224)}$", size=10)
        export(fig, "fig4_architecture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", choices=["loss", "architecture", "both"], default="both")
    args = parser.parse_args()
    if args.figure in ["loss", "both"]:
        make_loss_schematic()
    if args.figure in ["architecture", "both"]:
        plot_architecture_schematic()
