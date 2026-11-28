"""Figures 1-5 and Supplementary Figures S1-S2 of the TG paper drawn to the Frontiers artwork rules, 2026-11-27.

Frontiers author guidelines, figure requirements (read 2026-11-27):
  "Individual figures should not be longer than one page and with a width that corresponds to one column (85 mm)
   or two columns (180 mm)."
  "The smallest visible text should be no less than eight points in height when viewed at actual size."
  "Any lines in the graphic should be no smaller than two points wide."
  "For figures with more than one panel, panels should be clearly indicated using labels (A), (B), (C), (D), etc.
   However, do not embed the part labels over any part of the image."
  "All images must have a resolution of 300 dpi at final size." / "Images must be submitted in the color mode RGB."

Every figure is drawn at its printed width (180 mm; Figure 5 at 85 mm), so the sizes set here are the printed
sizes. Text is at least 8.5 pt and every stroked line at least 2.1 pt; the manuscript scales the 180 mm figures to
its 177.8 mm text width (x 0.988), which keeps them at 8.4 pt and 2.07 pt there. Sub- and superscripts shrink to
0.7 of their base size, so mathematics with scripts is set at 12.2 pt (scripts 8.5 pt); other labels avoid scripts.
Text is Arial; mathematics uses STIX Sans.

The data are those of the earlier figures, read by the same code:
  Figure 1  schematic; the illustrative distributions of scripts/generate_pipeline_figures.py
  Figure 2  tail_optimum() and SCENARIOS of scripts/generate_theory_figure.py
  Figure 3  the IDRiD row of the earlier grid: image selection and thumbnails of
            scripts/generate_dataset_overlap_figures.py (2026-11-28: IDRiD only, CC BY 4.0); in the code
            release the five selected files are read from the official IDRiD release (FIG3_IDRID)
  Figure 4  schematic; the ConvNeXt-Tiny numbers of scripts/generate_pipeline_figures.py; input photograph from
            IDRiD since 2026-11-28 (was an APTOS photograph)
  Figure 5, S1, S2  experiments/revision_30epoch_main_analysis/ through scripts/analyze_revision_30epoch_main.py
The authors' check of the plotted data against those earlier figures (scripts/check_frontiers_tg_figure_data.py)
is not part of the code release.

Output: figures/frontiers_tg/{pdf,png}/<name>.{pdf,png}; Figure 3 (photographs) also as a 400 dpi PNG for the TIFF.
Usage: python -X utf8 scripts/make_frontiers_tg_figures.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_revision_30epoch_main as r30  # noqa: E402
import generate_dataset_overlap_figures as dsfig  # noqa: E402
import generate_pipeline_figures as pipe  # noqa: E402
import generate_theory_figure as theory  # noqa: E402
import release_paths  # noqa: E402  (code release: local data paths)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "frontiers_tg"
MM = 1 / 25.4
W2, W1 = 180 * MM, 85 * MM  # two-column and one-column widths, inches
LW = 2.1                     # thinnest line, pt
FS = 8.5                     # smallest text, pt
FS_LABEL = 9.0               # axis labels
FS_PANEL = 10.0              # panel labels (A), (B), ...
FS_MATH = 12.2               # mathematics with sub- or superscripts (scripts at 0.7 x 12.2 = 8.5 pt)
INK, GRAY, AXIS = "#243038", "#69747b", "#5f6a70"
BOX = "#7d898f"
STYLE = {
    "font.family": "Arial", "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "svg.fonttype": "none",
    "font.size": FS, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": LW, "lines.linewidth": LW,
    "patch.linewidth": LW, "hatch.linewidth": LW, "grid.linewidth": LW,
    "xtick.major.width": LW, "ytick.major.width": LW, "xtick.minor.width": LW, "ytick.minor.width": LW,
    "xtick.major.size": 4.0, "ytick.major.size": 4.0, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS, "text.color": INK, "axes.labelcolor": INK,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.handlelength": 2.4, "axes.unicode_minus": True,
    "errorbar.capsize": 2.5, "savefig.facecolor": "white", "figure.facecolor": "white",
}


# ------------------------------------------------------------------------------------------------ helpers
def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, s, size=FS, color=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.2, **kw)


def panel(ax, x, y, tag):
    """Panel label in free space at the top left of its panel, never over the drawing."""
    return text(ax, x, y, f"({tag})", size=FS_PANEL, ha="left", va="top", fontweight="bold")


def box(ax, x, y, w, h, face="white", edge=BOX, dashed=False, lw=LW, zorder=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw,
                           linestyle=(0, (4, 2.5)) if dashed else "-", zorder=zorder))


def fill(ax, x, y, w, h, face, zorder=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="none", linewidth=0, zorder=zorder))


def arrow(ax, points, color=INK, dashed=False):
    """Polyline with an arrow head at the last point; all strokes LW wide."""
    style = (0, (4, 2.5)) if dashed else "-"
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, lw=LW, ls=style, solid_capstyle="butt", zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=11, color=color,
                                 lw=LW, linestyle=style, shrinkA=0, shrinkB=0, zorder=2))


def panel_title(ax, tag):
    """(A), (B), ... above the axes, left-aligned, outside the plotting area."""
    ax.annotate(f"({tag})", xy=(0, 1), xycoords="axes fraction", xytext=(-34, 8), textcoords="offset points",
                ha="left", va="bottom", fontsize=FS_PANEL, fontweight="bold", color=INK)


# ------------------------------------------------------------------------------------------------ Figure 1
# Illustrative distributions of the loss schematic (generate_pipeline_figures.make_loss_schematic), true grade 1.
PROBS = np.array([[.12, .45, .20, .15, .08], [.10, .56, .18, .11, .05], [.08, .65, .15, .08, .04]])
TRUE_GRADE = 1
RESOLUTIONS = (112, 168, 224)


def figure_1():
    tails = np.array([[p[np.abs(np.arange(5) - TRUE_GRADE) >= d].sum() for d in range(1, 5)] for p in PROBS])
    assert np.allclose(PROBS.sum(1), 1) and np.all(np.diff(tails, axis=1) <= 0)
    colors = pipe.COLORS
    fig, ax = canvas(W2, 3.45)

    # (A) predicted distributions at three resolutions; shaded grades are severe errors (|k - 1| >= 2)
    panel(ax, .02, 3.42, "A")
    x0, step, bar, hscale, row_h = .55, .33, .22, 1.0, .74
    rows = [2.43, 1.65, .87]
    for yb, p, col, res in zip(rows, PROBS, colors, RESOLUTIONS):
        fill(ax, x0 + 3 * step - .055, yb, 2 * step, row_h - .06, pipe.SHADE, zorder=0)
        text(ax, .05, yb + .3, str(res), color=col, ha="left")
        for k, value in enumerate(p):
            fill(ax, x0 + k * step, yb, bar, value * hscale, col, zorder=1)
        ax.plot([x0 - .06, x0 + 5 * step - .05], [yb, yb], color=GRAY, lw=LW, solid_capstyle="butt", zorder=2)
        ax.plot([x0 + TRUE_GRADE * step + bar / 2] * 2, [yb, yb + row_h - .06], color=INK, lw=LW,
                ls=(0, (1, 2)), zorder=3)
    for k in range(5):
        text(ax, x0 + k * step + bar / 2, rows[-1] - .14, str(k))
    text(ax, x0 + 2 * step + bar / 2, rows[-1] - .36, "Grade")
    fill(ax, .07, .12, .17, .15, pipe.SHADE)
    text(ax, .3, .195, "Severe error", ha="left")
    ax.plot([1.42, 1.42], [.1, .29], color=INK, lw=LW, ls=(0, (1, 2)))
    text(ax, 1.5, .195, "True grade", ha="left")

    # (B) error-tail probabilities; the boxed column is the severe tail used by the penalty
    panel(ax, 2.38, 3.42, "B")
    cx0, cstep, cw, ch = 2.8, .44, .4, .4
    trows = [2.42, 1.96, 1.50]
    for j in range(4):
        text(ax, cx0 + j * cstep + cw / 2, 2.98, f"$d$ = {j + 1}", size=FS)
    for idx, (yb, col) in enumerate(zip(trows, colors)):
        text(ax, 2.42, yb + ch / 2, str(RESOLUTIONS[idx]), color=col, ha="left")
        for j in range(4):
            x = cx0 + j * cstep
            fill(ax, x, yb, cw, ch, plt.cm.GnBu(.10 + tails[idx, j] * .90))
            text(ax, x + cw / 2, yb + ch / 2, f"{tails[idx, j]:.2f}", zorder=4)
    # 2026-11-28 (review): Equation (5) penalizes the severe tail of the highest-resolution (224) branch only, so
    # only that cell is boxed (the earlier box enclosed the column at all three resolutions).
    box(ax, cx0 + cstep - .04, trows[-1] - .04, cw + .08, ch + .08, face="none", edge=pipe.RED, zorder=5)

    # (C) loss terms. Dashed: the ordering term, used only by the Split EDO ablation.
    panel(ax, 4.66, 3.42, "C")
    bx, bw = 4.95, 2.07
    box(ax, bx, 2.62, bw, .55)
    text(ax, bx + bw / 2, 2.895, "Cross-entropy\n(all views)")  # averaged over the three resolutions
    box(ax, bx, 1.42, bw, .98, dashed=True)
    text(ax, bx + bw / 2, 2.2, "Ordering (EDO)")
    text(ax, bx + .2, 1.78, r"$\mu_B^{(l)}$", size=FS_MATH)
    arrow(ax, [(bx + .38, 1.78), (bx + .5, 1.78)], dashed=True)
    box(ax, bx + .52, 1.62, .34, .32)
    text(ax, bx + .69, 1.78, "sg")
    arrow(ax, [(bx + .86, 1.78), (bx + .98, 1.78)], dashed=True)
    box(ax, bx + 1.0, 1.62, .58, .32)
    text(ax, bx + 1.29, 1.78, "compare")
    arrow(ax, [(bx + 1.74, 1.78), (bx + 1.6, 1.78)])
    text(ax, bx + 1.89, 1.78, r"$\mu_B^{(h)}$", size=FS_MATH)
    box(ax, bx, .62, bw, .55)
    text(ax, bx + bw / 2, .895, "Severe tail\n(224 view)")  # Equation (5): highest-resolution branch only
    # row sums (expected error distances) feed the ordering term; the boxed 224 cell feeds the severe-tail penalty
    arrow(ax, [(cx0 + 4 * cstep - .02, 2.16), (4.78, 2.16), (4.78, 1.9), (bx - .03, 1.9)], color=pipe.TEAL)
    arrow(ax, [(cx0 + cstep + cw / 2, trows[-1] - .04), (cx0 + cstep + cw / 2, .895), (bx - .03, .895)],
          color=pipe.RED)

    text(ax, 3.5, .2, r"$\mathcal{L}_{\mathrm{TG}}=\overline{\mathcal{L}}_{\mathrm{CE}}+5\,\mathcal{L}_{\mathrm{tail}}$",
         size=FS_MATH)
    text(ax, 6.0, .2, r"$\mathcal{L}_{\mathrm{split}}=\mathcal{L}_{\mathrm{TG}}+2\,\mathcal{L}_{\mathrm{EDO}}$",
         size=FS_MATH)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 2
def figure_2():
    lams = np.logspace(-2, 2.3, 240)  # as in generate_theory_figure.main
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.8), constrained_layout=True)
    style = {"Adjacent ambiguity": "-", "Non-adjacent ambiguity": (0, (5, 2.5))}
    decimals = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")

    ax = axes[0]
    for name, (eta, color) in theory.SCENARIOS.items():
        tails = [theory.tail_optimum(eta, lam)[0] @ theory.tail_optimum(eta, lam)[1] for lam in lams]
        a = theory.COST.T @ eta
        mass_min = eta[np.isclose(a, a.min())].sum()
        bound = np.minimum(a.min() + (1.0 - mass_min) / lams, eta @ a)
        ax.plot(lams, tails, color=color, lw=3.0, ls=style[name], label=name.split()[0])
        ax.plot(lams, bound, color=color, lw=LW, ls=(0, (1, 1.6)))
        ax.axhline(a.min(), color=color, lw=LW, ls=(0, (6, 2, 1, 2)), alpha=0.8)
    ax.axvline(theory.LAMBDA_USED, color=theory.GRAY, lw=LW)
    ax.set_xscale("log")
    ax.set_ylabel("Severe-tail risk")
    # 2026-11-28 (review): inside panel (A) the legend was crossed by the dashed curve and the lambda = 5 line;
    # it now sits above the panels, where nothing is drawn.
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2)

    ax = axes[1]
    for name, (eta, color) in theory.SCENARIOS.items():
        kls, bounds = [], []
        for lam in lams:
            p, a = theory.tail_optimum(eta, lam)
            kls.append(np.sum(eta * np.log(eta / p)))
            bounds.append(lam * (eta @ a - p @ a))
        ax.plot(lams, kls, color=color, lw=3.0, ls=style[name], label=name.split()[0])
        ax.plot(lams, bounds, color=color, lw=LW, ls=(0, (1, 1.6)))
    ax.axvline(theory.LAMBDA_USED, color=theory.GRAY, lw=LW)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 5)
    ax.set_yticks([1e-4, 1e-2, 1])
    ax.set_ylabel("KL divergence")

    for ax in axes[:2]:
        ax.set_xticks([1e-2, 1, 100])
        ax.xaxis.set_major_formatter(decimals)
        ax.yaxis.set_major_formatter(decimals)
        ax.minorticks_off()
        ax.set_xlabel("Penalty weight λ")

    ax = axes[2]
    eta, _ = theory.SCENARIOS["Non-adjacent ambiguity"]
    grades = np.arange(theory.K)
    width = 0.26
    series = [("Posterior η", eta, theory.GRAY),
              ("Optimum, λ = 5", theory.tail_optimum(eta, 5.0)[0], theory.BLUE),
              ("Optimum, λ = 50", theory.tail_optimum(eta, 50.0)[0], theory.ORANGE)]
    for offset, (label, values, color) in zip((-width, 0.0, width), series):
        ax.bar(grades + offset, values, width=width - 0.03, color=color, label=label, linewidth=0)
    ax.set_xticks(grades)
    ax.set_xlabel("Grade")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", handlelength=1.2)
    for ax, tag in zip(axes, "ABC"):
        panel_title(ax, tag)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 3
# 2026-11-28: only IDRiD photographs (CC BY 4.0) appear in the figures. Frontiers publishes figures under CC BY;
# the APTOS, Messidor-2 and DDR terms do not allow that without permission. The IDRiD row is the one the earlier
# Figure 3 already showed: per grade, the image that generate_dataset_overlap_figures.pick_existing selects (the
# middle image of that grade in ID order) from the 455-image IDRiD copy used during development
# (IDRiD/idrid_labels.csv).
# Code release: the five selected files are byte-identical to files of the official IDRiD grading release, so
# they are read from there (paths from IDRiD_official/idrid_official_manifest.json, written by
# scripts/build_idrid_official_labels.py) and checked by SHA-256 and official grade. The drawing is unchanged.
PHOTO_DATASETS = ("idrid",)
FIG3_IDRID = {  # grade: (official id_code, SHA-256 of the JPEG)
    0: ("a. Training Set/IDRiD_221", "996abf672f725e0a173261729eeecca9697b593327de69ef143d397523d90474"),
    1: ("a. Training Set/IDRiD_291", "8b39ceeb25f98fa4d2684b93d567964b1c57221366b035d345e678c138236600"),
    2: ("a. Training Set/IDRiD_107", "c2b0eb53333eaefcc6cb60827fc9444b56ff707bb18d2d103f748cbc0783e3d4"),
    3: ("a. Training Set/IDRiD_095", "b0e2342831b4c3a5eb03ba2b4dc1a24e1c9b0f442e55774c4d2abd1f92495abe"),
    4: ("a. Training Set/IDRiD_086", "1b515f9b5e2ad1dc839c9398a95a23bea4f006178108be972d3395b529d7c5d5"),
}


def idrid_official_image(grade):
    """Path of the official IDRiD JPEG shown for this grade, after checking its hash and official grade."""
    official = release_paths.IDRID_OFFICIAL
    manifest = json.loads((official / "idrid_official_manifest.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(official / "idrid_official_labels.csv")
    id_code, digest = FIG3_IDRID[grade]
    row = labels.loc[labels.id_code == id_code]
    assert len(row) == 1 and int(row.diagnosis.iloc[0]) == grade, (id_code, grade)
    path = Path(manifest["images_root"]) / f"{id_code}.jpg"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    return path


def figure_3_thumbnails(datasets=PHOTO_DATASETS):
    """Same images and processing as generate_dataset_overlap_figures.plot_representative_grid."""
    grid = []
    for dataset in datasets:
        assert dataset == "idrid", dataset
        row = [dsfig.prepare_thumb(idrid_official_image(grade), 720) for grade in range(5)]
        grid.append((dsfig.DATASET_NAMES[dataset], row))
    return grid


def figure_3():
    grid = figure_3_thumbnails()
    assert len(grid) == 1, "one row of IDRiD photographs; the dataset is named in the caption"
    top, gap = .26, .05
    side = (W2 - 4 * gap) / 5
    height = top + side
    fig = plt.figure(figsize=(W2, height))
    for c, img in enumerate(grid[0][1]):
        x = c * (side + gap)
        ax = fig.add_axes((x / W2, 0, side / W2, side / height))
        ax.imshow(img)
        ax.set_axis_off()
        fig.text((x + side / 2) / W2, (height - top / 2) / height, f"Grade {c}", ha="center", va="center",
                 fontsize=FS_LABEL)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 4
STAGES = [(96, 56, 3), (192, 28, 3), (384, 14, 9), (768, 7, 3)]  # channels, spatial size (224 view), blocks


def resized_view(im, resolution):
    """Thumbnail of the input view, as generate_pipeline_figures.thumbnail draws it."""
    view = im.resize((resolution, resolution), Image.Resampling.BILINEAR)
    return view.resize((224, 224), Image.Resampling.BILINEAR)


# 2026-11-28: the input example was an APTOS validation photograph (000c1434d8d7, grade 2). It is replaced by the
# IDRiD photograph of the same grade that Figure 3 shows (fixed rule, no visual choice), cropped to the fundus and
# fitted to 448 x 448 like the Figure 3 thumbnails. Everything else in Figure 4 is unchanged.
FIG4_GRADE = 2


def figure_4_image():
    return dsfig.prepare_thumb(idrid_official_image(FIG4_GRADE), 448)  # code release: official IDRiD file


def figure_4(im=None):
    colors = pipe.COLORS
    stage_colors = [pipe.BLUE, pipe.TEAL, pipe.GOLD, pipe.RED]
    im = figure_4_image() if im is None else im
    fig, ax = canvas(W2, 4.35)

    # (A) multi-resolution forward pass through one shared backbone
    panel(ax, .02, 4.32, "A")
    text(ax, .43, 3.88, "Fundus image")
    ax.imshow(resized_view(im, 224), extent=(.03, .83, 2.75, 3.55), aspect="auto", zorder=3)
    ys = [3.36, 2.86, 2.36]
    ax.plot([.83, .95], [3.15, 3.15], color=INK, lw=LW, solid_capstyle="butt")
    ax.plot([.95, .95], [ys[-1] + .2, ys[0] + .2], color=INK, lw=LW, solid_capstyle="butt")
    for y, res, col in zip(ys, RESOLUTIONS, colors):
        arrow(ax, [(.94, y + .2), (1.08, y + .2)], col)
        ax.imshow(resized_view(im, res), extent=(1.1, 1.5, y, y + .4), aspect="auto", zorder=3)
        text(ax, 1.56, y + .2, f"{res}×{res}", color=col, ha="left")
        arrow(ax, [(2.16, y + .2), (2.3, y + .2)], col)
    ax.plot([2.32, 2.32], [ys[-1] + .2, ys[0] + .2], color=INK, lw=LW, solid_capstyle="butt")
    arrow(ax, [(2.31, 3.06), (2.45, 3.06)])

    box(ax, 2.47, 2.12, 3.33, 1.92, face="none", dashed=True)
    text(ax, 4.13, 3.84, "Shared ConvNeXt-Tiny")
    fill(ax, 2.55, 2.74, .26, .64, "#e3e9ec")
    text(ax, 2.68, 3.06, "Stem", rotation=90)
    text(ax, 2.68, 2.42, "4×4\ns=4")
    prev = 2.81
    xs = [3.0, 3.66, 4.32, 4.98]
    for x, (c, sp, n), col, tag in zip(xs, STAGES, stage_colors, ("S1", "S2", "S3", "S4")):
        w, h = .42, .62
        for j in (2, 1, 0):  # three stacked feature maps, filled only
            fill(ax, x + j * .045, 3.06 - h / 2 + j * .04, w, h,
                 matplotlib.colors.to_rgba(col, .25 + .2 * (2 - j)), zorder=3)
        text(ax, x + w / 2, 3.06, tag, zorder=4)
        text(ax, x + w / 2 + .04, 3.58, f"×{n}")
        text(ax, x + w / 2 + .04, 2.42, f"{sp}×{sp}\n$C$={c}")
        arrow(ax, [(prev + .01, 3.06), (x - .03, 3.06)])
        prev = x + w + .09
    arrow(ax, [(prev, 3.06), (5.5, 3.06)])
    fill(ax, 5.51, 2.55, .22, 1.02, "#e3e9ec")
    text(ax, 5.62, 3.06, "GAP+LN+FC", rotation=90)
    ax.plot([5.73, 5.86], [3.06, 3.06], color=INK, lw=LW, solid_capstyle="butt")
    ly = [3.42, 2.98, 2.54]
    ax.plot([5.86, 5.86], [ly[-1] + .1, ly[0] + .1], color=INK, lw=LW, solid_capstyle="butt")
    text(ax, 6.47, 3.86, "Logits")
    for y, col in zip(ly, colors):
        arrow(ax, [(5.85, y + .1), (5.99, y + .1)], col)
        for j in range(5):
            fill(ax, 6.01 + j * .19, y, .16, .2, matplotlib.colors.to_rgba(col, .25 + .15 * j), zorder=3)

    # (B) ConvNeXt block with its residual connection
    panel(ax, .02, 1.98, "B")
    nodes = ["DWConv\n7×7", "Layer\nNorm", "Linear\n$C$→4$C$", "GELU", "Linear\n4$C$→$C$", "Layer scale\n+ DropPath"]
    widths = [.78, .66, .76, .6, .76, 1.0]
    x, yb, h = .38, .92, .56
    lefts = []
    for label, w in zip(nodes, widths):
        box(ax, x, yb, w, h)
        text(ax, x + w / 2, yb + h / 2, label)
        lefts.append((x, w))
        x += w + .2
    for (xa, wa), (xb, _) in zip(lefts[:-1], lefts[1:]):
        arrow(ax, [(xa + wa + .01, yb + h / 2), (xb - .02, yb + h / 2)])
    arrow(ax, [(.06, yb + h / 2), (.36, yb + h / 2)])
    cx = lefts[-1][0] + lefts[-1][1] + .28
    ax.add_patch(Circle((cx, yb + h / 2), .11, facecolor="white", edgecolor=INK, lw=LW, zorder=3))
    text(ax, cx, yb + h / 2 + .005, "+", size=11, zorder=4)
    arrow(ax, [(lefts[-1][0] + lefts[-1][1] + .01, yb + h / 2), (cx - .12, yb + h / 2)])
    arrow(ax, [(.18, yb + h / 2), (.18, 1.72), (cx, 1.72), (cx, yb + h / 2 + .12)])

    # (C) training uses all three outputs; inference only the 224 output
    panel(ax, .02, .74, "C")
    for x0, label, used, formula in [
            (.45, "Training", colors,
             r"$\overline{\mathcal{L}}_{\mathrm{CE}}+5\,\mathcal{L}_{\mathrm{tail}}$"),
            (4.0, "Inference", colors[2:], r"$\hat{y}=\arg\max_k\,p_k^{(224)}$")]:
        text(ax, x0, .38, label, ha="left")
        for j, col in enumerate(used):
            fill(ax, x0 + .85 + j * .24, .27, .18, .22, col)
        start = x0 + .85 + len(used) * .24 + .02
        arrow(ax, [(start, .38), (start + .25, .38)])
        text(ax, start + .31, .38, formula, size=FS_MATH, ha="left")
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5
def paired_matrix():
    """Same matrix as analyze_revision_30epoch_main.plot_paired_deltas."""
    paired = pd.read_csv(r30.OUT / "paired_seed_tests.csv")
    comparators = ("mixed_ce", "edo_tail_split", "balanced_softmax")
    datasets = ("messidor2", "idrid", "ddr")
    metric_order = ("qwk_high", "mae_high", "severe_r2_high")
    raw = np.zeros((len(datasets) * len(comparators), len(metric_order)))
    rows = []
    for d_i, dataset in enumerate(datasets):
        for c_i, comparator in enumerate(comparators):
            rows.append((r30.DATASET_LABELS[dataset], r30.METHOD_LABELS[comparator]))
            for m_i, metric in enumerate(metric_order):
                row = paired.loc[(paired.dataset == dataset)
                                 & (paired.comparison == f"tail_only-minus-{comparator}")
                                 & (paired.metric == metric)].iloc[0]
                raw[d_i * len(comparators) + c_i, m_i] = row.mean_delta
    favorable = raw.copy()
    favorable[:, 1:] *= -1
    display = favorable / np.max(np.abs(favorable), axis=0)
    return raw, display, rows


def figure_5():
    raw, display, rows = paired_matrix()
    n_rows = len(rows)
    width_pt, cell_w, cell_h = W1 * 72, 35.0, 22.0
    left, top, bottom = 86.0, 18.0, 6.0
    height_pt = top + n_rows * cell_h + bottom
    fig = plt.figure(figsize=(W1, height_pt / 72))
    ax = fig.add_axes((left / width_pt, bottom / height_pt, 3 * cell_w / width_pt, n_rows * cell_h / height_pt))
    image = ax.pcolormesh(np.arange(4) - 0.5, np.arange(n_rows + 1) - 0.5, display, cmap="RdBu",
                          norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), edgecolors="white", linewidth=LW)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    for r in range(n_rows):
        for c in range(3):
            ink = "white" if abs(display[r, c]) > 0.6 else "black"
            ax.text(c, r, f"{raw[r, c]:+.3f}".replace("-", "−"), ha="center", va="center", fontsize=FS,
                    color=ink)
    ax.xaxis.tick_top()
    ax.set_xticks(range(3), ["ΔQWK", "ΔMAE", "Δtail"])
    ax.set_yticks(range(n_rows), [comparator for _, comparator in rows])
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    groups = [g for i, (g, _) in enumerate(rows) if i == 0 or rows[i - 1][0] != g]
    for g_i, name in enumerate(groups):  # dataset of each block of three rows, written vertically
        fig.text(7.0 / width_pt, (bottom + (n_rows - 3 * g_i - 1.5) * cell_h) / height_pt, name, rotation=90,
                 ha="center", va="center", fontsize=FS)
    cax = fig.add_axes(((left + 3 * cell_w + 6) / width_pt, bottom / height_pt, 7.0 / width_pt,
                        n_rows * cell_h / height_pt))
    bar = fig.colorbar(image, cax=cax, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=3, labelsize=FS)
    bar.set_label("Scaled effect", fontsize=FS)
    return fig


# ------------------------------------------------------------------------------------------------ Figure S1
def per_grade_values():
    """Means and SDs of analyze_revision_30epoch_main.plot_per_grade."""
    run_metrics = pd.read_csv(r30.OUT / "run_metrics.csv")
    methods = ("mixed_ce", "edo_tail_split", "balanced_softmax", "tail_only")
    out = {}
    for dataset in ("messidor2", "idrid", "ddr"):
        for method in methods:
            group = run_metrics.loc[(run_metrics.dataset == dataset) & (run_metrics.method == method)]
            out[dataset, method] = (np.array([group[f"severe_r2_high_grade{g}"].mean() for g in range(5)]),
                                    np.array([group[f"severe_r2_high_grade{g}"].std(ddof=1) for g in range(5)]))
    return methods, out


def figure_s1():
    methods, values = per_grade_values()
    grades, width = np.arange(5), 0.19
    fig, axes = plt.subplots(3, 1, figsize=(W2, 5.3), sharex=True, constrained_layout=True)
    for ax, dataset, tag in zip(axes, ("messidor2", "idrid", "ddr"), "ABC"):
        for m_i, method in enumerate(methods):
            mean, sd = values[dataset, method]
            ax.bar(grades + (m_i - 1.5) * width, mean, width, yerr=sd, color=r30.METHOD_COLORS[method],
                   linewidth=0, error_kw={"elinewidth": LW, "capsize": 2.5, "capthick": LW, "ecolor": INK},
                   label=r30.legend_label(method))
        ax.set_ylabel("Severe-tail risk")
        ax.set_ylim(0, 0.7)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        panel_title(ax, tag)
        ax.annotate(r30.DATASET_LABELS[dataset], xy=(0, 1), xycoords="axes fraction", xytext=(-12, 8),
                    textcoords="offset points", ha="left", va="bottom", fontsize=FS_LABEL)
    axes[-1].set_xticks(grades)
    axes[-1].set_xlabel("True grade")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(methods), handlelength=1.2)
    return fig


# ------------------------------------------------------------------------------------------------ Figure S2
def convergence_values():
    """Means and SDs of analyze_revision_30epoch_main.plot_convergence."""
    out = {}
    for method in r30.ours_last(r30.METHODS):
        values = []
        for seed in r30.SEEDS:
            history = pd.read_csv(r30.history_path(seed, method)).sort_values("epoch")
            values.append(history.validation_mae.to_numpy(float))
        array = np.vstack(values)
        out[method] = (array.mean(axis=0), array.std(axis=0, ddof=1))
    return out


def figure_s2():
    fig, ax = plt.subplots(figsize=(W2, 3.0), constrained_layout=True)
    epochs = np.arange(1, 31)
    for method, (avg, sd) in convergence_values().items():
        color = r30.METHOD_COLORS[method]
        ax.plot(epochs, avg, lw=LW, color=color, label=r30.legend_label(method))
        ax.fill_between(epochs, avg - sd, avg + sd, color=color, alpha=0.10, linewidth=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE")
    ax.set_xlim(1, 30)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    fig.legend(loc="outside upper center", ncol=5, handlelength=1.8)
    return fig


FIGURES = {  # output name -> builder; the order is the order of appearance
    "Figure_1": figure_1, "Figure_2": figure_2, "Figure_3": figure_3, "Figure_4": figure_4, "Figure_5": figure_5,
    "Supplementary_Figure_S1": figure_s1, "Supplementary_Figure_S2": figure_s2,
}
WIDTH_MM = {name: (85 if name == "Figure_5" else 180) for name in FIGURES}
PHOTO = {"Figure_3": 400}  # photographs: dpi of the PNG used for the TIFF (300 dpi minimum at printed size)


def build(name):
    with plt.rc_context(STYLE):
        return FIGURES[name]()


def main():
    for ext in ("pdf", "png"):
        (OUT / ext).mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        with plt.rc_context(STYLE):
            fig = FIGURES[name]()
            w_in = fig.get_size_inches()[0]
            assert abs(w_in - WIDTH_MM[name] * MM) < 1e-6, (name, w_in)  # printed width, no bbox cropping
            fig.canvas.draw()
            bb = fig.get_tightbbox(fig.canvas.get_renderer())  # nothing may stick out of the page
            w, h = fig.get_size_inches()
            assert bb.x0 > -0.005 and bb.y0 > -0.005 and bb.x1 < w + 0.005 and bb.y1 < h + 0.005, (name, bb, w, h)
            fig.savefig(OUT / "pdf" / f"{name}.pdf", dpi=PHOTO.get(name, 600))
            fig.savefig(OUT / "png" / f"{name}.png", dpi=PHOTO.get(name, 600))
            plt.close(fig)
        print("written", name)


if __name__ == "__main__":
    main()
