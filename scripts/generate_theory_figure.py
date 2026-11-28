"""Numerical illustration of the population analysis of the tail guard.

Solves the single-view population objective
    -sum_y eta_y log p_y + lambda * sum_k a_k p_k
in closed form (p_k = eta_k / (nu + lambda a_k)) for two illustrative grade
posteriors and plots the severe-tail risk, the calibration distortion and the
optimal predictive distributions against the bounds stated in the manuscript.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "earlier_manuscript"  # code release: was the earlier manuscript folder
K = 5
LAMBDA_USED = 5.0
COST = np.array([[float(abs(k - y) >= 2) for k in range(K)] for y in range(K)])
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8a85"
INK, MUTED = "#2b2b29", "#6b6b66"
SCENARIOS = {
    "Adjacent ambiguity": (np.array([0.03, 0.50, 0.41, 0.03, 0.03]), BLUE),
    "Non-adjacent ambiguity": (np.array([0.05, 0.05, 0.50, 0.05, 0.35]), ORANGE),
}
# Scenarios differ by line style as well as color so print copies stay legible.
LINESTYLE = {"Adjacent ambiguity": "-", "Non-adjacent ambiguity": "--"}
TICK, LABEL, LEGEND = 10, 11, 9.5


def tail_optimum(eta: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    a = COST.T @ eta
    if lam == 0.0:
        return eta.copy(), a
    lower = -lam * a.min()
    nu = brentq(lambda v: np.sum(eta / (v + lam * a)) - 1.0, lower + 1e-12, 2.0 + lam)
    return eta / (nu + lam * a), a


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelcolor=INK, labelsize=TICK)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    lams = np.logspace(-2, 2.3, 240)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), constrained_layout=True)

    ax = axes[0]
    for name, (eta, color) in SCENARIOS.items():
        tails = [tail_optimum(eta, lam)[0] @ tail_optimum(eta, lam)[1] for lam in lams]
        a = COST.T @ eta
        mass_min = eta[np.isclose(a, a.min())].sum()
        bound = np.minimum(a.min() + (1.0 - mass_min) / lams, eta @ a)
        ax.plot(lams, tails, color=color, linewidth=2, linestyle=LINESTYLE[name], label=name.split()[0])
        ax.plot(lams, bound, color=color, linewidth=1.1, linestyle=":")
        ax.axhline(a.min(), color=color, linewidth=0.9, linestyle="-.", alpha=0.8)
    ax.axvline(LAMBDA_USED, color=GRAY, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$", color=INK, fontsize=LABEL)
    ax.set_ylabel(r"Severe-tail risk $T(\lambda)$", color=INK, fontsize=LABEL)
    ax.set_title("(a)", fontsize=LABEL, color=INK, loc="left", fontweight="bold")
    style(ax)
    ax.legend(frameon=False, fontsize=LEGEND, labelcolor=INK, loc="center left", bbox_to_anchor=(0.0, 0.55))

    ax = axes[1]
    for name, (eta, color) in SCENARIOS.items():
        kls, bounds = [], []
        for lam in lams:
            p, a = tail_optimum(eta, lam)
            kls.append(np.sum(eta * np.log(eta / p)))
            bounds.append(lam * (eta @ a - p @ a))
        ax.plot(lams, kls, color=color, linewidth=2, linestyle=LINESTYLE[name], label=name.split()[0])
        ax.plot(lams, bounds, color=color, linewidth=1.1, linestyle=":")
    ax.axvline(LAMBDA_USED, color=GRAY, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 5)
    ax.set_xlabel(r"$\lambda$", color=INK, fontsize=LABEL)
    ax.set_ylabel(r"$\mathrm{KL}(\eta\,\|\,p^{\star}_{\lambda})$", color=INK, fontsize=LABEL)
    ax.set_title("(b)", fontsize=LABEL, color=INK, loc="left", fontweight="bold")
    style(ax)
    ax.legend(frameon=False, fontsize=LEGEND, labelcolor=INK, loc="lower right")

    ax = axes[2]
    eta, _ = SCENARIOS["Non-adjacent ambiguity"]
    grades = np.arange(K)
    width = 0.26
    series = [
        (r"$\eta$ (true posterior)", eta, GRAY),
        (r"$p^{\star}_{\lambda}$, $\lambda=5$", tail_optimum(eta, 5.0)[0], BLUE),
        (r"$p^{\star}_{\lambda}$, $\lambda=50$", tail_optimum(eta, 50.0)[0], ORANGE),
    ]
    for offset, (label, values, color) in zip((-width, 0.0, width), series):
        ax.bar(grades + offset, values, width=width - 0.03, color=color, label=label)
    ax.set_xticks(grades)
    ax.set_xlabel("Grade $k$", color=INK, fontsize=LABEL)
    ax.set_ylabel("Probability", color=INK, fontsize=LABEL)
    ax.set_title("(c)", fontsize=LABEL, color=INK, loc="left", fontweight="bold")
    style(ax)
    ax.legend(frameon=False, fontsize=LEGEND, labelcolor=INK, loc="upper left")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("jpg", "pdf", "png"):
        (FIG_DIR / ext).mkdir(parents=True, exist_ok=True)
        extra = {"pil_kwargs": {"quality": 95, "subsampling": 0}} if ext == "jpg" else {}
        fig.savefig(FIG_DIR / ext / f"fig2_tail_theory.{ext}", dpi=300, facecolor="white", **extra)
    for name, (eta, _) in SCENARIOS.items():
        p5, a = tail_optimum(eta, 5.0)
        print(name, "a=", a.round(3), "abar=", round(eta @ a, 4), "T(5)=", round(p5 @ a, 4),
              "KL(5)=", round(float(np.sum(eta * np.log(eta / p5))), 4), "p*(5)=", p5.round(3))


if __name__ == "__main__":
    main()
