"""Shared figure style (cream/navy palette used across the series)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BG, INK, MUTED, GRID = "#FBF7EE", "#1F2A44", "#5B6478", "#E6DECD"
GREEN, RUST, BLUE, SAND, AMBER, PLUM = "#1E8F6E", "#C65D3B", "#2B5C9E", "#A79F8E", "#B7791F", "#7A4E8C"
DIAG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diagrams")
os.makedirs(DIAG, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "DejaVu Sans", "figure.dpi": 110,
})
# method colours used everywhere
MCOL = {"CCA": SAND, "KCCA": AMBER, "DCCA": BLUE, "DCCAE0.1": "#6FA8D6", "DCCAE1": GREEN, "DCCAE10": "#0E5A43", "Teacher": PLUM}
MNAME = {"CCA": "linear CCA", "KCCA": "kernel CCA", "DCCA": "DCCA", "DCCAE0.1": "DCCAE λ=0.1", "DCCAE1": "DCCAE λ=1",
         "DCCAE10": "DCCAE λ=10", "Teacher": "teacher (sees labels)"}


def save(fig, name):
    fig.savefig(os.path.join(DIAG, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def sheet_colors(s):
    """2-D colour code for the hidden sheet: red channel = a, blue channel = b, so every point keeps its identity across views."""
    a, b = (s[:, 0] + 1) / 2, (s[:, 1] + 1) / 2
    return np.stack([0.15 + 0.8 * a, 0.55 - 0.35 * np.abs(a - b), 0.15 + 0.8 * b], 1).clip(0, 1)


def box(ax, xy, w, h, text, fc="#FFFFFF", ec=INK, fs=10.5, lw=1.4, weight="normal", tc=INK):
    p = FancyBboxPatch((xy[0], xy[1]), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(p)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4, weight=weight, color=tc, linespacing=1.3)


def arrow(ax, p0, p1, color=INK, lw=1.6, style="-|>", rad=0.0, ls="-", ms=14):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=2, ls=ls)
    ax.add_patch(a)
