"""Shared figure style for the paper (Neuroscience of Consciousness).

Single-column width (88 mm), one sans font (Arial) everywhere, recessive axes,
and a colourblind-safe palette checked with the dataviz validator:
families take categorical slots 1-3 (all-pairs CVD dE >= 12.6), ordered groups
take a one-hue blue ramp (ordinal check passed). Orange and aqua sit below 3:1
contrast on white, so every family line is also labelled directly.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

COL_W = 88 / 25.4  # single journal column, inches

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

FAMILY = {"Qwen3": "#257de0", "Gemma 3": "#f47230", "Llama 3": "#00b894"}
ORDINAL3 = ["#84b9f3", "#2370cd", "#0e3d7e"]  # easy, hard, wrong (light -> dark)
SEQ_CMAP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "text.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed TrueType so text stays editable
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT / f"{name}.pdf", OUT / f"{name}.png")
