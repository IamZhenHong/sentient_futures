"""Figure 3: the measures against model size, one line per family.

A: Experiment 1, middle-band same-input similarity as % of the way from the
   shuffled-prompt floor to the tied ceiling (results/round3/round3_headline.json).
B: Experiment 2, skip/repeat KL ratio in the middle band at k = 2 and k = 4,
   with 95% bootstrap CIs over prompts (results/ci/bootstrap_ci.json).
   Below 1 = repeating a block hurts more than skipping its neighbour.
Llama's line joins the two instruction-tuned models (8B, 70B); the 8B base
model is an unconnected open marker.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from style import COL_W, FAMILY, INK, INK2, RESULTS, grid, save

PARAMS = {  # billions
    "Gemma-3-270M-it": 0.27, "Gemma-3-1B-it": 1, "Gemma-3-4B-it": 4, "Gemma-3-12B-it": 12, "Gemma-3-27B-it": 27,
    "Qwen3-1.7B": 1.7, "Qwen3-4B": 4, "Qwen3-8B": 8, "Qwen3-14B": 14, "Qwen3-32B": 32,
    "Llama-3.1-8B-Instruct": 8, "Llama-3.3-70B-Instruct": 70, "Llama-3.1-8B": 8,
}
LINES = {
    "Qwen3": ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B"],
    "Gemma 3": ["Gemma-3-270M-it", "Gemma-3-1B-it", "Gemma-3-4B-it", "Gemma-3-12B-it", "Gemma-3-27B-it"],
    "Llama 3": ["Llama-3.1-8B-Instruct", "Llama-3.3-70B-Instruct"],
}
BASE = "Llama-3.1-8B"

head = json.loads((RESULTS / "round3/round3_headline.json").read_text())
ci = json.loads((RESULTS / "ci/bootstrap_ci.json").read_text())["experiment2"]
f2t = {m: 100 * head[m]["mini1"]["floor_to_tied"] for m in PARAMS}
r = {m: {k: ci[m][f"skip_over_repeat_kl_{k}"] for k in ("k2", "k4")} for m in PARAMS}

fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, COL_W * 1.25), sharex=True, gridspec_kw={"hspace": 0.32})
xt = [0.27, 1, 4, 8, 14, 32, 70]
for ax in (a, b):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.27", "1", "4", "8", "14", "32", "70"])
    ax.set_xlim(0.2, 100)
    grid(ax)

# Panel A
for fam, ms in LINES.items():
    c = FAMILY[fam]
    x = [PARAMS[m] for m in ms]
    y = [f2t[m] for m in ms]
    a.plot(x, y, color=c, lw=1.6, marker="o", ms=4, mec="white", mew=0.6, zorder=3)
a.set_ylim(0, 100)
a.set_ylabel("Same-input similarity\n(% of the way to identical)")
a.set_title("A  Experiment 1: middle blocks stay near unrelated")
a.text(0.21, 92, "100% = a weight-tied model (ALBERT)", color=INK2, fontsize=6, va="top")
# Zoomed inset: the same data on 0-8%, where the families separate
ins = a.inset_axes([0.45, 0.2, 0.52, 0.52])
for fam, ms in LINES.items():
    ins.plot([PARAMS[m] for m in ms], [f2t[m] for m in ms], color=FAMILY[fam], lw=1.4, marker="o", ms=3.4,
             mec="white", mew=0.5, zorder=3)
ins.plot(PARAMS[BASE] * 1.12, f2t[BASE], marker="D", ms=3, mfc=FAMILY["Llama 3"], mec=FAMILY["Llama 3"], ls="none",
         zorder=4)
ins.set_xscale("log")
ins.xaxis.set_major_locator(FixedLocator(xt))
ins.xaxis.set_minor_locator(NullLocator())
ins.set_xticklabels([])
ins.set_xlim(0.2, 100)
ins.set_ylim(0, 8)
ins.set_yticks([0, 4, 8])
ins.tick_params(labelsize=6)
ins.text(0.22, 7.9, "zoom, 0-8%", fontsize=5.5, color=INK2, va="top")
grid(ins)
for fam, (x, y, ha) in {"Qwen3": (14, 7.0, "center"), "Gemma 3": (27, 1.4, "center"),
                        "Llama 3": (70, 5.4, "center")}.items():
    ins.text(x, y, fam, color=INK, fontsize=6, ha=ha, va="center")
ins.annotate("8B base", (PARAMS[BASE] * 1.12, f2t[BASE]), xytext=(1.6, 7.0), fontsize=5.5, color=INK2,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))

# Panel B
for fam, ms in LINES.items():
    c = FAMILY[fam]
    x = np.array([PARAMS[m] for m in ms])
    for k, ls, mfc in (("k2", "-", c), ("k4", (0, (3, 1.5)), "white")):
        y = np.array([r[m][k]["value"] for m in ms])
        lo = y - np.array([r[m][k]["ci95"][0] for m in ms])
        hi = np.array([r[m][k]["ci95"][1] for m in ms]) - y
        b.errorbar(x, y, yerr=[lo, hi], color=c, lw=1.3, ls=ls, marker="o", ms=3.6, mfc=mfc, mec=c, mew=0.9,
                   elinewidth=0.7, capsize=0, zorder=3)
for k, mfc in (("k2", FAMILY["Llama 3"]), ("k4", "white")):
    v = r[BASE][k]
    b.errorbar(PARAMS[BASE] * 1.12, v["value"], yerr=[[v["value"] - v["ci95"][0]], [v["ci95"][1] - v["value"]]],
               marker="D", ms=3, mfc=mfc, mec=FAMILY["Llama 3"], mew=0.9, color=FAMILY["Llama 3"], ls="none",
               elinewidth=0.7, zorder=4)
b.axhline(1, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
b.text(95, 1.03, "repeat = skip", color=INK, fontsize=6, va="bottom", ha="right")
b.set_ylim(0, 1.15)
b.set_ylabel("Skip KL / repeat KL\n(above 1: repeating works better)")
b.set_xlabel("Parameters (billions, log scale)")
b.set_title("B  Experiment 2: repeating a block loses to skipping")
handles = [Line2D([], [], color=FAMILY[f], lw=1.6, label=f) for f in FAMILY] + [
    Line2D([], [], color=INK2, lw=1.2, marker="o", ms=3.5, label="window of 2 (k = 2)"),
    Line2D([], [], color=INK2, lw=1.2, ls=(0, (3, 1.5)), marker="o", ms=3.5, mfc="white", label="window of 4 (k = 4)"),
    Line2D([], [], color=FAMILY["Llama 3"], ls="none", marker="D", ms=3, label="Llama 3 8B base"),
]
b.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.2), columnspacing=1.2,
         handlelength=2.4)
save(fig, "fig3_scale")
