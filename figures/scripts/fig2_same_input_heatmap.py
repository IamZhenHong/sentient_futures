"""Figure 2: same-input similarity (Experiment 1), Qwen3-4B next to ALBERT.

Qwen3-4B: concept-space (J-lens) cosine between two blocks' updates on the
same input, each pair averaged over both blocks' natural inputs and 1,000
prompts (results/mini1/mini1_arrays.npz, H_concept). ALBERT has no J-lens, so
its panel is the raw-space version (results/mini3/mini3_mini1_arrays.npz,
H_raw), which is 1 by construction because every pass uses the same weights.
Shared colour scale 0 to 1; values below 0 are drawn at 0.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from style import COL_W, INK, INK2, RESULTS, save, seq_cmap

qwen = np.load(RESULTS / "mini1/mini1_arrays.npz")["H_concept"]
albert = np.load(RESULTS / "mini3/mini3_mini1_arrays.npz")["H_raw"]
n = qwen.shape[0]
mid = (n // 3, 2 * n // 3 - 1)  # middle third: blocks 12-23
off = ~np.eye(n, dtype=bool)
print(f"Qwen3-4B min {qwen.min():.3f}, middle-band mean {qwen[mid[0]:mid[1] + 1, mid[0]:mid[1] + 1][off[:12, :12]].mean():.3f}; "
      f"ALBERT off-diagonal range {albert[~np.eye(12, dtype=bool)].min():.4f}-{albert.max():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(COL_W, COL_W * 0.52), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.35})
cmap = seq_cmap()
for ax, H, title, sub in (
    (axes[0], qwen, "A  Qwen3-4B", "36 separate blocks"),
    (axes[1], albert, "B  ALBERT", "1 block applied 12 times"),
):
    im = ax.imshow(np.clip(H, 0, 1), cmap=cmap, vmin=0, vmax=1, origin="upper", interpolation="nearest")
    k = H.shape[0]
    ax.set_title(title, pad=10)
    ax.text(0, 1.015, sub, transform=ax.transAxes, color=INK2, fontsize=6.5, va="bottom")
    ticks = [0, k // 2, k - 1] if k > 12 else [0, 5, 11]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("Block")
    ax.set_ylabel("Block")
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].add_patch(Rectangle((mid[0] - 0.5, mid[0] - 0.5), mid[1] - mid[0] + 1, mid[1] - mid[0] + 1,
                            fill=False, ec=INK, lw=0.7, ls=(0, (2, 1.5))))
axes[0].text(mid[1] + 1.2, mid[0] - 1, "middle\nthird", color=INK, fontsize=6, va="bottom", ha="left")

cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03, ticks=[0, 0.5, 1])
cb.outline.set_visible(False)
cb.ax.tick_params(length=2, width=0.5)
cb.set_label("Update similarity (cosine)", fontsize=6.5)
save(fig, "fig2_same_input_heatmap")
