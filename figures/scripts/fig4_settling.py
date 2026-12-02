"""Figure 4: how the answer forms, in an ordinary stack and in a looped model.

Median KL divergence (nats) between the readout at each step and the model's
final next-token distribution, by difficulty group (terciles of the model's
own final answer log-probability among correct prompts; "wrong" = prompts it
answered incorrectly).
A: Qwen3-4B, J-lens readout of the residual stream after each block, against
   fraction of depth (results/round2/qwen3-4b/trajectory/trajectory_arrays.npz,
   jlens_kl; 1,000 correct + 500 wrong prompts).
B: Huginn-0125, its own output head after each iteration of the looped core
   (results/round2/huginn-0125/trajectory/trajectory_arrays.npz, exit_kl;
   778 correct + 478 wrong prompts, 64 iterations).
The final point of each trajectory is the final distribution itself (KL = 0
by definition) and is not drawn; the y-axis is logarithmic.
"""
import matplotlib.pyplot as plt
import numpy as np

from style import COL_W, INK, INK2, ORDINAL3, RESULTS, grid, save

GROUPS = ("easy", "hard", "wrong")


def groups(z):
    c = z["correct"].astype(bool)
    lp = z["final_answer_logprob"]
    q1, q2 = np.quantile(lp[c], [1 / 3, 2 / 3])
    return {"easy": c & (lp >= q2), "hard": c & (lp < q1), "wrong": ~c}


qwen = np.load(RESULTS / "round2/qwen3-4b/trajectory/trajectory_arrays.npz")
hug = np.load(RESULTS / "round2/huginn-0125/trajectory/trajectory_arrays.npz")

fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, COL_W * 0.62), sharey=True, gridspec_kw={"wspace": 0.12})
for ax in (a, b):
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 60)
    grid(ax)

# A: Qwen3-4B
K, g = qwen["jlens_kl"], groups(qwen)
n = K.shape[1] - 1  # 36 blocks; index 0 = embedding output
x = np.arange(n + 1) / n
for name, col in zip(GROUPS, ORDINAL3):
    m = np.median(K[g[name]], 0)
    a.plot(x[:-1], m[:-1], color=col, lw=1.6)
    print(f"Qwen3-4B {name}: n={g[name].sum()}, median KL at 50% depth {m[n // 2]:.2f}, at 80% {m[int(0.8 * n)]:.2f}")
a.set_xlim(0, 1)
a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
a.set_xlabel("Depth (% of blocks)")
a.set_ylabel("Distance from final output\n(median KL, nats)")
a.set_title("A  Qwen3-4B (ordinary)")
a.axvspan(0.65, 0.72, color="#efefef", zorder=0, lw=0)
a.text(0.685, 3e-5, "abrupt\ndrop", color=INK2, fontsize=6, ha="center", va="center")

# B: Huginn
K, g = hug["exit_kl"], groups(hug)
it = np.arange(K.shape[1])
for name, col in zip(GROUPS, ORDINAL3):
    m = np.median(K[g[name]], 0)
    b.plot(it[:-1], m[:-1], color=col, lw=1.6)
    print(f"Huginn {name}: n={g[name].sum()}, median KL at iterations 1-5 {np.round(m[1:6], 3)}")
b.set_xlim(0, 64)
b.set_xticks([0, 16, 32, 48, 64])
b.set_xlabel("Iteration of the looped block")
b.set_title("B  Huginn (looped)")
b.text(20, 0.3, "smooth approach to\na fixed point", color=INK2, fontsize=6, va="center")

# Direct labels (panel A, right end before the last block), plus a legend for the group order
for name, (xl, yl) in {"wrong": (0.84, 22), "hard": (0.8, 1.5), "easy": (0.84, 0.025)}.items():
    a.text(xl, yl, name, color=INK, fontsize=6, ha="center", va="center")
handles = [plt.Line2D([], [], color=c, lw=1.6, label=l) for l, c in
           zip(("easy", "hard", "wrong answer"), ORDINAL3)]
fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), title="Prompts (by the model's own confidence)",
           title_fontsize=6.5)
save(fig, "fig4_settling")
