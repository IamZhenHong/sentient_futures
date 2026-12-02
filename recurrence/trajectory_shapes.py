"""How each model approaches its answer: Qwen3 4B/8B/14B and Llama-3.1-8B
(J-lens), ALBERT (its own head, 12 passes) and the looped Huginn-0125 (its own
exit after t iterations). numpy/matplotlib only; runs on the Mac from the saved
trajectory arrays.

Per model, on the prompts it answers correctly:
* settling step (first step from which the final answer stays top-1);
* where the population's top-1 share crosses 10% and 60%;
* during the approach (steps up to the KL-settling step, KL <= 0.5 from then on):
  the fraction of steps where KL to the final prediction shrinks;
* turning cosine of consecutive updates before and after settling, and the
  relative step size over the last 10% of steps;
* un-settling: the answer was top-1 earlier and lost it again before settling.

Writes results/round2/trajectory_shapes.json and trajectory_shapes.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R2 = Path(__file__).resolve().parent.parent / "results" / "round2"
MODELS = {  # label: (arrays, readout)
    "Qwen3-4B": ("qwen3-4b/trajectory/trajectory_arrays.npz", "jlens"),
    "Qwen3-8B": ("qwen3-8b/trajectory/trajectory_arrays.npz", "jlens"),
    "Qwen3-14B": ("qwen3-14b/trajectory/trajectory_arrays.npz", "jlens"),
    "Llama-3.1-8B": ("llama-3.1-8b/trajectory/trajectory_arrays.npz", "jlens"),
    "ALBERT (tied)": ("qwen3-4b/trajectory/albert_trajectory_arrays.npz", "logit"),
    "Huginn-0125 (looped)": ("huginn-0125/trajectory/trajectory_arrays.npz", "exit"),
}
# Categorical slots 1-5 of the dataviz reference palette (validated, light mode).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GROUP_COLORS = {"easy": "#86b6ef", "medium": "#3987e5", "hard": "#184f95", "wrong": "#eb6834"}
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e6e5e0"


def settle(ok):
    bad = np.nonzero(~np.asarray(ok, bool))[0]
    return int(bad[-1] + 1) if len(bad) else 0


def load(path, readout):
    z = np.load(R2 / path)
    c = z["correct"]
    return {"kl": z[f"{readout}_kl"][c], "rank": z[f"{readout}_rank"][c], "turn": z["turn"][c],
            "step": z["step"][c], "lp": z["final_answer_logprob"][c],
            "kl_wrong": z[f"{readout}_kl"][~c], "rank_wrong": z[f"{readout}_rank"][~c]}


def shape(d):
    kl, rk, tu, st = d["kl"], d["rank"], d["turn"], d["step"]
    n = kl.shape[1] - 1
    s1 = np.array([settle(r == 0) for r in rk])
    sk = np.array([settle(k <= 0.5) for k in kl])
    top = (rk == 0).mean(0)
    mono, before, after, unset = [], [], [], []
    for i in range(len(kl)):
        s = max(sk[i], 1)
        mono.append(np.mean(np.diff(kl[i][: s + 1]) <= 0))
        unset.append(bool(np.any(rk[i][: max(s1[i] - 1, 0)] == 0)))
        # turn[j] is the cosine between updates j and j+1 (update j moves state j to j+1)
        if s1[i] >= 3:
            before.append(np.nanmean(tu[i][: s1[i] - 1]))
        if s1[i] < n - 2:
            after.append(np.nanmean(tu[i][s1[i]:]))
    return {"depth": n, "n_correct": int(len(kl)),
            "settle_median": float(np.median(s1)), "settle_mean": float(np.mean(s1)),
            "settle_median_frac": float(np.median(s1) / n),
            "top1_10pct_at": int(np.argmax(top >= 0.1)), "top1_60pct_at": int(np.argmax(top >= 0.6)),
            "kl_shrinks_frac_in_approach": float(np.mean(mono)),
            "turn_before_settle": float(np.mean(before)), "turn_after_settle": float(np.mean(after)),
            "final_rel_step": float(np.median(st[:, -max(1, n // 10):])),
            "unsettle_frac": float(np.mean(unset))}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    data = {k: load(*v) for k, v in MODELS.items()}
    out = {k: shape(d) for k, d in data.items()}
    hu = data["Huginn-0125 (looped)"]
    out["Huginn-0125 (looped)"]["turn_steps_3_16"] = float(np.nanmean(hu["turn"][:, 2:15]))
    out["Huginn-0125 (looped)"]["turn_steps_32_on"] = float(np.nanmean(hu["turn"][:, 31:]))
    out["Huginn-0125 (looped)"]["median_kl_steps_0_8"] = np.median(hu["kl"], 0)[:9].round(3).tolist()
    out["Huginn-0125 (looped)"]["top1_frac_steps_0_8"] = (hu["rank"] == 0).mean(0)[:9].round(3).tolist()
    (R2 / "trajectory_shapes.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:22s} " + "  ".join(f"{a} {b:.2f}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items() if not isinstance(b, list)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("#fcfcfb")
    ff = [k for k in MODELS if not k.startswith("Huginn")]
    for (ax, key) in ((axes[0, 0], "top1"), (axes[1, 0], "kl")):
        ax.set_facecolor("#fcfcfb")
        for k, c in zip(ff, COLORS):
            d = data[k]
            n = d["kl"].shape[1] - 1
            x = np.arange(n + 1) / n
            y = (d["rank"] == 0).mean(0) if key == "top1" else np.median(d["kl"], 0) + 1e-3
            ax.plot(x, y, color=c, lw=2, label=k)
        if key == "kl":
            ax.set_yscale("log")
    style(axes[0, 0], "Answer is top-1 (share of correct prompts)", "depth (fraction of layers or passes)", "share")
    style(axes[1, 0], "Distance to the final prediction (median KL, log scale)", "depth (fraction of layers or passes)", "KL, nats")
    axes[0, 0].set_xlim(0, 1.0)
    axes[1, 0].set_xlim(0, 1.0)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")

    # Huginn by difficulty, over iterations
    lp = hu["lp"]
    q1, q2 = np.quantile(lp, [1 / 3, 2 / 3])
    groups = {"easy": lp >= q2, "medium": (lp >= q1) & (lp < q2), "hard": lp < q1}
    T = 24
    x = np.arange(T + 1)
    for ax, key in ((axes[0, 1], "top1"), (axes[1, 1], "kl")):
        ax.set_facecolor("#fcfcfb")
        for g, m in groups.items():
            y = (hu["rank"][m] == 0).mean(0)[: T + 1] if key == "top1" else np.median(hu["kl"][m], 0)[: T + 1] + 1e-3
            ax.plot(x, y, color=GROUP_COLORS[g], lw=2, label=f"{g} (correct)")
        y = (hu["rank_wrong"] == 0).mean(0)[: T + 1] if key == "top1" else np.median(hu["kl_wrong"], 0)[: T + 1] + 1e-3
        ax.plot(x, y, color=GROUP_COLORS["wrong"], lw=2, label="wrong (its own final answer)")
        if key == "kl":
            ax.set_yscale("log")
    style(axes[0, 1], "Huginn-0125: final answer is top-1, by difficulty", "iterations of the recurrent block (of 64)", "share")
    style(axes[1, 1], "Huginn-0125: distance to the final prediction", "iterations of the recurrent block (of 64)", "median KL, nats")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Feedforward stacks commit late and abruptly; the looped decoder converges from the first iterations",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(R2 / "trajectory_shapes.png", dpi=130, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
