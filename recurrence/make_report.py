"""Overview figure and headline numbers across all minis (runs on the Mac or
the pod; reads only files in results/)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_npz(path):
    return dict(np.load(path, allow_pickle=True)) if path.exists() else None


def offset_profile(H):
    n = H.shape[0]
    return np.array([np.mean(np.diagonal(H, k)) for k in range(1, n)])


def main():
    m1 = load_npz(RESULTS / "mini1" / "mini1_arrays.npz")
    m2 = load_npz(RESULTS / "mini2" / "mini2_arrays.npz")
    m3 = load_npz(RESULTS / "mini3" / "mini3_mini1_arrays.npz")
    m3b = load_npz(RESULTS / "mini3" / "mini2_albert" / "mini2_arrays.npz")
    m4 = load_npz(RESULTS / "mini4" / "mini4_arrays.npz")
    rw = load_npz(RESULTS / "mini1" / "raw_weight_arrays.npz")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    ax = axes[0, 0]
    if m1:
        im = ax.imshow(m1["H_concept"], cmap="magma", vmin=-0.2, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Mini 1 (Qwen3-4B): same-input update cosine,\nJ-lens concept space", fontsize=10)
        ax.set_xlabel("block l'")
        ax.set_ylabel("block l")

    ax = axes[0, 1]
    if m1:
        for key, label, ls in (("H_concept", "Qwen same input, concept", "-"), ("H_raw", "Qwen same input, raw", "--"),
                               ("H_concept_shuffled", "Qwen shuffled prompts, concept", ":"),
                               ("H_natural_raw", "Qwen own inputs, raw", "-.")):
            prof = offset_profile(m1[key])
            ax.plot(np.arange(1, len(prof) + 1) / (len(prof) + 1), prof, ls=ls, label=label)
    if m3:
        for key, label in (("H_raw", "ALBERT same input, raw (= 1)"), ("H_natural_raw", "ALBERT own inputs, raw")):
            prof = offset_profile(m3[key])
            ax.plot(np.arange(1, len(prof) + 1) / (len(prof) + 1), prof, marker="o", ms=3, label=label)
    ax.set_xlabel("layer separation / depth")
    ax.set_ylabel("mean update cosine")
    ax.set_title("Mini 1 + 3: similarity vs layer separation", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    if rw:
        for k in ("OV", "QK", "MLP"):
            ax.plot(np.arange(1, rw[k].shape[0]), offset_profile(rw[k]), label=f"raw weights {k}")
    if m1:
        ax.plot(np.arange(1, m1["H_raw"].shape[0]), offset_profile(m1["H_raw"]), "k--", label="Mini 1 raw updates")
    ax.set_xlabel("layer separation")
    ax.set_ylabel("mean cosine")
    ax.set_title("Raw-weight baseline vs update similarity (Qwen3-4B)", fontsize=10)
    ax.legend(fontsize=7)

    for ax, data, name in ((axes[1, 0], m2, "Qwen3-4B"), (axes[1, 1], m3b, "ALBERT (tied)")):
        if not data:
            continue
        variants = list(data["variants"])
        kl = np.nanmean(data["kl"], axis=2)
        n = kl.shape[1]
        x = np.arange(n) / n
        for v, c, ls in (("repeat", "tab:blue", "-"), ("skip", "tab:red", "-"), ("swap", "tab:green", "-"),
                         ("random_repeat", "tab:blue", ":"), ("random_skip", "tab:red", ":")):
            y = kl[variants.index(v)]
            ax.plot(x, np.where(y > 0, y, np.nan), color=c, ls=ls, label=v.replace("_", " "))
        ax.set_yscale("log")
        ax.set_xlabel("window start / depth")
        ax.set_ylabel("KL(normal || manipulated)")
        ax.set_title(f"Mini 2 ({name}), k=2 window", fontsize=10)
        ax.legend(fontsize=7)

    ax = axes[1, 2]
    if m4:
        im = ax.imshow(m4["all_concept_frob"], cmap="magma", vmin=-0.2, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Mini 4 (Qwen3-4B): one-step update Jacobians,\nconcept coordinates, Frobenius cosine", fontsize=10)
        ax.set_xlabel("block l'")
        ax.set_ylabel("block l")
    fig.tight_layout()
    fig.savefig(RESULTS / "overview.png", dpi=120)
    print("saved", RESULTS / "overview.png")

    headline = {}
    for name, path in (("mini1", "mini1/mini1_summary.json"), ("raw_weights", "mini1/raw_weight_summary.json"),
                       ("mini2", "mini2/mini2_summary.json"), ("mini3_mini1", "mini3/mini3_mini1_summary.json"),
                       ("mini3_mini2", "mini3/mini2_albert/mini2_summary.json"), ("mini4", "mini4/mini4_summary.json")):
        p = RESULTS / path
        if p.exists():
            headline[name] = json.loads(p.read_text())
    (RESULTS / "headline.json").write_text(json.dumps(headline, indent=1))


if __name__ == "__main__":
    main()
