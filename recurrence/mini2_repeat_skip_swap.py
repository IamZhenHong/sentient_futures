"""Mini 2: can one block stand in for its neighbour?

For each window starting at block l, the window's blocks are replaced and the
rest of the model runs unchanged:

  k = 2 (A = l, B = l+1):  repeat [A, A]   skip [A]   swap [B, A]
  k = 4 (l .. l+3):        repeat4 [l]*4   skip4 [l]

Each manipulation is graded against the unmodified run (ceiling) and against
a random perturbation of the same size at the window's end (floor): every
position of the normal window-end residual is pushed in a random direction
by the same distance the manipulation moved it.

The key number is repeat versus skip: if A substituting for B beats removing
B, A is doing B's job rather than B being dispensable.
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DEV, RESULTS, QwenBackend, prompts_file

N_PROMPTS = 500
VARIANTS_K2 = ["repeat", "skip", "swap", "random_repeat", "random_skip"]
VARIANTS_K4 = ["repeat4", "skip4", "random_repeat4", "random_skip4"]


def random_like_displacement(normal, moved, gen):
    """``normal`` plus random directions with the per-position size of ``moved - normal``."""
    dist = (moved.float() - normal.float()).norm(dim=-1, keepdim=True)
    noise = torch.randn(normal.shape, generator=gen, device=normal.device)
    noise = noise / noise.norm(dim=-1, keepdim=True) * dist
    return (normal.float() + noise).to(normal.dtype)


@torch.no_grad()
def window_variants(backend, trace, l, k, gen):
    """Window-end residuals for each manipulation of blocks l..l+k-1."""
    s = trace.states[l]
    normal_end = trace.states[l + k]
    run = lambda blocks: _run(backend, trace, blocks, s)
    if k == 2:
        out = {"repeat": run([l, l]), "skip": run([l]), "swap": run([l + 1, l])}
        out["random_repeat"] = random_like_displacement(normal_end, out["repeat"], gen)
        out["random_skip"] = random_like_displacement(normal_end, out["skip"], gen)
    else:
        out = {"repeat4": run([l] * k), "skip4": run([l])}
        out["random_repeat4"] = random_like_displacement(normal_end, out["repeat4"], gen)
        out["random_skip4"] = random_like_displacement(normal_end, out["skip4"], gen)
    return out


def _run(backend, trace, blocks, hidden):
    for b in blocks:
        hidden = backend.run_block(trace, b, hidden)
    return hidden


@torch.no_grad()
def finish(backend, trace, start, hidden, pos):
    """Run the unmodified blocks ``start..n-1`` on a batch of residuals and
    return log-probs at the answer position."""
    for b in range(start, backend.n_layers):
        hidden = backend.run_block(trace, b, hidden)
    return torch.log_softmax(backend.logits(hidden[:, pos]).float(), dim=-1)


def main():
    backend = QwenBackend()
    prompts = json.loads(prompts_file().read_text())[: int(sys.argv[1]) if len(sys.argv) > 1 else N_PROMPTS]
    run(backend, prompts, RESULTS / "mini2")


def run(backend, prompts, out):
    n = backend.n_layers
    print(f"Mini 2 on {backend.name}: {len(prompts)} prompts, {n} blocks")
    variants = VARIANTS_K2 + VARIANTS_K4
    metrics = {m: np.full((len(variants), n, len(prompts)), np.nan) for m in ("kl", "correct", "cos_window", "answer_logprob_drop")}
    base_correct = np.zeros(len(prompts))
    gen = torch.Generator(device=DEV).manual_seed(0)
    t0 = time.time()

    for p, item in enumerate(prompts):
        ids, pos = backend.encode(item)
        trace = backend.capture(ids)
        base = torch.log_softmax(backend.logits(trace.states[-1][:, pos]).float(), dim=-1)[0]
        ans = item["answer_id"]
        base_correct[p] = float(base.argmax() == ans)
        for k, names in ((2, VARIANTS_K2), (4, VARIANTS_K4)):
            for l in range(n - k + 1):
                ends = window_variants(backend, trace, l, k, gen)
                batch = torch.cat([ends[v] for v in names], dim=0)
                logp = finish(backend, trace, l + k, batch, pos)
                kl = (base.exp() * (base - logp)).sum(-1)
                normal_end = trace.states[l + k][0, pos].float()
                cos = torch.nn.functional.cosine_similarity(batch[:, pos].float(), normal_end[None], dim=-1)
                for i, v in enumerate(names):
                    j = variants.index(v)
                    metrics["kl"][j, l, p] = kl[i].item()
                    metrics["correct"][j, l, p] = float(logp[i].argmax() == ans)
                    metrics["cos_window"][j, l, p] = cos[i].item()
                    metrics["answer_logprob_drop"][j, l, p] = (base[ans] - logp[i, ans]).item()
        if p % 50 == 0:
            print(f"  {p}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)

    mean = {m: np.nanmean(v, axis=2) for m, v in metrics.items()}  # [variant, l]
    third = n // 3
    middle = slice(third, 2 * third)
    summary = {"n_prompts": len(prompts), "base_accuracy": float(base_correct.mean()), "variants": variants}
    for v in variants:
        j = variants.index(v)
        summary[v] = {
            "middle_kl": float(np.nanmean(mean["kl"][j, middle])),
            "middle_accuracy": float(np.nanmean(mean["correct"][j, middle])),
            "first_window_kl": float(mean["kl"][j, 0]),
            "last_window_kl": float(mean["kl"][j][~np.isnan(mean["kl"][j])][-1]),
        }
        print(f"{v:15} middle KL={summary[v]['middle_kl']:.3f} acc={summary[v]['middle_accuracy']:.2f} "
              f"first KL={summary[v]['first_window_kl']:.3f} last KL={summary[v]['last_window_kl']:.3f}")
    for a, b in (("repeat", "skip"), ("repeat4", "skip4")):
        r = mean["kl"][variants.index(b)] / mean["kl"][variants.index(a)]
        summary[f"{b}_over_{a}_kl_ratio_by_layer"] = [float(x) for x in r]
        summary[f"{b}_over_{a}_kl_ratio_middle"] = float(np.nanmean(mean["kl"][variants.index(b), middle]) / np.nanmean(mean["kl"][variants.index(a), middle]))
        print(f"{b}/{a} middle KL ratio = {summary[f'{b}_over_{a}_kl_ratio_middle']:.2f}")

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "mini2_arrays.npz", variants=np.array(variants), base_correct=base_correct, **metrics)
    (out / "mini2_summary.json").write_text(json.dumps(summary, indent=1))
    plot(mean, variants, summary, out, n, backend.name)
    return summary


def plot(mean, variants, summary, out, n, model_name):
    style = {
        "repeat": ("tab:blue", "-"), "skip": ("tab:red", "-"), "swap": ("tab:green", "-"),
        "random_repeat": ("tab:blue", ":"), "random_skip": ("tab:red", ":"),
        "repeat4": ("tab:blue", "-"), "skip4": ("tab:red", "-"),
        "random_repeat4": ("tab:blue", ":"), "random_skip4": ("tab:red", ":"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, names, title in (
        (axes[0], VARIANTS_K2, "k=2: replace blocks l, l+1"),
        (axes[1], VARIANTS_K4, "k=4: replace blocks l..l+3"),
    ):
        for v in names:
            y = mean["kl"][variants.index(v)]
            c, ls = style[v]
            ax.plot(np.arange(n), y, color=c, ls=ls, label=v.replace("_", " "))
        ax.set_yscale("log")
        ax.set_xlabel("window start l")
        ax.set_ylabel("KL(normal || manipulated), answer position")
        ax.set_title(f"{model_name} Mini 2, {title}", fontsize=10)
        ax.legend(fontsize=8)
    ax = axes[2]
    for v in ("repeat", "skip", "swap"):
        c, ls = style[v]
        ax.plot(np.arange(n), mean["correct"][variants.index(v)], color=c, ls=ls, label=v)
    ax.axhline(summary["base_accuracy"], color="k", lw=0.8, label="unmodified")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("window start l")
    ax.set_ylabel("top-1 accuracy")
    ax.set_title("k=2 accuracy", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mini2_curves.png", dpi=140)


if __name__ == "__main__":
    main()
