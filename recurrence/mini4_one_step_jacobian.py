"""Mini 4: one-step Jacobians in J-lens concept coordinates.

For each block l, A_l = E[d s_{l+1} / d s_l] is estimated with the jlens
estimator (one-hot cotangent at every valid target position, gradient
averaged over valid source positions) on WikiText prompts, the distribution
the J-lens itself was fitted on. The identity carried by the residual
connection is shared by every block, so comparisons use the update Jacobian
U_l = A_l - I.

Blocks are compared by the Frobenius cosine of U_l in raw residual
coordinates (a basis every block shares) and in concept coordinates, where
the output side is read through the J-lens concept map P_m = K^{1/2} J_m
that Mini 1 uses. As in Mini 1, each pair shares one readout:
H[l, l'] = (cos(P_l U_l, P_l U_l') + cos(P_l' U_l, P_l' U_l')) / 2, so a
change of lens with depth cannot by itself make blocks look different. The
top-k singular subspaces of U_l give which directions each block reads from
and writes to. Split-half reliability is reported from even and odd prompts.

A concept-to-concept transition P_l U_l P_{l-1}^+ was tried first and
dropped: P is badly conditioned (smallest/largest singular value ~1e-7 in
early layers), so the pseudo-inverse is dominated by directions the lens
barely reads (none of its energy fell on the top 256 input concept
directions) and its similarities swing with the inversion cutoff.
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from jlens.examples import load_wikitext_prompts
from jlens.fitting import valid_position_mask

from common import RESULTS, capture, load
from mini1_layer_similarity import band_stats, concept_maps, heatmap

N_PROMPTS = 64
MAX_SEQ_LEN = 128
DIM_BATCH = 128
TOP_K = 64


def update_output(layer, x, block_kwargs):
    """The block's update f(x) = attn + MLP outputs, with grad. Differentiating
    f rather than x + f keeps the identity (which bf16 rounds at ~2^-7) out of
    the gradient, so small update-Jacobian entries survive."""
    parts = []
    grab = lambda module, args, output: parts.append(output if torch.is_tensor(output) else output[0])
    handles = [layer.self_attn.register_forward_hook(grab), layer.mlp.register_forward_hook(grab)]
    try:
        layer(x, **block_kwargs)
    finally:
        for h in handles:
            h.remove()
    return parts[0] + parts[1]


def one_step_jacobians(model, prompts):
    """Sum over prompts of each block's update Jacobian U_l, kept separately for
    even and odd prompts. Returns ``[2, n, d, d]`` fp32 sums and counts."""
    n, d = model.n_layers, model.d_model
    sums = torch.zeros(2, n, d, d)
    counts = [0, 0]
    t0 = time.time()
    for i, text in enumerate(prompts):
        ids = model.encode(text, max_length=MAX_SEQ_LEN)
        T = ids.shape[1]
        valid = valid_position_mask(T).nonzero(as_tuple=True)[0].cuda()
        trace = capture(model, ids)
        for l in range(n):
            x = trace.states[l].detach().expand(DIM_BATCH, T, d).clone().requires_grad_(True)
            with torch.enable_grad():
                f = update_output(model.layers[l], x, trace.block_kwargs)
                cot = torch.zeros_like(f)
                b_idx = torch.arange(DIM_BATCH, device=f.device)
                for start in range(0, d, DIM_BATCH):
                    m = min(DIM_BATCH, d - start)
                    cot.zero_()
                    cot[b_idx[:m, None], valid[None, :], start + b_idx[:m, None]] = 1.0
                    (g,) = torch.autograd.grad(f, x, cot, retain_graph=start + DIM_BATCH < d)
                    sums[i % 2, l, start : start + m] += g[:m, valid].float().mean(1).cpu()
            del x, f
        counts[i % 2] += 1
        print(f"  prompt {i + 1}/{len(prompts)} T={T}  {time.time() - t0:.0f}s", flush=True)
    return sums, counts


def frob_cos(Ms):
    flat = torch.stack([M.flatten() / M.norm() for M in Ms])
    return (flat @ flat.T).cpu().numpy()


def subspace_overlap(Qs):
    """Mean squared cosine between top-k subspaces; k/d for random subspaces."""
    k = Qs[0].shape[1]
    Q = torch.stack(Qs)  # [n, d, k]
    return (torch.einsum("adk,bdj->abkj", Q, Q).pow(2).sum((-1, -2)) / k).cpu().numpy()


def compare(U, P):
    """Similarity matrices for a list of update Jacobians U_l (on GPU), and the
    norm of each block's update Jacobian read at its own depth."""
    n = len(U)
    Us = torch.stack(U)
    res = {"raw_frob": frob_cos(U)}
    S = torch.empty(n, n)  # S[m, l'] = cos(P_m U_m, P_m U_l')
    norms = []
    for m in range(n):
        W = (P[m] @ Us).flatten(1)
        W = W / W.norm(dim=1, keepdim=True)
        S[m] = (W @ W[m]).cpu()
        norms.append(float((P[m] @ U[m]).norm()))
    S = S.numpy()
    res["concept_frob"] = 0.5 * (S + S.T)
    writes, reads = [], []
    for M in U:
        Usvd, _, Vh = torch.linalg.svd(M)
        writes.append(Usvd[:, :TOP_K])
        reads.append(Vh[:TOP_K].T)
    res["raw_write_overlap"] = subspace_overlap(writes)
    res["raw_read_overlap"] = subspace_overlap(reads)
    return res, norms


def main():
    hf_model, model, lens = load()
    n, d = model.n_layers, model.d_model
    prompts = load_wikitext_prompts(int(sys.argv[1]) if len(sys.argv) > 1 else N_PROMPTS)
    print(f"Mini 4 on {len(prompts)} WikiText prompts, {n} blocks, d={d}")
    out = RESULTS / "mini4"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"U_sums_{len(prompts)}.pt"  # lets the analysis be rerun without the GPU-heavy part
    if cache.exists():
        sums, counts = torch.load(cache)
    else:
        sums, counts = one_step_jacobians(model, prompts)
        torch.save((sums, counts), cache)

    P = concept_maps(model, lens)  # [n, d, d] on GPU
    results = {}
    for name, A in (
        ("all", (sums[0] + sums[1]) / sum(counts)),
        ("even", sums[0] / counts[0]),
        ("odd", sums[1] / counts[1]),
    ):
        U = [A[l].cuda() for l in range(n)]
        results[name], concept_norms = compare(U, P)
        if name == "all":
            sv = {
                "raw_update_frob_norm": [float(u.norm()) for u in U],
                "concept_update_frob_norm": concept_norms,
            }
        del U
        torch.cuda.empty_cache()

    off = ~np.eye(n, dtype=bool)
    reliability = {
        k: float(np.corrcoef(results["even"][k][off], results["odd"][k][off])[0, 1]) for k in results["all"]
    }
    summary = {k: band_stats(v) for k, v in results["all"].items()}
    summary.update(split_half_reliability=reliability, n_prompts=sum(counts), top_k=TOP_K,
                   random_subspace_overlap=TOP_K / d, **sv)
    for k, s in summary.items():
        if isinstance(s, dict) and "early" in s:
            print(f"{k:22} early={s['early']:.3f} middle={s['middle']:.3f} late={s['late']:.3f} "
                  f"adjacent={s['adjacent_mean']:.3f} split-half r={reliability[k]:.2f}")

    np.savez_compressed(out / "mini4_arrays.npz", **{f"{s}_{k}": v for s, r in results.items() for k, v in r.items()})
    (out / "mini4_summary.json").write_text(json.dumps(summary, indent=1))

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    fig.colorbar(heatmap(ax, results["all"]["concept_frob"], "Mini 4: one-step update Jacobians, concept coordinates\nQwen3-4B, Frobenius cosine"), ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "mini4_heatmap.png", dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, k, title in (
        (axes[0], "raw_frob", "raw residual coordinates, Frobenius cosine"),
        (axes[1], "raw_write_overlap", f"write subspaces (top {TOP_K} of U), overlap"),
        (axes[2], "raw_read_overlap", f"read subspaces (top {TOP_K} of U), overlap"),
    ):
        vmax = 1.0 if "frob" in k else float(np.quantile(results["all"][k][off], 0.99))
        fig.colorbar(heatmap(ax, results["all"][k], title, vmin=0 if "overlap" in k else -0.2, vmax=vmax), ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "mini4_supplement.png", dpi=120)


if __name__ == "__main__":
    main()
