"""Mini 4: one-step Jacobians in J-lens concept coordinates.

For each block l, A_l = E[d s_{l+1} / d s_l] is estimated with the jlens
estimator (one-hot cotangent at every valid target position, gradient
averaged over valid source positions) on WikiText prompts, the distribution
the J-lens itself was fitted on. The identity carried by the residual
connection is shared by every block, so comparisons use the update Jacobian
U_l = A_l - I.

Note: this estimator is not the strict per-position Jacobian dU[p]/dx[p]. The
gradient at source p sums dU[p']/dx[p] over every valid target p' >= p, so
it includes attention's cross-position terms. ``--diag-check`` compares it
with the strict diagonal block on a few prompts.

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

Usage: mini4_one_step_jacobian.py [n_prompts] [--diag-check]
"""
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from jlens.examples import load_wikitext_prompts
from jlens.fitting import valid_position_mask

from common import (BIG, DEV, MODEL, RESULTS, SLUG, band_means, capture, kwargs_for, layer_types, load, release,
                    update_output)
from mini1_layer_similarity import band_stats, concept_maps, heatmap

N_PROMPTS = 64
MAX_SEQ_LEN = 128
DIM_BATCH = int(os.environ.get("MINI4_DIM_BATCH", 128))
TOP_K = 64
MODEL_NAME = MODEL.split("/")[-1]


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
        valid = valid_position_mask(T).nonzero(as_tuple=True)[0].to(ids.device)
        trace = capture(model, ids)
        for l in range(n):
            x = trace.states[l].detach().expand(DIM_BATCH, T, d).clone().requires_grad_(True)
            with torch.enable_grad():
                f = update_output(model.layers[l], x, kwargs_for(trace, l))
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


def u_cache_path(n_prompts):
    return BIG / f"mini4_U_sums_{n_prompts}.pt"


def jacobians_cached(model, prompts):
    path = u_cache_path(len(prompts))
    if path.exists():
        print("loading cached Jacobians", path, flush=True)
        return torch.load(path)
    sums, counts = one_step_jacobians(model, prompts)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((sums, counts), path)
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
    norm of each block's update Jacobian read at its own depth. (The 29 Oct
    code path: n^2 d x d matmuls. ``compare_fast`` is the scalable equivalent.)"""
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


def concept_metrics(P):
    """M_m = P_m^T P_m: <P_m A, P_m B>_F = <M_m A, B>_F."""
    return torch.bmm(P.transpose(1, 2), P)


@torch.no_grad()
def compare_fast(R, Uc, M, overlaps=None):
    """``compare`` without the n^2 matmuls.

    R: ``[n, d, d]`` matrices compared in raw coordinates.
    Uc: ``[n, d, d]`` matrices whose output side is read through the concept
        metric (same as R unless a variant treats the readout differently).
    M: ``[n, d, d]`` concept metrics from ``concept_metrics``.
    overlaps: None, "exact" (full SVD, as ``compare``) or "lowrank"
        (randomised SVD; checked against exact on the unprojected Jacobians).

    Uses <P_m A, P_m B> = <M_m A, B> and ||P_m B||^2 = <M_m, B B^T>: 3n d x d
    matmuls instead of n^2.
    """
    flat = R.flatten(1)
    flat = flat / flat.norm(dim=1, keepdim=True)
    res = {"raw_frob": (flat @ flat.T).cpu().numpy()}
    del flat
    W = torch.bmm(M, Uc)
    num = W.flatten(1) @ Uc.flatten(1).T  # [m, l'] = <M_m U_m, U_l'>
    del W
    G = torch.bmm(Uc, Uc.transpose(1, 2))
    norms2 = M.flatten(1) @ G.flatten(1).T  # [m, l'] = ||P_m U_l'||^2
    del G
    num, norms2 = num.double(), norms2.double()
    S = (num / (norms2.diagonal()[:, None] * norms2).sqrt()).cpu().numpy()
    res["concept_frob"] = 0.5 * (S + S.T)
    concept_norms = norms2.diagonal().sqrt().cpu().numpy()
    if overlaps:
        writes, reads = [], []
        for Mat in R:
            if overlaps == "exact":
                Us, _, Vh = torch.linalg.svd(Mat)
                writes.append(Us[:, :TOP_K])
                reads.append(Vh[:TOP_K].T)
            else:
                Us, _, V = torch.svd_lowrank(Mat, q=TOP_K + 64, niter=6)
                writes.append(Us[:, :TOP_K])
                reads.append(V[:, :TOP_K])
        res["raw_write_overlap"] = subspace_overlap(writes)
        res["raw_read_overlap"] = subspace_overlap(reads)
    return res, concept_norms


def split_half_r(res_even, res_odd):
    n = res_even["raw_frob"].shape[0]
    off = ~np.eye(n, dtype=bool)
    return {k: float(np.corrcoef(res_even[k][off], res_odd[k][off])[0, 1]) for k in res_even}


def diagonal_check(model, Ps, n_prompts=4, n_pos=4, offset=N_PROMPTS):
    """Strict per-position update Jacobians dU[p]/dx[p] at ``n_pos`` valid
    positions of each of ``n_prompts`` WikiText prompts (taken after the main
    set), against the jlens estimator on the same prompts. Reports, per layer,
    the cosine between the two averaged Jacobians and the relative size of the
    cross-position part, and the band means of both similarity matrices (raw,
    and concept under each readout in ``Ps``). Both are cached on the volume."""
    n, d = model.n_layers, model.d_model
    prompts = load_wikitext_prompts(offset + n_prompts)[offset:]
    cache = BIG / f"mini4_diag_check_{n_prompts}x{n_pos}.pt"
    if cache.exists():
        diag, est = torch.load(cache)
        return _diag_report(diag, est, Ps, n_prompts, n_pos)
    dev = model.input_device
    diag = torch.zeros(n, d, d)
    n_total = 0
    t0 = time.time()
    for text in prompts:
        ids = model.encode(text, max_length=MAX_SEQ_LEN)
        T = ids.shape[1]
        valid = valid_position_mask(T).nonzero(as_tuple=True)[0]
        pos = valid[torch.linspace(0, len(valid) - 1, n_pos).round().long()].to(dev)
        trace = capture(model, ids)
        jobs_p = torch.arange(n_pos, device=dev).repeat_interleave(d)  # which position
        jobs_i = torch.arange(d, device=dev).repeat(n_pos)  # which output dim
        for l in range(n):
            x = trace.states[l].detach().expand(DIM_BATCH, T, d).clone().requires_grad_(True)
            with torch.enable_grad():
                f = update_output(model.layers[l], x, kwargs_for(trace, l))
                cot = torch.zeros_like(f)
                b_idx = torch.arange(DIM_BATCH, device=dev)
                for start in range(0, len(jobs_i), DIM_BATCH):
                    m = min(DIM_BATCH, len(jobs_i) - start)
                    pj, ii = pos[jobs_p[start : start + m]], jobs_i[start : start + m]
                    cot.zero_()
                    cot[b_idx[:m], pj, ii] = 1.0
                    (g,) = torch.autograd.grad(f, x, cot, retain_graph=start + DIM_BATCH < len(jobs_i))
                    diag[l].index_add_(0, ii.cpu(), g[b_idx[:m], pj].float().cpu())
            del x, f
        n_total += n_pos
        print(f"  diag check prompt done  {time.time() - t0:.0f}s", flush=True)
    diag /= n_total
    sums, counts = one_step_jacobians(model, prompts)
    est = (sums[0] + sums[1]) / sum(counts)
    torch.save((diag, est), cache)
    return _diag_report(diag, est, Ps, n_prompts, n_pos)


def _diag_report(diag, est, Ps, n_prompts, n_pos):
    n = diag.shape[0]
    out = {"n_prompts": n_prompts, "n_positions_per_prompt": n_pos}
    per_layer_cos, cross_frac = [], []
    for l in range(n):
        a, b = diag[l].flatten(), est[l].flatten()
        per_layer_cos.append(float(a @ b / (a.norm() * b.norm())))
        cross_frac.append(float((b - a).norm() / b.norm()))
    out["per_layer_cosine_diag_vs_estimator"] = per_layer_cos
    out["per_layer_rel_cross_position_norm"] = cross_frac
    for lens_name, P in Ps.items():
        M = concept_metrics(P)
        for name, U in (("strict_diagonal", diag), ("estimator", est)):
            Ug = U.to(M.device)
            res, _ = compare_fast(Ug, Ug, M)
            out.setdefault(name, {})["raw_frob"] = band_means(res["raw_frob"])
            out[name][f"concept_frob_{lens_name}_lens"] = band_means(res["concept_frob"])
            del Ug
        del M
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_prompts = int(args[0]) if args else N_PROMPTS
    hf_model, model, lens = load()
    n, d = model.n_layers, model.d_model
    prompts = load_wikitext_prompts(n_prompts)
    print(f"Mini 4 on {MODEL_NAME}: {len(prompts)} WikiText prompts, {n} blocks, d={d}, dim batch {DIM_BATCH}")
    out = RESULTS / "mini4"
    out.mkdir(parents=True, exist_ok=True)
    sums, counts = jacobians_cached(model, prompts)

    # The 29 Oct analysis (legacy lens convention) is the regression check;
    # corrected-lens and projected variants are in expA_housekeeping.py.
    P = concept_maps(model, lens, "legacy")
    types = layer_types(model)
    if "--diag-check" not in sys.argv:  # the analysis needs no model; big models need the GPU room
        release(hf_model)
    M = concept_metrics(P)
    results = {}
    for name, A in (
        ("all", (sums[0] + sums[1]) / sum(counts)),
        ("even", sums[0] / counts[0]),
        ("odd", sums[1] / counts[1]),
    ):
        U = A.to(DEV)
        results[name], concept_norms = compare_fast(U, U, M, overlaps="exact")
        if name == "all":
            sv = {
                "raw_update_frob_norm": [float(u.norm()) for u in U],
                "concept_update_frob_norm": [float(x) for x in concept_norms],
            }
            if SLUG == "qwen3-4b":  # the n^2 path is affordable here: check the fast one against it
                ref, _ = compare([u for u in U], P)
                sv["compare_fast_max_abs_diff"] = {k: float(np.abs(ref[k] - results[name][k]).max()) for k in ref}
                print("compare_fast vs compare, max |diff|:", sv["compare_fast_max_abs_diff"], flush=True)
        del U
        torch.cuda.empty_cache()

    reliability = split_half_r(results["even"], results["odd"])
    summary = {k: band_stats(v) for k, v in results["all"].items()}
    summary["bands"] = {k: band_means(v) for k, v in results["all"].items()}
    summary.update(split_half_reliability=reliability, n_prompts=sum(counts), top_k=TOP_K,
                   random_subspace_overlap=TOP_K / d, lens_convention="legacy", layer_types=types, **sv)
    for k, s in summary["bands"].items():
        print(f"{k:22} " + " ".join(f"{b}={v:.3f}" for b, v in s.items()) + f" split-half r={reliability[k]:.2f}")

    np.savez_compressed(out / "mini4_arrays.npz", **{f"{s}_{k}": v for s, r in results.items() for k, v in r.items()})
    (out / "mini4_summary.json").write_text(json.dumps(summary, indent=1))

    off = ~np.eye(n, dtype=bool)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    fig.colorbar(heatmap(ax, results["all"]["concept_frob"], f"Mini 4: one-step update Jacobians, concept coordinates\n{MODEL_NAME}, Frobenius cosine"), ax=ax, fraction=0.046)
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

    if "--diag-check" in sys.argv:
        del M
        torch.cuda.empty_cache()
        check = diagonal_check(model, {"output": P, "input": concept_maps(model, lens, "fixed")})
        (out / "mini4_diagonal_check.json").write_text(json.dumps(check, indent=1))
        print("diag check:", json.dumps({k: check[k] for k in ("strict_diagonal", "estimator")}, indent=1))


if __name__ == "__main__":
    main()
