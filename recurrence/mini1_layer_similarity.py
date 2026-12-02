"""Mini 1: do blocks make the same update from the same input?

For every prompt, the residual entering block m (m = 0..n-1) is fed through
every block l, and the update block_l(s_m) - s_m at the answer position is
kept: D[p, m, l]. Two blocks applied to the same state are compared by the
cosine of their updates, in two coordinate systems:

* raw: the residual stream itself (shared by all blocks);
* concept: the centred vocabulary-logit change the update would cause when
  read through the J-lens at depth m, i.e. cosine under the metric
  J_m^T diag(g) W_U^T C W_U diag(g) J_m (C centres over the vocabulary).

Controls: a prompt-centred version (each (m, l) mean update removed, so a
constant direction every block writes cannot create similarity) and a
shuffled-prompt baseline (updates from different prompts).

The headline heatmap pairs each (l, l') on both of their natural inputs:
H[l, l'] = (S[m=l][l, l'] + S[m=l'][l, l']) / 2.
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (BIG, DEV, MODEL, RESULTS, band_means, capture, concept_readout, layer_types, lens_for_state, load,
                    prompts_file, release, run_block_update, unit)

N_PROMPTS = 1000
MODEL_NAME = MODEL.split("/")[-1]


def collect(model, prompts):
    n, d = model.n_layers, model.d_model
    D = torch.empty(len(prompts), n, n, d, dtype=torch.bfloat16)  # [p, m, l, d]
    rel = torch.empty(len(prompts), n, n)  # ||update|| / ||state||
    t0 = time.time()
    for i, item in enumerate(prompts):
        trace = capture(model, model.encode(item["text"]))
        S = torch.cat(trace.states[:n], dim=0)  # [m, T, d]
        s_norm = S[:, -1].float().norm(dim=-1)
        for l in range(n):
            _, delta = run_block_update(model, trace, l, S)
            delta = delta[:, -1]  # [m, d]
            D[i, :, l] = delta.to(torch.bfloat16).cpu()
            rel[i, :, l] = (delta.norm(dim=-1) / s_norm).cpu()
        if i % 100 == 0:
            print(f"  collected {i}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    return D, rel


def d_cache_path(n_prompts):
    return BIG / f"mini1_D_{n_prompts}.pt"


def collect_cached(model, prompts):
    """``collect``, saved to the network volume (Experiment A reprojects these
    updates many times without rerunning the model)."""
    path = d_cache_path(len(prompts))
    if path.exists():
        print("loading cached updates", path, flush=True)
        return torch.load(path)
    D, rel = collect(model, prompts)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((D, rel), path)
    return D, rel


def concept_maps(model, lens, convention="legacy", device=DEV):
    """P[m] = K^{1/2} J, so ||P[m] x|| is the centred logit-change norm of x
    read at the depth of states[m] (see ``common.lens_for_state`` for which J;
    "legacy" is the 29 Oct choice, one block too deep)."""
    W_U, gamma = concept_readout(model)
    A = W_U.to(device) * gamma.to(device)
    s = A.sum(0)
    K = (A.T @ A).double() - torch.outer(s, s).double() / A.shape[0]
    evals, evecs = torch.linalg.eigh(K)
    K_half = (evecs * evals.clamp(min=0).sqrt()) @ evecs.T
    eye = torch.eye(model.d_model, dtype=torch.float64, device=K.device)
    maps = []
    for m in range(model.n_layers):
        J = lens_for_state(lens, m, model.n_layers, convention)
        maps.append((K_half @ (J.to(K.device).double() if J is not None else eye)).float())
    del A, K
    return torch.stack(maps)  # [m, d, d]


@torch.no_grad()
def analyse(D, P, chunk=8):
    N, n, _, d = D.shape
    dev = P.device
    mean = torch.zeros(n, n, d, device=dev)
    for a in range(0, N, chunk):
        mean += D[a : a + chunk].to(dev).float().sum(0)
    mean /= N

    keys = ["raw", "concept", "raw_centred", "concept_centred", "raw_shuffled", "concept_shuffled"]
    S = {k: torch.zeros(n, n, n, device=dev) for k in keys}  # [m, l, l']
    nat = {k: torch.zeros(n, n, device=dev) for k in ("raw", "concept")}
    idx = torch.arange(n)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        X = D[a:b].to(dev).float()  # [b, m, l, d]
        Xs = D[torch.arange(a, b).add(1) % N].to(dev).float()  # partner prompts
        Xc = X - mean
        to_concept = lambda T: torch.einsum("bmld,med->bmle", T, P)
        for name, T, T2 in (
            ("raw", X, None),
            ("raw_centred", Xc, None),
            ("raw_shuffled", X, Xs),
            ("concept", to_concept(X), None),
            ("concept_centred", to_concept(Xc), None),
            ("concept_shuffled", to_concept(X), to_concept(Xs)),
        ):
            U = unit(T)
            V = U if T2 is None else unit(T2)
            S[name] += (U @ V.transpose(-1, -2)).sum(0)
        # Natural input: each block on the state it really receives.
        Xn = X[:, idx, idx]  # [b, l, d]
        U = unit(Xn)
        nat["raw"] += (U @ U.transpose(-1, -2)).sum(0)
        U = unit(torch.einsum("bld,led->ble", Xn, P))
        nat["concept"] += (U @ U.transpose(-1, -2)).sum(0)
    S = {k: (v / N).cpu().numpy() for k, v in S.items()}
    nat = {k: (v / N).cpu().numpy() for k, v in nat.items()}
    return S, nat


@torch.no_grad()
def analyse_variant(D, raw_map=None, concept=None, chunk=16, tf32=True):
    """Experiment A fast path: ``analyse`` for the raw and concept cosines and
    their shuffled-prompt floors only, after a linear map of every update.

    raw_map: callable applied to updates ``[..., d]`` before the raw cosine
        (None = identity), e.g. x - (x Q) Q^T or x / std.
    concept: ``[m, e, d]`` readouts per input depth, already composed with the
        projection (P_m (I - QQ^T)); None skips concept space.

    Each prompt is transformed once; its shuffle partner (the next prompt, as
    in ``analyse``) reuses the next row. With no map and the same P this
    reproduces ``analyse`` (checked in expA_housekeeping.py). Returns the paired
    heatmaps H (``pair_on_natural_inputs``) and the raw S tensors.
    """
    N, n, _, d = D.shape
    dev = concept.device if concept is not None else DEV
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    spaces = ["raw"] + (["concept"] if concept is not None else [])
    S = {k: torch.zeros(n, n, n, device=dev) for s in spaces for k in (s, s + "_shuffled")}
    try:
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            X = D[torch.arange(a, b + 1) % N].to(dev).float()  # [b-a+1, m, l, d]; last row = partner only
            for name in spaces:
                if name == "raw":
                    T = X if raw_map is None else raw_map(X)
                else:
                    T = torch.einsum("bmld,med->bmle", X, concept)
                U = unit(T)
                S[name] += (U[:-1] @ U[:-1].transpose(-1, -2)).sum(0)
                S[name + "_shuffled"] += (U[:-1] @ U[1:].transpose(-1, -2)).sum(0)
                del T, U
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    S = {k: (v / N).cpu().numpy() for k, v in S.items()}
    return {k: pair_on_natural_inputs(v) for k, v in S.items()}, S


def pair_on_natural_inputs(S_m):
    n = S_m.shape[0]
    H = np.empty((n, n))
    for l in range(n):
        for k in range(n):
            H[l, k] = 0.5 * (S_m[l, l, k] + S_m[k, l, k])
    return H


def band_stats(H):
    n = H.shape[0]
    third = n // 3
    bands = {"early": range(0, third), "middle": range(third, 2 * third), "late": range(2 * third, n)}
    off = lambda rows: float(np.mean([H[i, j] for i in rows for j in rows if i != j]))
    stats = {name: off(rows) for name, rows in bands.items()}
    stats["adjacent_mean"] = float(np.mean([H[i, i + 1] for i in range(n - 1)]))
    stats["by_offset"] = [float(np.mean(np.diagonal(H, k))) for k in range(1, n)]
    return stats


def heatmap(ax, H, title, vmin=-0.2, vmax=1.0):
    im = ax.imshow(H, cmap="magma", vmin=vmin, vmax=vmax, origin="upper")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("block l'")
    ax.set_ylabel("block l")
    return im


def main():
    hf_model, model, lens = load()
    prompts = json.loads(prompts_file().read_text())[: int(sys.argv[1]) if len(sys.argv) > 1 else N_PROMPTS]
    print(f"Mini 1 on {MODEL_NAME}: {len(prompts)} prompts, {model.n_layers} blocks")
    D, rel = collect_cached(model, prompts)
    # The 29 Oct analysis, unchanged (legacy lens convention): the regression
    # check. Corrected-lens and projected variants: expA_housekeeping.py.
    P = concept_maps(model, lens, "legacy")
    release(hf_model)  # the analysis needs no model; big models need the GPU room
    S, nat = analyse(D, P)

    H = {k: pair_on_natural_inputs(v) for k, v in S.items()}
    H["natural_raw"], H["natural_concept"] = nat["raw"], nat["concept"]
    rel_mean = rel.mean(0).numpy()  # [m, l]
    summary = {k: band_stats(v) for k, v in H.items()}
    summary["bands"] = {k: band_means(v) for k, v in H.items()}
    summary["n_prompts"] = len(prompts)
    summary["layer_types"] = layer_types(model)
    summary["rel_update_norm_natural"] = [float(rel_mean[l, l]) for l in range(model.n_layers)]
    for k in ("concept", "raw", "concept_centred", "concept_shuffled", "natural_concept"):
        s = summary[k]
        print(f"{k:18} early={s['early']:.3f} middle={s['middle']:.3f} late={s['late']:.3f} adjacent={s['adjacent_mean']:.3f}")

    out = RESULTS / "mini1"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "mini1_arrays.npz", rel_mean=rel_mean, **{f"S_{k}": v for k, v in S.items()}, **{f"H_{k}": v for k, v in H.items()})
    (out / "mini1_summary.json").write_text(json.dumps(summary, indent=1))

    # Headline figure: one question, one plot.
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = heatmap(ax, H["concept"], f"Mini 1: same-input update cosine, J-lens concept space\n{MODEL_NAME}, pairs tested on both natural inputs")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "mini1_heatmap.png", dpi=150)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    panels = [
        ("raw", "raw residual space"),
        ("concept_centred", "concept, prompt-centred"),
        ("raw_centred", "raw, prompt-centred"),
        ("concept_shuffled", "concept, shuffled prompts (baseline)"),
        ("natural_concept", "concept, each block on its own input"),
    ]
    for ax, (k, title) in zip(axes.flat, panels):
        fig.colorbar(heatmap(ax, H[k], title), ax=ax, fraction=0.046)
    ax = axes.flat[-1]
    im = ax.imshow(rel_mean, cmap="viridis", origin="upper")
    ax.set_title("||update|| / ||state||  (row m = input state)", fontsize=10)
    ax.set_xlabel("block l")
    ax.set_ylabel("input state m")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "mini1_supplement.png", dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()
