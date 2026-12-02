"""Is Mini 4's concept-space shared component every block writing into the same
few readout-dominant directions?

Follow-up 1 split each update Jacobian U_l into its uniform part tau_l I and a
remainder R_l. In raw residual coordinates most of the cross-layer similarity
is that uniform damping; in concept coordinates (read through the lens,
P_m = K^{1/2} J_m) the remainder is about as similar as U itself. Candidate
explanation: the readout is very anisotropic, so cos(P_m U_l, P_m U_l') is
dominated by the few residual directions P_m amplifies most; if every block
writes something into those directions, blocks look alike in concept space
even where their updates differ. This applies Experiment A's projection logic
on the readout side.

With M_m = P_m^T P_m = Q diag(lambda) Q^T (eigenvalues descending):

* readout anisotropy: share of tr M_m in its top-k eigen-directions, and how
  much those top-k subspaces overlap across depth;
* where the updates go: share of ||P_m U_m||^2 (and of the raw ||U_m||^2, vs
  the chance level k/d) in the top-k readout directions of their own depth;
* cross-layer concept similarity (Mini 4's H) with
    - the top-k readout directions removed:  M_m - Q_k diag(lambda_k) Q_k^T
    - k random directions removed instead:   (I - G G^T) M_m (I - G G^T)
    - only the top-k readout directions kept: Q_k diag(lambda_k) Q_k^T
    - the top-k span with equal weights:      Q_k Q_k^T
  for U and for the remainder R = U - tau I.

If the hypothesis holds, removing a few top readout directions takes the concept
similarity down toward the raw-space remainder (and far more than removing
random directions); keeping only them keeps it high.

Uses the Mini 4 Jacobian cache in BIG (computed here if absent).
Writes RESULTS/readout_check/readout_check.json.
Usage: readout_check.py [n_prompts=32]
"""
import json
import sys
import time

import numpy as np
import torch
from jlens.examples import load_wikitext_prompts

import mini4_one_step_jacobian as mini4
from common import DEV, MODEL, RESULTS, band_means, bands, load, seed_everything
from mini1_layer_similarity import concept_maps

KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RANDOM_DRAWS = {8: 3, 32: 3, 256: 3}  # other k: one draw
SPAN_KS = (8, 64, 256)


def concept_bands(X, M):
    res, _ = mini4.compare_fast(X, X, M)
    return band_means(res["concept_frob"])


def main():
    seed_everything(0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_prompts = int(args[0]) if args else 32
    torch.backends.cuda.matmul.allow_tf32 = True
    hf_model, model, lens = load()
    n, d = model.n_layers, model.d_model
    t0 = time.time()
    sums, counts = mini4.jacobians_cached(model, load_wikitext_prompts(n_prompts))
    print(f"Jacobians ready ({sum(counts)} prompts) {time.time() - t0:.0f}s", flush=True)
    M = mini4.concept_metrics(concept_maps(model, lens, "legacy"))  # [n, d, d] on DEV
    del hf_model, model, lens
    torch.cuda.empty_cache()

    U = ((sums[0] + sums[1]) / sum(counts)).to(DEV)
    del sums
    tau = torch.diagonal(U, dim1=1, dim2=2).sum(-1) / d
    R = U.clone()
    R.diagonal(dim1=1, dim2=2).sub_(tau[:, None])
    kmax = max(KS)

    # Eigen-directions of each readout metric, descending.
    lam = torch.empty(n, d, device=DEV)
    Q = torch.empty(n, d, kmax, device=DEV)
    for m in range(n):
        ev, V = torch.linalg.eigh(M[m].double())
        lam[m] = ev.flip(0).clamp_min(0).float()
        Q[m] = V[:, -kmax:].flip(1).float()
        del ev, V
    tr = lam.sum(1)
    out = {"model": MODEL, "n_prompts": sum(counts), "d": d, "bands": bands(n), "ks": list(KS),
           "readout_top_share": {k: (lam[:, :k].sum(1) / tr).cpu().tolist() for k in KS},
           "readout_effective_rank": (tr ** 2 / lam.pow(2).sum(1)).cpu().tolist(),
           "readout_subspace_overlap": {k: band_means(mini4.subspace_overlap([Q[m, :, :k] for m in range(n)]))
                                        for k in (8, 32, 256)},
           "chance_overlap": {k: k / d for k in (8, 32, 256)}}

    # Where each block's update lands, read at its own depth.
    share = {}
    for name, X in (("U", U), ("R", R)):
        proj = torch.einsum("mdk,mde->mke", Q, X)  # q_i^T X_m, [n, kmax, d]
        rows = proj.pow(2).sum(-1)  # ||q_i^T X_m||^2, [n, kmax]
        conc_total = torch.einsum("mij,mij->m", M, torch.bmm(X, X.transpose(1, 2)))  # ||P_m X_m||^2
        raw_total = X.pow(2).sum((1, 2))
        share[name] = {"concept": {k: ((lam[:, :k] * rows[:, :k]).sum(1) / conc_total).cpu().tolist() for k in KS},
                       "raw": {k: (rows[:, :k].sum(1) / raw_total).cpu().tolist() for k in KS}}
        del proj
    out["update_share_in_top_readout"] = share
    out["raw_chance_share"] = {k: k / d for k in KS}

    sim = {"none": {"U": concept_bands(U, M), "R": concept_bands(R, M)}}
    raw_res, _ = mini4.compare_fast(U, U, M)
    raw_res_R, _ = mini4.compare_fast(R, R, M)
    sim["none"]["U_raw"] = band_means(raw_res["raw_frob"])
    sim["none"]["R_raw"] = band_means(raw_res_R["raw_frob"])
    del raw_res, raw_res_R
    gen = torch.Generator(device="cpu").manual_seed(0)
    for k in KS:
        Qk, lk = Q[:, :, :k], lam[:, :k]
        top = torch.bmm(Qk * lk[:, None, :], Qk.transpose(1, 2))  # Q_k diag(lambda_k) Q_k^T
        Mk = M - top
        sim[f"top_removed_{k}"] = {"U": concept_bands(U, Mk), "R": concept_bands(R, Mk)}
        del Mk
        sim[f"top_only_{k}"] = {"U": concept_bands(U, top), "R": concept_bands(R, top)}
        del top
        if k in SPAN_KS:
            span = torch.bmm(Qk, Qk.transpose(1, 2))
            sim[f"top_span_equal_{k}"] = {"U": concept_bands(U, span), "R": concept_bands(R, span)}
            del span
        draws = []
        for _ in range(RANDOM_DRAWS.get(k, 1)):
            G, _ = torch.linalg.qr(torch.randn(d, k, generator=gen))
            G = G.to(DEV)
            Pr = torch.eye(d, device=DEV) - G @ G.T
            Mr = Pr @ M @ Pr  # broadcasts over m
            draws.append({"U": concept_bands(U, Mr), "R": concept_bands(R, Mr)})
            del Mr, Pr
        sim[f"random_removed_{k}"] = {
            w: {b: float(np.mean([dr[w][b] for dr in draws])) for b in draws[0][w]} for w in ("U", "R")}
        sim[f"random_removed_{k}"]["n_draws"] = len(draws)
        torch.cuda.empty_cache()
        print(f"k={k:3d}  {time.time() - t0:.0f}s", flush=True)
    out["similarity"] = sim

    path = RESULTS / "readout_check"
    path.mkdir(parents=True, exist_ok=True)
    (path / "readout_check.json").write_text(json.dumps(out, indent=1))

    a, b = bands(n)["early_middle"]
    em = slice(a, b + 1)
    print(f"\n{MODEL}: early-middle band (layers {a}-{b})")
    print("readout top-k share of tr M:", {k: round(float(np.mean(out["readout_top_share"][k][em])), 3) for k in (1, 8, 32, 256)},
          " effective rank", round(float(np.mean(out["readout_effective_rank"][em])), 1))
    print("readout top-k subspace overlap across depth:", {k: round(v["early_middle"], 3) for k, v in out["readout_subspace_overlap"].items()},
          "chance", out["chance_overlap"])
    for w in ("U", "R"):
        c = {k: round(float(np.mean(share[w]["concept"][k][em])), 3) for k in (1, 8, 32, 256)}
        r = {k: round(float(np.mean(share[w]["raw"][k][em])), 4) for k in (1, 8, 32, 256)}
        print(f"{w}: share of concept energy in top-k {c}; raw share {r} (chance k/d)")
    print(f"concept similarity: none U {sim['none']['U']['early_middle']:.3f} R {sim['none']['R']['early_middle']:.3f}"
          f"  (raw U {sim['none']['U_raw']['early_middle']:.3f} R {sim['none']['R_raw']['early_middle']:.3f})")
    for k in KS:
        print(f"  k={k:3d}: top removed U {sim[f'top_removed_{k}']['U']['early_middle']:.3f} R {sim[f'top_removed_{k}']['R']['early_middle']:.3f}"
              f" | random removed U {sim[f'random_removed_{k}']['U']['early_middle']:.3f} R {sim[f'random_removed_{k}']['R']['early_middle']:.3f}"
              f" | top only U {sim[f'top_only_{k}']['U']['early_middle']:.3f} R {sim[f'top_only_{k}']['R']['early_middle']:.3f}")


if __name__ == "__main__":
    main()
