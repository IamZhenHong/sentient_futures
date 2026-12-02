"""Is Mini 4's shared component a uniform shrinkage of the residual?

Every block's gain along a random direction is negative in the middle layers
(Experiment B), which suggests each update Jacobian contains a uniform part
tau_l * I with tau_l < 0 that every layer shares. Split U_l = tau_l I + R_l
with tau_l = tr(U_l) / d (the best isotropic fit) and report:

* tau_l per layer and the share of ||U_l||^2 it explains;
* the cross-layer similarity of U versus the remainder R (raw, and concept
  space with the output-depth lens J_m), per band;
* the part of the raw cosine the isotropic parts alone account for,
  d tau_l tau_l' / (||U_l|| ||U_l'||).

Run on the cached jlens-estimator Jacobians (mini4_one_step_jacobian.py) and,
if present, the strict per-position Jacobians (mini4 diagonal check, the
largest cached sample). Writes RESULTS/mini4/shrink_check.json.
"""
import json

import numpy as np
import torch

import mini1_layer_similarity as mini1
import mini4_one_step_jacobian as mini4
from common import BIG, DEV, MODEL, RESULTS, band_means, bands, latest_cache, load, release


def analyse(U, M):
    n, d, _ = U.shape
    tau = torch.diagonal(U, dim1=1, dim2=2).sum(-1) / d
    norm2 = U.pow(2).sum((1, 2))
    res_U, _ = mini4.compare_fast(U, U, M)
    R = U.clone()
    R.diagonal(dim1=1, dim2=2).sub_(tau[:, None])
    res_R, _ = mini4.compare_fast(R, R, M)
    del R
    t, nrm = tau.double().cpu().numpy(), norm2.double().sqrt().cpu().numpy()
    iso_cos = d * np.outer(t, t) / np.outer(nrm, nrm)
    return {
        "tau": t.tolist(),
        "isotropic_energy_share": (d * t ** 2 / nrm ** 2).tolist(),
        "U": {k: band_means(v) for k, v in res_U.items()},
        "remainder": {k: band_means(v) for k, v in res_R.items()},
        "isotropic_part_of_raw_cosine": band_means(iso_cos),
    }


def main():
    # On the GPU, then released: a 70B model does not fit in the pod's RAM next to the Jacobian sums.
    hf_model, model, lens = load()
    n = model.n_layers
    P = mini1.concept_maps(model, lens, "legacy", device=DEV)
    release(hf_model)
    M = mini4.concept_metrics(P)
    del P
    torch.backends.cuda.matmul.allow_tf32 = True
    out = {"model": MODEL, "bands": bands(n)}
    sums, counts = torch.load(latest_cache("mini4_U_sums"))
    U = ((sums[0] + sums[1]) / sum(counts)).to(DEV)
    del sums
    out["estimator"] = analyse(U, M)
    out["estimator"]["n_prompts"] = sum(counts)
    del U
    torch.cuda.empty_cache()
    diag_caches = sorted(BIG.glob("mini4_diag_check_*x*.pt"),
                         key=lambda q: np.prod([int(x) for x in q.stem.rsplit("_", 1)[1].split("x")]))
    if diag_caches:
        diag, _ = torch.load(diag_caches[-1])
        out["strict_diagonal"] = analyse(diag.to(DEV), M)
        out["strict_diagonal"]["sample"] = diag_caches[-1].stem.rsplit("_", 1)[1]
    (RESULTS / "mini4").mkdir(parents=True, exist_ok=True)
    (RESULTS / "mini4" / "shrink_check.json").write_text(json.dumps(out, indent=1))
    a, b = bands(n)["early_middle"]
    for name in ("estimator", "strict_diagonal"):
        if name not in out:
            continue
        o = out[name]
        print(f"{name}: tau (layers {a}-{b}) {np.round(o['tau'][a:b + 1], 3).tolist()[:6]}... "
              f"isotropic energy share {np.mean(o['isotropic_energy_share'][a:b + 1]):.2f}")
        for sp in ("raw_frob", "concept_frob"):
            print(f"   {sp}: U {o['U'][sp]['early_middle']:.3f} -> remainder {o['remainder'][sp]['early_middle']:.3f}"
                  f"   (isotropic part of raw cosine {o['isotropic_part_of_raw_cosine']['early_middle']:.3f})")


if __name__ == "__main__":
    main()
