"""How much does Mini 4's concept-space similarity depend on the readout depth?

Reads the cached update Jacobians U_m (mini4_one_step_jacobian.py) through
K^{1/2} J_{m+s} for shifts s = -2..+2 (s = 0 is J_m, the lens at the block's
output, where the update is written; s = -1 is the lens of the block's input
state), and through K^{1/2} alone (the plain unembedding, no J). Reports the
band means of the paired concept Frobenius cosine for each, with raw for
reference. Writes RESULTS/mini4/lens_depth_check.json.
"""
import json

import torch

import mini4_one_step_jacobian as mini4
from common import DEV, RESULTS, band_means, concept_readout, latest_cache, load


def main():
    _, model, lens = load(device="cpu")
    n, d = model.n_layers, model.d_model
    sums, counts = torch.load(latest_cache("mini4_U_sums"))
    U = ((sums[0] + sums[1]) / sum(counts)).to(DEV)
    del sums
    W_U, gamma = concept_readout(model)
    A = W_U.to(DEV) * gamma.to(DEV)
    s = A.sum(0)
    K = (A.T @ A).double() - torch.outer(s, s).double() / A.shape[0]
    evals, evecs = torch.linalg.eigh(K)
    K_half = (evecs * evals.clamp(min=0).sqrt()) @ evecs.T
    del A, K
    eye = torch.eye(d, dtype=torch.float64, device=DEV)
    out = {}
    for shift in (-2, -1, 0, 1, 2, "unembed_only"):
        maps = []
        for m in range(n):
            if shift == "unembed_only":
                J = None
            else:
                j = min(max(m + shift, 0), n - 1)
                J = lens.jacobians.get(j)  # j = n-1 (last block's output): identity
            maps.append((K_half @ (J.to(DEV).double() if J is not None else eye)).float())
        M = mini4.concept_metrics(torch.stack(maps))
        del maps
        res, _ = mini4.compare_fast(U, U, M)
        out[str(shift)] = band_means(res["concept_frob"])
        if shift == 0:
            out["raw"] = band_means(res["raw_frob"])
        print(shift, {k: round(v, 3) for k, v in out[str(shift)].items()}, flush=True)
        del M
        torch.cuda.empty_cache()
    (RESULTS / "mini4" / "lens_depth_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
