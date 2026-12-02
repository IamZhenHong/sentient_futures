"""Is Mini 4's shared component a common "erase" subspace?

Reading block m's update Jacobian U_m through the lens one layer earlier
(J_{m-1} ~ J_m (I + U_m)) almost removes its cross-layer similarity
(lens_depth_check.py), which would happen if the shared part of U_m lies
where I + U_m ~ 0: directions the block erases (update ~ -input there). Tests:

1. Frobenius cosine across layers of U_m versus of (I + U_m) U_m (raw, and
   concept with the output lens). If the shared part lives in erased
   directions, the second should lose most of the similarity.
2. The erase subspace of each block: the bottom-k right singular vectors of
   I + U_m (inputs the block maps closest to zero). Its overlap across layers
   against the random value k/d, and the smallest singular values.
3. How much of U_m's energy lies in its own erase subspace, and how much of
   the cross-layer inner product <U_l, U_l'> comes from the shared erase
   subspace of the band.

Writes RESULTS/mini4/erase_check.json.
"""
import json

import numpy as np
import torch

import mini1_layer_similarity as mini1
import mini4_one_step_jacobian as mini4
from common import DEV, RESULTS, band_means, bands, latest_cache, load

KS = (16, 64, 256)


def main():
    _, model, lens = load(device="cpu")
    n, d = model.n_layers, model.d_model
    sums, counts = torch.load(latest_cache("mini4_U_sums"))
    U = ((sums[0] + sums[1]) / sum(counts)).to(DEV)
    del sums
    I = torch.eye(d, device=DEV)
    M = mini4.concept_metrics(mini1.concept_maps(model, lens, "legacy", device=DEV))
    out = {"bands": bands(n)}

    res_U, _ = mini4.compare_fast(U, U, M)
    V = U + torch.bmm(U, U)  # (I + U) U
    res_V, _ = mini4.compare_fast(V, V, M)
    out["U"] = {k: band_means(v) for k, v in res_U.items()}
    out["I_plus_U_times_U"] = {k: band_means(v) for k, v in res_V.items()}
    out["energy_ratio_V_over_U"] = (V.flatten(1).norm(dim=1) / U.flatten(1).norm(dim=1)).cpu().tolist()
    del V

    a, b = bands(n)["early_middle"]
    erase, smallest = {k: [] for k in KS}, []
    for m in range(n):
        _, S, Vh = torch.linalg.svd(I + U[m])
        smallest.append(S[-8:].cpu().tolist())
        for k in KS:
            erase[k].append(Vh[-k:].T)  # [d, k], inputs mapped closest to zero
    out["smallest_singular_values_of_I_plus_U"] = smallest
    out["erase_overlap"] = {}
    out["own_erase_energy_fraction"] = {}
    out["shared_erase_inner_product_fraction"] = {}
    for k in KS:
        ov = mini4.subspace_overlap(erase[k])
        out["erase_overlap"][k] = dict(band_means(ov), random=k / d)
        # Fraction of ||U_m||^2 from inputs in its own erase subspace.
        out["own_erase_energy_fraction"][k] = [float((U[m] @ erase[k][m]).pow(2).sum() / U[m].pow(2).sum()) for m in range(n)]
        # Shared erase subspace of the band: top-k principal directions of the
        # stacked per-layer erase bases; share of <U_l, U_l'> (l != l' in the
        # band) carried by inputs in it.
        stack = torch.cat([erase[k][m] for m in range(a, b + 1)], 1)
        Q, _, _ = torch.linalg.svd(stack, full_matrices=False)
        Q = Q[:, :k]
        tot, part = 0.0, 0.0
        for l in range(a, b + 1):
            for l2 in range(a, b + 1):
                if l != l2:
                    tot += float((U[l] * U[l2]).sum())
                    part += float(((U[l] @ Q) * (U[l2] @ Q)).sum())
        out["shared_erase_inner_product_fraction"][k] = {"fraction": part / tot, "random_expectation": k / d}
    (RESULTS / "mini4" / "erase_check.json").write_text(json.dumps(out, indent=1))
    print("U         ", {s: round(out["U"][s]["early_middle"], 3) for s in ("raw_frob", "concept_frob")})
    print("(I+U)U    ", {s: round(out["I_plus_U_times_U"][s]["early_middle"], 3) for s in ("raw_frob", "concept_frob")})
    print("energy ratio (I+U)U / U, layers 6-22:", round(float(np.mean(out["energy_ratio_V_over_U"][a:b + 1])), 3))
    for k in KS:
        print(f"k={k}: erase overlap 6-22 {out['erase_overlap'][k]['early_middle']:.3f} (random {k / d:.3f}); "
              f"own-erase energy {np.mean(out['own_erase_energy_fraction'][k][a:b + 1]):.3f}; "
              f"shared-erase share of <U_l,U_l'> {out['shared_erase_inner_product_fraction'][k]['fraction']:.3f} (random {k / d:.3f})")
    print("smallest singular values of I+U, layers 6-22 (min):", round(min(min(s) for s in smallest[a:b + 1]), 4))


if __name__ == "__main__":
    main()
