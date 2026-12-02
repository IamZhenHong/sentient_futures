"""Experiment A's housekeeping projection on the strict per-position update
Jacobians (the spec's definition of U) from ``mini4 --diag-check``, next to
the estimator on the same prompts. Small sample (4 prompts x 4 positions), so
it checks the direction of A's conclusion, not its exact numbers.
Writes RESULTS/mini4/diag_projection_check.json."""
import json

import torch

import mini1_layer_similarity as mini1
import mini4_one_step_jacobian as mini4
from common import BIG, DEV, RESULTS, band_means, load
from expA_housekeeping import load_subspaces


def project(A, Q):
    QtA = torch.einsum("dk,nde->nke", Q, A)
    AQ = A @ Q
    return A - Q @ QtA - AQ @ Q.T + Q @ (QtA @ Q) @ Q.T


def main():
    _, model, lens = load(device="cpu")
    d = model.d_model
    diag, est = torch.load(sorted(BIG.glob("mini4_diag_check_*.pt"))[-1])
    sub = load_subspaces()
    M = mini4.concept_metrics(mini1.concept_maps(model, lens, "legacy", device=DEV))
    torch.backends.cuda.matmul.allow_tf32 = True
    out = {}
    for name, U in (("strict_diagonal", diag), ("estimator", est)):
        U = U.to(DEV)
        rows = {}
        variants = [("none", None), ("coordinate_k8", sub["coordinate"][:, :8]), ("coordinate_k32", sub["coordinate"][:, :32]),
                    ("principal_k8", sub["principal"][:, :8]), ("principal_k32", sub["principal"][:, :32]),
                    ("mean_k1", sub["mean"])]
        for r in range(3):
            g = torch.Generator().manual_seed(1000 * 32 + r)
            variants.append((f"random_k32_d{r}", torch.linalg.qr(torch.randn(d, 32, generator=g))[0].to(DEV)))
        for vname, Q in variants:
            R = U if Q is None else project(U, Q)
            res, _ = mini4.compare_fast(R, R, M)
            rows[vname] = {k: band_means(v)["early_middle"] for k, v in res.items()}
            del R
        s = sub["std"]
        res, _ = mini4.compare_fast(U * (s[None, None, :] / s[None, :, None]), U * s[None, None, :], M)
        rows["whiten"] = {k: band_means(v)["early_middle"] for k, v in res.items()}
        out[name] = rows
        print(name, {v: (round(x["concept_frob"], 3), round(x["raw_frob"], 3)) for v, x in rows.items()}, flush=True)
        del U
    (RESULTS / "mini4" / "diag_projection_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
