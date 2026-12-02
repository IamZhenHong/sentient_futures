"""Follow-up to mlp_weight_check.py: is Qwen's shared MLP weight-product
component an identity-like (diagonal) part?

Removing the largest residual coordinates did not lower Qwen's middle-band
cosine of MLP = W_down W_up diag(g) (it is spread over all coordinates). Round 2
found that every middle block's update Jacobian contains a uniform damping,
tau I with tau ~ -0.25. If the MLP products themselves contain such a part
(c I, or a diagonal), every layer shares it and the cosine is high for a
content-free reason. Per model, middle band:

* ``tau``: tr(M)/d per layer, and its share of ||M||^2 (d tau^2 / ||M||^2);
* ``cos_full`` and ``cos_minus_iso`` (each M minus its tau I);
* ``iso_part_of_cos``: what the isotropic parts alone contribute to the
  cosine, d tau_l tau_l' / (||M_l|| ||M_l'||), averaged over pairs;
* ``diag_share`` (||diag M||^2 / ||M||^2), ``cos_offdiag`` (diagonal zeroed)
  and ``diag_part_of_cos`` (sum_c M_l[c,c] M_l'[c,c] / norms).

Writes results/round3/<slug>/mlp_weight_check2.json.
Usage: mlp_weight_check2.py <hf-model> [<hf-model> ...]
"""
import gc
import json
import sys

import torch

from bands import bands
from common import ROOT_RESULTS, load, release
from raw_weight_baseline import layer_products


def pair_mean(G):
    L = len(G)
    return float((G.sum() - G.diagonal().sum()) / (L * (L - 1)))


def cos_matrix(P):
    X = P.flatten(1)
    X = X / X.norm(dim=1, keepdim=True)
    return X @ X.T


@torch.no_grad()
def run(model_name):
    hf_model, model, _ = load(model_name, lens_file=None)
    cfg = hf_model.config.get_text_config()
    n, d = model.n_layers, model.d_model
    lo, hi = bands(n)["middle"]
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q
    M = torch.stack([layer_products(model.layers[l], n_q, n_kv, hd)["MLP"] for l in range(lo, hi + 1)])
    release(hf_model)

    norms = M.flatten(1).norm(dim=1)  # [L]
    diag = torch.diagonal(M, dim1=1, dim2=2)  # [L, d]
    tau = diag.sum(1) / d
    R = M.clone()
    R.diagonal(dim1=1, dim2=2).sub_(tau[:, None])
    O = M.clone()
    O.diagonal(dim1=1, dim2=2).zero_()
    out = {
        "model": model_name, "middle_band": [lo, hi], "d_model": d,
        "tau_mean": float(tau.mean()), "tau_rel_mean": float((tau * d ** 0.5 / norms).mean()),
        "iso_share_mean": float((d * tau ** 2 / norms ** 2).mean()),
        "cos_full": pair_mean(cos_matrix(M)),
        "cos_minus_iso": pair_mean(cos_matrix(R)),
        "iso_part_of_cos": pair_mean(d * torch.outer(tau, tau) / torch.outer(norms, norms)),
        "diag_share_mean": float((diag.pow(2).sum(1) / norms ** 2).mean()),
        "cos_offdiag": pair_mean(cos_matrix(O)),
        "diag_part_of_cos": pair_mean((diag @ diag.T) / torch.outer(norms, norms)),
        "diag_sign_agreement": float((torch.sign(diag) == torch.sign(diag.mean(0))).float().mean()),
    }
    slug = model_name.split("/")[-1].lower()
    path = ROOT_RESULTS / "round3" / slug / "mlp_weight_check2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"{slug:24} cos={out['cos_full']:.3f} minus_iso={out['cos_minus_iso']:.3f} iso_part={out['iso_part_of_cos']:.3f} "
          f"tau={out['tau_mean']:+.4f} iso_share={out['iso_share_mean']:.1%} | diag_share={out['diag_share_mean']:.1%} "
          f"offdiag={out['cos_offdiag']:.3f} diag_part={out['diag_part_of_cos']:.3f}", flush=True)
    del hf_model, model, M, R, O
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
