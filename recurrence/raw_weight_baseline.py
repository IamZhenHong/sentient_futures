"""Raw-weight baseline (Riley's correction, added alongside Mini 1).

Raw weight matrices do not line up across layers because each layer's
internal ordering (heads, neurons) is arbitrary. Products that cancel that
ordering live entirely in the shared residual basis and *are* comparable:

* OV  = sum_h W_O^h W_V^h diag(g_attn)            (what attention writes)
* QK  = sum_h diag(g_attn) W_Q^h' diag(q_norm) diag(k_norm) W_K^h diag(g_attn)
* MLP = W_down W_up diag(g_mlp)

(W_down W_gate is not used: flipping the sign of a neuron's up and down
weights leaves the model unchanged but flips that product's term.)

Each is a d_model x d_model matrix; layers are compared by the cosine of
the flattened matrices. RoPE and the q/k RMS normalisation are ignored, so
QK is only a rough proxy.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, load


@torch.no_grad()
def layer_products(layer, n_q, n_kv, hd):
    att, mlp = layer.self_attn, layer.mlp
    g_attn = layer.input_layernorm.weight.float()
    g_mlp = layer.post_attention_layernorm.weight.float()
    Wq, Wk, Wv, Wo = (m.weight.float() for m in (att.q_proj, att.k_proj, att.v_proj, att.o_proj))
    rep = n_q // n_kv
    expand = lambda W: W.view(n_kv, hd, -1).repeat_interleave(rep, dim=0).reshape(n_q * hd, -1)
    Wk_e, Wv_e = expand(Wk), expand(Wv)
    qn = att.q_norm.weight.float().repeat(n_q)
    kn = att.k_norm.weight.float().repeat(n_q)
    OV = Wo @ Wv_e * g_attn
    QK = (Wq * qn[:, None]).T @ (Wk_e * kn[:, None]) * g_attn[:, None] * g_attn[None, :]
    MLP = mlp.down_proj.weight.float() @ mlp.up_proj.weight.float() * g_mlp
    return {"OV": OV, "QK": QK, "MLP": MLP}


def main():
    hf_model, model, _ = load(lens_file=None)
    cfg = hf_model.config
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    flat = {k: [] for k in ("OV", "QK", "MLP")}
    for layer in model.layers:
        for k, M in layer_products(layer, n_q, n_kv, hd).items():
            flat[k].append(M.flatten() / M.norm())
    sims = {k: (torch.stack(v) @ torch.stack(v).T).cpu().numpy() for k, v in flat.items()}

    n = model.n_layers
    third = n // 3
    summary = {}
    for k, H in sims.items():
        band = lambda r: float(np.mean([H[i, j] for i in r for j in r if i != j]))
        summary[k] = {
            "early": band(range(0, third)),
            "middle": band(range(third, 2 * third)),
            "late": band(range(2 * third, n)),
            "adjacent_mean": float(np.mean([H[i, i + 1] for i in range(n - 1)])),
        }
        print(f"{k:9} " + " ".join(f"{b}={v:.3f}" for b, v in summary[k].items()))

    out = RESULTS / "mini1"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "raw_weight_arrays.npz", **sims)
    (out / "raw_weight_summary.json").write_text(json.dumps(summary, indent=1))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (k, H) in zip(axes, sims.items()):
        im = ax.imshow(H, cmap="magma", vmin=-0.2, vmax=1.0)
        ax.set_title(f"raw weights: {k} (cosine)", fontsize=10)
        ax.set_xlabel("layer")
        ax.set_ylabel("layer")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "raw_weight_heatmaps.png", dpi=120)


if __name__ == "__main__":
    main()
