"""Why does Qwen's raw MLP weight-product similarity rise with size (round 3)?

The raw-weight baseline compares MLP = W_down W_up diag(g_mlp) across layers by
the cosine of the flattened d x d products. In Qwen3 the middle-band cosine
rises 0.07 -> 0.40 from 1.7B to 32B; Gemma 3 is flat. Hypothesis: a few
residual coordinates (the very large "massive activation" coordinates Qwen
develops with scale) dominate every layer's product, so the products share
the same large rows and columns whatever the rest of the layer computes.

Per model, middle band (``bands``), mean off-diagonal cosine of:
* ``full``: the baseline's MLP product (reproduces the round-3 number);
* ``no_gain``: W_down W_up without the norm gains;
* ``drop_act_k``: full, with the rows and columns of the k residual
  coordinates of largest RMS removed. RMS is over 16 WikiText prompts,
  positions >= 16 (as the minis read them), pooled over middle-band inputs;
* ``drop_weight_k``: the same with coordinates ranked by their share of the
  products' energy (row + column), pooled over the middle band;
* ``drop_random_k``: k random coordinates (mean of 5 draws), the control.
Also: the residual's largest-coordinate RMS / median RMS, and the share of the
products' energy in the top-k coordinates' rows and columns.

Writes results/round3/<slug>/mlp_weight_check.json.
Usage: mlp_weight_check.py <hf-model> [<hf-model> ...]
"""
import gc
import json
import sys

import torch
from jlens.examples import load_wikitext_prompts
from jlens.fitting import valid_position_mask

from bands import bands
from common import DEV, ROOT_RESULTS, capture, load, release
from raw_weight_baseline import layer_products

KS = [1, 2, 4, 8, 16, 32, 64]
N_RANDOM = 5


def band_cos(P, keep=None):
    """Mean off-diagonal cosine of the products ``P`` [L, d, d], optionally
    restricted to residual coordinates ``keep`` (rows and columns)."""
    if keep is not None:
        P = P[:, keep][:, :, keep]
    X = P.flatten(1)
    X = X / X.norm(dim=1, keepdim=True)
    G = X @ X.T
    L = len(G)
    return float((G.sum() - G.diagonal().sum()) / (L * (L - 1)))


@torch.no_grad()
def run(model_name):
    hf_model, model, _ = load(model_name, lens_file=None)
    cfg = hf_model.config.get_text_config()
    n, d = model.n_layers, model.d_model
    lo, hi = bands(n)["middle"]
    mid = list(range(lo, hi + 1))

    # residual RMS per coordinate entering each middle-band block
    sq = torch.zeros(len(mid), d, dtype=torch.float64, device=DEV)
    count = 0
    for text in load_wikitext_prompts(16):
        ids = model.encode(text, max_length=128)
        tr = capture(model, ids)
        pos = valid_position_mask(ids.shape[1]).to(ids.device)
        for i, l in enumerate(mid):
            sq[i] += tr.states[l][0, pos].double().pow(2).sum(0)
        count += int(pos.sum())
        del tr
    rms = (sq / count).sqrt()  # [mid, d]
    act_rank = torch.argsort(rms.mean(0), descending=True).cpu()
    massive_ratio = float((rms.max(1).values / rms.median(1).values).mean())

    # products for the middle band
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q
    full, raw = [], []
    for l in mid:
        layer = model.layers[l]
        full.append(layer_products(layer, n_q, n_kv, hd)["MLP"])
        raw.append(layer.mlp.down_proj.weight.float() @ layer.mlp.up_proj.weight.float())
    full, raw = torch.stack(full), torch.stack(raw)
    release(hf_model)  # 32B weights + several [21, d, d] arrays do not fit on 80 GB together

    energy = full.pow(2)
    tot = energy.sum((1, 2), keepdim=True)
    coord_energy = ((energy.sum(2) + energy.sum(1)) / tot[:, :, 0]).mean(0)  # row + column share, pooled
    weight_rank = torch.argsort(coord_energy, descending=True).cpu()

    def keep_without(drop):
        mask = torch.ones(d, dtype=torch.bool)
        mask[drop] = False
        return mask.nonzero(as_tuple=True)[0].to(full.device)

    out = {"model": model_name, "n_layers": n, "d_model": d, "middle_band": [lo, hi],
           "full": band_cos(full), "no_gain": band_cos(raw), "massive_ratio": massive_ratio,
           "top_act_coords": act_rank[:16].tolist(), "top_weight_coords": weight_rank[:16].tolist(),
           "top8_overlap_act_weight": len(set(act_rank[:8].tolist()) & set(weight_rank[:8].tolist())),
           "drop_act": {}, "drop_weight": {}, "drop_random": {}, "energy_share_top_act": {}}
    gen = torch.Generator().manual_seed(0)
    for k in KS:
        out["drop_act"][k] = band_cos(full, keep_without(act_rank[:k]))
        out["drop_weight"][k] = band_cos(full, keep_without(weight_rank[:k]))
        out["drop_random"][k] = sum(band_cos(full, keep_without(torch.randperm(d, generator=gen)[:k]))
                                    for _ in range(N_RANDOM)) / N_RANDOM
        drop = act_rank[:k].to(full.device)
        rows_cols = energy[:, drop, :].sum((1, 2)) + energy[:, :, drop].sum((1, 2)) - energy[:, drop][:, :, drop].sum((1, 2))
        out["energy_share_top_act"][k] = float((rows_cols / tot[:, 0, 0]).mean())
    slug = model_name.split("/")[-1].lower()
    path = ROOT_RESULTS / "round3" / slug / "mlp_weight_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"{slug:24} full={out['full']:.3f} no_gain={out['no_gain']:.3f} massive={massive_ratio:.0f}x "
          + " ".join(f"k{k}: act={out['drop_act'][k]:.3f} w={out['drop_weight'][k]:.3f} rnd={out['drop_random'][k]:.3f}"
                     for k in (1, 4, 16, 64)), flush=True)
    del hf_model, model, full, raw, energy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
