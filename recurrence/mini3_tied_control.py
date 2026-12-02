"""Mini 3: tied-model control on ALBERT-xxlarge-v2.

ALBERT applies one shared layer 12 times, so recurrence is true by
construction. Minis 1 and 2 run unchanged through the same block-level
interface. Two of their measurements are fixed analytically for a tied model
(same-input update cosine = 1, repeat = the unmodified run), so on those the
run validates the pipeline; the informative references are the natural-input
update similarity (each pass on the state it really receives), the skip and
random floors, and the gap between repeat and skip.

Caveats from the plan: ALBERT is a masked-LM encoder (the answer position is a
[MASK] slot) and differs from Qwen in training as well as tying, so this is a
signature to compare against, not a controlled toggle. No J-lens exists for
ALBERT, so its Mini 1 comparisons are in raw residual space only.
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

import mini2_repeat_skip_swap as mini2
from common import RESULTS, Trace
from mini1_layer_similarity import band_stats, heatmap, pair_on_natural_inputs, unit

MODEL = "albert/albert-xxlarge-v2"


class AlbertBackend:
    name = "ALBERT-xxlarge-v2 (tied)"

    def __init__(self, model_name: str = MODEL, **model_kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.hf_model = AutoModelForMaskedLM.from_pretrained(model_name, dtype=torch.float32, **model_kwargs).cuda().eval()
        cfg = self.hf_model.config
        assert cfg.num_hidden_groups == 1 and cfg.inner_group_num == 1, "expected one shared layer"
        self.group = self.hf_model.albert.encoder.albert_layer_groups[0]
        self.n_layers = cfg.num_hidden_layers
        self.d_model = cfg.hidden_size

    def encode(self, item):
        ids = self.tokenizer(item["albert_text"], return_tensors="pt").input_ids.cuda()
        pos = int((ids[0] == self.tokenizer.mask_token_id).nonzero()[0])
        return ids, pos

    @torch.no_grad()
    def capture(self, input_ids):
        inputs, outputs, extra = [], [], {}

        def pre(module, args, kwargs):
            inputs.append(args[0])
            if not extra:
                extra.update(args=args[1:], kwargs=kwargs)

        def post(module, args, output):
            outputs.append(output if torch.is_tensor(output) else output[0])

        handles = [self.group.register_forward_pre_hook(pre, with_kwargs=True), self.group.register_forward_hook(post)]
        try:
            self.hf_model.albert(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()
        assert len(inputs) == self.n_layers
        return Trace(input_ids=input_ids, states=inputs + [outputs[-1]], block_kwargs=extra)

    @torch.no_grad()
    def run_block(self, trace, block, hidden):
        # Every block index is the same shared module; ``block`` is unused by design.
        out = self.group(hidden, *trace.block_kwargs["args"], **trace.block_kwargs["kwargs"])
        return out if torch.is_tensor(out) else out[0]

    def logits(self, hidden):
        return self.hf_model.predictions(hidden)


def build_prompts(backend):
    """Qwen's CounterFact items (correct and wrong) with the answer turned into a
    [MASK] slot, kept when the answer is one ALBERT token and ALBERT gets it."""
    tok = backend.tokenizer
    candidates = json.loads((RESULTS / "prompts.json").read_text()) + json.loads((RESULTS / "prompts_wrong.json").read_text())
    kept = []
    for item in candidates:
        answer_ids = tok(item["answer"].strip(), add_special_tokens=False).input_ids
        if len(answer_ids) != 1:
            continue
        item = dict(item, albert_text=f"{item['text']} {tok.mask_token}.", albert_answer_id=answer_ids[0])
        ids, pos = backend.encode(item)
        with torch.no_grad():
            pred = backend.hf_model(input_ids=ids).logits[0, pos].argmax().item()
        if pred == answer_ids[0]:
            kept.append(dict(item, answer_id=answer_ids[0]))
    print(f"ALBERT prompt set: {len(kept)} correct of {len(candidates)} candidates")
    return kept


@torch.no_grad()
def mini1_raw(backend, prompts):
    """Mini 1 in raw residual space: D[p, m, l] = block_l(s_m) - s_m at the answer slot."""
    n, d = backend.n_layers, backend.d_model
    D = torch.empty(len(prompts), n, n, d)
    for i, item in enumerate(prompts):
        ids, pos = backend.encode(item)
        trace = backend.capture(ids)
        S = torch.cat(trace.states[:n], dim=0)
        for l in range(n):
            D[i, :, l] = (backend.run_block(trace, l, S) - S)[:, pos].cpu()
    mean = D.mean(0)
    idx = torch.arange(n)
    cos = lambda A, B: unit(A) @ unit(B).transpose(-1, -2)
    S = {
        "raw": cos(D, D).mean(0).numpy(),
        "raw_centred": cos(D - mean, D - mean).mean(0).numpy(),
        "raw_shuffled": cos(D, D.roll(1, dims=0)).mean(0).numpy(),
    }
    nat = D[:, idx, idx]
    H = {k: pair_on_natural_inputs(v) for k, v in S.items()}
    H["natural_raw"] = cos(nat, nat).mean(0).numpy()
    return S, H


def main():
    torch.manual_seed(0)
    backend = AlbertBackend()
    prompts = build_prompts(backend)[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    out = RESULTS / "mini3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "albert_prompts.json").write_text(json.dumps(prompts, indent=1))

    t0 = time.time()
    S, H = mini1_raw(backend, prompts)
    summary = {k: band_stats(v) for k, v in H.items()}
    summary["n_prompts"] = len(prompts)
    for k in ("raw", "raw_centred", "raw_shuffled", "natural_raw"):
        s = summary[k]
        print(f"ALBERT Mini1 {k:13} early={s['early']:.3f} middle={s['middle']:.3f} late={s['late']:.3f} adjacent={s['adjacent_mean']:.3f}")
    print(f"  ({time.time() - t0:.0f}s)")
    np.savez_compressed(out / "mini3_mini1_arrays.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"H_{k}": v for k, v in H.items()})
    (out / "mini3_mini1_summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (k, title) in zip(axes, (("raw", "same input (= 1 by construction)"), ("raw_centred", "same input, prompt-centred"), ("natural_raw", "each pass on its own input"))):
        fig.colorbar(heatmap(ax, H[k], f"ALBERT (tied) Mini 1: {title}"), ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "mini3_mini1_heatmaps.png", dpi=130)

    mini2.run(backend, prompts[: mini2.N_PROMPTS], out / "mini2_albert")


if __name__ == "__main__":
    main()
