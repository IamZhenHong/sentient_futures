"""Per-model sanity check for the block-level machinery (round 3, new families).

Before any mini runs on a model, check on a few prompts that
1. replaying every block from the embedding output with ``run_block`` (each
   block with its own captured kwargs) reproduces the native forward pass
   exactly, and each block's output equals the next state;
2. the hooked update (``update_writers``: attention + MLP, or Gemma's post-norm
   outputs) equals out - in (cosine). The reference out - in is a difference
   of bf16 tensors, which loses precision where the update is small next to
   the residual (Qwen3-32B: worst layer 0.989), so the test is mean >= 0.995
   and worst >= 0.95; a missing post-norm or a wrong hook gives far lower
   values in most layers;
3. ``concept_readout``'s gain matches the final norm (Gemma: 1 + w);
4. the J-lens readout of the second-to-last block's output agrees with the
   model's own top-1 at the answer position (lens loads and lines up).
Exits non-zero if 1-3 fail. Writes RESULTS/replay_check.json.

Usage: replay_check.py [n_prompts]
"""
import json
import sys

import torch

from common import (MODEL, RESULTS, capture, concept_readout, layer_types, load, prompts_file, run_block,
                    run_block_update, run_sequence)


@torch.no_grad()
def main():
    n_prompts = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    hf_model, model, lens = load()
    prompts = json.loads(prompts_file().read_text())[:n_prompts]
    n = model.n_layers
    out = {"model": MODEL, "n_layers": n, "d_model": model.d_model, "layer_types": layer_types(model),
           "replay_max_abs_diff": 0.0, "block_output_max_abs_diff": 0.0, "update_cos_min": 1.0, "update_cos_mean": 0.0,
           "lens_top1_agree": 0, "native_top1_is_answer": 0, "n_prompts": len(prompts)}
    coss = []
    for item in prompts:
        ids = model.encode(item["text"])
        trace = capture(model, ids)
        replay = run_sequence(model, trace, list(range(n)))
        out["replay_max_abs_diff"] = max(out["replay_max_abs_diff"], float((replay - trace.states[n]).abs().max()))
        for l in range(n):
            s = trace.states[l]
            o, upd = run_block_update(model, trace, l, s)
            out["block_output_max_abs_diff"] = max(out["block_output_max_abs_diff"],
                                                   float((o - trace.states[l + 1]).abs().max()))
            ref = (o.float() - s.float()).flatten()
            cos = float(upd.flatten() @ ref / (upd.norm() * ref.norm()))
            out["update_cos_min"] = min(out["update_cos_min"], cos)
            coss.append(cos)
        native = hf_model(input_ids=ids).logits[0, -1].float()
        top1 = int(native.argmax())
        out["native_top1_is_answer"] += int(top1 == item.get("answer_id", -1))
        h = trace.states[n - 1][0, -1].float()  # output of block n-2
        J = lens.jacobians[n - 2].to(h.device).float()
        out["lens_top1_agree"] += int(int(model.unembed((h @ J.T)[None]).float()[0].argmax()) == top1)

    out["update_cos_mean"] = float(sum(coss) / len(coss))
    W_U, gamma = concept_readout(model)
    norm = model._final_norm
    x = torch.randn(8, model.d_model, device=W_U.device)
    eps = getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))
    expect = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma.to(x.device)
    got = norm(x.to(norm.weight.dtype)).float()
    out["final_norm_gain_rel_err"] = float((got - expect).norm() / expect.norm())

    ok = (out["replay_max_abs_diff"] == 0.0 and out["block_output_max_abs_diff"] == 0.0
          and out["update_cos_mean"] >= 0.995 and out["update_cos_min"] >= 0.95
          and out["final_norm_gain_rel_err"] < 0.02)
    out["pass"] = ok
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "replay_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
