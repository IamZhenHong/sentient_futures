"""Setup sanity check (folded into setup by the plan, not its own mini).

1. The lens loads and covers the expected layers.
2. Re-running blocks by hand from captured states reproduces the model's own
   forward pass (the plumbing Minis 1 and 2 rely on).
3. On a handful of factual prompts, the J-lens and logit lens read the answer
   token, and the J-lens surfaces it earlier than the logit lens.
"""
import json

import torch

from common import PREFIX, RESULTS, capture, load, run_sequence

PROMPTS = [
    ("The capital of France is", " Paris"),
    ("The Great Wall is located in", " China"),
    ("The native language of Lionel Messi is", " Spanish"),
    ("Mount Fuji is located in", " Japan"),
    ("The currency of the United Kingdom is the", " pound"),
    ("Barack Obama is a citizen of the", " United"),
    ("The Amazon River flows through", " Brazil"),
    ("Toyota was founded in", " Japan"),
    ("The chemical symbol for gold is", " Au"),
    ("William Shakespeare wrote in", " English"),
]


def first_rank(logits: torch.Tensor, token: int) -> int:
    return int((logits > logits[token]).sum())


def main():
    _, model, lens = load()
    tok = model.tokenizer
    print(lens)
    report = {"lens": repr(lens), "n_layers": model.n_layers, "prompts": []}

    # 2. Hand-run blocks must match the model's own forward pass.
    ids = model.encode(PREFIX + PROMPTS[0][0])
    trace = capture(model, ids)
    rerun = run_sequence(model, trace, list(range(model.n_layers)))
    diff = (rerun - trace.states[-1]).abs().max().item()
    scale = trace.states[-1].abs().max().item()
    print(f"hand-run vs native final residual: max|diff|={diff:.3e} (max|h|={scale:.1f})")
    report["rerun_max_abs_diff"] = diff
    report["rerun_scale"] = scale

    # 3. Lens readouts.
    layers = lens.source_layers
    for with_prefix in (False, True):
        for prompt, answer in PROMPTS:
            text = (PREFIX if with_prefix else "") + prompt
            answer_id = tok.encode(answer, add_special_tokens=False)[0]
            j_logits, final_logits, input_ids = lens.apply(model, text, layers=layers, positions=[-1])
            l_logits, _, _ = lens.apply(model, text, layers=layers, positions=[-1], use_jacobian=False)
            model_top = tok.decode(final_logits[0].argmax())
            j_ranks = [first_rank(j_logits[l][0], answer_id) for l in layers]
            l_ranks = [first_rank(l_logits[l][0], answer_id) for l in layers]
            first_top1 = lambda ranks: next((l for l, r in zip(layers, ranks) if r == 0), None)
            row = {
                "prefix": with_prefix,
                "prompt": prompt,
                "answer": answer,
                "seq_len": int(input_ids.shape[1]),
                "model_top1": model_top,
                "correct": model_top == tok.decode(answer_id),
                "jlens_first_top1_layer": first_top1(j_ranks),
                "logit_first_top1_layer": first_top1(l_ranks),
                "jlens_top1_by_layer": [tok.decode(j_logits[l][0].argmax()) for l in layers],
            }
            report["prompts"].append(row)
            print(
                f"prefix={with_prefix!s:5} len={row['seq_len']:3} {prompt!r:48} -> {model_top!r:12}"
                f" ok={row['correct']!s:5} J first@{row['jlens_first_top1_layer']} "
                f"logit first@{row['logit_first_top1_layer']}"
            )
        print()

    sample = report["prompts"][-len(PROMPTS)]
    print("J-lens top-1 by layer for", repr(sample["prompt"]), "(with prefix):")
    print(" | ".join(f"{l}:{t!r}" for l, t in zip(layers, sample["jlens_top1_by_layer"])))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "sanity_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
