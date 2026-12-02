"""Trajectory study on a genuinely recurrent decoder: Huginn-0125.

The trajectory study found that Qwen and Llama settle on the answer across depth
(later on harder prompts) by an abrupt late commit, whereas the tied ALBERT
refines gradually with alternating steps. ALBERT differs from them in more than
recurrence (masked LM, post-LN, encoder), so the shape difference could come
from any of those. Huginn-0125 (Geiping et al. 2025, arXiv 2502.05171) is an
autoregressive decoder whose middle is one 4-layer block applied r times:
prelude -> s_0 (random) -> s_t = R(s_{t-1}, e) for t = 1..r -> coda -> head.
It was trained with a random number of iterations, so the coda and head can
read the latent after any number of steps: that readout is what the model
outputs when run with num_steps = t, and it is the matched analogue of reading
every layer of Qwen.

For every prompt, at the answer position and every step t = 0..T: log-probs of
the exit readout, KL to the final prediction, target log-prob, rank and top-1;
relative step size, turning cosine and cosine to the final latent (as
trajectory.py). Settling step: first t from which the final top-1 stays top-1.
Same prompts (the pool and the wrong-set pool, answers re-tokenized; single-token
answers only), same difficulty groups and tests as trajectory.py. A second
initial-noise seed on the first prompts checks that settling does not depend on
the random s_0.

Usage: looped_trajectory.py [n_steps=64] [n_seed_check=200]
Writes results/round2/huginn-0125/{prompts,prompts_wrong}.json and
trajectory/{trajectory_arrays.npz,trajectory_summary.json}.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import trajectory as T
from common import DEV, ROOT_RESULTS, seed_everything

NAME = "tomg-group-umd/huginn-0125"
OUT = Path(os.environ.get("RECUR_RESULTS", ROOT_RESULTS / "round2" / "huginn-0125"))


def load_huginn():
    tok = AutoTokenizer.from_pretrained(NAME)
    try:
        model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16, trust_remote_code=True)
    return tok, model.to(DEV).eval()


def build_items(tok):
    """Pool prompts whose answer is one Huginn token, with Huginn's answer id."""
    pools = {}
    for name in ("prompts", "prompts_wrong"):
        keep = []
        for it in json.loads((ROOT_RESULTS / f"{name}.json").read_text()):
            ids = tok.encode(it["answer"], add_special_tokens=False)
            if len(ids) == 1:
                keep.append({**it, "answer_id": ids[0]})
        pools[name] = keep
    return pools


@torch.no_grad()
def trajectory(model, tok, item, n_steps, seed):
    ids = tok.encode(item["text"], return_tensors="pt", add_special_tokens=True).to(DEV)
    torch.manual_seed(seed)
    e, _ = model.embed_inputs(ids)
    s = model.initialize_state(e)
    H, LP = [], []
    for t in range(n_steps + 1):
        if t:
            s, _, _ = model.iterate_one_step(e, s, current_step=t - 1)
        H.append(s[0, -1].float())
        LP.append(torch.log_softmax(model.predict_from_latents(s).logits[0, -1].float(), -1))
    return torch.stack(H), torch.stack(LP)


def run(model, tok, items, n_steps, seed=0, log_every=200):
    rows = []
    t0 = time.time()
    for i, item in enumerate(items):
        H, lp = trajectory(model, tok, item, n_steps, seed)
        target = int(lp[-1].argmax())
        row = {"target": target, "answer_id": item["answer_id"], "relation_id": item["relation_id"],
               "final_answer_logprob": float(lp[-1, item["answer_id"]]), "correct": target == item["answer_id"]}
        row["exit_kl"], row["exit_tgt_logp"], row["exit_rank"] = T.readout_metrics(lp, target)
        row["step"], row["turn"], row["cos_final"] = T.motion(H)
        rows.append(row)
        if i % log_every == 0:
            print(f"  {i}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    seed_everything(0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_steps = int(args[0]) if args else 64
    n_seed = int(args[1]) if len(args) > 1 else 200
    n_correct = int(args[2]) if len(args) > 2 else 1000
    n_wrong = int(args[3]) if len(args) > 3 else 500
    tok, model = load_huginn()
    pools = build_items(tok)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.json").write_text(json.dumps(pools["prompts"][:n_correct]))
    (OUT / "prompts_wrong.json").write_text(json.dumps(pools["prompts_wrong"][:n_wrong]))
    items = pools["prompts"][:n_correct] + pools["prompts_wrong"][:n_wrong]
    print(f"Huginn-0125, {n_steps} steps: {len(pools['prompts'][:n_correct])} pool + "
          f"{len(pools['prompts_wrong'][:n_wrong])} wrong-pool prompts with single-token answers", flush=True)
    rows = run(model, tok, items, n_steps)
    summ = T.summarise(rows, n_steps, ("exit",))
    summ.update(model=NAME, n_steps=n_steps, readout="model's own exit (coda + head) after t steps",
                accuracy=float(np.mean([r["correct"] for r in rows[:len(pools['prompts'][:n_correct])]])))
    # Does settling depend on the random initial latent? Re-run the first prompts with another seed.
    if n_seed:
        rows2 = run(model, tok, items[:n_seed], n_steps, seed=1, log_every=10 ** 9)
        same = [(a, b) for a, b in zip(rows[:n_seed], rows2) if a["correct"] and b["correct"]]
        s1 = np.array([T.settle(np.asarray(a["exit_rank"]) == 0) for a, _ in same])
        s2 = np.array([T.settle(np.asarray(b["exit_rank"]) == 0) for _, b in same])
        summ["seed_check"] = {"n": len(same), "same_final_top1": float(np.mean([a["target"] == b["target"] for a, b in zip(rows[:n_seed], rows2)])),
                              "settle_spearman": T.spearman(s1, s2) if len(same) > 3 else None,
                              "settle_mean_abs_diff": float(np.mean(np.abs(s1 - s2))) if len(same) else None}
    out = OUT / "trajectory"
    out.mkdir(parents=True, exist_ok=True)
    T.save_rows(rows, out / "trajectory_arrays.npz")
    (out / "trajectory_summary.json").write_text(json.dumps(summ, indent=1))
    for g, rec in summ["groups"].items():
        print(f"{g:7} n={summ['n'][g]:4}  settle(top-1) {rec['exit_settle_top1']['mean']:.1f}/{n_steps}  "
              f"settle(KL<{T.KL_SETTLE}) {rec['exit_settle_kl']['mean']:.1f}")
    print("accuracy on the pool:", summ["accuracy"], " KL-monotone step fraction:", summ["exit_kl_monotone_frac"])
    print("tests:", json.dumps(summ["tests"], indent=1))
    print("seed check:", json.dumps(summ.get("seed_check"), indent=1))


if __name__ == "__main__":
    main()
