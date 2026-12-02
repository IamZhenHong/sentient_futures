"""Round 4: the "yes" references from Huginn-0125, a model that really loops.

Huginn-0125 (Geiping et al. 2025) runs one 4-layer block r times:
s_t = R(s_{t-1}, e). Its passes are the same step by construction, so the
round-4 measures on its passes show what "yes" looks like on real data.

``main``: on Huginn's round-2 prompt set (one-step facts), the change made by
every pass at the answer position, Delta_t = s_t - s_{t-1} for t = 1..32 (seeded
initial state), then the main test's measures over the middle third of the
passes (dirblind.layer_matrices), and the reaction-map profiles of those passes
(the Mini 4 estimator applied to f(s) = R(s, e) - s on WikiText prompts). The
largest profile gap between nearby passes is the rule-out threshold.

``probe``: the two-step probe on Huginn. Greedy answers (8 tokens, decoded
pass by pass with 32 passes per token, stopping once no name can still match)
filter the questions it gets fully right; lookups are located per pass as in r4_two_step.py:
lookup 1 by Patchscopes (the latent after pass t, patched into the identity
prompt after pass t, the remaining passes and the coda run as usual), lookup 2
by Huginn's own exit readout (coda + head, which it was trained to apply after
any number of passes) of its answer token at the last position; lookup bands are passes t1-2..t1 and t2-2..t2, changes
s_t1 - s_(t1-3) at the first phrase's end and s_t2 - s_(t2-3) at the last
position; then debiased CKA and the held-out rotation match, with floors.

Needs Huginn's transformers 4.x install (PYTHONPATH=/workspace/hf4).
Usage: r4_huginn.py main [n_prompts=826] [n_jacobian_prompts=16]
       r4_huginn.py probe [max_items=3000]
Writes results/round4/huginn-0125/{main_test,two_step}/.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import dirblind as db
from common import DEV, PREFIX, ROOT_RESULTS, bands, seed_everything
from looped_trajectory import load_huginn

OUT = Path(os.environ.get("R4_DIR", ROOT_RESULTS / "round4")) / "huginn-0125"
N_STEPS = 32
SEED = 0
MAX_SEQ_LEN = 128
DIM_BATCH = int(os.environ.get("MINI4_DIM_BATCH", 128))
TOP_K_READ = 10


def states(model, ids, n_steps=N_STEPS, seed=SEED):
    """e and s_0..s_n (each [1, T, d])."""
    e, _ = model.embed_inputs(ids)
    torch.manual_seed(seed)
    s = model.initialize_state(e)
    out = [s]
    for t in range(n_steps):
        s, _, _ = model.iterate_one_step(e, s, current_step=t)
        out.append(s)
    return e, out


@torch.no_grad()
def pass_updates(model, tok, texts):
    """Each pass's change and its input state at the answer position, [N, 32, d]."""
    X = Xin = None
    t0 = time.time()
    for i, text in enumerate(texts):
        ids = tok.encode(text, return_tensors="pt", add_special_tokens=True).to(DEV)
        _, S = states(model, ids)
        d = torch.stack([(S[t + 1] - S[t])[0, -1].float() for t in range(N_STEPS)])  # [32, d]
        if X is None:
            X, Xin = torch.zeros(len(texts), N_STEPS, d.shape[-1]), torch.zeros(len(texts), N_STEPS, d.shape[-1])
        X[i] = d.cpu()
        Xin[i] = torch.stack([S[t][0, -1].float() for t in range(N_STEPS)]).cpu()
        if i % 200 == 0:
            print(f"  passes {i}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    return X, Xin


def pass_jacobians(model, tok, prompts, passes):
    """Mean Jacobian of f(s) = R(s, e) - s at each pass in ``passes`` (the Mini 4
    estimator), [len(passes), d, d] fp32."""
    from jlens.fitting import valid_position_mask

    sums = None
    t0 = time.time()
    for i, text in enumerate(prompts):
        ids = tok.encode(text, return_tensors="pt", add_special_tokens=True, truncation=True,
                         max_length=MAX_SEQ_LEN).to(DEV)
        T = ids.shape[1]
        valid = valid_position_mask(T).nonzero(as_tuple=True)[0].to(DEV)
        with torch.no_grad():
            e, S = states(model, ids, n_steps=max(passes))
        d = e.shape[-1]
        if sums is None:
            sums = torch.zeros(len(passes), d, d)
        eB = e.expand(DIM_BATCH, T, d)
        for j, t in enumerate(passes):  # pass t maps s_{t-1} -> s_t
            x = S[t - 1].detach().expand(DIM_BATCH, T, d).clone().requires_grad_(True)
            with torch.enable_grad():
                y, _, _ = model.iterate_one_step(eB, x, current_step=t - 1)
                f = y - x
                cot = torch.zeros_like(f)
                b_idx = torch.arange(DIM_BATCH, device=f.device)
                for start in range(0, d, DIM_BATCH):
                    m = min(DIM_BATCH, d - start)
                    cot.zero_()
                    cot[b_idx[:m, None], valid[None, :], start + b_idx[:m, None]] = 1.0
                    (g,) = torch.autograd.grad(f, x, cot, retain_graph=start + DIM_BATCH < d)
                    sums[j, start: start + m] += g[:m, valid].float().mean(1).cpu()
            del x, y, f
        print(f"  jacobians {i + 1}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    return sums / len(prompts)


def main_ref(n_prompts=826, n_jac=16):
    out = OUT / "main_test"
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    tok, model = load_huginn()
    items = json.loads((ROOT_RESULTS / "round2" / "huginn-0125" / "prompts.json").read_text())[:n_prompts]
    X, Xin = pass_updates(model, tok, [it["text"] for it in items])
    lo, hi = bands(N_STEPS)["middle"]
    idx = list(range(lo, hi + 1))  # Delta index; pass t = index + 1
    M, k = db.layer_matrices(X, idx, device=DEV, inputs=Xin)
    res = {"model": "tomg-group-umd/huginn-0125", "n_prompts": len(items), "n_steps": N_STEPS,
           "passes": [i + 1 for i in idx], "proc_k": k, **{f"{n}_near": db.near_mean(v) for n, v in M.items()},
           "update_norm_mean": [float(X[:, i].norm(dim=-1).mean()) for i in idx]}
    if n_jac > 0:
        from r4_main_test import profiles

        # Under Huginn's transformers 4.x install, `datasets` cannot be imported
        # (its huggingface_hub is too old), so the runner saves the WikiText
        # prompts from the main environment first (R4_WIKITEXT).
        if os.environ.get("R4_WIKITEXT"):
            prompts = json.loads(Path(os.environ["R4_WIKITEXT"]).read_text())[:n_jac]
        else:
            from jlens.examples import load_wikitext_prompts
            prompts = load_wikitext_prompts(n_jac)
        U = pass_jacobians(model, tok, prompts, [i + 1 for i in idx])
        curves, D = profiles(U)
        res["n_jacobian_prompts"] = n_jac
        res["profile_distance_near"] = db.near_mean(D)
        res["profile_distance_max_near"] = float(max(D[a, b] for a in range(len(idx)) for b in range(len(idx))
                                                     if a != b and abs(a - b) <= 3))
        res["sanity_rotated_copy"] = db.rotated_copy_check(X[:, idx[len(idx) // 2]].to(DEV), U[len(idx) // 2])
        np.savez(out / "matrices.npz", passes=np.array(res["passes"]), profile_distance=D, energy_curves=curves, **M)
    else:
        np.savez(out / "matrices.npz", passes=np.array(res["passes"]), **M)
    (out / "main_test.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k_: v for k_, v in res.items() if "near" in k_}, indent=1))


# ---------------------------------------------------------------- probe
def can_still_match(text, names):
    t = text.split("\n")[0].strip().lower()
    return "\n" not in text.strip() and any(a.strip().lower().startswith(t) for a in names)


@torch.no_grad()
def greedy_answer(model, tok, text, names, max_new=8):
    from r4_two_step import matches

    ids = tok.encode(text, return_tensors="pt", add_special_tokens=True).to(DEV)
    n0 = ids.shape[1]
    out = ""
    for _ in range(max_new):
        _, S = states(model, ids)
        nxt = int(model.predict_from_latents(S[-1]).logits[0, -1].argmax())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=DEV)], 1)
        out = tok.decode(ids[0, n0:], skip_special_tokens=True)
        t = out.strip().lower()
        if any(t.startswith(a.strip().lower()) for a in names):
            return out, True, int(ids[0, n0])
        if not can_still_match(out, names):
            return out, False, int(ids[0, n0])
    return out, matches(out, names), int(ids[0, n0])


class HuginnPatchscope:
    """r4_two_step.Patchscope for Huginn: the latent after pass t at the first
    phrase's end replaces "x"'s latent after pass t in the identity prompt; the
    remaining passes and the coda run as usual."""

    def __init__(self, model, tok):
        from r4_two_step import PATCH_PROMPT

        self.model = model
        ids = tok.encode(PATCH_PROMPT, return_tensors="pt", add_special_tokens=True).to(DEV)
        self.x_pos = ids.shape[1] - 2
        self.e, self.S = states(model, ids)

    @torch.no_grad()
    def top1(self, t, state):
        s = self.S[t].clone()
        s[0, self.x_pos] = state.to(s.dtype)
        for u in range(t, N_STEPS):
            s, _, _ = self.model.iterate_one_step(self.e, s, current_step=u)
        return int(self.model.predict_from_latents(s).logits[0, -1].argmax())

    def first(self, latents, targets):
        for t in range(1, N_STEPS + 1):
            if self.top1(t, latents[t]) in targets:
                return t
        return None


@torch.no_grad()
def probe(max_items=3000):
    from r4_two_step import FORCE_CORRECT, FORCE_LOOKUPS, ITEMS, direction_blind

    out = OUT / "two_step"
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load_huginn()
    ps = HuginnPatchscope(model, tok)
    items = json.loads(ITEMS.read_text())[:max_items]
    t0 = time.time()
    rows, drops, counts = [], {}, {"items": len(items), "fully_right": 0}
    for i, it in enumerate(items):
        g12 = greedy_answer(model, tok, PREFIX + it["p12"], it["aliases3"])
        ok = FORCE_CORRECT or (g12[1] and all(greedy_answer(model, tok, PREFIX + it[p], it[a])[1]
                                              for p, a in (("p1", "aliases2"), ("p2", "aliases3"))))
        if i % 100 == 0:
            print(f"  {i}/{len(items)} fully right {counts['fully_right']} kept {len(rows)}  {time.time() - t0:.0f}s",
                  flush=True)
        if not ok:
            continue
        counts["fully_right"] += 1
        ids = tok.encode(PREFIX + it["p12"], return_tensors="pt", add_special_tokens=True).to(DEV)
        cut = tok.encode(PREFIX + it["cut"], return_tensors="pt", add_special_tokens=True).to(DEV)
        Lc = cut.shape[1]
        if Lc >= ids.shape[1] or not torch.equal(ids[0, :Lc], cut[0]):
            drops["tokenisation"] = drops.get("tokenisation", 0) + 1
            continue
        p1 = Lc - 1
        _, S = states(model, ids)
        lp = torch.stack([torch.log_softmax(model.predict_from_latents(s).logits[0, [p1, -1]].float(), -1)
                          for s in S])  # [33, 2, V]
        t1 = ps.first([s_[0, p1] for s_ in S], {tok.encode(" " + a.strip(), add_special_tokens=False)[0]
                                                for a in it["aliases2"]})
        t2 = _first(lp[:, 1], g12[2])
        if FORCE_LOOKUPS:
            t1, t2 = FORCE_LOOKUPS
        reason = ("never_readable" if t1 is None or t2 is None else "lookup1_too_early" if t1 < 3
                  else "bands_overlap" if t2 - t1 < 3 else None)
        if reason:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        rows.append({"uid": it["uid"], "t1": t1, "t2": t2, "dA": (S[t1] - S[t1 - 3])[0, p1].float().cpu(),
                     "dB": (S[t2] - S[t2 - 3])[0, -1].float().cpu()})
    res = {"model": "tomg-group-umd/huginn-0125", "counts": counts, "drops": drops, "n": len(rows)}
    if len(rows) >= 8:
        XA = torch.stack([r["dA"] for r in rows]).double()
        XB = torch.stack([r["dB"] for r in rows]).double()
        res["lookup"] = direction_blind(XA, XB)
        res["t1_median"] = float(np.median([r["t1"] for r in rows]))
        res["t2_median"] = float(np.median([r["t2"] for r in rows]))
    (out / "two_step.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "lookup"}, indent=1))
    if "lookup" in res:
        print({m: round(v, 4) for m, v in res["lookup"].items() if isinstance(v, float)})


def _first(lp, target):
    rank = (lp > lp[:, target:target + 1]).sum(-1)
    rank[0] = 10 ** 9  # s_0 is the random initial state, not a pass
    hit = (rank < TOP_K_READ).nonzero(as_tuple=True)[0]
    return int(hit[0]) if len(hit) else None


if __name__ == "__main__":
    cmd, rest = sys.argv[1], [int(a) for a in sys.argv[2:]]
    if cmd == "main":
        main_ref(*rest)
    elif cmd == "probe":
        probe(*rest)
    else:
        raise SystemExit(__doc__)
