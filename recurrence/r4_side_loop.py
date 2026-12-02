"""Round 4, optional side check: forcing a loop (back-patching).

Capacity only (what the layers *could* do if forced), so it does not enter
the verdict. On two-step questions the model gets wrong while getting both
one-step parts right (r4_two_step.py's filter), the residual at the last
position entering an earlier block a is moved toward the residual entering a
later block b (a < b <= n), by a fraction alpha in {0.25, 0.5, 1}, and the pass
continues from block a, so blocks a..b-1 run twice (Biran et al. 2024's
back-patching; damping as in the 2026 training-free looping papers). An answer
counts as fixed when the top-1 next token is the first token of the answer or
an alias.

1. Choose (a, b, alpha) on 30% of the wrong questions (best fix rate); also
   report the paper-style figure (share fixed by *some* pair at alpha = 1).
2. On the other 70%, with that one choice: fix rate, and two controls with the
   same a and alpha: a random push of the same size, and the later state from
   a different question of the same type.
3. Format check: is the middle entity readable (J-lens top 10) in the
   copied-in state? Reported for fixed and unfixed questions.
4. Harm check: the same choice on two-step questions the model gets right and
   on the second one-step prompts: share whose answer token is lost.
Pass (applied in r4_report.py): fix rate at least 10 points above the better
control, 95% bootstrap interval of the gap above zero.

Usage: r4_side_loop.py [max_dev=150] [max_test=400]
Writes $RECUR_RESULTS/side_loop/side_loop.json.
"""
import json
import sys
import time

import numpy as np
import torch

from common import DEV, MODEL, PREFIX, RESULTS, capture, lens_for_state, load, run_block
from r4_two_step import ITEMS, TOP_K_READ, first_token

OUT = RESULTS / "side_loop"
ALPHAS = (0.25, 0.5, 1.0)
DEV_FRAC = 0.3
MAX_BATCH = 96


def answer_tokens(tok, names):
    return {first_token(tok, a) for a in names}


@torch.no_grad()
def top1_from(model, trace, a, last_states):
    """Run blocks a..n-1 on trace.states[a] with the last position replaced by
    each row of ``last_states`` [B, d]; top-1 next token per row."""
    n = model.n_layers
    outs = []
    for i in range(0, len(last_states), MAX_BATCH):
        chunk = last_states[i:i + MAX_BATCH]
        hidden = trace.states[a].expand(len(chunk), -1, -1).clone()
        hidden[:, -1] = chunk.to(hidden.dtype)
        for blk in range(a, n):
            hidden = run_block(model, trace, blk, hidden)
        outs.append(model.unembed(hidden[:, -1]).argmax(-1).cpu())
    return torch.cat(outs)


@torch.no_grad()
def replay_diff(model, trace):
    """A "loop" that copies nothing (alpha 0) must reproduce the normal output:
    largest logit difference between rerunning blocks a..n-1 on the unchanged
    state and the native pass, over a few start blocks."""
    n = model.n_layers
    native = model.unembed(trace.states[n][0, -1]).float()
    worst = 0.0
    for a in sorted({1, n // 2, n - 1}):
        hidden = trace.states[a].clone()
        for blk in range(a, n):
            hidden = run_block(model, trace, blk, hidden)
        worst = max(worst, float((model.unembed(hidden[0, -1]).float() - native).abs().max()))
    return worst


def grid_fixes(model, trace, targets):
    """{(a, b, alpha): fixed} over every a < b <= n."""
    n = model.n_layers
    H = [s[0, -1].float() for s in trace.states]  # n+1 residuals
    res = {}
    for a in range(1, n):
        combos = [(b, al) for b in range(a + 1, n + 1) for al in ALPHAS]
        lasts = torch.stack([H[a] + al * (H[b] - H[a]) for b, al in combos])
        top = top1_from(model, trace, a, lasts)
        for (b, al), t in zip(combos, top.tolist()):
            res[(a, b, al)] = t in targets
    return res


def boot_ci(x, n_boot=2000, seed=0):
    g = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = [x[g.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    args = [int(a) for a in sys.argv[1:]]
    max_dev = args[0] if args else 150
    max_test = args[1] if len(args) > 1 else 400
    OUT.mkdir(parents=True, exist_ok=True)
    items = {it["uid"]: it for it in json.loads(ITEMS.read_text())}
    filt = json.loads((RESULTS / "two_step" / "filter.json").read_text())
    hf_model, model, lens = load()
    tok, n = model.tokenizer, model.n_layers
    enc = lambda text: model.encode(PREFIX + text)

    wrong = []
    for r in filt:
        if r["c1"] and r["c2"] and not r["c12"]:
            it = items[r["uid"]]
            tr = capture(model, enc(it["p12"]))
            tg = answer_tokens(tok, it["aliases3"])
            if int(model.unembed(tr.states[-1][0, -1]).argmax()) not in tg:  # wrong at the first token too
                wrong.append(it)
    rng = np.random.default_rng(0)
    rng.shuffle(wrong)
    n_dev = int(round(DEV_FRAC * len(wrong)))
    dev, test = wrong[:n_dev][:max_dev], wrong[n_dev:][:max_test]
    print(f"{len(wrong)} wrong questions: dev {len(dev)}, test {len(test)}", flush=True)
    res = {"model": MODEL, "n_wrong": len(wrong), "n_dev": len(dev), "n_test": len(test)}
    if wrong:
        res["replay_max_logit_diff"] = replay_diff(model, capture(model, enc(wrong[0]["p12"])))
        print("replay check (must be ~0):", res["replay_max_logit_diff"], flush=True)
        assert res["replay_max_logit_diff"] < 1e-2, "rerunning the blocks does not reproduce the native pass"
    if len(dev) < 5 or len(test) < 10:
        (OUT / "side_loop.json").write_text(json.dumps(res, indent=1))
        print("too few wrong questions")
        return

    t0 = time.time()
    tally, any_fix = {}, []
    for i, it in enumerate(dev):
        g = grid_fixes(model, capture(model, enc(it["p12"])), answer_tokens(tok, it["aliases3"]))
        for k, v in g.items():
            tally[k] = tally.get(k, 0) + v
        any_fix.append(any(v for (a, b, al), v in g.items() if al == 1.0))
        print(f"  dev {i + 1}/{len(dev)}  {time.time() - t0:.0f}s", flush=True)
    a, b, al = max(sorted(tally), key=lambda k: tally[k])
    res.update({"choice": {"a": a, "b": b, "alpha": al, "dev_fix_rate": tally[(a, b, al)] / len(dev)},
                "paper_style_some_pair_fixes_dev": float(np.mean(any_fix))})

    # states entering block b for every test question, for the wrong-question control
    by_type = {}
    traces = []
    for it in test:
        tr = capture(model, enc(it["p12"]))
        traces.append(tr)
        by_type.setdefault(it["type"], []).append(len(traces) - 1)
    Jb = lens_for_state(lens, b, n, "fixed")
    Jb = None if Jb is None else Jb.to(DEV).float()
    fixed, rand_fixed, other_fixed, readable = [], [], [], []
    g = torch.Generator().manual_seed(0)
    for i, (it, tr) in enumerate(zip(test, traces)):
        tg = answer_tokens(tok, it["aliases3"])
        Ha, Hb = tr.states[a][0, -1].float(), tr.states[b][0, -1].float()
        pool = [j for j in by_type[it["type"]] if j != i] or [j for j in range(len(test)) if j != i]
        Hb_other = traces[pool[int(rng.integers(len(pool)))]].states[b][0, -1].float()
        r = torch.randn(Ha.shape, generator=g).to(Ha.device)
        r = r / r.norm() * (Hb - Ha).norm()
        lasts = torch.stack([Ha + al * (Hb - Ha), Ha + al * r, Ha + al * (Hb_other - Ha)])
        top = top1_from(model, tr, a, lasts).tolist()
        fixed.append(top[0] in tg)
        rand_fixed.append(top[1] in tg)
        other_fixed.append(top[2] in tg)
        x = Hb if Jb is None else Jb @ Hb
        lp = model.unembed(x).float()
        e2 = first_token(tok, it["e2"])
        readable.append(bool((lp > lp[e2]).sum() < TOP_K_READ))
    fixed, rand_fixed, other_fixed, readable = map(np.array, (fixed, rand_fixed, other_fixed, readable))
    best_ctl = rand_fixed if rand_fixed.mean() >= other_fixed.mean() else other_fixed
    res["test"] = {"fix_rate": float(fixed.mean()), "random_push_fix_rate": float(rand_fixed.mean()),
                   "wrong_question_fix_rate": float(other_fixed.mean()),
                   "gap_vs_better_control": float(fixed.mean() - best_ctl.mean()),
                   "gap_ci": boot_ci(fixed.astype(float) - best_ctl.astype(float)),
                   "middle_entity_readable_fixed": float(readable[fixed].mean()) if fixed.any() else None,
                   "middle_entity_readable_unfixed": float(readable[~fixed].mean()) if (~fixed).any() else None}

    # harm check
    harm = {}
    right = [items[r["uid"]] for r in filt if r["c1"] and r["c2"] and r["c12"]][:200]
    for name, key in (("two_step_right", "p12"), ("one_step_2", "p2")):
        lost = []
        for it in right:
            tr = capture(model, enc(it[key]))
            tg = answer_tokens(tok, it["aliases3"])
            if int(model.unembed(tr.states[-1][0, -1]).argmax()) not in tg:
                continue
            Ha, Hb = tr.states[a][0, -1].float(), tr.states[b][0, -1].float()
            lost.append(int(top1_from(model, tr, a, (Ha + al * (Hb - Ha))[None])[0]) not in tg)
        harm[name] = {"n": len(lost), "share_lost": float(np.mean(lost)) if lost else None}
    res["harm"] = harm
    (OUT / "side_loop.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
