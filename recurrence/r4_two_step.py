"""Round 4, two-step probe: does the model run the same step at two depths?

"The author of the novel Nineteen Eighty-Four was born in the city of" needs
one kind of step, a fact lookup, twice in one ordinary forward pass:
lookup 1 (novel -> George Orwell), then lookup 2 (Orwell -> Motihari).
Following Biran et al. 2024 / Yang et al. 2024, the middle entity is read at
the last token of the first phrase ("... Nineteen Eighty-Four") and the answer
at the last position.

``build`` (Mac): sample TwoHopFact (soheeyang/TwoHopFact, 45,595 questions of
52 types) into results/round4/twohop_items.json, capped per type.

``run`` (pod), per model:

1. Filter: greedy continuations (8 tokens) of the two one-step prompts and the
   two-step prompt; an answer counts if the continuation starts with the
   entity or one of its aliases. Kept: questions the model gets fully right.
   Also saved: questions with both one-step parts right but the two-step
   question wrong (for r4_side_loop.py).
2. Locate. Lookup 1 ends at l1, the first depth m at which the state at the
   end of the first phrase, patched into an identity prompt ("Syria: Syria;
   Leonardo DiCaprio: Leonardo DiCaprio; Samsung: Samsung; x:", at "x", same
   depth; Patchscopes, as Biran et al.), makes the model name the middle entity
   (top-1 = the first token of the entity or an alias). The J-lens cannot do
   this: it reads that position's next-token prediction (" was"), and on the
   smoke questions the middle entity rarely reached its top 100 there. Lookup 2
   ends at l2, the first m at which the model's own answer token is in the
   J-lens top 10 at the last position. Lookup bands: blocks l1-3..l1-1 and l2-3..l2-1. Questions
   are dropped (and counted) when l1 < 3, a lookup is never readable, or the
   bands overlap (l2 - l1 < 3).
3. Compare, per question, the lookup-1 change (sum of the band's updates at
   the first phrase's end) with the lookup-2 change (at the last position):
   * direction-blind (dirblind.py): debiased CKA and held-out rotation match
     between the two sets of changes across questions;
   * same-input test (round 1's Mini 1 on these bands): run the lookup-2 band
     on the lookup-1 band's input and compare its change with lookup 1's own,
     in J-lens concept space at that depth (and the reverse); 1 = identical
     step, floor = questions shuffled.
   Controls: the same with both bands shifted by 4 blocks (same spacing, away
   from the lookups; +4, else -4), and questions shuffled (floor).
   Intervals: half-samples of questions (CKA, same-input), random fitting
   splits (rotation match).

Usage: r4_two_step.py build <TwoHopFact.csv> [n=6000]
       r4_two_step.py run [max_items]
Writes $RECUR_RESULTS/two_step/{filter.json,locations.json,two_step.json}.
"""
import ast
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

import dirblind as db
from common import (DEV, MODEL, PREFIX, RESULTS, ROOT_RESULTS, SLUG, capture, concept_readout, lens_for_state, load,
                    run_block, run_block_update, unit)

ITEMS = ROOT_RESULTS / "round4" / "twohop_items.json"
OUT = RESULTS / "two_step"
TOP_K_READ = 10
BAND = 3
SHIFT = 4
GEN_TOKENS = 8
GEN_BATCH = 64
PATCH_PROMPT = "Syria: Syria; Leonardo DiCaprio: Leonardo DiCaprio; Samsung: Samsung; x:"
# Test-only switches (tiny random models get nothing right): treat every answer
# as correct / force the lookup depths "l1,l2".
FORCE_CORRECT = bool(os.environ.get("R4_FORCE_CORRECT"))
FORCE_LOOKUPS = tuple(int(x) for x in os.environ["R4_FORCE_LOOKUPS"].split(",")) if os.environ.get("R4_FORCE_LOOKUPS") else None


# ---------------------------------------------------------------- build (Mac)
def aliases(field: str, value: str) -> list[str]:
    out = [value]
    try:
        for group in ast.literal_eval(field):
            out += [a for a in group if isinstance(a, str)]
    except (ValueError, SyntaxError):
        pass
    return list(dict.fromkeys(a for a in out if a.strip()))


def build(csv_path: str, n: int = 6000, seed: int = 0):
    by_type = defaultdict(list)
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            by_type[r["fact_comp_type"]].append(r)
    rng = random.Random(seed)
    cap = math.ceil(n / len(by_type))
    items = []
    for t in sorted(by_type):
        rows = by_type[t]
        rng.shuffle(rows)
        for r in rows[:cap]:
            items.append({"uid": r["uid"], "type": t, "e1": r["e1.value"], "e2": r["e2.value"], "e3": r["e3.value"],
                          "aliases2": aliases(r["e2.aliases"], r["e2.value"]),
                          "aliases3": aliases(r["e3.aliases"], r["e3.value"]),
                          "p1": r["r1(e1).prompt"], "p2": r["r2(e2).prompt"], "p12": r["r2(r1(e1)).prompt"],
                          "cut": r["r2(r1(e1)).subject_cut.prompt"]})
    rng.shuffle(items)
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text(json.dumps(items[:n], indent=0))
    print(f"{min(n, len(items))} items from {len(by_type)} types (cap {cap}) -> {ITEMS}")


# ---------------------------------------------------------------- filter
def matches(text: str, names: list[str]) -> bool:
    t = text.split("\n")[0].strip().lower()
    for a in names:
        a = a.strip().lower()
        if t.startswith(a) or (len(t) >= 4 and a.startswith(t)):
            return True
    return False


@torch.no_grad()
def greedy(hf_model, tok, texts: list[str]) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(texts), GEN_BATCH):
        enc = tok(texts[i:i + GEN_BATCH], return_tensors="pt", padding=True).to(hf_model.device)
        gen = hf_model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def filter_items(hf_model, tok, items):
    texts = [PREFIX + it[k] for it in items for k in ("p1", "p2", "p12")]
    t0 = time.time()
    gen = greedy(hf_model, tok, texts)
    rows = []
    for i, it in enumerate(items):
        g1, g2, g12 = gen[3 * i: 3 * i + 3]
        c = [matches(g1, it["aliases2"]), matches(g2, it["aliases3"]), matches(g12, it["aliases3"])]
        if FORCE_CORRECT:
            c = [True, True, i % 3 != 0]  # every third two-step question "wrong", for the side check
        rows.append({"uid": it["uid"], "c1": c[0], "c2": c[1], "c12": c[2], "gen12": g12})
    print(f"  filtered {len(items)} items in {time.time() - t0:.0f}s", flush=True)
    return rows


# ---------------------------------------------------------------- locate + changes
@torch.no_grad()
def capture_with_updates(model, ids, positions):
    """Trace plus every block's fp32 update at ``positions``: [n, P, d]."""
    from common import update_writers

    n = model.n_layers
    buf = {}

    def grab(l):
        def hook(module, args, output):
            o = (output if torch.is_tensor(output) else output[0])[0, positions].float()
            buf[l] = buf[l] + o if l in buf else o
        return hook

    handles = [w.register_forward_hook(grab(l)) for l, layer in enumerate(model.layers) for w in update_writers(layer)]
    try:
        trace = capture(model, ids)
    finally:
        for h in handles:
            h.remove()
    return trace, torch.stack([buf[l] for l in range(n)])


def first_token(tok, name: str) -> int:
    return tok.encode(" " + name.strip(), add_special_tokens=False)[0]


def lens_stack(model, lens):
    n, d = model.n_layers, model.d_model
    return torch.stack([(J.float() if (J := lens_for_state(lens, m, n, "fixed")) is not None else torch.eye(d))
                        for m in range(n + 1)])


def concept_half(model):
    """K^{1/2} of the centred readout (as mini1.concept_maps)."""
    W_U, gamma = concept_readout(model)
    A = W_U.to(DEV) * gamma.to(DEV)
    s = A.sum(0)
    K = (A.T @ A).double() - torch.outer(s, s).double() / A.shape[0]
    ev, V = torch.linalg.eigh(K)
    return ((V * ev.clamp(min=0).sqrt()) @ V.T).float()


def first_readable(lp, target):
    """First depth at which ``target`` is in the top TOP_K_READ (None if never)."""
    if target is None:
        return None
    rank = (lp > lp[:, target:target + 1]).sum(-1)
    hit = (rank < TOP_K_READ).nonzero(as_tuple=True)[0]
    return int(hit[0]) if len(hit) else None


@torch.no_grad()
def band_rerun(model, trace, band_blocks, start_state, pos):
    """Run ``band_blocks`` in order on ``trace.states[start_state]``; the summed
    fp32 update at ``pos``."""
    hidden = trace.states[start_state]
    total = 0
    for b in band_blocks:
        hidden, upd = run_block_update(model, trace, b, hidden)
        total = total + upd[0, pos]
    return total


def band(end_state):
    return list(range(end_state - BAND, end_state))


@torch.no_grad()
def diagnose(results_dir, max_items=40):
    """Per fully-right question: how close the middle entity (any alias) gets
    to the top of the J-lens readout at the first phrase's end and at the last
    position, and the answer (the model's own first generated token) at the
    last position; best rank and the depth where it is reached."""
    from pathlib import Path

    filt = json.loads((Path(results_dir) / "two_step" / "filter.json").read_text())
    ok = {r["uid"]: r for r in filt if r["c1"] and r["c2"] and r["c12"]}
    items = [it for it in json.loads(ITEMS.read_text()) if it["uid"] in ok][:max_items]
    _, model, lens = load()
    tok, n = model.tokenizer, model.n_layers
    J = lens_stack(model, lens).to(DEV)
    ps = Patchscope(model)
    for it in items:
        ids = model.encode(PREFIX + it["p12"])
        Lc = model.encode(PREFIX + it["cut"]).shape[1]
        trace = capture(model, ids)
        H = torch.stack([s[0, [Lc - 1, ids.shape[1] - 1]] for s in trace.states]).float()
        lp = torch.log_softmax(model.unembed(torch.einsum("mij,mpj->mpi", J, H)).float(), -1)  # [n+1, 2, V]
        e2 = sorted({first_token(tok, a) for a in it["aliases2"]})
        ans = tok.encode(ok[it["uid"]]["gen12"], add_special_tokens=False)[0]

        def best(pos, toks):
            r = torch.stack([(lp[:, pos] > lp[:, pos, t:t + 1]).sum(-1) for t in toks]).min(0).values  # [n+1]
            m = int(r.argmin())
            first10 = (r < 10).nonzero(as_tuple=True)[0]
            first100 = (r < 100).nonzero(as_tuple=True)[0]
            return (f"best {int(r[m]):>6} at {m:>2}  first<10 {int(first10[0]) if len(first10) else '-':>2}"
                    f"  first<100 {int(first100[0]) if len(first100) else '-':>2}  final {int(r[-1]):>6}")

        print(f"{it['type'][:34]:34} {it['e2'][:18]:18} -> {it['e3'][:14]:14} gen={ok[it['uid']]['gen12'][:16]!r}")
        print(f"   e2 @phrase {best(0, e2)}\n   e2 @last   {best(1, e2)}\n   ans @last  {best(1, [ans])}")
        r_phrase = ps.best_rank([s[0, Lc - 1] for s in trace.states], set(e2))
        r_last = ps.best_rank([s[0, -1] for s in trace.states], set(e2))
        print(f"   patchscope e2 best rank (depth): phrase end {r_phrase}, last position {r_last};"
              f" lens answer first<10 at last: {first_readable(lp[:, 1], ans)}")
    print("n_layers", n)


class Patchscope:
    """Identity-prompt decoder: which entity does a residual state name?"""

    def __init__(self, model):
        self.model = model
        ids = model.encode(PATCH_PROMPT)
        self.x_pos = ids.shape[1] - 2  # "x"; the prediction is read at the final ":"
        self.trace = capture(model, ids)

    @torch.no_grad()
    def top1(self, m, state):
        """Top-1 next token after patching ``state`` into "x" at depth m."""
        hidden = self.trace.states[m].clone()
        hidden[0, self.x_pos] = state.to(hidden.dtype)
        for b in range(m, self.model.n_layers):
            hidden = run_block(self.model, self.trace, b, hidden)
        return int(self.model.unembed(hidden[0, -1]).argmax())

    @torch.no_grad()
    def best_rank(self, states, targets):
        """Best rank of any target over depths, and the depth (diagnostics)."""
        out = []
        for m in range(self.model.n_layers):
            hidden = self.trace.states[m].clone()
            hidden[0, self.x_pos] = states[m].to(hidden.dtype)
            for b in range(m, self.model.n_layers):
                hidden = run_block(self.model, self.trace, b, hidden)
            lg = self.model.unembed(hidden[0, -1]).float()
            out.append(min(int((lg > lg[t]).sum()) for t in targets))
        m = min(range(len(out)), key=lambda i: out[i])
        return out[m], m

    def first(self, states, targets, start=0):
        """First depth m >= start whose state names one of ``targets``."""
        for m in range(start, self.model.n_layers):
            if self.top1(m, states[m]) in targets:
                return m
        return None


def answer_token(tok, gen: str):
    ids = tok.encode(gen, add_special_tokens=False)
    return ids[0] if ids else None


def locate_and_compare(model, lens, tok, items):
    n = model.n_layers
    J = lens_stack(model, lens)
    J = J.to(DEV) if model.d_model < 6000 else J
    Kh = concept_half(model)
    ps = Patchscope(model)
    rows, drops = [], defaultdict(int)
    t0 = time.time()
    for i, it in enumerate(items):
        ids = model.encode(PREFIX + it["p12"])
        cut = model.encode(PREFIX + it["cut"])
        Lc = cut.shape[1]
        if Lc >= ids.shape[1] or not torch.equal(ids[0, :Lc], cut[0]):
            drops["tokenisation"] += 1
            continue
        p1, pL = Lc - 1, ids.shape[1] - 1
        trace, U = capture_with_updates(model, ids, [p1, pL])  # U [n, 2, d]
        H = torch.stack([s[0, [p1, pL]] for s in trace.states]).float()  # [n+1, 2, d]
        JH = torch.einsum("mij,mpj->mpi", J, H.to(J.device)).to(H.device)
        lp = torch.log_softmax(model.unembed(JH).float(), -1)  # [n+1, 2, V]
        l1 = ps.first([s[0, p1] for s in trace.states], {first_token(tok, a) for a in it["aliases2"]})
        l2 = first_readable(lp[:, 1], answer_token(tok, it["gen12"]))
        if FORCE_LOOKUPS:
            l1, l2 = FORCE_LOOKUPS
        if l1 is None or l2 is None:
            drops["never_readable"] += 1
            continue
        if l1 < BAND:
            drops["lookup1_too_early"] += 1
            continue
        if l2 - l1 < BAND:
            drops["bands_overlap"] += 1
            continue
        row = {"uid": it["uid"], "type": it["type"], "l1": l1, "l2": l2,
               "dA": U[band(l1), 0].sum(0).cpu(), "dB": U[band(l2), 1].sum(0).cpu()}
        # same-input test: B's band on A's input (read at A's output depth) and the reverse
        PA, PB = Kh @ J[l1].to(DEV), Kh @ J[l2].to(DEV)  # read at each band's output depth
        sBA = band_rerun(model, trace, band(l2), l1 - BAND, p1)
        sAB = band_rerun(model, trace, band(l1), l2 - BAND, pL)
        row["cA"], row["cBA"] = (PA @ row["dA"].to(DEV)).cpu(), (PA @ sBA).cpu()
        row["cB"], row["cAB"] = (PB @ row["dB"].to(DEV)).cpu(), (PB @ sAB).cpu()
        # same spacing, away from the lookups
        for s in (SHIFT, -SHIFT):
            a_end, b_end = l1 + s, l2 + s
            if a_end - BAND >= 0 and b_end <= n:
                row["shift"] = s
                row["dA_s"], row["dB_s"] = U[band(a_end), 0].sum(0).cpu(), U[band(b_end), 1].sum(0).cpu()
                PAs, PBs = Kh @ J[a_end].to(DEV), Kh @ J[b_end].to(DEV)
                row["cA_s"] = (PAs @ row["dA_s"].to(DEV)).cpu()
                row["cBA_s"] = (PAs @ band_rerun(model, trace, band(b_end), a_end - BAND, p1)).cpu()
                row["cB_s"] = (PBs @ row["dB_s"].to(DEV)).cpu()
                row["cAB_s"] = (PBs @ band_rerun(model, trace, band(a_end), b_end - BAND, pL)).cpu()
                break
        rows.append(row)
        if i % 100 == 0:
            print(f"  located {i}/{len(items)} kept {len(rows)}  {time.time() - t0:.0f}s", flush=True)
    return rows, dict(drops)


# ---------------------------------------------------------------- scores
def cos_rows(a, b):
    return (unit(a) * unit(b)).sum(-1)


def same_input(rows, idx, suffix="", perm=None):
    """Mean of the two directions' concept-space cosines over ``idx`` (with
    ``perm``, A's own change comes from another question: the floor)."""
    cA = torch.stack([rows[i]["cA" + suffix] for i in idx])
    cBA = torch.stack([rows[i]["cBA" + suffix] for i in idx])
    cB = torch.stack([rows[i]["cB" + suffix] for i in idx])
    cAB = torch.stack([rows[i]["cAB" + suffix] for i in idx])
    if perm is not None:
        cA, cB = cA[perm], cB[perm]
    return float(((cos_rows(cBA, cA) + cos_rows(cAB, cB)) / 2).mean())


def direction_blind(XA, XB, n_splits=50):
    n = XA.shape[0]
    base = db.pair_scores(XA, XB, seed=0)
    procs = []
    for s in range(n_splits):
        fit, test = db.split(n, s)
        procs.append(db.procrustes_score(XA, XB, fit, test))
    base["proc_splits"] = procs
    return base


def score(rows):
    n = len(rows)
    XA = torch.stack([r["dA"] for r in rows]).double()
    XB = torch.stack([r["dB"] for r in rows]).double()
    allidx = np.arange(n)
    out = {"n": n, "lookup": direction_blind(XA, XB)}
    floor_perm = torch.as_tensor(db.shuffled(n, 7))
    out["lookup"]["same_input"] = same_input(rows, allidx)
    out["lookup"]["same_input_floor"] = same_input(rows, allidx, perm=floor_perm)
    out["lookup"]["same_input_ci"] = db.half_sample_ci(lambda ix: same_input(rows, ix), n)

    ctl = [i for i, r in enumerate(rows) if "shift" in r]
    out["n_control"] = len(ctl)
    if len(ctl) >= 8:
        cr = [rows[i] for i in ctl]
        XAc = torch.stack([r["dA"] for r in cr]).double()
        XBc = torch.stack([r["dB"] for r in cr]).double()
        XAs = torch.stack([r["dA_s"] for r in cr]).double()
        XBs = torch.stack([r["dB_s"] for r in cr]).double()
        nc = len(cr)
        cidx = np.arange(nc)
        out["lookup_on_control_items"] = direction_blind(XAc, XBc)
        out["control"] = direction_blind(XAs, XBs)
        out["control"]["same_input"] = same_input(cr, cidx, "_s")
        out["lookup_on_control_items"]["same_input"] = same_input(cr, cidx)
        out["gap_ci"] = {
            "cka": db.half_sample_ci(lambda ix: db.debiased_cka(XAc[ix], XBc[ix]) - db.debiased_cka(XAs[ix], XBs[ix]), nc),
            "same_input": db.half_sample_ci(lambda ix: same_input(cr, ix) - same_input(cr, ix, "_s"), nc),
            "proc": [float(np.percentile(np.subtract(out["lookup_on_control_items"]["proc_splits"],
                                                     out["control"]["proc_splits"]), q)) for q in (2.5, 97.5)],
        }
        out["shift_counts"] = {str(s): sum(r["shift"] == s for r in cr) for s in (SHIFT, -SHIFT)}
    return out


def run(max_items=None):
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads(ITEMS.read_text())[:max_items]
    hf_model, model, lens = load()
    tok = model.tokenizer
    filt = filter_items(hf_model, tok, items)
    (OUT / "filter.json").write_text(json.dumps(filt))
    ok = {r["uid"] for r in filt if r["c1"] and r["c2"] and r["c12"]}
    counts = {"items": len(items), "one_step_1": sum(r["c1"] for r in filt), "one_step_2": sum(r["c2"] for r in filt),
              "two_step": sum(r["c12"] for r in filt), "fully_right": len(ok),
              "both_one_step_right_two_step_wrong": sum(r["c1"] and r["c2"] and not r["c12"] for r in filt)}
    print(counts, flush=True)
    gen = {r["uid"]: r["gen12"] for r in filt}
    rows, drops = locate_and_compare(model, lens, tok, [dict(it, gen12=gen[it["uid"]]) for it in items if it["uid"] in ok])
    (OUT / "locations.json").write_text(json.dumps([{"uid": r["uid"], "type": r["type"], "l1": r["l1"], "l2": r["l2"],
                                                     "shift": r.get("shift")} for r in rows]))
    res = {"model": MODEL, "n_layers": model.n_layers, "counts": counts, "drops": drops,
           "l1_median": float(np.median([r["l1"] for r in rows])) if rows else None,
           "l2_median": float(np.median([r["l2"] for r in rows])) if rows else None}
    if len(rows) >= 8:
        res.update(score(rows))
    (OUT / "two_step.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("lookup", "control", "lookup_on_control_items")},
                     indent=1))
    for k in ("lookup", "control"):
        if k in res:
            print(k, {m: round(v, 4) for m, v in res[k].items() if isinstance(v, float)})


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6000)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif sys.argv[1] == "diag":
        diagnose(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    else:
        raise SystemExit(__doc__)
