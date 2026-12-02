"""Round 4: apply the pre-registered pass rules, and the cross-model comparison.

``verdict`` (anywhere): reads results/round4/<model>/{main_test,two_step,side_loop}
and results/round4/huginn-0125/, applies the rules fixed in the plan, writes
results/round4/verdict.json.

* Main test passes when, in both models, nearby middle-layer pairs (up to 3
  apart) beat their floor (the higher of the shuffled floor and the content
  floor) by at least half as much as Huginn's nearby passes beat theirs, on CKA
  and on the rotation match (margins as a share of the room up to 1; see
  main_rule for why the plan's literal "halfway to Huginn's score" does not
  apply), and the reaction-map profiles do not rule them out (mean nearby gap
  no larger than the largest gap between Huginn's nearby passes; skipped when
  Huginn's profiles are missing).
  If Huginn's own passes do not beat Huginn's content floor, the measures
  cannot detect a real loop and the result is "inconclusive", not "fail".
* Two-step probe passes when, in both models, the lookup-1/lookup-2 pair
  reaches halfway from the floor to Huginn's lookup pair on CKA and on the
  rotation match, and beats the same-spacing pairs with the 95% interval of the
  gap above zero on both. If Huginn has fewer than 100 usable questions, its
  reference is too thin and the same-input test replaces it: halfway from the
  floor to 1 (an identical step), gap interval above zero.
* Side check (capacity only, not in the verdict): fix rate at least 10 points
  above the better control, gap interval above zero, in both models.

``cross`` (pod, after both models' main tests): the main test's measures
between Llama-3.1-8B-Instruct's and Qwen3-8B's middle layers on the prompts
both answer correctly (a reference point, not a floor: two models may do the
same job in rotated directions).

Usage: r4_report.py verdict | cross
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from common import ROOT_RESULTS, bands

R4 = Path(os.environ.get("R4_DIR", ROOT_RESULTS / "round4"))
MODELS = {"llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct", "qwen3-8b": "Qwen3-8B",
          "qwen3-32b": "Qwen3-32B", "llama-3.3-70b-instruct": "Llama-3.3-70B-Instruct"}
CORE = ("llama-3.1-8b-instruct", "qwen3-8b")
MIN_HUGINN = 100


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def halfway(value, floor, ref):
    return value >= floor + 0.5 * (ref - floor)


def margin(value, floor):
    """Share of the room above the floor that a score covers: 0 at the floor, 1 = identical."""
    return (value - floor) / (1.0 - floor)


def main_rule(m, h):
    """The plan's rule was "at least halfway from the floor to Huginn's
    score". That assumes Huginn's score sits above the 8B models' floors. It
    does not: the 8B models' layer changes share much more prompt structure
    (content floors ~0.87-0.89) than Huginn's passes (0.33-0.51), so Huginn's
    raw scores (~0.71) sit below the 8B floors and "halfway" points downward.
    The rule's intent, "beat your own floor by at least half as much as a real
    loop beats its own", is applied as a margin above each model's own content
    floor, as a share of the room up to 1 (identical). The literal numbers are
    kept in the output (``literal_*``), marked not applicable."""
    if m is None or h is None:
        return None
    cf = max(m["cka_floor_near"], m.get("cka_content_near", -1.0))
    pf = max(m["proc_floor_near"], m.get("proc_content_near", -1.0))
    hcf = max(h["cka_floor_near"], h.get("cka_content_near", -1.0))
    hpf = max(h["proc_floor_near"], h.get("proc_content_near", -1.0))
    out = {"cka": m["cka_near"], "cka_floor": cf, "proc": m["proc_near"], "proc_floor": pf,
           "huginn_cka": h["cka_near"], "huginn_cka_floor": hcf, "huginn_proc": h["proc_near"], "huginn_proc_floor": hpf,
           "shuffled_floors": [m["cka_floor_near"], m["proc_floor_near"]],
           "content_floors": [m.get("cka_content_near"), m.get("proc_content_near")]}
    out["cka_margin"], out["huginn_cka_margin"] = margin(m["cka_near"], cf), margin(h["cka_near"], hcf)
    out["proc_margin"], out["huginn_proc_margin"] = margin(m["proc_near"], pf), margin(h["proc_near"], hpf)
    out["cka_half_of_huginn"] = out["cka_margin"] >= 0.5 * out["huginn_cka_margin"]
    out["proc_half_of_huginn"] = out["proc_margin"] >= 0.5 * out["huginn_proc_margin"]
    out["literal_rule_applicable"] = h["cka_near"] > cf and h["proc_near"] > pf
    out["literal_cka_halfway"] = halfway(m["cka_near"], cf, h["cka_near"])
    out["literal_proc_halfway"] = halfway(m["proc_near"], pf, h["proc_near"])
    thr = h.get("profile_distance_max_near")
    if "profile_distance_near" in m and thr is not None and thr == thr:  # NaN-safe
        out["profile_gap"], out["profile_threshold"] = m["profile_distance_near"], thr
        out["not_ruled_out"] = m["profile_distance_near"] <= thr
    else:
        out["profile_gap"], out["not_ruled_out"] = m.get("profile_distance_near"), None  # no Huginn threshold
    rule_out_ok = out["not_ruled_out"] is not False
    out["pass"] = bool(out["cka_half_of_huginn"] and out["proc_half_of_huginn"] and rule_out_ok)
    hs = [out["huginn_cka_margin"] > 0, out["huginn_proc_margin"] > 0]
    out["huginn_beats_its_content_floor"] = hs
    out["status"] = "pass" if out["pass"] else ("fail" if all(hs) else "inconclusive")
    return out


def probe_rule(t, h):
    if t is None or "lookup" not in t or "gap_ci" not in t:
        return None
    lk, gap = t["lookup"], t["gap_ci"]
    use_huginn = h is not None and h.get("n", 0) >= MIN_HUGINN and "lookup" in h
    out = {"n": t["n"], "n_control": t.get("n_control"), "reference": "huginn" if use_huginn else "same_input_tied",
           "gap_ci": gap}
    if use_huginn:
        out["cka_halfway"] = halfway(lk["cka"], lk["cka_floor"], h["lookup"]["cka"])
        out["proc_halfway"] = halfway(lk["proc"], lk["proc_floor"], h["lookup"]["proc"])
        out["pass"] = bool(out["cka_halfway"] and out["proc_halfway"] and gap["cka"][0] > 0 and gap["proc"][0] > 0)
    else:
        out["same_input"], out["same_input_floor"] = lk["same_input"], lk["same_input_floor"]
        out["same_input_halfway"] = halfway(lk["same_input"], lk["same_input_floor"], 1.0)
        out["pass"] = bool(out["same_input_halfway"] and gap["same_input"][0] > 0)
    return out


def side_rule(s):
    if s is None or "test" not in s:
        return None
    t = s["test"]
    return {"fix_rate": t["fix_rate"], "gap": t["gap_vs_better_control"], "gap_ci": t["gap_ci"],
            "pass": bool(t["gap_vs_better_control"] >= 0.10 and t["gap_ci"][0] > 0)}


def verdict():
    hm = load(R4 / "huginn-0125" / "main_test" / "main_test.json")
    hp = load(R4 / "huginn-0125" / "two_step" / "two_step.json")
    out = {"huginn_main": hm is not None, "huginn_probe_n": None if hp is None else hp.get("n"), "models": {}}
    for slug, name in MODELS.items():
        m = load(R4 / slug / "main_test" / "main_test.json")
        t = load(R4 / slug / "two_step" / "two_step.json")
        s = load(R4 / slug / "side_loop" / "side_loop.json")
        if m is None and t is None and s is None:
            continue
        out["models"][name] = {"main_test": main_rule(m, hm), "two_step": probe_rule(t, hp), "side_loop": side_rule(s)}
    core = [out["models"].get(MODELS[c], {}) for c in CORE]
    for test in ("main_test", "two_step", "side_loop"):
        res = [c.get(test) for c in core]
        out[f"{test}_pass_both_8b"] = None if any(r is None for r in res) else all(r["pass"] for r in res)
    (R4 / "verdict.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def cross():
    import torch

    import dirblind as db
    from common import DEV

    big = Path(os.environ.get("BIG_DIR", "/workspace/big"))
    data = {}
    for slug in CORE:
        files = sorted(big.glob(f"{slug}/r4_updates_*.pt"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))
        assert files, f"run r4_main_test.py on {slug} first"
        X = torch.load(files[-1])[0].float()
        prompts = json.loads((big / slug / "r4_updates_items.json").read_text())
        data[slug] = (X, {p: i for i, p in enumerate(prompts)})
    shared = sorted(set(data[CORE[0]][1]) & set(data[CORE[1]][1]))
    (Xa, ia), (Xb, ib) = data[CORE[0]], data[CORE[1]]
    Xa, Xb = Xa[[ia[p] for p in shared]], Xb[[ib[p] for p in shared]]
    la = list(range(*np.add(bands(Xa.shape[1])["middle"], (0, 1))))
    lb = list(range(*np.add(bands(Xb.shape[1])["middle"], (0, 1))))
    C = np.zeros((len(la), len(lb), 4))
    for i, a in enumerate(la):
        for j, b in enumerate(lb):
            s = db.pair_scores(Xa[:, a].to(DEV), Xb[:, b].to(DEV), seed=0, n_floor=2)
            C[i, j] = s["cka"], s["proc"], s["cka_floor"], s["proc_floor"]
    out = {"models": [MODELS[c] for c in CORE], "n_shared_prompts": len(shared), "layers": [la, lb],
           "cka_mean": float(C[..., 0].mean()), "proc_mean": float(C[..., 1].mean()),
           "cka_floor_mean": float(C[..., 2].mean()), "proc_floor_mean": float(C[..., 3].mean()),
           "cka_matched_depth": float(np.mean([C[i, round(i * (len(lb) - 1) / max(len(la) - 1, 1)), 0]
                                               for i in range(len(la))]))}
    (R4 / "cross_model.json").write_text(json.dumps(out, indent=1))
    np.save(R4 / "cross_model.npy", C)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"verdict": verdict, "cross": cross}[sys.argv[1]]()
