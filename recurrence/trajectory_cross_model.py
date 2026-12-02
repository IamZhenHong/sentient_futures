"""Cross-model checks on the trajectory study (numpy/scipy only; runs on the Mac
from results/round2/<model>/trajectory/).

For every pair of models, on the prompts both answer correctly:
  - does one model's settling depth follow the OTHER model's confidence?
    (a non-circular difficulty measure)
  - do the two models' settling depths agree prompt by prompt? Raw, within
    relation, controlling both models' confidence, and additionally prompt and
    answer length (all as ranks).
  - do prompts the other model gets wrong settle later?
Settling depth = first depth from which the final answer stays J-lens top-1,
as a fraction of depth (as in trajectory.py).

Usage: trajectory_cross_model.py [--logit] [slug ...]   (default: every model
with a trajectory summary; --logit uses the logit-lens readout instead of the
J-lens). Writes results/round2/trajectory_cross_model[_logit].json.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent / "results"
R2 = ROOT / "round2"


def settle(rank_row):
    bad = np.where(rank_row != 0)[0]
    return (bad[-1] + 1) if len(bad) else 0


def prompt_files(slug):
    d = R2 / slug
    pf = d / "prompts.json" if (d / "prompts.json").exists() else ROOT / "prompts.json"
    wf = d / "prompts_wrong.json" if (d / "prompts_wrong.json").exists() else ROOT / "prompts_wrong.json"
    return pf, wf


def load(slug, readout="jlens"):
    """Rows of trajectory_arrays.npz are prompts.json[:1000] + prompts_wrong.json[:500].
    readout: "jlens" or "logit" (Qwen/Llama); models with only their own exit
    readout (the looped Huginn) always use "exit"."""
    z = np.load(R2 / slug / "trajectory" / "trajectory_arrays.npz")
    key = f"{readout}_rank" if f"{readout}_rank" in z.files else "exit_rank"
    pf, wf = prompt_files(slug)
    items = json.loads(pf.read_text())[:1000] + json.loads(wf.read_text())[:500]
    assert len(items) >= len(z["correct"]), slug
    n = z["step"].shape[1]
    return {it["text"]: {"settle": settle(rk) / n, "correct": bool(c), "lp": float(lp), "n": n,
                         "relation": it["relation_id"], "len_prompt": len(it["prompt"]), "len_answer": len(it["answer"])}
            for it, rk, c, lp in zip(items, z[key], z["correct"], z["final_answer_logprob"])}


def resid(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def within(v, groups):
    v = np.asarray(v, float).copy()
    for g in set(groups):
        i = np.array([x == g for x in groups])
        v[i] -= v[i].mean()
    return v


def pair(a, b):
    keys = [k for k in a if k in b and a[k]["correct"] and b[k]["correct"]]
    sa, sb = rankdata([a[k]["settle"] for k in keys]), rankdata([b[k]["settle"] for k in keys])
    la, lb = rankdata([a[k]["lp"] for k in keys]), rankdata([b[k]["lp"] for k in keys])
    lens = [rankdata([a[k][f] for k in keys]) for f in ("len_prompt", "len_answer")]
    rel = [a[k]["relation"] for k in keys]
    r1 = spearmanr(sa, lb)
    r2 = spearmanr(sb, la)
    out = {"n": len(keys),
           "a_settle_vs_b_confidence": {"rho": float(r1.statistic), "p": float(r1.pvalue)},
           "b_settle_vs_a_confidence": {"rho": float(r2.statistic), "p": float(r2.pvalue)},
           "settle_settle": {
               "raw": float(np.corrcoef(sa, sb)[0, 1]),
               "within_relation": float(np.corrcoef(within(sa, rel), within(sb, rel))[0, 1]),
               "controlling_confidences": float(np.corrcoef(resid(sa, [la, lb]), resid(sb, [la, lb]))[0, 1]),
               "all_controls_within_relation": float(np.corrcoef(within(resid(sa, [la, lb] + lens), rel),
                                                                 within(resid(sb, [la, lb] + lens), rel))[0, 1])}}
    for tag, x, y in (("a_on_b_wrong", a, b), ("b_on_a_wrong", b, a)):
        kw = [k for k in x if k in y and x[k]["correct"] and not y[k]["correct"]]
        kr = [k for k in x if k in y and x[k]["correct"] and y[k]["correct"]]
        if len(kw) >= 10:
            u, v = np.array([x[k]["settle"] for k in kw]), np.array([x[k]["settle"] for k in kr])
            t = mannwhitneyu(u, v, alternative="greater")
            out[tag] = {"n_wrong": len(kw), "settle_layer_wrong": float(u.mean() * x[kw[0]]["n"]),
                        "settle_layer_right": float(v.mean() * x[kw[0]]["n"]), "n_layers": x[kw[0]]["n"],
                        "p_later": float(t.statistic / (len(u) * len(v))), "p": float(t.pvalue)}
    return out


def main():
    readout = "logit" if "--logit" in sys.argv else "jlens"
    slugs = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(
        p.parent.parent.name for p in R2.glob("*/trajectory/trajectory_arrays.npz"))
    M = {s: load(s, readout) for s in slugs}
    res = {f"{a} x {b}": pair(M[a], M[b]) for a, b in combinations(slugs, 2)}
    name = "trajectory_cross_model.json" if readout == "jlens" else f"trajectory_cross_model_{readout}.json"
    (R2 / name).write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        s = r["settle_settle"]
        print(f"{k} (n={r['n']}): settle vs other's confidence {r['a_settle_vs_b_confidence']['rho']:+.2f} / "
              f"{r['b_settle_vs_a_confidence']['rho']:+.2f}; settle-settle {s['raw']:+.2f}, within relation "
              f"{s['within_relation']:+.2f}, + confidences {s['controlling_confidences']:+.2f}, all controls "
              f"{s['all_controls_within_relation']:+.2f}")
        for tag in ("a_on_b_wrong", "b_on_a_wrong"):
            if tag in r:
                w = r[tag]
                print(f"   {tag}: layer {w['settle_layer_wrong']:.1f} vs {w['settle_layer_right']:.1f} of {w['n_layers']} "
                      f"(n={w['n_wrong']}), P(later)={w['p_later']:.2f}, p={w['p']:.0e}")


if __name__ == "__main__":
    main()
