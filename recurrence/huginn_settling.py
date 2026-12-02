"""Does the looped Huginn-0125 settle late on the same prompts as the
feedforward models?

On the prompts all five models answer correctly: each model's settling step as a
rank, residualised on its own confidence (as settling_features.py). Compares
Huginn with the four feedforward models' consensus (raw, within relation, and
between relation means), checks that the prompts line up (confidence agreement),
and lists which prompt features Huginn's settling follows, within relation,
next to the consensus. numpy/scipy only.

Usage: huginn_settling.py   Writes results/round2/huginn-0125/settling_vs_feedforward.json.
"""
import json

import numpy as np
from scipy.stats import rankdata, spearmanr

import settling_features as SF
import trajectory_cross_model as X

FF = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "llama-3.1-8b"]
HU = "huginn-0125"
FEATURES = ["relation_answer_share", "answer_log_freq", "answer_chars", "answer_in_demos", "subject_chars", "prompt_chars"]


def zscores(M, keys):
    Z = {}
    for s in M:
        st = rankdata([M[s][k]["settle"] for k in keys])
        lp = rankdata([M[s][k]["lp"] for k in keys])
        z = SF.resid(st, [lp])
        Z[s] = (z - z.mean()) / z.std()
    return Z


def main():
    items = {it["text"]: it for it in json.loads((X.ROOT / "prompts.json").read_text())
             + json.loads((X.ROOT / "prompts_wrong.json").read_text())}
    out = {}
    for readout in ("jlens", "logit"):
        M = {s: X.load(s, readout) for s in FF + [HU]}
        keys = [k for k in M[HU] if k in items and all(k in M[s] and M[s][k]["correct"] for s in M)]
        rel = [M[FF[0]][k]["relation"] for k in keys]
        Z = zscores(M, keys)
        C, H = np.mean([Z[s] for s in FF], 0), Z[HU]
        rels = sorted(set(rel))
        rmean = lambda v: np.array([v[[g == r for g in rel]].mean() for r in rels])
        hl = [M[HU][k]["lp"] for k in keys]
        rec = {"n_prompts": len(keys), "n_relations": len(rels),
               "confidence_rho_with": {s: float(spearmanr(hl, [M[s][k]["lp"] for k in keys]).statistic) for s in FF},
               "raw_settle_rho_with": {s: float(spearmanr([M[HU][k]["settle"] for k in keys], [M[s][k]["settle"] for k in keys]).statistic) for s in FF},
               "huginn_vs_consensus": float(np.corrcoef(H, C)[0, 1]),
               "huginn_vs_consensus_within_relation": float(np.corrcoef(SF.within(H, rel), SF.within(C, rel))[0, 1]),
               "relation_means_rho": float(spearmanr(rmean(H), rmean(C)).statistic),
               "r2_by_relation": {"huginn": SF.r2(H, SF.dummies(rel)), "consensus": SF.r2(C, SF.dummies(rel))}}
        if readout == "jlens":
            F = SF.features([items[k] for k in keys])
            rec["features_within_relation"] = {}
            for f in FEATURES:
                v = np.array([F[k][f] for k in keys])
                ok = ~np.isnan(v)
                vr = SF.within(rankdata(v[ok]), [g for g, o in zip(rel, ok) if o])
                rec["features_within_relation"][f] = {"huginn": float(spearmanr(vr, SF.within(H, rel)[ok]).statistic),
                                                      "consensus": float(spearmanr(vr, SF.within(C, rel)[ok]).statistic)}
            demos = np.array([F[k]["answer_in_demos"] for k in keys])
            rec["relation_level_rho_with_answer_in_demos"] = {"huginn": float(spearmanr(rmean(H), rmean(demos)).statistic),
                                                              "consensus": float(spearmanr(rmean(C), rmean(demos)).statistic)}
        out[readout] = rec
        print(f"[{readout}] {json.dumps(rec, indent=1)}")
    (X.R2 / HU / "settling_vs_feedforward.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
