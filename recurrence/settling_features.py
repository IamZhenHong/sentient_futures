"""What makes a prompt's answer settle late in every model?

trajectory_cross_model.py found that settling depth (first depth from which the
answer stays J-lens top-1) agrees across Qwen3-4B/8B/14B and Llama-3.1-8B on
the same prompts (rho ~0.5), beyond each model's confidence, relation and
prompt length. This looks for the prompt property behind that agreement.

On the prompts every model answers correctly:
* each model's settling depth as a rank, residualised on that model's own
  confidence (answer log-prob rank); the consensus is their mean, and its
  reliability comes from splitting the models into halves;
* candidate prompt features: whether the answer already appears in the few-shot
  demonstrations (and in the last one), how often the same answer occurs in its
  relation, answer frequency (WikiText, Qwen tokenizer, from Experiment A0),
  capitalised (name) vs lower-case answer, answer and subject length, digits in
  the subject, how much of the subject appears in the demonstrations, the
  distance from the subject to the answer position, prompt length, and source
  (known_1000 vs CounterFact);
* Spearman with the consensus (raw and within relation); variance explained by
  relation, then by the features (OLS on ranks), against the reliability
  ceiling; and whether the cross-model agreement survives controlling them;
* the answer token itself: variance between answers within relation, and
  agreement after demeaning within answer.

numpy/scipy only. Writes results/round2/settling_features.json.
Usage: settling_features.py [--logit] [slug ...]
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.stats import rankdata, spearmanr

import trajectory_cross_model as X

DEFAULT = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "llama-3.1-8b"]


def demos_and_final(text):
    lines = text.split("\n")
    return lines[1:-1], lines[-1]  # first line is the instruction


def features(items):
    pool = json.loads((X.ROOT / "prompts.json").read_text())
    a0 = np.load(X.R2 / "qwen3-4b" / "expA0" / "per_prompt.npz")
    freq = {it["text"]: float(f) for it, f in zip(pool, a0["answer_log_freq"])}
    rel_answers = {}
    for it in pool:
        rel_answers.setdefault(it["relation_id"], []).append(it["answer"].strip())
    F = {}
    for it in items:
        demos, final = demos_and_final(it["text"])
        ans, subj = it["answer"].strip(), it["subject"]
        dtext = "\n".join(demos)
        words = [w for w in subj.split() if len(w) > 2]
        rel = rel_answers.get(it["relation_id"], [])
        k = final.find(subj)
        F[it["text"]] = {
            "answer_in_demos": float(ans in dtext),
            "answer_in_last_demo": float(bool(demos) and ans in demos[-1]),
            "answer_count_in_demos": float(dtext.count(ans)),
            "relation_answer_share": rel.count(ans) / max(len(rel), 1),
            "answer_log_freq": freq.get(it["text"], np.nan),
            "answer_capitalised": float(ans[:1].isupper()),
            "answer_chars": float(len(ans)),
            "subject_chars": float(len(subj)),
            "subject_has_digit": float(any(c.isdigit() for c in subj)),
            "subject_words_in_demos": float(np.mean([w in dtext for w in words])) if words else 0.0,
            "subject_to_answer_chars": float(len(final) - (k + len(subj))) if k >= 0 else np.nan,
            "prompt_chars": float(len(it["text"])),
            "counterfact": float(it.get("source") == "counterfact"),
        }
    return F


def resid(y, Xs):
    A = np.column_stack([np.ones(len(y))] + list(Xs))
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def within(v, groups):
    v = np.asarray(v, float).copy()
    for g in set(groups):
        i = np.array([x == g for x in groups])
        v[i] -= v[i].mean()
    return v


def r2(y, Xs):
    A = np.column_stack([np.ones(len(y))] + list(Xs))
    e = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1 - e.var() / y.var())


def dummies(groups):
    u = sorted(set(groups))[1:]
    return [np.array([g == x for g in groups], float) for x in u]


def main():
    readout = "logit" if "--logit" in sys.argv else "jlens"
    slugs = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT
    M = {s: X.load(s, readout) for s in slugs}
    keys = [k for k in M[slugs[0]] if all(k in M[s] and M[s][k]["correct"] for s in slugs)]
    items = {it["text"]: it for it in json.loads((X.ROOT / "prompts.json").read_text())
             + json.loads((X.ROOT / "prompts_wrong.json").read_text())}
    keys = [k for k in keys if k in items]
    n = len(keys)
    rel = [M[slugs[0]][k]["relation"] for k in keys]
    # Each model's settling depth (rank), residualised on its own confidence (rank).
    Z = {}
    for s in slugs:
        st = rankdata([M[s][k]["settle"] for k in keys])
        lp = rankdata([M[s][k]["lp"] for k in keys])
        z = resid(st, [lp])
        Z[s] = (z - z.mean()) / z.std()
    C = np.mean([Z[s] for s in slugs], 0)
    splits = []
    for half in combinations(slugs, len(slugs) // 2):
        if slugs[0] not in half:
            continue
        a = np.mean([Z[s] for s in half], 0)
        b = np.mean([Z[s] for s in slugs if s not in half], 0)
        r = np.corrcoef(a, b)[0, 1]
        splits.append({"half": list(half), "r": float(r), "spearman_brown": float(2 * r / (1 + r))})
    reliability = float(np.mean([x["spearman_brown"] for x in splits]))

    F = features([items[k] for k in keys])
    names = list(next(iter(F.values())).keys())
    V = {f: np.array([F[k][f] for k in keys]) for f in names}
    out = {"models": slugs, "readout": readout, "n_prompts": n, "consensus_reliability": reliability, "splits": splits, "features": {}}
    Cw = within(C, rel)
    for f in names:
        v = V[f]
        ok = ~np.isnan(v)
        r_raw = spearmanr(v[ok], C[ok])
        r_w = spearmanr(within(rankdata(v[ok]), [g for g, o in zip(rel, ok) if o]), Cw[ok])
        per_model = {s: float(spearmanr(v[ok], Z[s][ok]).statistic) for s in slugs}
        rec = {"rho": float(r_raw.statistic), "p": float(r_raw.pvalue), "rho_within_relation": float(r_w.statistic),
               "p_within_relation": float(r_w.pvalue), "per_model": per_model, "mean": float(np.nanmean(v))}
        if set(np.unique(v[ok])) <= {0.0, 1.0}:
            rec["consensus_mean_if_1_vs_0"] = [float(C[v == 1].mean()), float(C[v == 0].mean())]
            rec["share_1"] = float(np.mean(v[ok]))
        out["features"][f] = rec

    # Variance explained (OLS on ranks; NaN features filled with the median).
    Xf = [rankdata(np.where(np.isnan(V[f]), np.nanmedian(V[f]), V[f])) for f in names]
    D = dummies(rel)
    out["r2"] = {"relation": r2(C, D), "features": r2(C, Xf), "relation_plus_features": r2(C, D + Xf),
                 "ceiling": reliability}
    out["r2"]["features_within_relation"] = r2(Cw, [within(x, rel) for x in Xf])
    # Answer identity, within relation: answers with >= 3 prompts.
    ans = [items[k]["answer"].strip() for k in keys]
    grp = [f"{r}|{a}" for r, a in zip(rel, ans)]
    cnt = {g: grp.count(g) for g in set(grp)}
    keep = np.array([cnt[g] >= 3 for g in grp])
    if keep.sum() > 20:
        Ck, gk, rk = C[keep], [g for g, o in zip(grp, keep) if o], [r for r, o in zip(rel, keep) if o]
        out["answer_identity"] = {"n_prompts": int(keep.sum()), "n_answers": len(set(gk)),
                                  "r2_relation": r2(Ck, dummies(rk)), "r2_relation_plus_answer": r2(Ck, dummies(gk))}
    # Does the cross-model agreement survive the features (and answer identity)?
    agree = {}
    for a, b in combinations(slugs, 2):
        base = np.corrcoef(within(Z[a], rel), within(Z[b], rel))[0, 1]
        Xw = [within(x, rel) for x in Xf]
        ctrl = np.corrcoef(resid(within(Z[a], rel), Xw), resid(within(Z[b], rel), Xw))[0, 1]
        rec = {"within_relation_conf_resid": float(base), "plus_features": float(ctrl)}
        if keep.sum() > 20:
            rec["within_answer"] = float(np.corrcoef(within(Z[a][keep], gk), within(Z[b][keep], gk))[0, 1])
            rec["within_relation_same_prompts"] = float(np.corrcoef(within(Z[a][keep], rk), within(Z[b][keep], rk))[0, 1])
        agree[f"{a} x {b}"] = rec
    out["agreement"] = agree
    (X.R2 / ("settling_features.json" if readout == "jlens" else f"settling_features_{readout}.json")).write_text(json.dumps(out, indent=1))

    print(f"{n} prompts correct in all of {slugs}; consensus reliability (Spearman-Brown) {reliability:.2f}")
    print(f"R2: relation {out['r2']['relation']:.2f}, features {out['r2']['features']:.2f}, both "
          f"{out['r2']['relation_plus_features']:.2f}, features within relation {out['r2']['features_within_relation']:.2f}")
    for f, rec in sorted(out["features"].items(), key=lambda kv: -abs(kv[1]["rho"])):
        extra = f"  mean C if 1/0: {rec['consensus_mean_if_1_vs_0'][0]:+.2f}/{rec['consensus_mean_if_1_vs_0'][1]:+.2f} (share {rec['share_1']:.2f})" if "share_1" in rec else ""
        print(f"  {f:26s} rho {rec['rho']:+.2f} (p {rec['p']:.0e})  within rel {rec['rho_within_relation']:+.2f} (p {rec['p_within_relation']:.0e})  "
              f"per model {' '.join(f'{v:+.2f}' for v in rec['per_model'].values())}{extra}")
    if "answer_identity" in out:
        print("answer identity:", out["answer_identity"])
    for k, v in agree.items():
        print(f"  {k}: " + ", ".join(f"{a} {b:.2f}" for a, b in v.items()))


if __name__ == "__main__":
    main()
