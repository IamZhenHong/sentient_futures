"""Trajectory study: does the answer's representation settle across depth, and
later on harder inputs?

The recurrence claim has two halves (plan PDF): a repeated *mechanism* (the
minis and round 2 found none) and a *signature*, a representation that is
iteratively refined toward a stable answer and refined more on harder inputs.
This measures the signature, so that together they test the dissociation the
project named as its best outcome: the signature produced without the
mechanism.

For every prompt, at the answer position and every depth m = 0..n (the
residual entering block m; m = n is the last block's output):

* readouts: J-lens (the lens of that residual: J_{m-1}, identity at m = n) and
  logit lens, each through the model's own final norm and unembedding;
* distance to the model's final prediction, KL(p_final || p_m);
* log-probability and rank of the target (the model's own top-1: the answer
  for correct prompts) and whether it is top-1 at m;
* the residual's motion: relative step ||h_{m+1} - h_m|| / ||h_m||, turning
  cosine between consecutive steps, cosine to the final residual.

Settling depth: the first m from which the target stays top-1 to the end (and
the first m from which KL stays below KL_SETTLE). Difficulty: correct prompts
in terciles of the final answer log-probability (easy / medium / hard), plus
prompts the model gets wrong (target = its own output). Tests: settling depth
easy vs hard (Mann-Whitney), and Spearman of settling depth with confidence.
With ``--albert``, the same readout per pass of ALBERT (the tied model, via its
MLM head) as the reference for a genuinely iterated computation.

Usage: trajectory.py [--albert] [n_correct] [n_wrong]
"""
import json
import math
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DEV, MODEL, ROOT_RESULTS, RESULTS, SLUG, capture, lens_for_state, load, prompts_file, seed_everything

KL_SETTLE = 0.5
OUT = RESULTS / "trajectory"
MODEL_NAME = MODEL.split("/")[-1]
GROUPS = ("easy", "medium", "hard", "wrong")


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    r = float(np.corrcoef(ranks(x), ranks(y))[0, 1])
    z = r * math.sqrt(max(len(x) - 2, 1)) / math.sqrt(max(1 - r * r, 1e-12))
    return {"rho": r, "p": float(math.erfc(abs(z) / math.sqrt(2)))}


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U (normal approximation) and the common-language
    effect size P(a > b) + P(a = b)/2."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = ranks(np.concatenate([a, b])) + 1
    u = r[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    mu, sd = len(a) * len(b) / 2, math.sqrt(len(a) * len(b) * (len(a) + len(b) + 1) / 12)
    return {"U": float(u), "p": float(math.erfc(abs((u - mu) / sd) / math.sqrt(2))), "p_a_greater": float(u / (len(a) * len(b)))}


def settle(flags_or_ok):
    """First index from which every later entry is True (len if never)."""
    ok = np.asarray(flags_or_ok, bool)
    bad = np.nonzero(~ok)[0]
    return int(bad[-1] + 1) if len(bad) else 0


def readout_metrics(logp, target):
    """logp [depth, V] log-probabilities; target the final top-1."""
    final = logp[-1]
    p_final = final.exp()
    kl = (p_final * (final - logp)).sum(-1)
    tgt = logp[:, target]
    rank = (logp > tgt[:, None]).sum(-1)
    return kl.cpu().numpy(), tgt.cpu().numpy(), rank.cpu().numpy()


def motion(H):
    """H [depth, d] fp32 residuals at the answer position."""
    D = H[1:] - H[:-1]
    step = (D.norm(dim=-1) / H[:-1].norm(dim=-1)).cpu().numpy()
    Du = D / D.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    turn = (Du[1:] * Du[:-1]).sum(-1).cpu().numpy()
    Hu = H / H.norm(dim=-1, keepdim=True)
    to_final = (Hu @ Hu[-1]).cpu().numpy()
    return step, turn, to_final


@torch.no_grad()
def run_qwen_like(items):
    _, model, lens = load()
    n = model.n_layers
    J = torch.stack([(J_.float() if (J_ := lens_for_state(lens, m, n, "fixed")) is not None
                      else torch.eye(model.d_model)) for m in range(n + 1)])
    J = J.to(DEV) if model.d_model < 5000 else J
    rows = []
    t0 = time.time()
    for i, item in enumerate(items):
        trace = capture(model, model.encode(item["text"]))
        H = torch.cat([s[:, -1] for s in trace.states], 0).float()  # [n+1, d]
        JH = torch.einsum("mij,mj->mi", J, H.to(J.device)).to(H.device)
        lp_j = torch.log_softmax(model.unembed(JH).float(), -1)
        lp_l = torch.log_softmax(model.unembed(H).float(), -1)
        target = int(lp_l[-1].argmax())
        row = {"target": target, "answer_id": item["answer_id"], "relation_id": item["relation_id"],
               "final_answer_logprob": float(lp_l[-1, item["answer_id"]]), "correct": target == item["answer_id"]}
        for name, lp in (("jlens", lp_j), ("logit", lp_l)):
            kl, tgt, rank = readout_metrics(lp, target)
            row[f"{name}_kl"], row[f"{name}_tgt_logp"], row[f"{name}_rank"] = kl, tgt, rank
        row["step"], row["turn"], row["cos_final"] = motion(H)
        rows.append(row)
        if i % 200 == 0:
            print(f"  {i}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    return rows, n


@torch.no_grad()
def run_albert(n_items):
    from mini3_tied_control import AlbertBackend

    backend = AlbertBackend()
    items = json.loads((ROOT_RESULTS / "mini3" / "albert_prompts.json").read_text())[:n_items]
    rows = []
    for item in items:
        ids, pos = backend.encode(item)
        trace = backend.capture(ids)
        H = torch.cat([s[:, pos] for s in trace.states], 0).float()
        lp = torch.log_softmax(backend.logits(H).float(), -1)
        target = int(lp[-1].argmax())
        row = {"target": target, "answer_id": item["answer_id"], "final_answer_logprob": float(lp[-1, item["answer_id"]]),
               "correct": target == item["answer_id"]}
        row["logit_kl"], row["logit_tgt_logp"], row["logit_rank"] = readout_metrics(lp, target)
        row["step"], row["turn"], row["cos_final"] = motion(H)
        rows.append(row)
    return rows, backend.n_layers


def group_rows(rows):
    correct = [r for r in rows if r["correct"]]
    lp = np.array([r["final_answer_logprob"] for r in correct])
    q1, q2 = np.quantile(lp, [1 / 3, 2 / 3]) if len(lp) >= 3 else (-np.inf, np.inf)
    groups = {"easy": [r for r in correct if r["final_answer_logprob"] >= q2],
              "medium": [r for r in correct if q1 <= r["final_answer_logprob"] < q2],
              "hard": [r for r in correct if r["final_answer_logprob"] < q1],
              "wrong": [r for r in rows if not r["correct"]]}
    return groups


def summarise(rows, n, readouts):
    groups = group_rows(rows)
    out = {"n_layers": n, "n": {g: len(v) for g, v in groups.items()}, "groups": {}}
    for g, rs in groups.items():
        if not rs:
            continue
        rec = {}
        for key in ("step", "turn", "cos_final") + tuple(f"{r}_{m}" for r in readouts for m in ("kl", "tgt_logp")):
            rec[key] = np.mean([r[key] for r in rs], 0).tolist()
        for r_ in readouts:
            rec[f"{r_}_top1_frac"] = np.mean([np.asarray(r[f"{r_}_rank"]) == 0 for r in rs], 0).tolist()
            sd = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in rs]
            sk = [settle(np.asarray(r[f"{r_}_kl"]) <= KL_SETTLE) for r in rs]
            rec[f"{r_}_settle_top1"] = {"mean": float(np.mean(sd)), "median": float(np.median(sd)), "frac_of_depth": float(np.mean(sd) / n)}
            rec[f"{r_}_settle_kl"] = {"mean": float(np.mean(sk)), "median": float(np.median(sk)), "frac_of_depth": float(np.mean(sk) / n)}
        out["groups"][g] = rec
    out["tests"] = {}
    correct = [r for r in rows if r["correct"]]
    for r_ in readouts:
        if groups["easy"] and groups["hard"]:
            e = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in groups["easy"]]
            h = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in groups["hard"]]
            out["tests"][f"{r_}_settle_hard_vs_easy"] = mann_whitney(h, e)
        if len(correct) > 3:
            sd = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in correct]
            out["tests"][f"{r_}_settle_vs_confidence"] = spearman(np.array(sd), np.array([r["final_answer_logprob"] for r in correct]))
        if groups["wrong"] and correct:
            w = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in groups["wrong"]]
            c = [settle(np.asarray(r[f"{r_}_rank"]) == 0) for r in correct]
            out["tests"][f"{r_}_settle_wrong_vs_correct"] = mann_whitney(w, c)
    # Shape of the approach: fraction of steps where the distance to the final prediction shrinks.
    for r_ in readouts:
        mono = [float(np.mean(np.diff(np.asarray(r[f"{r_}_kl"])) <= 0)) for r in rows]
        out[f"{r_}_kl_monotone_frac"] = float(np.mean(mono))
    return out


def plot(summ, n, albert=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    colors = {"easy": "tab:green", "medium": "tab:blue", "hard": "tab:orange", "wrong": "tab:red"}
    x = np.arange(n + 1) / n
    panels = [(axes[0, 0], "jlens_kl", "KL(final || J-lens readout), nats", True),
              (axes[0, 1], "jlens_tgt_logp", "log p(target), J-lens", False),
              (axes[0, 2], "jlens_top1_frac", "target is top-1 (J-lens)", False),
              (axes[1, 0], "logit_kl", "KL(final || logit-lens readout), nats", True)]
    for ax, key, title, logy in panels:
        for g, rec in summ["groups"].items():
            ax.plot(x, rec[key], color=colors[g], label=f"{g} (n={summ['n'][g]})")
        if albert and key.startswith("logit"):
            na = albert["n_layers"]
            ax.plot(np.arange(na + 1) / na, albert["groups"]["easy"][key], "k--", label="ALBERT (tied), easy")
            ax.plot(np.arange(na + 1) / na, albert["groups"]["hard"][key], "k:", label="ALBERT (tied), hard")
        if logy:
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(f"{MODEL_NAME}: {title}", fontsize=10)
        ax.set_xlabel("depth (residual entering block m) / n")
        ax.legend(fontsize=7)
    for ax, key, title in ((axes[1, 1], "step", "relative step ||h_{m+1}-h_m|| / ||h_m||"),
                           (axes[1, 2], "turn", "turning cosine between consecutive steps")):
        for g, rec in summ["groups"].items():
            xs = np.arange(len(rec[key])) / n
            ax.plot(xs, rec[key], color=colors[g], label=g)
        if albert:
            na = albert["n_layers"]
            ax.plot(np.arange(len(albert["groups"]["easy"][key])) / na, albert["groups"]["easy"][key], "k--", label="ALBERT (tied)")
        ax.set_title(f"{MODEL_NAME}: {title}", fontsize=10)
        ax.set_xlabel("depth / n")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "trajectory.png", dpi=120)


def save_rows(rows, path):
    keys = [k for k in rows[0] if isinstance(rows[0][k], np.ndarray)]
    np.savez_compressed(path, **{k: np.stack([r[k] for r in rows]) for k in keys},
                        correct=np.array([r["correct"] for r in rows]),
                        final_answer_logprob=np.array([r["final_answer_logprob"] for r in rows]))


def main():
    seed_everything(0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_correct = int(args[0]) if args else 1000
    n_wrong = int(args[1]) if len(args) > 1 else 500
    correct = json.loads(prompts_file().read_text())[:n_correct]
    wrong_path = RESULTS / "prompts_wrong.json" if (RESULTS / "prompts_wrong.json").exists() else ROOT_RESULTS / "prompts_wrong.json"
    wrong = json.loads(wrong_path.read_text())[:n_wrong] if SLUG == "qwen3-4b" or wrong_path.parent == RESULTS else []
    print(f"trajectory on {MODEL_NAME}: {len(correct)} correct-set + {len(wrong)} wrong-set prompts", flush=True)
    rows, n = run_qwen_like(correct + wrong)
    summ = summarise(rows, n, ("jlens", "logit"))
    summ.update(model=MODEL_NAME, kl_settle=KL_SETTLE)
    OUT.mkdir(parents=True, exist_ok=True)
    save_rows(rows, OUT / "trajectory_arrays.npz")
    albert = None
    if "--albert" in sys.argv:
        arows, na = run_albert(n_correct)
        albert = summarise(arows, na, ("logit",))
        summ["albert"] = albert
        save_rows(arows, OUT / "albert_trajectory_arrays.npz")
    (OUT / "trajectory_summary.json").write_text(json.dumps(summ, indent=1))
    for g, rec in summ["groups"].items():
        print(f"{g:7} n={summ['n'][g]:4}  settle(top-1, J-lens) {rec['jlens_settle_top1']['mean']:.1f}/{n}  "
              f"settle(KL<{KL_SETTLE}) {rec['jlens_settle_kl']['mean']:.1f}  logit-lens settle {rec['logit_settle_top1']['mean']:.1f}")
    print("tests:", json.dumps(summ["tests"], indent=1))
    if albert:
        for g, rec in albert["groups"].items():
            print(f"ALBERT {g:7} settle(top-1) {rec['logit_settle_top1']['mean']:.1f}/{na}")
    plot(summ, n, albert)


if __name__ == "__main__":
    main()
