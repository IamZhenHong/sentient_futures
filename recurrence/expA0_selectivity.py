"""Experiment A0: is the Mini 1 average hiding a selective subset?

Re-analyses the cached Mini 1 updates (mini1_layer_similarity.py must have
run; it stores every update on the volume) prompt by prompt:

* per-prompt paired heatmaps H_p[l, l'] (same pairing on both natural inputs
  as Mini 1) in raw space and concept space. ``concept_legacy`` reads each
  update with the lens of the depth it is written to (J_m, the 29 Oct choice
  and the main one); ``concept`` with the lens of the input state (J_{m-1});
* a per-prompt shuffled floor from SHIFTS partner prompts (prompt p's updates
  against prompt p+s's), so every prompt has its own floor distribution;
* distribution: percentiles of the per-prompt middle-band cosine, and the
  fraction of prompts above the floor's 99th percentile;
* by relation: mean and spread, ranked; per-relation permutation p-values
  against the floor (sign-flip of x - floor) and against the other relations
  (label permutation), each Benjamini-Hochberg corrected;
* by layer pair: top-decile prompts versus the rest;
* correlates (Spearman): answer log-probability, answer-token frequency
  (WikiText-103 counts), prompt length, and the layer from which the logit
  lens's top-1 is the answer at every later depth;
* replication: relations ranked on half the prompts are re-scored on the
  other half (fresh prompts, 200 random splits); for single prompts, two
  disjoint measurements of the same prompt (layer pairs with l+l' even vs
  odd, and earlier-input vs later-input readings) are compared.

Usage: expA0_selectivity.py
"""
import json
import math
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import mini1_layer_similarity as mini1
from common import (BIG, DEV, MODEL, RESULTS, bands, capture, floor_to_tied, latest_cache, load, prompts_file, seed_everything,
                    token_log_counts, unit)

SHIFTS = (1, 2, 3, 4, 5)
OUT = RESULTS / "expA0"
MODEL_NAME = MODEL.split("/")[-1]
N_PERM = 10000
SPACES = ("concept", "concept_legacy", "raw")
MAIN = "concept_legacy"  # updates read at the depth they are written (J_m); see expA_housekeeping.py


def pair_batch(S):
    """``pair_on_natural_inputs`` for a batch: S [B, m, l, l'] -> H [B, l, l'],
    plus the readings on the earlier and the later input separately."""
    A = S.diagonal(dim1=1, dim2=2).transpose(1, 2)  # [b, l, k] = S[b, l, l, k]  (input = l)
    Bm = S.diagonal(dim1=1, dim2=3)  # [b, l, k] = S[b, k, l, k]  (input = k)
    n = S.shape[-1]
    upper = torch.ones(n, n, dtype=torch.bool, device=S.device).triu(1)
    early = torch.where(upper, A, Bm)  # input = min(l, k)
    late = torch.where(upper, Bm, A)  # input = max(l, k)
    return 0.5 * (A + Bm), early, late


def band_masks(n, device):
    masks = {}
    ll, kk = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    for name, (a, b) in bands(n).items():
        inb = (ll >= a) & (ll <= b) & (kk >= a) & (kk <= b) & (ll != kk)
        masks[name] = inb
        masks[name + "_even"] = inb & ((ll + kk) % 2 == 0)
        masks[name + "_odd"] = inb & ((ll + kk) % 2 == 1)
    return {k: v.to(device).float() for k, v in masks.items()}


def bmean(H, mask):
    return (H * mask).sum((-1, -2)) / mask.sum()


@torch.no_grad()
def per_prompt(D, maps, chunk=8):
    N, n, _, d = D.shape
    K = max(SHIFTS)
    masks = band_masks(n, DEV)
    names = list(bands(n))
    out = {s: {"H": np.zeros((N, n, n), np.float16), "x": np.zeros((N, len(names))),
               "floor": np.zeros((N, len(SHIFTS), len(names))), "parity": np.zeros((N, 2, len(names))),
               "input": np.zeros((N, 2, len(names))), "H_floor_sum": np.zeros((n, n))} for s in maps}
    t0 = time.time()
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        B = b - a
        X = D[torch.arange(a, b + K) % N].to(DEV).float()
        for space, P in maps.items():
            U = unit(X if P is None else torch.einsum("bmld,med->bmle", X, P))
            H, early, late = pair_batch(U[:B] @ U[:B].transpose(-1, -2))
            o = out[space]
            o["H"][a:b] = H.cpu().numpy().astype(np.float16)
            for j, name in enumerate(names):
                o["x"][a:b, j] = bmean(H, masks[name]).cpu().numpy()
                o["parity"][a:b, 0, j] = bmean(H, masks[name + "_even"]).cpu().numpy()
                o["parity"][a:b, 1, j] = bmean(H, masks[name + "_odd"]).cpu().numpy()
                o["input"][a:b, 0, j] = bmean(early, masks[name]).cpu().numpy()
                o["input"][a:b, 1, j] = bmean(late, masks[name]).cpu().numpy()
            for si, s in enumerate(SHIFTS):
                Hs, _, _ = pair_batch(U[:B] @ U[s:s + B].transpose(-1, -2))
                for j, name in enumerate(names):
                    o["floor"][a:b, si, j] = bmean(Hs, masks[name]).cpu().numpy()
                o["H_floor_sum"] += Hs.sum(0).cpu().numpy()
            del U
        if a % 200 == 0:
            print(f"  per-prompt {a}/{N}  {time.time() - t0:.0f}s", flush=True)
    for o in out.values():
        o["H_floor"] = o.pop("H_floor_sum") / (N * len(SHIFTS))
    return out, names


@torch.no_grad()
def correlates(model, prompts, log_counts):
    n = model.n_layers
    rows = []
    for item in prompts:
        trace = capture(model, model.encode(item["text"]))
        a = item["answer_id"]
        H = torch.cat([s[:, -1] for s in trace.states], 0)  # [n+1, d] answer position, every depth
        top1 = model.unembed(H).float().argmax(-1).cpu().numpy()  # logit lens (final norm + unembed)
        logp = torch.log_softmax(model.unembed(H[-1:]).float(), -1)[0, a].item()
        stab = n
        while stab > 0 and top1[stab - 1] == a:
            stab -= 1
        rows.append({"answer_logprob": logp, "logit_lens_stable_from": stab,
                     "answer_log_freq": float(log_counts[a]), "seq_len": int(trace.input_ids.shape[1])})
    return rows


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    r = float(np.corrcoef(rx, ry)[0, 1])
    z = r * math.sqrt(max(len(x) - 2, 1)) / math.sqrt(max(1 - r * r, 1e-12))
    return {"rho": r, "p_normal_approx": float(math.erfc(abs(z) / math.sqrt(2)))}


def bh(pvals, q=0.05):
    """Benjamini-Hochberg: which hypotheses are rejected at FDR q."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    thresh = q * np.arange(1, len(p) + 1) / len(p)
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(len(p), bool)
    rej[order[:k]] = True
    return rej


def relation_tests(x, f, rel, rng):
    """x, f: per-prompt value and floor (mean over partners). rel: labels."""
    out = {}
    labels = sorted(set(rel))
    rel = np.asarray(rel)
    d = x - f
    for r in labels:
        idx = rel == r
        dr = d[idx]
        signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(dr)))
        p_floor = float((1 + ((signs * dr).mean(1) >= dr.mean()).sum()) / (N_PERM + 1))
        stat = x[idx].mean() - x[~idx].mean()
        perm = np.array([x[p[: idx.sum()]].mean() - x[p[idx.sum():]].mean() for p in (rng.permutation(len(x)) for _ in range(2000))])
        p_rest = float((1 + (np.abs(perm) >= abs(stat)).sum()) / (len(perm) + 1))
        out[r] = {"n": int(idx.sum()), "mean": float(x[idx].mean()), "sd": float(x[idx].std(ddof=1)) if idx.sum() > 1 else 0.0,
                  "floor": float(f[idx].mean()), "floor_to_tied": floor_to_tied(x[idx].mean(), f[idx].mean()),
                  "p_vs_floor": p_floor, "p_vs_rest": p_rest, "diff_vs_rest": float(stat)}
    for key in ("p_vs_floor", "p_vs_rest"):
        rej = bh([out[r][key] for r in labels])
        for r, flag in zip(labels, rej):
            out[r][key.replace("p_", "bh_reject_")] = bool(flag)
    return out


def replicate_relations(x, f, rel, rng, n_splits=200, top=3):
    rel = np.asarray(rel)
    labels = [r for r in sorted(set(rel)) if (rel == r).sum() >= 6]
    rs, top_b, top_b_f2t, overall_b = [], [], [], []
    for _ in range(n_splits):
        half = np.zeros(len(x), bool)
        for r in labels:
            idx = np.nonzero(rel == r)[0]
            half[rng.permutation(idx)[: len(idx) // 2]] = True
        mA = np.array([x[half & (rel == r)].mean() for r in labels])
        mB = np.array([x[~half & (rel == r)].mean() for r in labels])
        fB = np.array([f[~half & (rel == r)].mean() for r in labels])
        rs.append(spearman(mA, mB)["rho"])
        best = np.argsort(-mA)[:top]
        top_b.append(mB[best].mean())
        top_b_f2t.append(floor_to_tied(mB[best].mean(), fB[best].mean()))
        overall_b.append(mB.mean())
    return {"n_relations": len(labels), "spearman_halves_median": float(np.median(rs)),
            "spearman_halves_iqr": [float(np.quantile(rs, 0.25)), float(np.quantile(rs, 0.75))],
            "frac_splits_positive": float(np.mean(np.array(rs) > 0)),
            f"top{top}_in_A_mean_in_B": float(np.mean(top_b)), f"top{top}_in_A_floor_to_tied_in_B": float(np.mean(top_b_f2t)),
            "all_relations_mean_in_B": float(np.mean(overall_b))}


def replicate_prompts(halves):
    """halves [N, 2]: two disjoint measurements of each prompt."""
    a, b = halves[:, 0], halves[:, 1]
    k = max(1, len(a) // 10)
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return {"spearman": spearman(a, b), "top_decile_overlap": len(ta & tb) / k, "chance_overlap": k / len(a)}


def main():
    seed_everything(0)
    rng = np.random.default_rng(0)
    _, model, lens = load()
    D, _ = torch.load(latest_cache("mini1_D"))
    prompts = json.loads(prompts_file().read_text())[: D.shape[0]]
    n = model.n_layers
    print(f"A0 on {MODEL_NAME}: {len(prompts)} prompts", flush=True)
    maps = {"concept": mini1.concept_maps(model, lens, "fixed"), "concept_legacy": mini1.concept_maps(model, lens, "legacy"), "raw": None}
    pp, names = per_prompt(D, maps)
    del maps, D
    torch.cuda.empty_cache()
    log_counts = token_log_counts(model.tokenizer, model._lm_head.weight.shape[0])
    corr_rows = correlates(model, prompts, log_counts)

    bi = {name: j for j, name in enumerate(names)}
    rel = [it["relation_id"] for it in prompts]
    summary = {"model": MODEL_NAME, "n_prompts": len(prompts), "bands": bands(n), "shifts": list(SHIFTS), "spaces": {}}
    for space in SPACES:
        o = pp[space]
        x = o["x"][:, bi["middle"]]
        fl = o["floor"][:, :, bi["middle"]]
        f = fl.mean(1)
        f99 = float(np.quantile(fl.ravel(), 0.99))
        s = {
            "middle_mean": float(x.mean()), "floor_mean": float(f.mean()),
            "middle_floor_to_tied": floor_to_tied(x.mean(), f.mean()),
            "percentiles": {q: float(np.quantile(x, q / 100)) for q in (10, 50, 90, 95, 99)},
            "floor_percentiles": {q: float(np.quantile(fl.ravel(), q / 100)) for q in (50, 90, 99)},
            "frac_above_floor_p99": float((x > f99).mean()),
            "top_decile_mean": float(np.sort(x)[-len(x) // 10:].mean()),
            "top_decile_floor_to_tied_biased": floor_to_tied(np.sort(x)[-len(x) // 10:].mean(), f.mean()),
            "all_bands_mean": {name: float(o["x"][:, j].mean()) for name, j in bi.items()},
            "all_bands_floor": {name: float(o["floor"][:, :, j].mean()) for name, j in bi.items()},
            "by_relation": relation_tests(x, f, rel, rng),
            "replication_relations": replicate_relations(x, f, rel, rng),
            "replication_prompts_parity_split": replicate_prompts(o["parity"][:, :, bi["middle"]]),
            "replication_prompts_input_split": replicate_prompts(o["input"][:, :, bi["middle"]]),
            "correlates": {k: spearman(x, np.array([r[k] for r in corr_rows])) for k in corr_rows[0]},
        }
        br = s["by_relation"]
        s["n_relations_above_floor_bh"] = sum(v["bh_reject_vs_floor"] for v in br.values())
        s["n_relations_differ_from_rest_bh"] = sum(v["bh_reject_vs_rest"] for v in br.values())
        s["relations_ranked"] = sorted(br, key=lambda r: -br[r]["mean"])
        summary["spaces"][space] = s
        print(f"{space:15} mean={s['middle_mean']:.3f} floor={s['floor_mean']:.3f} p90/95/99="
              f"{s['percentiles'][90]:.3f}/{s['percentiles'][95]:.3f}/{s['percentiles'][99]:.3f} "
              f">floor99={s['frac_above_floor_p99']:.2f} rel>floor(BH)={s['n_relations_above_floor_bh']} "
              f"rel!=rest(BH)={s['n_relations_differ_from_rest_bh']} rel split r={s['replication_relations']['spearman_halves_median']:.2f} "
              f"prompt split r={s['replication_prompts_parity_split']['spearman']['rho']:.2f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selectivity_summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(OUT / "per_prompt.npz", band_names=np.array(names), relation=np.array(rel),
                        **{f"{s}_{k}": v for s, o in pp.items() for k, v in o.items()},
                        **{k: np.array([r[k] for r in corr_rows]) for k in corr_rows[0]})
    plot(pp, summary, corr_rows, bi, rel, n)


def plot(pp, summary, corr_rows, bi, rel, n):
    o, s = pp[MAIN], summary["spaces"][MAIN]
    x = o["x"][:, bi["middle"]]
    fl = o["floor"][:, :, bi["middle"]]
    a, b = summary["bands"]["middle"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, space in ((axes[0, 0], MAIN), (axes[0, 1], "raw")):
        xs, fs = pp[space]["x"][:, bi["middle"]], pp[space]["floor"][:, :, bi["middle"]].ravel()
        bins = np.linspace(min(xs.min(), fs.min()), max(xs.max(), fs.max()), 60)
        ax.hist(fs, bins=bins, density=True, alpha=0.5, color="0.5", label="shuffled floor (5 partners)")
        ax.hist(xs, bins=bins, density=True, alpha=0.6, color="tab:blue", label="same prompt")
        ax.axvline(np.quantile(fs, 0.99), color="k", ls=":", label="floor 99th pct")
        ax.set_title(f"{MODEL_NAME} A0: per-prompt mean cosine, {space}, layers {a}-{b}", fontsize=10)
        ax.set_xlabel("cosine")
        ax.legend(fontsize=8)
    ax = axes[0, 2]
    br = s["by_relation"]
    ranked = s["relations_ranked"]
    means = [br[r]["mean"] for r in ranked]
    errs = [1.96 * br[r]["sd"] / math.sqrt(br[r]["n"]) for r in ranked]
    colors = ["tab:red" if br[r]["bh_reject_vs_rest"] else "tab:blue" for r in ranked]
    ax.bar(range(len(ranked)), means, yerr=errs, color=colors)
    ax.axhline(s["floor_mean"], color="0.4", ls=":", label="floor")
    ax.axhline(s["middle_mean"], color="k", ls="--", lw=0.8, label="all prompts")
    ax.set_xticks(range(len(ranked)), ranked, rotation=90, fontsize=7)
    ax.set_title(f"by relation ({MAIN}); red = differs from rest (BH)", fontsize=10)
    ax.legend(fontsize=8)
    top = x >= np.quantile(x, 0.9)
    Hm = o["H"].astype(np.float32)
    for ax, M, title in ((axes[1, 0], Hm[top].mean(0), "top-decile prompts"), (axes[1, 1], Hm[~top].mean(0), "other 90%"),
                         (axes[1, 2], Hm[top].mean(0) - Hm[~top].mean(0), "top decile minus rest")):
        vmin, vmax = (-0.2, 1.0) if "minus" not in title else (-0.3, 0.3)
        im = ax.imshow(M, cmap="magma" if "minus" not in title else "RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(f"{MAIN}: {title} (selected on layers {a}-{b})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "selectivity.png", dpi=120)

    keys = list(corr_rows[0])
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 4))
    for ax, k in zip(axes, keys):
        y = np.array([r[k] for r in corr_rows])
        ax.scatter(y, x, s=4, alpha=0.5)
        ax.set_xlabel(k)
        ax.set_ylabel(f"{MAIN} cosine, layers {a}-{b}")
        ax.set_title(f"rho = {s['correlates'][k]['rho']:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "correlates.png", dpi=110)


if __name__ == "__main__":
    main()
