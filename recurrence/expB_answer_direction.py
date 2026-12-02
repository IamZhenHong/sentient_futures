"""Experiment B: channel-restricted recurrence.

Do different blocks apply the same map to the answer's direction, and does
that direction causally control the answer?

Directions at depth m (the residual entering block m), for a token t:
  v_{t,m} = J^T diag(gamma) (w_t - w_bar), normalised,
the residual direction whose lens readout most raises t's centred logit (J is
the J-lens for states[m], corrected convention: see common.lens_for_state;
gamma is the final-norm scale, as in the Mini 1 concept readout). Three kinds:
the answer, a distractor (CounterFact target_false when it is one token,
else another same-relation answer) and a random unit vector.

Stage ``causal`` (run first): at each depth l, at the answer position,
  steer    h += alpha ||h|| v, alpha in ALPHAS
  ablate   h -= (h.v) v
then run the rest of the model and measure the change in log p(answer) (and
log p(distractor)). Also: ablation along each layer's own direction at every
layer of the middle band at once, and, after a single-layer answer ablation,
the answer-direction component at every later depth (does the model rebuild
it?). A layer passes when, at alpha = 0.1, steering raises and ablation lowers
log p(answer) more than the same operation along the random direction (paired
95% CI excluding 0) and by at least twice the random effect.

Stage ``restricted``: Mini 1's same-input setup. Every block b runs on every
input state X[m] (full sequence). With v = v_{t,m} at the answer position:
  c = U v     write vector (JVP, tangent v at the answer position only)
  r = U^T v   read vector (VJP, cotangent v at the answer position)
  g = v.U.v   gain (from c; the same number from r is a JVP/VJP check)
  p = v.f     push: the update along v (additive construction, not a map)
where U is the update Jacobian at the answer position (the answer is the last
token, so this is the strict diagonal block). Blocks l, l' are compared by
cos(c), cos(r) and gain sign agreement / log ratio, paired on both natural
inputs as in Mini 1.

Stage ``workspace`` (spec Step 4): are workspace concepts processed more alike
across blocks than non-workspace concepts? Per prompt and depth m, the
workspace set W is the top-10 word-like tokens (jlens's display mask) by
J-lens readout at the answer position, answer excluded (jlens exposes no
workspace measure, so the spec's fallback is used). The non-workspace set NW
takes, for each W token, the token from readout ranks 500-1000 closest in
WikiText log-frequency. The restricted maps run on the answer, a random
direction, W and NW at every depth; W - NW per band is tested with a
per-prompt sign-flip permutation. On the first N_WS_CAUSAL prompts, steering
(alpha = 0.1) and ablation along two W and two NW directions per layer are
graded on log p(that token) against the random direction, as in ``causal``.

Usage: expB_answer_direction.py causal|restricted|workspace [n_prompts]
"""
import json
import os
import random
import sys
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.autograd import forward_ad

import mini1_layer_similarity as mini1
from common import (DEV, MODEL, RESULTS, band_means, bands, capture, concept_readout, floor_to_tied, lens_for_state,
                    kwargs_for, load, prompts_file, run_block, seed_everything, token_log_counts, unit, update_output)

N_PROMPTS = 300
N_WS = 100
N_WS_CAUSAL = 50
TOP_W = 10
NW_RANKS = (500, 1000)
MAX_ROWS = int(os.environ.get("EXPB_MAX_ROWS", 512))
ALPHAS = (0.05, 0.1, 0.2)
DIRS = ("answer", "distractor", "random")
N_PERM = 10000
OUT = RESULTS / "expB"
MODEL_NAME = MODEL.split("/")[-1]


class Readout:
    """Token directions at every depth m = 0..n (m = n is the last block's
    output, read with the identity)."""

    def __init__(self, model, lens, convention="fixed"):
        # On the GPU when it fits easily (4B, 8B); on the CPU for 14B to spare
        # GPU memory (one d-vector product per call either way).
        n, d = model.n_layers, model.d_model
        self.dev = DEV if d < 5000 else "cpu"
        W_U, gamma = concept_readout(model)
        self.W_U, self.gamma = W_U.to(self.dev), gamma.to(self.dev)
        self.w_bar = self.W_U.mean(0)
        Js = [lens_for_state(lens, m, n, convention) for m in range(n + 1)]
        missing = [m for m, J in enumerate(Js[:-1]) if J is None]
        assert not missing, f"lens has no matrix for states {missing}"
        self.J = torch.stack([J.float().to(self.dev) if J is not None else torch.eye(d, device=self.dev) for J in Js])  # [n+1, d, d]

    def dirs(self, token_id: int) -> torch.Tensor:
        u = self.gamma * (self.W_U[token_id] - self.w_bar)
        return unit(torch.einsum("mij,i->mj", self.J, u)).to(DEV)  # J_m^T u, [n+1, d]

    def dirs_at(self, m: int, token_ids) -> torch.Tensor:
        """Directions of several tokens at one depth: ``[len(token_ids), d]``."""
        U = self.gamma * (self.W_U[torch.as_tensor(token_ids, device=self.dev)] - self.w_bar)
        return unit(U @ self.J[m]).to(DEV)

    def readout_logits(self, model, h: torch.Tensor, m: int) -> torch.Tensor:
        """J-lens logits of a residual ``h`` [d] at depth m (final norm + unembed of J h)."""
        x = self.J[m] @ h.float().to(self.dev)
        return model.unembed(x[None].to(DEV)).float()[0]


def random_dirs(p: int, rows: int, d: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(12345 + p)
    return unit(torch.randn(rows, d, generator=g)).to(DEV)


def select_prompts(tokenizer, n_prompts):
    """The first ``n_prompts`` prompts that have a distractor, with it."""
    from datasets import load_dataset

    prompts = json.loads(prompts_file().read_text())
    cf = load_dataset("NeelNanda/counterfact-tracing", split="train")
    false_by_prompt = {(r["prompt"], r["subject"]): r["target_false"] for r in cf}
    by_rel = defaultdict(set)
    for it in prompts:
        by_rel[it["relation_id"]].add(it["answer_id"])
    rng = random.Random(0)
    kept, dists, sources = [], [], []
    for it in prompts:
        dist, src = None, None
        tf = false_by_prompt.get((it["prompt"], it["subject"]))
        if tf is not None:
            ids = tokenizer.encode(tf, add_special_tokens=False)
            if len(ids) == 1 and ids[0] != it["answer_id"]:
                dist, src = ids[0], "counterfact"
        if dist is None:
            others = sorted(by_rel[it["relation_id"]] - {it["answer_id"]})
            if others:
                dist, src = rng.choice(others), "same_relation"
        if dist is not None:
            kept.append(it)
            dists.append(dist)
            sources.append(src)
        if len(kept) == n_prompts:
            break
    return kept, dists, sources


# ----------------------------------------------------------------- causal

@torch.no_grad()
def causal(model, readout, prompts, dists):
    n, d, N = model.n_layers, model.d_model, len(prompts)
    lo, hi = bands(n)["middle"]
    nan = np.nan
    A = len(ALPHAS)
    res = {
        "steer": np.full((3, A, n, N), nan), "steer_dist": np.full((3, A, n, N), nan),
        "ablate": np.full((3, n, N), nan), "ablate_dist": np.full((3, n, N), nan),
        "component": np.full((3, n, N), nan),  # (h.v)/||h|| at the answer position
        "restore_ablated": np.full((n, n + 1, N), nan), "restore_clean": np.full((n + 1, N), nan),
        "band_ablate": np.full((3, N), nan), "band_ablate_dist": np.full((3, N), nan),
    }
    t0 = time.time()
    for p, item in enumerate(prompts):
        trace = capture(model, model.encode(item["text"]))
        a, dd = item["answer_id"], dists[p]
        base = torch.log_softmax(model.unembed(trace.states[-1][:, -1]).float(), -1)[0]
        V = {"answer": readout.dirs(a), "distractor": readout.dirs(dd), "random": random_dirs(p, n + 1, d)}
        Va = V["answer"]
        res["restore_clean"][:, p] = [float(trace.states[m][0, -1].float() @ Va[m]) for m in range(n + 1)]
        for l in range(n):
            h = trace.states[l]
            x = h[0, -1].float()
            rows = []
            for i, dn in enumerate(DIRS):
                v = V[dn][l]
                res["component"][i, l, p] = float(x @ v / x.norm())
                rows += [x + alpha * x.norm() * v for alpha in ALPHAS]
            rows += [x - (x @ V[dn][l]) * V[dn][l] for dn in DIRS]
            X = h.expand(len(rows), -1, -1).clone()
            X[:, -1] = torch.stack(rows).to(X.dtype)
            comps = torch.full((len(rows), n + 1), nan)
            for b in range(l, n):
                X = run_block(model, trace, b, X)
                comps[:, b + 1] = (X[:, -1].float() @ Va[b + 1]).cpu()
            logp = torch.log_softmax(model.unembed(X[:, -1]).float(), -1)
            da, dd_ = (logp[:, a] - base[a]).cpu().numpy(), (logp[:, dd] - base[dd]).cpu().numpy()
            res["steer"][:, :, l, p] = da[: 3 * A].reshape(3, A)
            res["steer_dist"][:, :, l, p] = dd_[: 3 * A].reshape(3, A)
            res["ablate"][:, l, p] = da[3 * A:]
            res["ablate_dist"][:, l, p] = dd_[3 * A:]
            res["restore_ablated"][l, :, p] = comps[3 * A].numpy()  # the answer-direction ablation
        X = trace.states[lo].expand(3, -1, -1).clone()
        for b in range(lo, n):
            if b <= hi:
                x = X[:, -1].float()
                Vb = torch.stack([V[dn][b] for dn in DIRS])
                X[:, -1] = (x - (x * Vb).sum(-1, keepdim=True) * Vb).to(X.dtype)
            X = run_block(model, trace, b, X)
        logp = torch.log_softmax(model.unembed(X[:, -1]).float(), -1)
        res["band_ablate"][:, p] = (logp[:, a] - base[a]).cpu().numpy()
        res["band_ablate_dist"][:, p] = (logp[:, dd] - base[dd]).cpu().numpy()
        if p % 25 == 0:
            print(f"  causal {p}/{N}  {time.time() - t0:.0f}s", flush=True)
    return res


def paired(eff, ref):
    """Mean of eff, ref and their paired difference with a 95% CI."""
    diff = eff - ref
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {"mean": float(eff.mean()), "random_mean": float(ref.mean()), "diff": float(diff.mean()),
            "ci": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)]}


def summarise_causal(res, n):
    out = {"criterion": "alpha=0.1 steer raises and ablation lowers log p(answer) more than along the random "
                        "direction (paired 95% CI excludes 0), by at least 2x the random effect",
           "per_layer": [], "alphas": list(ALPHAS)}
    ia = ALPHAS.index(0.1)
    for l in range(n):
        row = {"layer": l}
        for i, dn in enumerate(DIRS[:2]):
            row[f"steer_{dn}"] = [paired(res["steer"][i, a, l], res["steer"][2, a, l]) for a in range(len(ALPHAS))]
            row[f"ablate_{dn}"] = paired(res["ablate"][i, l], res["ablate"][2, l])
        row["steer_random"] = [float(res["steer"][2, a, l].mean()) for a in range(len(ALPHAS))]
        row["ablate_random"] = float(res["ablate"][2, l].mean())
        row["component"] = {dn: float(np.abs(res["component"][i, l]).mean()) for i, dn in enumerate(DIRS)}
        s, ab = row["steer_answer"][ia], row["ablate_answer"]
        row["passes"] = bool(
            s["ci"][0] > 0 and s["mean"] > 2 * abs(s["random_mean"])
            and ab["ci"][1] < 0 and ab["mean"] < -2 * abs(ab["random_mean"]))
        out["per_layer"].append(row)
    out["passing_layers"] = [r["layer"] for r in out["per_layer"] if r["passes"]]
    out["band_pass_fraction"] = {
        name: float(np.mean([out["per_layer"][l]["passes"] for l in range(a, b + 1)])) for name, (a, b) in bands(n).items()}
    out["middle_band_ablation"] = {dn: {"dlogp_answer": float(res["band_ablate"][i].mean()),
                                        "dlogp_distractor": float(res["band_ablate_dist"][i].mean())}
                                   for i, dn in enumerate(DIRS)}
    # Restoration: mean answer-direction component at later depths after a
    # single-layer ablation, over its clean mean (a ratio of means: per-prompt
    # ratios blow up where the clean component is near 0).
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.nanmean(res["restore_ablated"], axis=2) / res["restore_clean"].mean(1)[None]  # [l, depth]
    out["restore_ratio_final"] = [float(ratio[l, n]) for l in range(n)]
    out["restore_ratio_next"] = [float(ratio[l, l + 1]) for l in range(n)]
    return out, ratio


def stage_causal(n_prompts):
    _, model, lens = load(attn_implementation="eager")
    readout = Readout(model, lens)
    prompts, dists, sources = select_prompts(model.tokenizer, n_prompts)
    n = model.n_layers
    print(f"Exp B causal on {MODEL_NAME}: {len(prompts)} prompts; distractors {dict((s, sources.count(s)) for s in set(sources))}")
    res = causal(model, readout, prompts, dists)
    summary, ratio = summarise_causal(res, n)
    summary.update(n_prompts=len(prompts), distractor_sources={s: sources.count(s) for s in set(sources)})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "causal_arrays.npz", restore_ratio=ratio, distractor_ids=np.array(dists), **res)
    (OUT / "causal_summary.json").write_text(json.dumps(summary, indent=1))
    print("passing layers:", summary["passing_layers"])
    print("band pass fraction:", summary["band_pass_fraction"])
    plot_causal(res, summary, ratio, n)


def plot_causal(res, summary, ratio, n):
    ia = ALPHAS.index(0.1)
    x = np.arange(n)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    colors = {"answer": "tab:blue", "distractor": "tab:orange", "random": "0.5"}
    for ax, key, title in ((axes[0], "steer", "steer alpha=0.1"), (axes[1], "ablate", "ablate")):
        for i, dn in enumerate(DIRS):
            eff = res[key][i, ia] if key == "steer" else res[key][i]
            mu = eff.mean(-1)
            se = eff.std(-1, ddof=1) / np.sqrt(eff.shape[-1])
            ax.plot(x, mu, color=colors[dn], label=dn)
            ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=colors[dn], alpha=0.2)
        for l in summary["passing_layers"]:
            ax.axvspan(l - 0.5, l + 0.5, color="tab:green", alpha=0.08, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("layer (residual entering block)")
        ax.set_ylabel("change in log p(answer)")
        ax.set_title(f"{MODEL_NAME} Exp B: {title} (green = layer passes)", fontsize=10)
        ax.legend(fontsize=8)
    ax = axes[2]
    im = ax.imshow(np.clip(ratio[:, : n + 1], -0.5, 1.5), cmap="viridis", vmin=-0.5, vmax=1.5, aspect="auto")
    ax.set_xlabel("depth read")
    ax.set_ylabel("layer ablated")
    ax.set_title("answer-direction component after ablation / clean", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "causal.png", dpi=130)


# ------------------------------------------------------------- restricted

def restricted_maps(update_fn, n_blocks, X, V, pos, max_rows=MAX_ROWS):
    """For every block b, input state X[m] and direction V[k, m] (at the input's
    depth): write c = U v, read r = U^T v, gains v.c and v.r, push v.f.

    update_fn(b, x) -> block b's update for inputs x ``[B, T, d]``.
    X: ``[n_m, T, d]`` input states; V: ``[k, n_m, d]`` unit directions.
    Rows (direction, input) are processed ``max_rows`` at a time.
    Returns C, R ``[k, n_m, n_blocks, d]`` and g, g_r, push ``[k, n_m, n_blocks]`` (fp32).
    """
    k, n_m, d = V.shape
    rows = k * n_m  # row = dir * n_m + m
    Vb = V.reshape(rows, d).float()
    C = torch.empty(rows, n_blocks, d, device=X.device)
    R = torch.empty_like(C)
    push = torch.empty(rows, n_blocks, device=X.device)
    for b in range(n_blocks):
        for s in range(0, rows, max_rows):
            e = min(s + max_rows, rows)
            Xc = X.detach()[torch.arange(s, e, device=X.device) % n_m]
            Vc = Vb[s:e]
            x = Xc.clone().requires_grad_(True)
            with torch.enable_grad():
                f = update_fn(b, x)
                cot = torch.zeros_like(f)
                cot[:, pos] = Vc.to(f.dtype)
                (gx,) = torch.autograd.grad(f, x, cot)
            R[s:e, b] = gx[:, pos].detach().float()
            push[s:e, b] = (f[:, pos].detach().float() * Vc).sum(-1)
            del x, f, gx, cot
            tangent = torch.zeros_like(Xc)
            tangent[:, pos] = Vc.to(Xc.dtype)
            with forward_ad.dual_level():
                fd = update_fn(b, forward_ad.make_dual(Xc, tangent))
                C[s:e, b] = forward_ad.unpack_dual(fd).tangent[:, pos].detach().float()
            del fd, tangent, Xc
    g = (C * Vb[:, None]).sum(-1)
    g_r = (R * Vb[:, None]).sum(-1)
    shape = lambda T: T.view(k, n_m, *T.shape[1:])
    return shape(C), shape(R), shape(g), shape(g_r), shape(push)


def gain_pair_stats(G):
    """G ``[P, n_m, n_b]`` gains. For blocks (l, l') on input m: sign agreement
    and |log(|g_l| / |g_l'|)|; each pair averaged over its two natural inputs."""
    sign = np.sign(G)
    agree = (sign[:, :, :, None] == sign[:, :, None, :]).mean(0)  # [m, l, l']
    logabs = np.log(np.abs(G) + 1e-12)
    lr = np.median(np.abs(logabs[:, :, :, None] - logabs[:, :, None, :]), axis=0)
    return mini1.pair_on_natural_inputs(agree), mini1.pair_on_natural_inputs(lr)


def stage_restricted(n_prompts):
    _, model, lens = load(attn_implementation="eager")
    readout = Readout(model, lens)
    P = mini1.concept_maps(model, lens, "fixed", device=DEV)
    prompts, dists, _ = select_prompts(model.tokenizer, n_prompts)
    n, d, N = model.n_layers, model.d_model, len(prompts)
    print(f"Exp B restricted maps on {MODEL_NAME}: {N} prompts, {n} x {n} blocks x inputs")
    S = {q: torch.zeros(3, n, n, n, device=DEV) for q in ("c", "c_concept", "r")}
    per = {q: np.zeros((N, 3, n, n), np.float32) for q in ("g", "g_r", "push", "c_norm", "r_norm")}
    t0 = time.time()
    for p, item in enumerate(prompts):
        trace = capture(model, model.encode(item["text"]))
        X = torch.cat(trace.states[:n], 0)
        V = torch.stack([readout.dirs(item["answer_id"])[:n], readout.dirs(dists[p])[:n], random_dirs(p, n, d)])
        fn = lambda b, x: update_output(model.layers[b], x, kwargs_for(trace, b))
        C, R, g, g_r, push = restricted_maps(fn, n, X, V, pos=-1)
        with torch.no_grad():
            for q, T in (("c", C), ("r", R), ("c_concept", torch.einsum("kmbd,med->kmbe", C, P))):
                U = unit(T)
                S[q] += U @ U.transpose(-1, -2)
        for q, T in (("g", g), ("g_r", g_r), ("push", push), ("c_norm", C.norm(dim=-1)), ("r_norm", R.norm(dim=-1))):
            per[q][p] = T.cpu().numpy()
        if p % 10 == 0:
            print(f"  restricted {p}/{N}  {time.time() - t0:.0f}s", flush=True)
    S = {q: (v / N).cpu().numpy() for q, v in S.items()}
    H = {f"{q}_{dn}": mini1.pair_on_natural_inputs(S[q][i]) for q in S for i, dn in enumerate(DIRS)}
    for i, dn in enumerate(DIRS):
        H[f"gain_sign_agree_{dn}"], H[f"gain_abs_log_ratio_{dn}"] = gain_pair_stats(per["g"][:, i])

    summary = {"n_prompts": N, "bands": bands(n), "band_means": {k: band_means(v) for k, v in H.items()}}
    fl = {}
    for q in ("c", "c_concept", "r", "gain_sign_agree"):
        fl[q] = {}
        for floor in ("random", "distractor"):
            fl[q][floor] = {b: floor_to_tied(summary["band_means"][f"{q}_answer"][b], summary["band_means"][f"{q}_{floor}"][b])
                            for b in bands(n)}
    summary["floor_to_tied"] = fl
    rel = np.abs(per["g"] - per["g_r"]) / (np.abs(per["g"]) + np.abs(per["g_r"]) + 1e-12)
    summary["jvp_vjp_gain_rel_diff_median"] = float(np.median(rel))
    summary["self_gain_natural"] = {dn: [float(np.median(per["g"][:, i, l, l])) for l in range(n)] for i, dn in enumerate(DIRS)}
    summary["self_push_natural"] = {dn: [float(np.median(per["push"][:, i, l, l])) for l in range(n)] for i, dn in enumerate(DIRS)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "restricted_arrays.npz", **{f"S_{q}": v for q, v in S.items()},
                        **{f"H_{k}": v for k, v in H.items()}, **per)
    (OUT / "restricted_summary.json").write_text(json.dumps(summary, indent=1))
    for q in ("c", "c_concept", "r", "gain_sign_agree"):
        print(q, {dn: round(summary["band_means"][f"{q}_{dn}"]["middle"], 3) for dn in DIRS})
    print("JVP/VJP gain rel diff (median):", summary["jvp_vjp_gain_rel_diff_median"])
    plot_restricted(H)


def plot_restricted(H):
    rows = (("c", "write cos (c = U v)"), ("r", "read cos (r = U^T v)"), ("gain_sign_agree", "gain sign agreement"))
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 4.2 * len(rows)))
    for i, (q, title) in enumerate(rows):
        for j, dn in enumerate(DIRS):
            ax = axes[i, j]
            vmin = 0 if q == "gain_sign_agree" else -0.2
            fig.colorbar(mini1.heatmap(ax, H[f"{q}_{dn}"], f"{MODEL_NAME} {title}, {dn} dir", vmin=vmin), ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "restricted_heatmaps.png", dpi=110)


# -------------------------------------------------------------- workspace

def workspace_sets(model, readout, trace, answer, mask, log_counts):
    """Per depth m: W [n, TOP_W] (top word-like tokens by J-lens readout at the
    answer position, answer excluded) and NW [n, TOP_W] (for each W token, the
    readout-rank 500-1000 token closest in log frequency, without replacement)."""
    n = model.n_layers
    W = torch.empty(n, TOP_W, dtype=torch.long)
    NW = torch.empty_like(W)
    for m in range(n):
        logits = readout.readout_logits(model, trace.states[m][0, -1], m).cpu()
        logits[~mask] = -float("inf")
        logits[answer] = -float("inf")
        order = torch.argsort(logits, descending=True)[: int(mask.sum()) - 1]
        W[m] = order[:TOP_W]
        pool = order[NW_RANKS[0]: NW_RANKS[1]]
        lf = log_counts[pool].clone()
        for i, t in enumerate(W[m]):
            j = int((lf - log_counts[t]).abs().argmin())
            NW[m, i] = pool[j]
            lf[j] = float("inf")
    return W, NW


def stage_workspace(n_prompts):
    from expA0_selectivity import band_masks, bmean, pair_batch

    try:
        from jlens.vis import _meaningful_token_mask
    except ImportError:  # private helper; the mask is only a filter
        _meaningful_token_mask = None
    _, model, lens = load(attn_implementation="eager")
    readout = Readout(model, lens)
    V_size = readout.W_U.shape[0]
    mask = (_meaningful_token_mask(model.tokenizer, V_size, torch.device("cpu")) if _meaningful_token_mask
            else torch.ones(V_size, dtype=torch.bool))
    log_counts = token_log_counts(model.tokenizer, V_size)
    prompts, _, _ = select_prompts(model.tokenizer, n_prompts)
    n, d, N = model.n_layers, model.d_model, len(prompts)
    names = list(bands(n))
    masks = band_masks(n, DEV)
    groups = {"answer": [0], "random": [1], "workspace": list(range(2, 2 + TOP_W)),
              "non_workspace": list(range(2 + TOP_W, 2 + 2 * TOP_W))}
    print(f"Exp B Step 4 on {MODEL_NAME}: {N} prompts, {2 + 2 * TOP_W} directions per depth", flush=True)
    x = {q: np.zeros((N, 2 + 2 * TOP_W, len(names))) for q in ("c", "r", "gain_sign_agree")}
    H_sum = {q: {gname: np.zeros((n, n)) for gname in groups} for q in ("c", "r")}
    push_self = np.zeros((N, 2 + 2 * TOP_W, n))
    freq_gap, tokens = [], []
    causal_eff = {k: np.full((min(N, N_WS_CAUSAL), n, 4), np.nan) for k in ("steer", "steer_rand", "ablate", "ablate_rand")}
    t0 = time.time()
    for p, item in enumerate(prompts):
        trace = capture(model, model.encode(item["text"]))
        a = item["answer_id"]
        W, NW = workspace_sets(model, readout, trace, a, mask, log_counts)
        freq_gap.append(float((log_counts[W] - log_counts[NW]).abs().mean()))
        tokens.append(torch.stack([W, NW]).numpy())
        Vans = readout.dirs(a)[:n]
        Vw = torch.stack([readout.dirs_at(m, W[m]) for m in range(n)], 1)  # [TOP_W, n, d]
        Vnw = torch.stack([readout.dirs_at(m, NW[m]) for m in range(n)], 1)
        V = torch.cat([Vans[None], random_dirs(p, n, d)[None], Vw, Vnw])  # [22, n, d]
        X = torch.cat(trace.states[:n], 0)
        fn = lambda b, xx: update_output(model.layers[b], xx, kwargs_for(trace, b))
        C, R, g, _, push = restricted_maps(fn, n, X, V, pos=-1)
        with torch.no_grad():
            for q, T in (("c", C), ("r", R)):
                U = unit(T)
                H, _, _ = pair_batch(U @ U.transpose(-1, -2))  # [22, n, n]
                for j, name in enumerate(names):
                    x[q][p, :, j] = bmean(H, masks[name]).cpu().numpy()
                Hn = H.cpu().numpy()
                for gname, idx in groups.items():
                    H_sum[q][gname] += Hn[idx].mean(0)
            sg = torch.sign(g)
            agree = (sg[:, :, :, None] == sg[:, :, None, :]).float()  # [22, m, l, l']
            Ha, _, _ = pair_batch(agree)
            for j, name in enumerate(names):
                x["gain_sign_agree"][p, :, j] = bmean(Ha, masks[name]).cpu().numpy()
            push_self[p] = push.diagonal(dim1=1, dim2=2).cpu().numpy()  # block m on its own input
        if p < N_WS_CAUSAL:
            ws_causal(model, readout, trace, W, NW, p, causal_eff)
        if p % 10 == 0:
            print(f"  workspace {p}/{N}  {time.time() - t0:.0f}s", flush=True)

    summary = {"n_prompts": N, "bands": bands(n), "top_w": TOP_W, "nw_ranks": list(NW_RANKS),
               "mean_abs_log_freq_gap_W_vs_NW": float(np.mean(freq_gap)), "metrics": {}}
    rng = np.random.default_rng(0)
    for q in x:
        summary["metrics"][q] = {}
        for j, name in enumerate(names):
            grp = {gname: x[q][:, idx, j].mean(1) for gname, idx in groups.items()}  # per-prompt group means
            diff = grp["workspace"] - grp["non_workspace"]
            signs = rng.choice([-1.0, 1.0], size=(N_PERM, N))
            perm = (signs * diff).mean(1)
            rec = {gname: float(v.mean()) for gname, v in grp.items()}
            rec.update(ws_minus_nws=float(diff.mean()),
                       p_perm=float((1 + (np.abs(perm) >= abs(diff.mean())).sum()) / (N_PERM + 1)),
                       ws_floor_to_tied=floor_to_tied(rec["workspace"], rec["random"]),
                       nws_floor_to_tied=floor_to_tied(rec["non_workspace"], rec["random"]))
            summary["metrics"][q][name] = rec
    ce = causal_eff
    summary["causal"] = {}
    for gname, cols in (("workspace", [0, 1]), ("non_workspace", [2, 3])):
        per_layer = []
        for l in range(n):
            st, sr = ce["steer"][:, l, cols].ravel(), ce["steer_rand"][:, l, cols].ravel()
            ab, ar = ce["ablate"][:, l, cols].ravel(), ce["ablate_rand"][:, l, cols].ravel()
            ps, pa = paired(st, sr), paired(ab, ar)
            per_layer.append({"steer": ps, "ablate": pa, "passes": bool(
                ps["ci"][0] > 0 and ps["mean"] > 2 * abs(ps["random_mean"])
                and pa["ci"][1] < 0 and pa["mean"] < -2 * abs(pa["random_mean"]))})
        summary["causal"][gname] = {
            "per_layer": per_layer,
            "band_pass_fraction": {name: float(np.mean([per_layer[l]["passes"] for l in range(a_, b_ + 1)]))
                                   for name, (a_, b_) in bands(n).items()}}
    summary["self_push_median"] = {gname: [float(np.median(np.abs(push_self[:, idx, l]))) for l in range(n)]
                                   for gname, idx in groups.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "workspace_summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(OUT / "workspace_arrays.npz", band_names=np.array(names), tokens=np.stack(tokens),
                        push_self=push_self, **{f"x_{q}": v for q, v in x.items()},
                        **{f"H_{q}_{g}": v / N for q, hs in H_sum.items() for g, v in hs.items()},
                        **{f"causal_{k}": v for k, v in ce.items()})
    for q in ("c", "r", "gain_sign_agree"):
        m = summary["metrics"][q]["middle"]
        print(f"{q:16} middle: W={m['workspace']:.3f} NW={m['non_workspace']:.3f} answer={m['answer']:.3f} "
              f"random={m['random']:.3f} W-NW={m['ws_minus_nws']:.3f} p={m['p_perm']:.4f}")
    print("causal pass fraction (middle):", {g: summary["causal"][g]["band_pass_fraction"]["middle"] for g in summary["causal"]})
    plot_workspace(H_sum, N, summary, n)


@torch.no_grad()
def ws_causal(model, readout, trace, W, NW, p, ce):
    """Steer (alpha = 0.1) / ablate along the top-2 W and their NW matches at
    every depth; the effect on log p(token) against the same operation along a
    random direction."""
    n, d = model.n_layers, model.d_model
    rnd = random_dirs(10_000 + p, n, d)
    base = torch.log_softmax(model.unembed(trace.states[-1][:, -1]).float(), -1)[0]
    for l in range(n):
        toks = torch.cat([W[l, :2], NW[l, :2]])
        Vt = readout.dirs_at(l, toks)
        h = trace.states[l]
        x0 = h[0, -1].float()
        r = rnd[l]
        rows = [x0 + 0.1 * x0.norm() * v for v in Vt] + [x0 + 0.1 * x0.norm() * r]
        rows += [x0 - (x0 @ v) * v for v in Vt] + [x0 - (x0 @ r) * r]
        X = h.expand(len(rows), -1, -1).clone()
        X[:, -1] = torch.stack(rows).to(X.dtype)
        for b in range(l, n):
            X = run_block(model, trace, b, X)
        dl = (torch.log_softmax(model.unembed(X[:, -1]).float(), -1)[:, toks.to(DEV)] - base[toks.to(DEV)]).cpu().numpy()
        ce["steer"][p, l] = dl[np.arange(4), np.arange(4)]
        ce["steer_rand"][p, l] = dl[4]
        ce["ablate"][p, l] = dl[5 + np.arange(4), np.arange(4)]
        ce["ablate_rand"][p, l] = dl[9]


def plot_workspace(H_sum, N, summary, n):
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6))
    for i, q in enumerate(("c", "r")):
        for j, g in enumerate(("workspace", "non_workspace", "answer", "random")):
            fig.colorbar(mini1.heatmap(axes[i, j], H_sum[q][g] / N, f"{MODEL_NAME} {q} cos, {g} dirs"), ax=axes[i, j], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "workspace_heatmaps.png", dpi=110)


def main():
    seed_everything(0)
    stage = sys.argv[1]
    default = N_WS if stage == "workspace" else N_PROMPTS
    n_prompts = int(sys.argv[2]) if len(sys.argv) > 2 else default
    {"causal": stage_causal, "restricted": stage_restricted, "workspace": stage_workspace}[stage](n_prompts)


if __name__ == "__main__":
    main()
