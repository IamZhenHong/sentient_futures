"""Acceptance tests on the tied control (ALBERT-xxlarge-v2).

ALBERT runs one shared layer 12 times, so on the same input every block makes
the same update and has the same Jacobian. Every new same-input metric must
therefore read 1 here, through the same code the Qwen runs use:

1. projected Mini 1 (Experiment A): raw cosine after projecting out the top-8
   coordinates, the mean direction, 8 random directions, and after whitening;
2. restricted maps (Experiment B): cos(c), cos(r) and gain agreement for a
   gradient-defined answer direction and a random direction;
3. Mini 2: repeat and swap still cost ~0 (KL).

No J-lens exists for ALBERT, so everything is in raw residual space.
"""
import json
import sys

import numpy as np
import torch

import mini1_layer_similarity as mini1
import mini2_repeat_skip_swap as mini2
from common import ROOT_RESULTS, RESULTS, seed_everything, unit
from expA_housekeeping import project_vectors
from expB_answer_direction import gain_pair_stats, random_dirs, restricted_maps
from mini3_tied_control import AlbertBackend

N_MINI1 = 100
N_RESTRICTED = 50
N_MINI2 = 100
OUT = RESULTS / "albert_checks"


def block_fn(backend, trace):
    args, kwargs = trace.block_kwargs["args"], trace.block_kwargs["kwargs"]

    def call(x):
        out = backend.group(x, *args, **kwargs)
        return out if torch.is_tensor(out) else out[0]

    return call


@torch.no_grad()
def collect_updates(backend, prompts):
    n, d = backend.n_layers, backend.d_model
    D = torch.empty(len(prompts), n, n, d)
    resid = []
    for i, item in enumerate(prompts):
        ids, pos = backend.encode(item)
        trace = backend.capture(ids)
        S = torch.cat(trace.states[:n], dim=0)
        resid.append(S[:, 1:].reshape(-1, d).float().cpu())  # every position but the first
        for l in range(n):
            D[i, :, l] = (backend.run_block(trace, l, S) - S)[:, pos].cpu()
    return D, torch.cat(resid)


def answer_dirs(backend, trace, pos, answer_id):
    """Gradient of log p(answer) with respect to each pass's input at the mask slot."""
    call = block_fn(backend, trace)
    dirs = []
    for m in range(backend.n_layers):
        x = trace.states[m].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            h = x
            for _ in range(m, backend.n_layers):
                h = call(h)
            lp = torch.log_softmax(backend.logits(h[:, pos]), -1)[0, answer_id]
            (g,) = torch.autograd.grad(lp, x)
        dirs.append(unit(g[0, pos].float()))
    return torch.stack(dirs)


def off_diag(H):
    n = H.shape[0]
    v = H[~np.eye(n, dtype=bool)]
    return {"min": float(v.min()), "mean": float(v.mean())}


def main():
    seed_everything(0)
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # >1 shrinks the run for smoke tests
    backend = AlbertBackend(attn_implementation="eager")
    backend.hf_model.requires_grad_(False)  # gradients only with respect to activations
    prompts = json.loads((ROOT_RESULTS / "mini3" / "albert_prompts.json").read_text())
    n, d = backend.n_layers, backend.d_model
    report = {}

    # 1. Projected Mini 1.
    D, resid = collect_updates(backend, prompts[: N_MINI1 // scale])
    mean_abs = resid.abs().mean(0)
    Q_coord = torch.eye(d)[:, torch.argsort(mean_abs, descending=True)[:8]].cuda()
    mu = resid.mean(0)
    Q_mean = (mu / mu.norm())[:, None].cuda()
    Q_rand, _ = torch.linalg.qr(torch.randn(d, 8, generator=torch.Generator().manual_seed(0)))
    std = resid.std(0).cuda()
    report["mini1_projected"] = {}
    for name, fn in (("none", None), ("coordinate_k8", project_vectors(Q_coord)), ("mean_k1", project_vectors(Q_mean)),
                     ("random_k8", project_vectors(Q_rand.cuda())), ("whiten", lambda X: X / std)):
        H, _ = mini1.analyse_variant(D, fn, None, tf32=False)
        report["mini1_projected"][name] = {"raw": off_diag(H["raw"]), "raw_shuffled": off_diag(H["raw_shuffled"])}
    del D

    # 2. Restricted maps.
    S = {q: torch.zeros(2, n, n, n) for q in ("c", "r")}
    gains = []
    rel = []
    for p, item in enumerate(prompts[: N_RESTRICTED // scale]):
        ids, pos = backend.encode(item)
        trace = backend.capture(ids)
        X = torch.cat(trace.states[:n], 0)
        V = torch.stack([answer_dirs(backend, trace, pos, item["albert_answer_id"]), random_dirs(p, n, d)])
        call = block_fn(backend, trace)
        C, R, g, g_r, _ = restricted_maps(lambda b, x: call(x) - x, n, X, V, pos)
        for q, T in (("c", C), ("r", R)):
            U = unit(T)
            S[q] += (U @ U.transpose(-1, -2)).cpu()
        gains.append(g.cpu().numpy())
        rel.append(((g - g_r).abs() / (g.abs() + g_r.abs() + 1e-12)).cpu().numpy())
    G = np.stack(gains)  # [P, 2, n, n]
    report["restricted"] = {}
    for i, dn in enumerate(("answer_gradient", "random")):
        sign, lr = gain_pair_stats(G[:, i])
        report["restricted"][dn] = {
            "cos_c": off_diag(mini1.pair_on_natural_inputs((S["c"][i] / len(gains)).numpy())),
            "cos_r": off_diag(mini1.pair_on_natural_inputs((S["r"][i] / len(gains)).numpy())),
            "gain_sign_agree": off_diag(sign),
            "gain_abs_log_ratio_max": float(lr[~np.eye(n, dtype=bool)].max()),
        }
    report["restricted"]["jvp_vjp_gain_rel_diff_median"] = float(np.median(np.concatenate([r.ravel() for r in rel])))

    # 3. Mini 2.
    m2 = mini2.run(backend, prompts[: N_MINI2 // scale], OUT / "mini2")
    report["mini2"] = {v: {"middle_kl": m2[v]["middle_kl"]} for v in ("repeat", "swap", "skip", "repeat4", "skip4")}

    tol = 1e-3
    report["pass"] = {
        "mini1_projected": all(r["raw"]["min"] > 1 - tol for r in report["mini1_projected"].values()),
        "restricted": all(report["restricted"][dn][q]["min"] > 1 - tol
                          for dn in ("answer_gradient", "random") for q in ("cos_c", "cos_r", "gain_sign_agree")),
        "mini2_repeat_swap_zero": report["mini2"]["repeat"]["middle_kl"] < 1e-4 and report["mini2"]["swap"]["middle_kl"] < 1e-4,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "albert_checks.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["pass"], indent=1))
    print(json.dumps(report["restricted"], indent=1))


if __name__ == "__main__":
    main()
