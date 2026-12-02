"""Round 4, main test: does any middle layer repeat another's step along
different directions, in a normal pass?

For each prompt the model answers correctly (its round-2/3 prompt set), every
block's update (attention + MLP output, fp32) at the answer position is
recorded in one ordinary forward pass. Over the middle third of the layers:

1. debiased linear CKA between two layers' updates across prompts;
2. held-out best-rotation match (Procrustes in each layer's top-k PCA
   directions, fitted on half the prompts, scored on the other half);
3. rule-out: share-of-energy curves of each layer's reaction map (update
   Jacobian, round 3's Mini 4 estimator on WikiText prompts, with the uniform
   shrink tau*I removed), compared by their largest gap.

Floors: the same measures with prompts shuffled between the two layers, and
the content floor (dirblind.py): layer a's update against a random linear map
of layer b's input, i.e. an unrelated operation on the same content.
Sanity check: a middle layer against a randomly rotated copy of itself must
score CKA 1, match 1, profile distance 0. Huginn-0125's looped block (the
"yes" reference) is measured the same way by r4_huginn.py; the pass rule is
applied in r4_report.py. The updates are kept on the volume for the
cross-model comparison (r4_report.py cross).

Usage: r4_main_test.py [n_prompts=1000] [n_jacobian_prompts=64]
Writes $RECUR_RESULTS/main_test/{main_test.json,matrices.npz}.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import dirblind as db
from common import BIG, DEV, MODEL, ROOT_RESULTS, RESULTS, SLUG, bands, capture, kwargs_for, load, update_output, \
    update_writers

OUT = RESULTS / "main_test"
MAX_SEQ_LEN = 128
DIM_BATCH = int(os.environ.get("MINI4_DIM_BATCH", 128))


def own_prompts(slug: str = SLUG) -> list[dict]:
    """The model's own correct-answer prompt set from round 3 or round 2
    (R4_PROMPTS overrides, for tests)."""
    if os.environ.get("R4_PROMPTS"):
        return json.loads(Path(os.environ["R4_PROMPTS"]).read_text())
    for rnd in ("round3", "round2"):
        p = ROOT_RESULTS / rnd / slug / "prompts.json"
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"no round-2/3 prompts.json for {slug}")


@torch.no_grad()
def natural_updates(model, texts, positions=(-1,)):
    """Block updates and block inputs, each [n_prompts, n_layers, len(positions), d]
    fp32, from one ordinary forward pass per prompt (hooks on each block's input
    and on the two writers of its update)."""
    n, d = model.n_layers, model.d_model
    out = torch.zeros(len(texts), n, len(positions), d)
    ins = torch.zeros(len(texts), n, len(positions), d)
    buf, ibuf = {}, {}

    def grab_in(l):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            ibuf[l] = h[0, list(positions)].float()
        return hook

    def grab(l):
        def hook(module, args, output):
            o = (output if torch.is_tensor(output) else output[0])[0, list(positions)].float()
            buf[l] = buf[l] + o if l in buf else o
        return hook

    handles = []
    for l, layer in enumerate(model.layers):
        handles.append(layer.register_forward_pre_hook(grab_in(l), with_kwargs=True))
        for w in update_writers(layer):
            handles.append(w.register_forward_hook(grab(l)))
    t0 = time.time()
    try:
        for i, text in enumerate(texts):
            buf.clear()
            model.forward(model.encode(text))
            for l in range(n):
                out[i, l] = buf[l].cpu()
                ins[i, l] = ibuf[l].cpu()
            if i % 200 == 0:
                print(f"  updates {i}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    finally:
        for h in handles:
            h.remove()
    return out, ins


def band_jacobians(model, prompts, layers):
    """Mean update Jacobian of each block in ``layers`` (Mini 4's estimator:
    one-hot cotangent at every valid target position, gradient averaged over
    valid source positions). Returns [len(layers), d, d] fp32 on the CPU."""
    from jlens.fitting import valid_position_mask

    d = model.d_model
    sums = torch.zeros(len(layers), d, d)
    t0 = time.time()
    for i, text in enumerate(prompts):
        ids = model.encode(text, max_length=MAX_SEQ_LEN)
        T = ids.shape[1]
        valid = valid_position_mask(T).nonzero(as_tuple=True)[0].to(ids.device)
        trace = capture(model, ids)
        for j, l in enumerate(layers):
            x = trace.states[l].detach().expand(DIM_BATCH, T, d).clone().requires_grad_(True)
            with torch.enable_grad():
                f = update_output(model.layers[l], x, kwargs_for(trace, l))
                cot = torch.zeros_like(f)
                b_idx = torch.arange(DIM_BATCH, device=f.device)
                for start in range(0, d, DIM_BATCH):
                    m = min(DIM_BATCH, d - start)
                    cot.zero_()
                    cot[b_idx[:m, None], valid[None, :], start + b_idx[:m, None]] = 1.0
                    (g,) = torch.autograd.grad(f, x, cot, retain_graph=start + DIM_BATCH < d)
                    sums[j, start: start + m] += g[:m, valid].float().mean(1).cpu()
            del x, f
        print(f"  jacobians {i + 1}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    return sums / len(prompts)


def profiles(U_band):
    """Energy curves of each map with the shrink removed, and the pairwise gaps."""
    curves = np.stack([db.energy_curve(db.remove_shrink(U.to(DEV, torch.float64))) for U in U_band])
    L = len(curves)
    D = np.zeros((L, L))
    for a in range(L):
        for b in range(L):
            D[a, b] = db.profile_distance(curves[a], curves[b])
    return curves, D


def summarise(M, k, layers, prof_D=None):
    s = {"layers": list(layers), "proc_k": k}
    for name, mat in M.items():
        s[f"{name}_near"] = db.near_mean(mat)
    if prof_D is not None:
        s["profile_distance_near"] = db.near_mean(prof_D)
        s["profile_distance_max_near"] = float(max(prof_D[a, b] for a in range(len(layers)) for b in range(len(layers))
                                                   if a != b and abs(a - b) <= 3))
    return s


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_prompts = int(args[0]) if args else 1000
    n_jac = int(args[1]) if len(args) > 1 else 64
    OUT.mkdir(parents=True, exist_ok=True)
    hf_model, model, _ = load(lens_file=None)
    n = model.n_layers
    lo, hi = bands(n)["middle"]
    layers = list(range(lo, hi + 1))
    items = own_prompts()[:n_prompts]
    print(f"{SLUG}: {len(items)} prompts, middle band {lo}-{hi}", flush=True)

    upd_path = BIG / f"r4_updates_{len(items)}.pt"
    if upd_path.exists():
        X, Xin = torch.load(upd_path)
    else:
        X, Xin = natural_updates(model, [it["text"] for it in items])
        X, Xin = X[:, :, 0], Xin[:, :, 0]  # [N, n, d]
        upd_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save((X.half(), Xin.half()), upd_path)
        (BIG / "r4_updates_items.json").write_text(json.dumps([it.get("prompt", it["text"]) for it in items]))
    X, Xin = X.float(), Xin.float()

    t0 = time.time()
    M, k = db.layer_matrices(X, layers, device=DEV, inputs=Xin)
    print(f"  measures 1-2 over {len(layers)} layers in {time.time() - t0:.0f}s", flush=True)

    U = None
    prof_D = curves = None
    if n_jac > 0:
        from jlens.examples import load_wikitext_prompts

        U = band_jacobians(model, load_wikitext_prompts(n_jac), layers)
        curves, prof_D = profiles(U)

    mid = layers[len(layers) // 2]
    sanity = db.rotated_copy_check(X[:, mid].to(DEV), None if U is None else U[len(layers) // 2])
    summary = {"model": MODEL, "n_prompts": len(items), "n_jacobian_prompts": n_jac, "middle_band": [lo, hi],
               **summarise(M, k, layers, prof_D), "sanity_rotated_copy": sanity,
               "update_norm_mean": [float(X[:, l].norm(dim=-1).mean()) for l in layers]}
    (OUT / "main_test.json").write_text(json.dumps(summary, indent=1))
    np.savez(OUT / "matrices.npz", layers=np.array(layers), **M,
             **({} if prof_D is None else {"profile_distance": prof_D, "energy_curves": curves}))
    print(json.dumps({k_: v for k_, v in summary.items() if k_.endswith("near") or k_.startswith("sanity")}, indent=1))


if __name__ == "__main__":
    main()
