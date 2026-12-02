"""Experiment A: is the shared component housekeeping?

Projects a few dominant residual-stream directions out of every Mini 1 update
and every Mini 4 update Jacobian, and asks whether the cross-layer similarity
survives, against projecting out the same number of random directions.

Stages (run in this order; ``mini1`` and ``mini4`` need the cached arrays
from mini1_layer_similarity.py and mini4_one_step_jacobian.py):

  stats  residual statistics on the Mini 1 prompts + 64 WikiText prompts
         (every position except the first) -> housekeeping subspaces
  mini1  Mini 1 same-input cosines under every projection, with floors
  mini4  Mini 4 Frobenius cosines and subspace overlaps under every projection

Housekeeping subspaces H (one per variant and k, shared by all layers):
  coordinate  top-k residual coordinates by mean |activation|
  mean        the mean residual direction (k = 1)
  principal   top-k uncentred principal directions of the residual stream
Statistics are computed per layer on the residual entering each block, then
pooled across layers with each layer scaled by its mean squared norm, so late
layers (larger norms) do not dominate. One shared H, rather than one per
layer, keeps the comparison of two layers on the same coordinates: removing
different directions from different layers would itself lower their
similarity. Per-layer subspaces are computed too, and their overlap with the
shared one is reported (``housekeeping_stats.json``).

Controls: k random orthonormal directions (``N_DRAWS`` draws per k) and a
whitening variant S^-1 U S, S = diag(per-coordinate std, pooled the same way).
Under whitening the concept readout keeps residual coordinates on the output
side (P_m U S); a Mini 1 update is an output-side vector, so whitening has no
concept-space version there and only raw is reported.

Concept readout (``--lens``): an update is written into the residual at the
block's output, so it is read with the lens for that depth, jlens's J_m for
block m (``output``, the default and the 29 Oct choice). ``input`` reads it
with the lens of the block's input state (J_{m-1}) and writes to expA_inputlens/.

Usage: expA_housekeeping.py stats|mini1|mini4 [--draws N] [--lens output|input]
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from jlens.examples import load_wikitext_prompts

import mini1_layer_similarity as mini1
import mini4_one_step_jacobian as mini4
from common import (BIG, DEV, MODEL, RESULTS, band_means, bands, capture, floor_to_tied, latest_cache, load, prompts_file,
                    seed_everything)

KS = [1, 2, 4, 8, 16, 32]
N_DRAWS = 10
LENS = sys.argv[sys.argv.index("--lens") + 1] if "--lens" in sys.argv else "output"
CONVENTION = {"output": "legacy", "input": "fixed"}[LENS]  # common.lens_for_state names
OUT = RESULTS / ("expA" if LENS == "output" else "expA_inputlens")
STATS_PATH = BIG / "resid_stats.pt"
MODEL_NAME = MODEL.split("/")[-1]


# ------------------------------------------------------------------ stats

@torch.no_grad()
def residual_stats(model, id_list):
    """Per-layer sums over every position but the first, of |h|, h, h^2 and
    h h^T, for the residual entering each block."""
    n, d = model.n_layers, model.d_model
    st = {
        "abs": torch.zeros(n, d, dtype=torch.float64, device=DEV),
        "s1": torch.zeros(n, d, dtype=torch.float64, device=DEV),
        "s2": torch.zeros(n, d, dtype=torch.float64, device=DEV),
        "M": torch.zeros(n, d, d, device=DEV),
        "count": 0,
    }
    t0 = time.time()
    for i, ids in enumerate(id_list):
        trace = capture(model, ids)
        H = torch.stack([s[0, 1:] for s in trace.states[:n]]).float()  # [n, T-1, d]
        st["abs"] += H.abs().sum(1).double()
        st["s1"] += H.sum(1).double()
        st["s2"] += H.pow(2).sum(1).double()
        st["M"] += H.transpose(1, 2) @ H
        st["count"] += H.shape[1]
        if i % 200 == 0:
            print(f"  stats {i}/{len(id_list)}  {time.time() - t0:.0f}s", flush=True)
    return st


def pooled(st):
    """Layer-pooled statistics, each layer scaled by its mean squared norm."""
    n = st["abs"].shape[0]
    c = st["count"]
    rms2 = st["s2"].sum(1) / c  # [n] mean ||h||^2 per position
    mean_abs = (st["abs"] / c / rms2.sqrt()[:, None]).mean(0)
    mean_vec = (st["s1"] / c / rms2.sqrt()[:, None]).mean(0)
    var = st["s2"] / c - (st["s1"] / c) ** 2
    std = (var / rms2[:, None]).mean(0).sqrt()
    M = (st["M"].double() / (c * rms2[:, None, None])).mean(0)
    return {"rms2": rms2, "mean_abs": mean_abs, "mean_vec": mean_vec, "std": std, "M": M, "n": n}


def subspaces(p, kmax=max(KS)):
    """Bases for the shared housekeeping subspaces (fp32, columns orthonormal)."""
    d = p["mean_abs"].shape[0]
    coord_idx = torch.argsort(p["mean_abs"], descending=True)[:kmax]
    evals, evecs = torch.linalg.eigh(p["M"])
    order = torch.argsort(evals, descending=True)[:kmax]
    return {
        "coord_idx": coord_idx,
        "coordinate": torch.eye(d, dtype=torch.float64, device=coord_idx.device)[:, coord_idx],
        "mean": (p["mean_vec"] / p["mean_vec"].norm())[:, None],
        "principal": evecs[:, order],
        "principal_evals": evals[order],
        "M_trace": torch.trace(p["M"]),
    }


def stage_stats():
    _, model, _ = load()
    prompts = json.loads(prompts_file().read_text())
    ids = [model.encode(item["text"]) for item in prompts]
    ids += [model.encode(t, max_length=mini4.MAX_SEQ_LEN) for t in load_wikitext_prompts(mini4.N_PROMPTS)]
    print(f"residual stats on {len(ids)} prompts ({len(prompts)} Mini 1 + {mini4.N_PROMPTS} WikiText)")
    st = residual_stats(model, ids)
    BIG.mkdir(parents=True, exist_ok=True)
    torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in st.items()}, STATS_PATH)

    p = pooled(st)
    sub = subspaces(p)
    n, d = model.n_layers, model.d_model
    # Diagnostics: energy of each layer's residual in the shared subspaces,
    # and how well per-layer subspaces agree with the shared one.
    diag = {"n_positions": st["count"], "residual_energy_in_H": {}, "per_layer_overlap_with_shared": {}}
    Ml = st["M"].double()
    tr = torch.diagonal(Ml, dim1=1, dim2=2).sum(1)
    for fam in ("coordinate", "mean", "principal"):
        for k in ([1] if fam == "mean" else KS):
            Q = sub[fam][:, :k]
            e = torch.einsum("dk,nde,ek->n", Q, Ml, Q) / tr
            diag["residual_energy_in_H"][f"{fam}_k{k}"] = e.cpu().tolist()
    kmax = max(KS)
    eye = torch.eye(d, dtype=torch.float64, device=Ml.device)
    per_layer = {"coordinate": [], "principal": []}
    for m in range(n):
        per_layer["coordinate"].append(eye[:, torch.argsort(st["abs"][m], descending=True)[:kmax]])
        ev, evec = torch.linalg.eigh(Ml[m].float())
        per_layer["principal"].append(evec[:, torch.argsort(ev, descending=True)[:kmax]].double())
    for fam in ("coordinate", "principal"):
        for k in (1, 8, 32):
            Q = sub[fam][:, :k]
            diag["per_layer_overlap_with_shared"][f"{fam}_k{k}"] = [
                float((Q.T @ Ql[:, :k]).pow(2).sum() / k) for Ql in per_layer[fam]]
    diag["top_coordinates"] = sub["coord_idx"][:16].cpu().tolist()
    diag["top_coordinate_mean_abs_over_median"] = (
        p["mean_abs"][sub["coord_idx"][:16]] / p["mean_abs"].median()).cpu().tolist()
    diag["principal_energy_fraction"] = (sub["principal_evals"] / sub["M_trace"]).cpu().tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "housekeeping.npz",
        coord_idx=sub["coord_idx"].cpu().numpy(), mean_dir=sub["mean"][:, 0].cpu().numpy(),
        principal=sub["principal"].float().cpu().numpy(), std=p["std"].cpu().numpy(),
        mean_abs=p["mean_abs"].cpu().numpy(), rms2=p["rms2"].cpu().numpy(),
    )
    (OUT / "housekeeping_stats.json").write_text(json.dumps(diag, indent=1))
    print("top coordinates:", diag["top_coordinates"][:8],
          "x median |h|:", [round(x, 1) for x in diag["top_coordinate_mean_abs_over_median"][:8]])
    print("principal energy fractions:", [round(x, 3) for x in diag["principal_energy_fraction"][:8]])


# --------------------------------------------------------------- variants

def load_subspaces(device=DEV):
    hk = np.load(RESULTS / "expA" / "housekeeping.npz")
    d = hk["std"].shape[0]
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return {
        "coordinate": torch.eye(d, device=device)[:, torch.tensor(hk["coord_idx"], device=device)],
        "mean": t(hk["mean_dir"])[:, None],
        "principal": t(hk["principal"]),
        "std": t(hk["std"]),
    }


def variants(sub, d, n_draws, device=DEV):
    """(name, family, k, Q) for every projection; Q is None for 'none' and
    'whiten'. Random draws are seeded by (k, draw)."""
    out = [("none", "none", 0, None)]
    for k in KS:
        out.append((f"coordinate_k{k}", "coordinate", k, sub["coordinate"][:, :k]))
    out.append(("mean_k1", "mean", 1, sub["mean"]))
    for k in KS:
        out.append((f"principal_k{k}", "principal", k, sub["principal"][:, :k]))
    out.append(("whiten", "whiten", 0, None))
    for k in KS:
        for r in range(n_draws):
            g = torch.Generator().manual_seed(1000 * k + r)
            Q, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
            out.append((f"random_k{k}_d{r}", "random", k, Q.to(device)))
    return out


def project_vectors(Q):
    return lambda X: X - (X @ Q) @ Q.T


def project_concept(P, Q):
    """P_m (I - QQ^T) for every m, without a d x d product."""
    return P - (P @ Q) @ Q.T


# ------------------------------------------------------------------ mini1

def stage_mini1(n_draws):
    _, model, lens = load(device="cpu")  # only the readout weights are needed
    n = model.n_layers
    D, _ = torch.load(latest_cache("mini1_D"))
    free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    if free > D.numel() * 2 + 30e9:
        D = D.to(DEV)
    print(f"Mini 1 projections on {D.shape[0]} prompts ({'GPU' if D.is_cuda else 'CPU'} resident)", flush=True)

    sub = load_subspaces()
    P_legacy = mini1.concept_maps(model, lens, "legacy", device=DEV)
    # Check: the fast path reproduces the original analysis (legacy readout, no projection).
    H_legacy, _ = mini1.analyse_variant(D, None, P_legacy, tf32=False)
    old = np.load(RESULTS / "mini1" / "mini1_arrays.npz")
    check = {k: float(np.abs(H_legacy[k] - old[f"H_{k}"]).max()) for k in H_legacy}
    print("fast path vs analyse(), max |diff|:", check, flush=True)
    del P_legacy
    torch.cuda.empty_cache()
    P = mini1.concept_maps(model, lens, CONVENTION, device=DEV)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"n_prompts": int(D.shape[0]), "lens": LENS, "fast_path_check_max_abs_diff": check, "bands": bands(n),
               "none_legacy": record(H_legacy), "variants": {}}
    keep = {f"none_legacy__{k}": v for k, v in H_legacy.items()}
    t0 = time.time()
    for name, fam, k, Q in variants(sub, model.d_model, n_draws):
        if fam == "whiten":
            std = sub["std"]
            H, _ = mini1.analyse_variant(D, lambda X: X / std, None)
        elif Q is None:
            H, _ = mini1.analyse_variant(D, None, P, tf32=False)
        else:
            Pc = project_concept(P, Q)
            H, _ = mini1.analyse_variant(D, project_vectors(Q), Pc)
            del Pc
        summary["variants"][name] = dict(record(H), family=fam, k=k)
        if fam != "random":
            keep.update({f"{name}__{key}": v for key, v in H.items()})
        (OUT / "mini1_projected_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"  {name:20} concept mid={summary['variants'][name].get('concept', {}).get('middle', float('nan')):.3f} "
              f"raw mid={summary['variants'][name]['raw']['middle']:.3f}  {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / "mini1_projected_arrays.npz", **keep)
    plot_curves(summary, "mini1", ("concept", "raw"))
    plot_heatmaps(keep, "mini1", ("concept", "raw"))


def record(H):
    """Band means per space, plus floor-to-tied positions against each space's
    shuffled-prompt floor."""
    rec = {key: band_means(v) for key, v in H.items()}
    for space in ("raw", "concept"):
        if space in H:
            rec[f"{space}_floor_to_tied"] = {
                b: floor_to_tied(rec[space][b], rec[f"{space}_shuffled"][b]) for b in rec[space] if b != "adjacent"}
    return rec


# ------------------------------------------------------------------ mini4

def stage_mini4(n_draws):
    _, model, lens = load(device="cpu")
    n, d = model.n_layers, model.d_model
    sums, counts = torch.load(latest_cache("mini4_U_sums"))
    halves = {"all": (sums[0] + sums[1]) / sum(counts), "even": sums[0] / counts[0], "odd": sums[1] / counts[1]}
    del sums
    sub = load_subspaces()

    M_legacy = mini4.concept_metrics(mini1.concept_maps(model, lens, "legacy", device=DEV))
    U = halves["all"].to(DEV)
    res_legacy, _ = mini4.compare_fast(U, U, M_legacy)
    old = np.load(RESULTS / "mini4" / "mini4_arrays.npz")
    check = {k: float(np.abs(res_legacy[k] - old[f"all_{k}"]).max()) for k in res_legacy}
    del M_legacy
    torch.cuda.empty_cache()
    M = mini4.concept_metrics(mini1.concept_maps(model, lens, CONVENTION, device=DEV))

    # Low-rank overlaps (used for the projected variants) against exact SVD on U.
    exact, _ = mini4.compare_fast(U, U, M, overlaps="exact")
    lowrank, _ = mini4.compare_fast(U, U, M, overlaps="lowrank")
    check["lowrank_overlap_max_abs_diff"] = {
        k: float(np.abs(exact[k] - lowrank[k]).max()) for k in ("raw_write_overlap", "raw_read_overlap")}
    print("Mini 4 checks:", check, flush=True)
    u_norm2 = U.pow(2).sum((1, 2))

    summary = {"n_prompts": sum(counts), "lens": LENS, "checks": check, "bands": bands(n), "top_k": mini4.TOP_K,
               "random_subspace_overlap": mini4.TOP_K / d,
               "none_legacy": {key: band_means(v) for key, v in res_legacy.items()}, "variants": {}}
    keep = {f"none_legacy__{k}": v for k, v in res_legacy.items()}
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    for name, fam, k, Q in variants(sub, d, n_draws):
        def transform(A):
            if fam == "whiten":
                s = sub["std"]
                return A * (s[None, None, :] / s[None, :, None]), A * s[None, None, :]  # S^-1 A S, A S
            if Q is None:
                return A, A
            QtA = torch.einsum("dk,nde->nke", Q, A)
            AQ = A @ Q
            R = A - Q @ QtA - AQ @ Q.T + Q @ (QtA @ Q) @ Q.T
            return R, R

        R, Uc = transform(U)
        res, _ = mini4.compare_fast(R, Uc, M, overlaps=None if fam == "random" else ("exact" if Q is None and fam == "none" else "lowrank"))
        rec = {key: band_means(v) for key, v in res.items()}
        rec.update(family=fam, k=k)
        if Q is not None:
            rec["jacobian_energy_removed"] = (1 - R.pow(2).sum((1, 2)) / u_norm2).cpu().tolist()
        del R, Uc
        if fam != "random":
            halves_res = {}
            for half in ("even", "odd"):
                Rh, Uch = transform(halves[half].to(DEV))
                halves_res[half], _ = mini4.compare_fast(Rh, Uch, M)
                del Rh, Uch
            rec["split_half_r"] = mini4.split_half_r(halves_res["even"], halves_res["odd"])
            keep.update({f"{name}__{key}": v for key, v in res.items()})
        summary["variants"][name] = rec
        (OUT / "mini4_projected_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"  {name:20} concept 6-22={rec['concept_frob']['early_middle']:.3f} "
              f"raw 6-22={rec['raw_frob']['early_middle']:.3f}  {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / "mini4_projected_arrays.npz", **keep)
    plot_curves(summary, "mini4", ("concept_frob", "raw_frob"))
    plot_heatmaps(keep, "mini4", ("concept_frob", "raw_frob"))


# ------------------------------------------------------------------ plots

def plot_curves(summary, mini, spaces, band_names=("early_middle", "middle", "late")):
    V = summary["variants"]
    fig, axes = plt.subplots(len(spaces), len(band_names), figsize=(5 * len(band_names), 4 * len(spaces)), squeeze=False)
    for i, space in enumerate(spaces):
        for j, band in enumerate(band_names):
            ax = axes[i, j]
            get = lambda name: V[name].get(space, {}).get(band, np.nan)
            ax.axhline(get("none"), color="k", ls="--", lw=1, label="no projection")
            if not np.isnan(get("whiten")):
                ax.axhline(get("whiten"), color="tab:purple", ls=":", lw=1.5, label="whitened")
            for fam, color in (("coordinate", "tab:red"), ("principal", "tab:blue")):
                ax.plot(KS, [get(f"{fam}_k{k}") for k in KS], "o-", color=color, label=fam)
            ax.plot([1], [get("mean_k1")], "s", color="tab:green", label="mean direction")
            rnd = np.array([[V[n][space][band] for n in V if V[n]["family"] == "random" and V[n]["k"] == k] for k in KS])
            if rnd.size:
                mu, sd = rnd.mean(1), rnd.std(1)
                ax.plot(KS, mu, color="0.5", label="random (mean ± sd)")
                ax.fill_between(KS, mu - sd, mu + sd, color="0.5", alpha=0.25)
            if f"{space}_shuffled" in V["none"]:
                ax.plot(KS, [V[f"coordinate_k{k}"][f"{space}_shuffled"][band] for k in KS], ":", color="tab:red", lw=1, label="coordinate, shuffled floor")
            ax.set_xscale("log", base=2)
            ax.set_xticks(KS, [str(k) for k in KS])
            a, b = summary["bands"][band]
            ax.set_title(f"{MODEL_NAME} {mini}: {space}, layers {a}-{b}", fontsize=10)
            ax.set_xlabel("k directions projected out")
            ax.set_ylabel("mean cross-layer cosine")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"{mini}_projected_curves.png", dpi=130)


def plot_heatmaps(keep, mini, spaces):
    names = [("none", "no projection"), ("coordinate_k8", "top-8 coordinates out"),
             ("principal_k8", "top-8 principal directions out"), ("whiten", "whitened")]
    fig, axes = plt.subplots(len(spaces), len(names), figsize=(4.6 * len(names), 4.2 * len(spaces)), squeeze=False)
    for i, space in enumerate(spaces):
        for j, (name, title) in enumerate(names):
            ax = axes[i, j]
            key = f"{name}__{space}"
            if key in keep:
                fig.colorbar(mini1.heatmap(ax, keep[key], f"{mini} {space}: {title}"), ax=ax, fraction=0.046)
            else:
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"{mini}_projected_heatmaps.png", dpi=110)


def main():
    seed_everything(0)
    stage = sys.argv[1]
    n_draws = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else N_DRAWS
    {"stats": stage_stats, "mini1": lambda: stage_mini1(n_draws), "mini4": lambda: stage_mini4(n_draws)}[stage]()


if __name__ == "__main__":
    main()
