"""Round 3: the original minis across model size (numpy only; runs on the Mac).

Collects the headline numbers of Minis 1, 2, 4 and the raw-weight baseline for
every model run so far (round 1/2 outputs plus results/round3/<slug>/), with
the round-2 definitions (depth-fraction bands, Mini 1 floor = shuffled-prompt
concept similarity), and plots them against parameter count per family.

For models with mixed attention types (Gemma 3: 5 local : 1 global), layer
pairs in the middle band are also split into local-local, global-global and
mixed pairs, so an architecture stripe is visible rather than averaged in.

Writes results/round3/round3_headline.json and results/round3/scale_round3.png
and prints the table used in RESULTS_ROUND3.md.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bands import band_means, bands, floor_to_tied

ROOT = Path(__file__).resolve().parent.parent / "results"
R2, R3 = ROOT / "round2", ROOT / "round3"
# name: (slug, family, billions of parameters, instruct?)
MODELS = {
    "Gemma-3-270M-it": ("gemma-3-270m-it", "Gemma 3", 0.27, True),
    "Gemma-3-1B-it": ("gemma-3-1b-it", "Gemma 3", 1.0, True),
    "Qwen3-1.7B": ("qwen3-1.7b", "Qwen3", 1.7, True),
    "Qwen3-4B": ("qwen3-4b", "Qwen3", 4.0, True),
    "Gemma-3-4B-it": ("gemma-3-4b-it", "Gemma 3", 4.0, True),
    "Llama-3.1-8B": ("llama-3.1-8b", "Llama 3", 8.0, False),
    "Llama-3.1-8B-Instruct": ("llama-3.1-8b-instruct", "Llama 3", 8.0, True),
    "Qwen3-8B": ("qwen3-8b", "Qwen3", 8.2, True),
    "Gemma-3-12B-it": ("gemma-3-12b-it", "Gemma 3", 12.0, True),
    "Qwen3-14B": ("qwen3-14b", "Qwen3", 14.8, True),
    "Gemma-3-27B-it": ("gemma-3-27b-it", "Gemma 3", 27.0, True),
    "Qwen3-32B": ("qwen3-32b", "Qwen3", 32.8, True),
    "Llama-3.3-70B-Instruct": ("llama-3.3-70b-instruct", "Llama 3", 70.6, True),
}
COLORS = {"Qwen3": "#1f77b4", "Gemma 3": "#d62728", "Llama 3": "#2ca02c"}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def first(*paths):
    for p in paths:
        if p.exists():
            return p
    return None


def split_by_type(H, types, band):
    """Mean of H over off-diagonal pairs in ``band``, split by attention type."""
    lo, hi = bands(len(H))[band]
    out = {"local_local": [], "global_global": [], "mixed": []}
    for i in range(lo, hi + 1):
        for j in range(lo, hi + 1):
            if i == j:
                continue
            gi, gj = types[i] == "full_attention", types[j] == "full_attention"
            out["global_global" if gi and gj else "mixed" if gi != gj else "local_local"].append(H[i, j])
    return {k: (float(np.mean(v)) if v else None, len(v)) for k, v in out.items()}


def headline(name, slug):
    dirs = [R3 / slug, R2 / slug]
    h = {"slug": slug}
    m1p = first(*(d / "mini1" / "mini1_summary.json" for d in dirs))
    if m1p:
        s = load(m1p)
        m1 = s["bands"]
        h["n_layers"] = len(s["rel_update_norm_natural"])
        h["prompts_mini1"] = s.get("n_prompts")
        h["mini1"] = {"concept_middle": m1["concept"]["middle"], "raw_middle": m1["raw"]["middle"],
                      "floor_middle": m1["concept_shuffled"]["middle"],
                      "floor_to_tied": floor_to_tied(m1["concept"]["middle"], m1["concept_shuffled"]["middle"]),
                      "natural_concept_middle": m1["natural_concept"]["middle"]}
        types = s.get("layer_types")
        if types:
            A = np.load(m1p.parent / "mini1_arrays.npz")
            h["mini1_by_type"] = {k: split_by_type(A[f"H_{k}"], types, "middle") for k in ("concept", "concept_shuffled", "raw")}
    m2p = first(*(d / "mini2" / "mini2_summary.json" for d in dirs), *( [ROOT / "mini2" / "mini2_summary.json"] if slug == "qwen3-4b" else []))
    if m2p:
        m2 = load(m2p)
        h["mini2"] = {v: {"kl": m2[v]["middle_kl"], "acc": m2[v]["middle_accuracy"]} for v in
                      ("repeat", "skip", "swap", "random_repeat", "repeat4", "skip4")}
        h["mini2"]["skip_over_repeat"] = m2["skip"]["middle_kl"] / m2["repeat"]["middle_kl"]
        h["mini2"]["skip4_over_repeat4"] = m2["skip4"]["middle_kl"] / m2["repeat4"]["middle_kl"]
    m4p = first(*(d / "mini4" / "mini4_summary.json" for d in dirs))
    if m4p:
        s = load(m4p)
        m4 = s["bands"]
        h["prompts_mini4"] = s.get("n_prompts")
        h["mini4"] = {b: {"concept": m4["concept_frob"][b], "raw": m4["raw_frob"][b]} for b in ("early_middle", "middle", "late")}
        h["mini4_split_half_r"] = s["split_half_reliability"]["concept_frob"]
        types = s.get("layer_types")
        if types:
            A = np.load(m4p.parent / "mini4_arrays.npz")
            h["mini4_by_type"] = {k: split_by_type(A[f"all_{k}"], types, "early_middle") for k in ("concept_frob", "raw_frob")}
    rwp = first(R3 / slug / "mini1" / "raw_weight_arrays.npz", *( [ROOT / "mini1" / "raw_weight_arrays.npz"] if slug == "qwen3-4b" else []))
    if rwp:
        A = np.load(rwp)
        h["raw_weight"] = {k: band_means(A[k]) for k in ("OV", "QK", "MLP")}
        rws = load(rwp.parent / "raw_weight_summary.json") or {}
        types = rws.get("layer_types")
        if types:
            h["raw_weight_by_type"] = {k: split_by_type(A[k], types, "middle") for k in ("OV", "QK", "MLP")}
    shp = first(R3 / slug / "mini4" / "shrink_check.json", R2 / slug / "mini4" / "shrink_check.json",
                R2 / slug / "followup" / "mini4" / "shrink_check.json")
    if shp:  # uniform-damping split of Mini 4 (round-2 follow-up 1), early-middle band
        sh = load(shp)
        e = sh.get("estimator", sh)
        lo, hi = bands(len(e["tau"]))["early_middle"]
        h["shrink"] = {"tau_mean": float(np.mean(e["tau"][lo:hi + 1])),
                       "iso_energy_share": float(np.mean(e["isotropic_energy_share"][lo:hi + 1])),
                       "raw_U": e["U"]["raw_frob"]["early_middle"], "raw_remainder": e["remainder"]["raw_frob"]["early_middle"],
                       "iso_part_of_raw": e["isotropic_part_of_raw_cosine"]["early_middle"],
                       "concept_U": e["U"]["concept_frob"]["early_middle"],
                       "concept_remainder": e["remainder"]["concept_frob"]["early_middle"]}
    rf = load(R3 / slug / "refilter_summary.json") or load(R2 / slug / "refilter_summary.json")
    if rf:
        h["prompts_correct"] = rf["kept"]
    return h if len(h) > 1 else None


def plot(H):
    panels = [
        ("Mini 1: concept similarity, middle (dashed: shuffled floor)", lambda h: h["mini1"]["concept_middle"], lambda h: h["mini1"]["floor_middle"]),
        ("Mini 1: floor-to-tied position", lambda h: h["mini1"]["floor_to_tied"], None),
        ("Mini 2: KL skip / KL repeat, middle (k=2; >1 = repeat wins)", lambda h: h["mini2"]["skip_over_repeat"], None),
        ("Mini 4: concept Jacobian similarity, early-middle (dashed: raw)", lambda h: h["mini4"]["early_middle"]["concept"], lambda h: h["mini4"]["early_middle"]["raw"]),
        ("Mini 4 raw, uniform damping removed (dashed: with it)", lambda h: h["shrink"]["raw_remainder"], lambda h: h["shrink"]["raw_U"]),
        ("Raw weights: MLP product cosine, middle (dashed: OV)", lambda h: h["raw_weight"]["MLP"]["middle"], lambda h: h["raw_weight"]["OV"]["middle"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    axes = axes.flat
    for ax, (title, f, g) in zip(axes, panels):
        for fam, c in COLORS.items():
            for fn, ls, mk in ((f, "-", "o"), (g, "--", "x")):
                if fn is None:
                    continue
                pts = []
                for name, h in H.items():
                    _, family, size, instruct = MODELS[name]
                    if family != fam:
                        continue
                    try:
                        pts.append((size, fn(h), instruct))
                    except (KeyError, TypeError):
                        pass
                if not pts:
                    continue
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, color=c, marker=mk, ms=4,
                        label=fam if ls == "-" else None)
                for x, y, inst in pts:  # base models: open markers
                    if not inst:
                        ax.plot([x], [y], marker="s", ms=7, mfc="none", color=c)
        if "floor-to-tied" in title:  # on the scale's own terms: tied model = 1
            ax.set_ylim(0, 1.05)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.text(0.3, 0.93, "tied model (ALBERT) = 1", fontsize=7)
        if "Mini 2" in title:
            ax.set_ylim(0, 1.15)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.text(0.3, 1.03, "repeat would win above this line", fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("parameters (B)")
        ax.set_title(title, fontsize=8.5)
        ax.grid(alpha=0.3)
    fig.axes[0].legend(fontsize=8)
    fig.suptitle("Round 3: the original minis across model size (open square = base model)", fontsize=10)
    fig.tight_layout()
    fig.savefig(R3 / "scale_round3.png", dpi=130)


def main():
    R3.mkdir(parents=True, exist_ok=True)
    H = {name: h for name, (slug, *_r) in MODELS.items() if (h := headline(name, slug))}
    (R3 / "round3_headline.json").write_text(json.dumps(H, indent=1))
    plot(H)
    rows = [
        ("layers", lambda h: f"{h['n_layers']}"),
        ("prompts correct (Mini 1 used)", lambda h: f"{h.get('prompts_correct', '-')} ({h['prompts_mini1']})"),
        ("Mini 1 concept, middle (floor)", lambda h: f"{h['mini1']['concept_middle']:.3f} ({h['mini1']['floor_middle']:.3f})"),
        ("Mini 1 floor-to-tied", lambda h: f"{h['mini1']['floor_to_tied']:.0%}"),
        ("Mini 1 raw, middle", lambda h: f"{h['mini1']['raw_middle']:.3f}"),
        ("Mini 2 KL repeat / skip / swap (k=2)", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(*(h['mini2'][v]['kl'] for v in ('repeat', 'skip', 'swap')))),
        ("Mini 2 skip/repeat KL ratio, k=2 / k=4", lambda h: "{:.2f} / {:.2f}".format(h['mini2']['skip_over_repeat'], h['mini2']['skip4_over_repeat4'])),
        ("Mini 4 concept / raw, early-middle", lambda h: "{:.3f} / {:.3f}".format(h['mini4']['early_middle']['concept'], h['mini4']['early_middle']['raw'])),
        ("Mini 4 concept / raw, middle third", lambda h: "{:.3f} / {:.3f}".format(h['mini4']['middle']['concept'], h['mini4']['middle']['raw'])),
        ("Mini 4 prompts, split-half r", lambda h: "{}, {:.2f}".format(h['prompts_mini4'], h['mini4_split_half_r'])),
        ("Damping tau (share of ||U||^2), early-middle", lambda h: "{:.2f} ({:.0%})".format(h['shrink']['tau_mean'], h['shrink']['iso_energy_share'])),
        ("Mini 4 raw U -> without damping", lambda h: "{:.3f} -> {:.3f}".format(h['shrink']['raw_U'], h['shrink']['raw_remainder'])),
        ("Mini 4 concept U -> without damping", lambda h: "{:.3f} -> {:.3f}".format(h['shrink']['concept_U'], h['shrink']['concept_remainder'])),
        ("Raw weights OV / QK / MLP, middle", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(*(h['raw_weight'][k]['middle'] for k in ('OV', 'QK', 'MLP')))),
    ]

    def safe(f, h):
        try:
            return f(h)
        except (KeyError, TypeError):
            return "-"
    names = list(H)
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, f in rows:
        print(f"| {label} | " + " | ".join(safe(f, H[n]) for n in names) + " |")
    for name, h in H.items():
        for key in ("mini1_by_type", "mini4_by_type", "raw_weight_by_type"):
            if key in h:
                print(f"{name} {key}: " + json.dumps({k: {t: (round(v[0], 3) if v[0] is not None else None, v[1]) for t, v in d.items()} for k, d in h[key].items()}))


if __name__ == "__main__":
    main()
