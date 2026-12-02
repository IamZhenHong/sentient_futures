"""Round-2 headline numbers and overview figure, across models (numpy only;
runs on the Mac from results/round2/<model>/ plus the 29 Oct Qwen3-4B Mini 2).

Writes results/round2/round2_headline.json and results/round2/overview_round2.png,
and prints the cross-model table used in RESULTS_ROUND2.md.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bands import bands, floor_to_tied

ROOT = Path(__file__).resolve().parent.parent / "results"
R2 = ROOT / "round2"
MODELS = {"Qwen3-4B": "qwen3-4b", "Qwen3-8B": "qwen3-8b", "Qwen3-14B": "qwen3-14b", "Llama-3.1-8B": "llama-3.1-8b"}
KS = [1, 2, 4, 8, 16, 32]


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def rnd_stats(V, space, band, k):
    xs = [v[space][band] for v in V.values() if v["family"] == "random" and v["k"] == k]
    return float(np.mean(xs)), float(np.std(xs))


def headline(name, slug):
    d = R2 / slug
    if not d.exists():
        return None
    h = {}
    rf = load(d / "refilter_summary.json")
    h["prompts"] = rf["kept"] if rf and slug != "qwen3-4b" else 1000
    m1 = load(d / "mini1" / "mini1_summary.json")["bands"]
    h["mini1"] = {"concept_middle": m1["concept"]["middle"], "raw_middle": m1["raw"]["middle"],
                  "floor_middle": m1["concept_shuffled"]["middle"],
                  "floor_to_tied": floor_to_tied(m1["concept"]["middle"], m1["concept_shuffled"]["middle"])}
    m2 = load(d / "mini2" / "mini2_summary.json") or (load(ROOT / "mini2" / "mini2_summary.json") if slug == "qwen3-4b" else None)
    h["mini2"] = {v: {"kl": m2[v]["middle_kl"], "acc": m2[v]["middle_accuracy"]} for v in
                  ("repeat", "skip", "swap", "random_repeat", "repeat4", "skip4")}
    m4s = load(d / "mini4" / "mini4_summary.json")
    m4 = m4s["bands"]
    h["mini4"] = {b: {"concept": m4["concept_frob"][b], "raw": m4["raw_frob"][b], "read": m4["raw_read_overlap"][b],
                      "write": m4["raw_write_overlap"][b]} for b in ("early_middle", "middle", "late")}
    a4 = load(d / "expA" / "mini4_projected_summary.json")
    a1 = load(d / "expA" / "mini1_projected_summary.json")
    if a4:
        V = a4["variants"]
        h["expA_mini4"] = {}
        for sp in ("concept_frob", "raw_frob"):
            row = {"none": V["none"][sp]["early_middle"], "mean_k1": V["mean_k1"][sp]["early_middle"],
                   "whiten": V["whiten"][sp]["early_middle"]}
            for k in KS:
                row[f"coordinate_k{k}"] = V[f"coordinate_k{k}"][sp]["early_middle"]
                row[f"principal_k{k}"] = V[f"principal_k{k}"][sp]["early_middle"]
                row[f"random_k{k}"] = rnd_stats(V, sp, "early_middle", k)
            h["expA_mini4"][sp] = row
        n_l = len(V["principal_k8"]["jacobian_energy_removed"])
        lo, hi = bands(n_l)["early_middle"]
        h["n_layers"] = n_l
        h["expA_mini4"]["energy_removed_principal_k8"] = float(np.mean(V["principal_k8"]["jacobian_energy_removed"][lo:hi + 1]))
        h["expA_mini4"]["energy_removed_coordinate_k8"] = float(np.mean(V["coordinate_k8"]["jacobian_energy_removed"][lo:hi + 1]))
    if a1:
        W = a1["variants"]
        h["expA_mini1"] = {}
        for sp in ("concept", "raw"):
            row = {}
            for v in ["none", "mean_k1"] + [f"{f}_k{k}" for f in ("coordinate", "principal") for k in (8, 32)] + (["whiten"] if sp == "raw" else []):
                row[v] = {"value": W[v][sp]["middle"], "floor": W[v][f"{sp}_shuffled"]["middle"],
                          "floor_to_tied": W[v][f"{sp}_floor_to_tied"]["middle"]}
            for k in (8, 32):
                f2t = [v[f"{sp}_floor_to_tied"]["middle"] for v in W.values() if v["family"] == "random" and v["k"] == k]
                row[f"random_k{k}"] = {"value": rnd_stats(W, sp, "middle", k)[0], "floor_to_tied": float(np.mean(f2t))}
            h["expA_mini1"][sp] = row
    a0 = load(d / "expA0" / "selectivity_summary.json")
    if a0:
        h["expA0"] = {}
        for sp in ("concept_legacy", "raw"):
            s = a0["spaces"][sp]
            top = s["relations_ranked"][:3]
            h["expA0"][sp] = {
                "mean": s["middle_mean"], "floor": s["floor_mean"], "floor_to_tied": s["middle_floor_to_tied"],
                "p90": s["percentiles"]["90"], "p95": s["percentiles"]["95"], "p99": s["percentiles"]["99"],
                "frac_above_floor_p99": s["frac_above_floor_p99"],
                "n_relations": len(s["by_relation"]),
                "relations_above_floor_bh": s["n_relations_above_floor_bh"],
                "relations_differ_from_rest_bh": s["n_relations_differ_from_rest_bh"],
                "top3_relations": {r: s["by_relation"][r]["floor_to_tied"] for r in top},
                "relation_split_half_spearman": s["replication_relations"]["spearman_halves_median"],
                "top3_heldout_floor_to_tied": s["replication_relations"]["top3_in_A_floor_to_tied_in_B"],
                "prompt_split_spearman_parity": s["replication_prompts_parity_split"]["spearman"]["rho"],
                "prompt_split_spearman_input": s["replication_prompts_input_split"]["spearman"]["rho"],
                "top_decile_overlap_parity": s["replication_prompts_parity_split"]["top_decile_overlap"],
                "correlates": {k: v["rho"] for k, v in s["correlates"].items()},
            }
    c = load(d / "expB" / "causal_summary.json")
    if c:
        lo, hi = a0["bands"]["middle"] if a0 else (12, 23)
        mid = range(lo, hi + 1)
        h["expB_causal"] = {
            "pass_fraction": c["band_pass_fraction"],
            "middle_steer01_answer": float(np.mean([c["per_layer"][l]["steer_answer"][1]["mean"] for l in mid])),
            "middle_steer01_random": float(np.mean([c["per_layer"][l]["steer_random"][1] for l in mid])),
            "middle_ablate_answer": float(np.mean([c["per_layer"][l]["ablate_answer"]["mean"] for l in mid])),
            "middle_ablate_random": float(np.mean([c["per_layer"][l]["ablate_random"] for l in mid])),
            "middle_component": float(np.mean([c["per_layer"][l]["component"]["answer"] for l in mid])),
            "middle_band_ablation": c["middle_band_ablation"],
            "restore_ratio_final_middle": float(np.nanmean([c["restore_ratio_final"][l] for l in mid])),
        }
    r = load(d / "expB" / "restricted_summary.json")
    if r:
        h["expB_restricted"] = {q: {dn: r["band_means"][f"{q}_{dn}"]["middle"] for dn in ("answer", "distractor", "random")}
                                for q in ("c", "r", "gain_sign_agree")}
        h["expB_restricted"]["jvp_vjp_gain_rel_diff"] = r["jvp_vjp_gain_rel_diff_median"]
    w = load(d / "expB" / "workspace_summary.json")
    if w:
        h["expB_workspace"] = {q: {k: w["metrics"][q]["middle"][k] for k in ("workspace", "non_workspace", "answer", "random", "ws_minus_nws", "p_perm")}
                               for q in ("c", "r", "gain_sign_agree")}
        h["expB_workspace"]["causal_middle_pass"] = {g: w["causal"][g]["band_pass_fraction"]["middle"] for g in w["causal"]}
        h["expB_workspace"]["log_freq_gap"] = w["mean_abs_log_freq_gap_W_vs_NW"]
    for extra in ("lens_depth_check", "erase_check", "mini4_diagonal_check", "diag_projection_check"):
        e = load(d / "mini4" / f"{extra}.json")
        if e:
            h[extra] = e
    sh = load(d / "mini4" / "shrink_check.json") or load(d / "followup" / "mini4" / "shrink_check.json")
    if sh:
        e = sh["estimator"]
        lo, hi = sh["bands"]["early_middle"]
        h["shrink"] = {"band": [lo, hi], "n_prompts": e.get("n_prompts"),
                       "tau_mean": float(np.mean(e["tau"][lo:hi + 1])), "tau_min": float(np.min(e["tau"][lo:hi + 1])),
                       "tau_max": float(np.max(e["tau"][lo:hi + 1])),
                       "iso_energy_share": float(np.mean(e["isotropic_energy_share"][lo:hi + 1])),
                       "raw_U": e["U"]["raw_frob"]["early_middle"], "raw_remainder": e["remainder"]["raw_frob"]["early_middle"],
                       "concept_U": e["U"]["concept_frob"]["early_middle"],
                       "concept_remainder": e["remainder"]["concept_frob"]["early_middle"],
                       "iso_part_of_raw": e["isotropic_part_of_raw_cosine"]["early_middle"]}
    tr = load(d / "trajectory" / "trajectory_summary.json")
    if tr:
        g, t = tr["groups"], tr["tests"]
        h["trajectory"] = {"n": tr["n"],
                           "settle_frac": {k: g[k]["jlens_settle_top1"]["frac_of_depth"] for k in g},
                           "settle_frac_logit": {k: g[k]["logit_settle_top1"]["frac_of_depth"] for k in g},
                           "p_hard_later": t["jlens_settle_hard_vs_easy"]["p_a_greater"],
                           "p_hard_later_pvalue": t["jlens_settle_hard_vs_easy"]["p"],
                           "rho_confidence": t["jlens_settle_vs_confidence"]["rho"],
                           "rho_confidence_pvalue": t["jlens_settle_vs_confidence"]["p"],
                           "p_wrong_later": t["jlens_settle_wrong_vs_correct"]["p_a_greater"],
                           "jlens_kl_monotone_frac": tr["jlens_kl_monotone_frac"]}
    al = load(d / "albert_checks" / "albert_checks.json")
    if al:
        h["albert_checks"] = al["pass"]
    return h


def overview(H):
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    colors = {"Qwen3-4B": "tab:blue", "Qwen3-8B": "tab:orange", "Qwen3-14B": "tab:green", "Llama-3.1-8B": "tab:purple"}
    ax = axes[0, 0]
    for name, h in H.items():
        if "expA_mini4" not in h:
            continue
        row = h["expA_mini4"]["concept_frob"]
        c = colors[name]
        ax.axhline(row["none"], color=c, ls="--", lw=1)
        ax.plot(KS, [row[f"principal_k{k}"] for k in KS], "o-", color=c, label=f"{name} principal dirs out")
        ax.plot(KS, [row[f"coordinate_k{k}"] for k in KS], "s:", color=c, label=f"{name} top coordinates out")
        mu = np.array([row[f"random_k{k}"][0] for k in KS])
        sd = np.array([row[f"random_k{k}"][1] for k in KS])
        ax.fill_between(KS, mu - sd, mu + sd, color=c, alpha=0.15)
        ax.plot(KS, mu, color=c, lw=0.8, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_ylim(0, 0.35)
    ax.set_xlabel("k directions projected out")
    ax.set_ylabel("Mini 4 concept Frobenius cosine, early-middle band")
    ax.set_title("A: projecting out housekeeping directions\n(dashed = none; band = random directions)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for name, h in H.items():
        p = R2 / MODELS[name] / "expA0" / "per_prompt.npz"
        if not p.exists():
            continue
        z = np.load(p)
        names = list(z["band_names"])
        j = names.index("middle")
        x, f = z["concept_legacy_x"][:, j], z["concept_legacy_floor"][:, :, j].ravel()
        bins = np.linspace(-0.05, 0.2, 60)
        ax.hist(f, bins=bins, density=True, histtype="step", ls=":", color=colors[name], label=f"{name} shuffled floor")
        ax.hist(x, bins=bins, density=True, alpha=0.35, color=colors[name], label=f"{name} per prompt")
    ax.set_xlabel("per-prompt mean concept cosine, middle band")
    ax.set_title("A0: per-prompt Mini 1 similarity vs floor\n(tied model = 1.0)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    groups = [("answer", "expB_restricted"), ("distractor", "expB_restricted"), ("random", "expB_restricted"),
              ("workspace", "expB_workspace"), ("non_workspace", "expB_workspace")]
    width = 0.8 / max(len(H), 1)
    for i, (name, h) in enumerate(H.items()):
        if "expB_restricted" not in h:
            continue
        vals = [h[src]["c"][g] for g, src in groups]
        ax.bar(np.arange(len(groups)) + i * width, vals, width, color=colors[name], label=f"{name} write cos (c)")
        vals = [h[src]["r"][g] for g, src in groups]
        ax.scatter(np.arange(len(groups)) + i * width, vals, color="k", marker="_", s=200, zorder=3, label="read cos (r)" if i == 0 else None)
    ax.set_xticks(np.arange(len(groups)) + width * (len(H) - 1) / 2, [g for g, _ in groups], fontsize=8)
    ax.set_ylabel("cross-block cosine, middle band (tied = 1)")
    ax.set_title("B: restricted maps along content vs random directions", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    for name, h in H.items():
        p = R2 / MODELS[name] / "expB" / "causal_arrays.npz"
        if not p.exists():
            continue
        z = np.load(p)
        n = z["steer"].shape[2]
        x = np.arange(n) / n
        ax.plot(x, z["steer"][0, 1].mean(-1), color=colors[name], label=f"{name} steer answer (alpha=0.1)")
        ax.plot(x, z["ablate"][0].mean(-1), color=colors[name], ls="--", label=f"{name} ablate answer")
        ax.plot(x, z["steer"][2, 1].mean(-1), color=colors[name], ls=":", lw=0.8, label=f"{name} random dir")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("depth (layer / n)")
    ax.set_ylabel("change in log p(answer), nats")
    ax.set_title("B: causal test of the answer direction", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    labels = ["Mini 1\nconcept", "Mini 1\nfloor", "Mini 4\nconcept", "Mini 4\nraw", "Mini 2 KL\nrepeat", "Mini 2 KL\nskip"]
    for i, (name, h) in enumerate(H.items()):
        vals = [h["mini1"]["concept_middle"], h["mini1"]["floor_middle"], h["mini4"]["early_middle"]["concept"],
                h["mini4"]["early_middle"]["raw"], h["mini2"]["repeat"]["kl"], h["mini2"]["skip"]["kl"]]
        ax.bar(np.arange(len(labels)) + i * width, vals, width, color=colors[name], label=name)
    ax.set_xticks(np.arange(len(labels)) + width * (len(H) - 1) / 2, labels, fontsize=8)
    ax.set_title("C: headline numbers across models (Mini 4 band = early-middle)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    h = H.get("Qwen3-4B", {})
    if "lens_depth_check" in h:
        ld = h["lens_depth_check"]
        keys = ["-2", "-1", "0", "1", "2", "unembed_only"]
        ax.bar(range(len(keys)), [ld[k]["early_middle"] for k in keys], color=["0.6", "tab:red", "tab:blue", "0.6", "0.6", "0.3"])
        ax.axhline(ld["raw"]["early_middle"], color="k", ls="--", lw=1, label="raw (no lens)")
        ax.set_xticks(range(len(keys)), ["J_{m-2}", "J_{m-1}\n(input)", "J_m\n(output)", "J_{m+1}", "J_{m+2}", "unembed\nonly"], fontsize=8)
        ax.set_ylabel("Mini 4 concept Frobenius cosine, layers 6-22")
        ax.set_title("Qwen3-4B: Mini 4 concept similarity vs readout depth", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R2 / "overview_round2.png", dpi=110)


def main():
    H = {name: h for name, slug in MODELS.items() if (h := headline(name, slug))}
    (R2 / "round2_headline.json").write_text(json.dumps(H, indent=1))
    overview(H)
    names = list(H)
    rows = [
        ("prompts", lambda h: f"{h['prompts']}"),
        ("Mini 1 concept, middle (floor)", lambda h: f"{h['mini1']['concept_middle']:.3f} ({h['mini1']['floor_middle']:.3f})"),
        ("Mini 1 floor-to-tied", lambda h: f"{h['mini1']['floor_to_tied']:.0%}"),
        ("Mini 1 raw, middle", lambda h: f"{h['mini1']['raw_middle']:.3f}"),
        ("Mini 2 KL repeat / skip / swap (k=2)", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(*(h['mini2'][v]['kl'] for v in ('repeat', 'skip', 'swap')))),
        ("Mini 2 KL repeat / skip (k=4)", lambda h: "{:.2f} / {:.2f}".format(h['mini2']['repeat4']['kl'], h['mini2']['skip4']['kl'])),
        ("Mini 4 concept / raw, early-middle", lambda h: "{:.3f} / {:.3f}".format(h['mini4']['early_middle']['concept'], h['mini4']['early_middle']['raw'])),
        ("Mini 4 concept / raw, middle third", lambda h: "{:.3f} / {:.3f}".format(h['mini4']['middle']['concept'], h['mini4']['middle']['raw'])),
        ("A0 mean (floor), floor-to-tied", lambda h: "{:.3f} ({:.3f}), {:.0%}".format(h['expA0']['concept_legacy']['mean'], h['expA0']['concept_legacy']['floor'], h['expA0']['concept_legacy']['floor_to_tied'])),
        ("A0 relations above floor / differ (BH)", lambda h: "{} / {} of {}".format(h['expA0']['concept_legacy']['relations_above_floor_bh'], h['expA0']['concept_legacy']['relations_differ_from_rest_bh'], h['expA0']['concept_legacy']['n_relations'])),
        ("A0 relation split-half rho; top-3 held-out f2t", lambda h: "{:.2f}; {:.0%}".format(h['expA0']['concept_legacy']['relation_split_half_spearman'], h['expA0']['concept_legacy']['top3_heldout_floor_to_tied'])),
        ("A Mini 4 concept: none / principal k8 / k32 / random k32", lambda h: "{:.3f} / {:.3f} / {:.3f} / {:.3f}".format(h['expA_mini4']['concept_frob']['none'], h['expA_mini4']['concept_frob']['principal_k8'], h['expA_mini4']['concept_frob']['principal_k32'], h['expA_mini4']['concept_frob']['random_k32'][0])),
        ("A Mini 4 raw: none / principal k8 / whiten", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(h['expA_mini4']['raw_frob']['none'], h['expA_mini4']['raw_frob']['principal_k8'], h['expA_mini4']['raw_frob']['whiten'])),
        ("A Jacobian energy in top-8 principal", lambda h: "{:.1%}".format(h['expA_mini4']['energy_removed_principal_k8'])),
        ("B causal pass (early/em/mid/late/last)", lambda h: " / ".join(f"{h['expB_causal']['pass_fraction'][b]:.0%}" for b in ('early', 'early_middle', 'middle', 'late', 'last'))),
        ("B middle: steer 0.1 / ablate, answer vs random", lambda h: "{:+.3f} vs {:+.3f} / {:+.3f} vs {:+.3f}".format(h['expB_causal']['middle_steer01_answer'], h['expB_causal']['middle_steer01_random'], h['expB_causal']['middle_ablate_answer'], h['expB_causal']['middle_ablate_random'])),
        ("B ablate answer dir at all middle layers", lambda h: "{:+.3f}".format(h['expB_causal']['middle_band_ablation']['answer']['dlogp_answer'])),
        ("B answer share of residual |h.v|/|h|, middle", lambda h: "{:.1%}".format(h['expB_causal']['middle_component'])),
        ("B write cos answer / distractor / random", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(*(h['expB_restricted']['c'][k] for k in ('answer', 'distractor', 'random')))),
        ("B read cos answer / distractor / random", lambda h: "{:.3f} / {:.3f} / {:.3f}".format(*(h['expB_restricted']['r'][k] for k in ('answer', 'distractor', 'random')))),
        ("B4 write cos workspace vs non-ws (p)", lambda h: "{:.3f} vs {:.3f} ({:.0e})".format(h['expB_workspace']['c']['workspace'], h['expB_workspace']['c']['non_workspace'], h['expB_workspace']['c']['p_perm'])),
        ("Shrink tau mean (range), early-middle", lambda h: "{:.2f} ({:.2f} to {:.2f})".format(h['shrink']['tau_mean'], h['shrink']['tau_min'], h['shrink']['tau_max'])),
        ("Shrink share of ||U||^2", lambda h: "{:.0%}".format(h['shrink']['iso_energy_share'])),
        ("Shrink raw U -> remainder (uniform part)", lambda h: "{:.3f} -> {:.3f} ({:.3f})".format(h['shrink']['raw_U'], h['shrink']['raw_remainder'], h['shrink']['iso_part_of_raw'])),
        ("Shrink concept U -> remainder", lambda h: "{:.3f} -> {:.3f}".format(h['shrink']['concept_U'], h['shrink']['concept_remainder'])),
        ("Trajectory settle easy/med/hard/wrong", lambda h: " / ".join(f"{h['trajectory']['settle_frac'][k]:.2f}" for k in ('easy', 'medium', 'hard', 'wrong'))),
        ("Trajectory P(hard later), rho(conf)", lambda h: "{:.2f}, {:.2f}".format(h['trajectory']['p_hard_later'], h['trajectory']['rho_confidence'])),
        ("Trajectory KL-monotone step fraction", lambda h: "{:.2f}".format(h['trajectory']['jlens_kl_monotone_frac'])),
    ]
    def safe(f, h):
        try:
            return f(h)
        except (KeyError, TypeError):
            return "-"
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, f in rows:
        print(f"| {label} | " + " | ".join(safe(f, H[n]) for n in names) + " |")


if __name__ == "__main__":
    main()
