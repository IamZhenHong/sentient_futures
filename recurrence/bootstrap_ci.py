"""95% bootstrap confidence intervals over prompts for the paper's Tables 2-4,
from the per-prompt arrays already on disk (numpy only, runs on the Mac).

* Experiment 2 (Mini 2): ``mini2_arrays.npz`` keeps KL and top-1 correctness
  per (variant, window start, prompt) for every model. Middle band = window
  starts n//3 .. 2(n//3) - 1, exactly as ``mini2_repeat_skip_swap.py`` slices
  it (one window fewer than ``bands.py``'s middle third when n % 3 == 2).
* Experiment 1 (Mini 1): per-prompt values exist only where Experiment A0 ran
  (round 2: Qwen3-4B/8B/14B, Llama-3.1-8B), in ``expA0/per_prompt.npz``. The
  29 Oct lens convention (``concept_legacy``) is the one the headline uses.
  A0's per-prompt floor averages 5 partner prompts; the headline floor uses
  one (the next prompt), so the floor point estimates can differ slightly.
  Round-3 models kept only prompt-averaged matrices: no CI without a rerun.
* Experiment 3 (Mini 4) and the damping split: only even/odd-prompt sums were
  ever kept, so no prompt-level bootstrap is possible.

Percentile intervals, 10,000 resamples of prompts with replacement, seed 0.
Ratios and floor-to-tied positions are recomputed on each resample from the
resampled means. Usage: python recurrence/bootstrap_ci.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "results"
B = 10_000
SEED = 0

MINI2 = {
    "Gemma-3-270M-it": "round3/gemma-3-270m-it", "Gemma-3-1B-it": "round3/gemma-3-1b-it",
    "Qwen3-1.7B": "round3/qwen3-1.7b", "Qwen3-4B": ".", "Gemma-3-4B-it": "round3/gemma-3-4b-it",
    "Llama-3.1-8B": "round2/llama-3.1-8b", "Llama-3.1-8B-Instruct": "round3/llama-3.1-8b-instruct",
    "Qwen3-8B": "round2/qwen3-8b", "Gemma-3-12B-it": "round3/gemma-3-12b-it", "Qwen3-14B": "round2/qwen3-14b",
    "Gemma-3-27B-it": "round3/gemma-3-27b-it", "Qwen3-32B": "round3/qwen3-32b",
    "Llama-3.3-70B-Instruct": "round3/llama-3.3-70b-instruct",
}
A0 = {"Qwen3-4B": "round2/qwen3-4b", "Qwen3-8B": "round2/qwen3-8b", "Qwen3-14B": "round2/qwen3-14b",
      "Llama-3.1-8B": "round2/llama-3.1-8b"}
A0_BANDS = ["early", "early_middle", "middle", "late", "last"]  # order of band_names in per_prompt.npz


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def boot_index(n, rng):
    return rng.integers(0, n, size=(B, n))


def boot_mean(x, idx):
    """Point estimate and CI of the mean of per-prompt values ``x`` [N]."""
    return {"value": float(x.mean()), "ci95": ci(x[idx].mean(1))}


def boot_ratio(num, den, idx):
    """CI of mean(num) / mean(den) with prompts resampled jointly."""
    return {"value": float(num.mean() / den.mean()), "ci95": ci(num[idx].mean(1) / den[idx].mean(1))}


def mini2(path, rng):
    z = np.load(ROOT / path / ("mini2/mini2_arrays.npz"), allow_pickle=True)
    variants = list(z["variants"])
    n = z["kl"].shape[1]
    mid = slice(n // 3, 2 * (n // 3))
    # Per-prompt middle-band means (every middle window is defined for both k).
    kl = {v: np.nanmean(z["kl"][variants.index(v), mid], axis=0) for v in variants}
    acc = {v: np.nanmean(z["correct"][variants.index(v), mid], axis=0) for v in variants}
    kl_w = {v: z["kl"][variants.index(v), mid] for v in variants}  # [windows, prompts]
    N = len(kl["repeat"])
    idx = boot_index(N, rng)
    out = {"n_prompts": N, "middle_window_starts": [n // 3, 2 * (n // 3) - 1]}
    for v in variants:
        out[f"kl_{v}"] = boot_mean(kl[v], idx)
        out[f"acc_{v}"] = boot_mean(acc[v], idx)
    out["skip_over_repeat_kl_k2"] = boot_ratio(kl["skip"], kl["repeat"], idx)
    out["skip_over_repeat_kl_k4"] = boot_ratio(kl["skip4"], kl["repeat4"], idx)
    for a, b, name in (("repeat", "skip", "k2"), ("repeat4", "skip4", "k4")):
        wins = (kl_w[a] < kl_w[b]).mean(0)  # per prompt: share of middle windows where repeat has lower KL
        out[f"repeat_beats_skip_frac_{name}"] = boot_mean(wins, idx)
    return out


def mini1(path, rng):
    z = np.load(ROOT / path / "expA0/per_prompt.npz", allow_pickle=True)
    names = [str(b) for b in z["band_names"]]
    N = z["concept_legacy_x"].shape[0]
    idx = boot_index(N, rng)
    out = {"n_prompts": N, "band_names": names}
    for b, name in enumerate(names):
        c = z["concept_legacy_x"][:, b]
        f = z["concept_legacy_floor"][:, :, b].mean(1)  # [prompt, partner, band]: mean over the 5 partners
        r = z["raw_x"][:, b]
        cm, fm = c[idx].mean(1), f[idx].mean(1)
        out[name] = {
            "concept": boot_mean(c, idx),
            "floor": boot_mean(f, idx),
            "raw": boot_mean(r, idx),
            "floor_to_tied": {"value": float((c.mean() - f.mean()) / (1 - f.mean())),
                              "ci95": ci((cm - fm) / (1 - fm))},
        }
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"resamples": B, "seed": SEED, "method": "percentile bootstrap over prompts",
           "experiment2": {m: mini2(p, rng) for m, p in MINI2.items()},
           "experiment1": {m: mini1(p, rng) for m, p in A0.items()},
           "experiment1_no_per_prompt_data": [m for m in MINI2 if m not in A0],
           "experiment3_and_damping": "no per-prompt Jacobians were kept; no bootstrap possible"}
    out = ROOT / "ci"
    out.mkdir(exist_ok=True)
    (out / "bootstrap_ci.json").write_text(json.dumps(res, indent=1))

    f = lambda d, k=3: f"{d['value']:.{k}f} [{d['ci95'][0]:.{k}f}, {d['ci95'][1]:.{k}f}]"
    print("Table 2 (Qwen3-4B, Exp 1, A0 per-prompt):")
    for b in ("early", "middle", "late", "last"):
        e = res["experiment1"]["Qwen3-4B"][b]
        print(f"  {b:7} concept {f(e['concept'])}  floor {f(e['floor'])}  raw {f(e['raw'])}  f2t {f(e['floor_to_tied'])}")
    q = res["experiment2"]["Qwen3-4B"]
    print("Table 3 (Qwen3-4B, Exp 2):")
    for v in ("swap", "skip", "repeat", "skip4", "repeat4", "random_skip", "random_repeat", "random_skip4", "random_repeat4"):
        print(f"  {v:15} KL {f(q['kl_' + v])}  acc {f(q['acc_' + v])}")
    print(f"  repeat beats skip k2 {f(q['repeat_beats_skip_frac_k2'])}  k4 {f(q['repeat_beats_skip_frac_k4'])}")
    print("Table 4:")
    for m, e in res["experiment2"].items():
        e1 = res["experiment1"].get(m, {}).get("middle", {}).get("floor_to_tied")
        print(f"  {m:24} Exp2 k2 {f(e['skip_over_repeat_kl_k2'], 2)}  k4 {f(e['skip_over_repeat_kl_k4'], 2)}"
              + (f"  Exp1 f2t {f(e1)}" if e1 else ""))


if __name__ == "__main__":
    main()
