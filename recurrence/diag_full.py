"""A larger strict-diagonal Mini 4 sample: the spec's definition of the update
Jacobian (dU[p]/dx[p] at the same position), on N_PROMPTS WikiText prompts x
N_POS positions, next to the jlens estimator on the same prompts. The 4 x 4
sample from ``mini4 --diag-check`` showed the strict block is more alike across
layers (0.31 vs 0.23 concept); this checks it at 8x the sample size.
Caches the Jacobians on the volume (shrink_check.py reads them).

Usage: diag_full.py [n_prompts] [n_pos]   (default 16 8)
"""
import json
import sys

import mini4_one_step_jacobian as mini4
from common import RESULTS, load
from mini1_layer_similarity import concept_maps


def main():
    n_prompts = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    n_pos = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    _, model, lens = load()
    Ps = {"output": concept_maps(model, lens, "legacy"), "input": concept_maps(model, lens, "fixed")}
    check = mini4.diagonal_check(model, Ps, n_prompts=n_prompts, n_pos=n_pos)
    out = RESULTS / "mini4"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"mini4_diagonal_check_{n_prompts}x{n_pos}.json").write_text(json.dumps(check, indent=1))
    for name in ("strict_diagonal", "estimator"):
        print(name, {k: round(v["early_middle"], 3) for k, v in check[name].items()})


if __name__ == "__main__":
    main()
