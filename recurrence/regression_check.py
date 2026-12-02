"""Regression check (spec section 2): the round-2 Qwen3-4B Minis 1 and 4,
run with the current code, must reproduce the 29 Oct headline numbers within
+-0.01. Compares band means of the old (results/) and new
(results/round2/qwen3-4b/) arrays, plus the largest elementwise difference.
numpy only; run on the Mac after pulling. Exit status 1 on failure."""
import json
import sys
from pathlib import Path

import numpy as np

from bands import band_means

ROOT = Path(__file__).resolve().parent.parent / "results"
NEW = ROOT / "round2" / "qwen3-4b"
TOL = 0.01
CHECKS = [  # (file, array, band): the spec's headline numbers
    ("mini1/mini1_arrays.npz", "H_concept", "middle"),           # 0.07
    ("mini1/mini1_arrays.npz", "H_raw", "middle"),               # 0.11
    ("mini1/mini1_arrays.npz", "H_concept_shuffled", "middle"),  # 0.02 floor
    ("mini4/mini4_arrays.npz", "all_concept_frob", "early_middle"),  # 0.24
    ("mini4/mini4_arrays.npz", "all_raw_frob", "early_middle"),      # 0.39
]


def main():
    rows, ok = [], True
    for f, key, band in CHECKS:
        if not (NEW / f).exists():
            rows.append({"array": key, "status": "missing"})
            ok = False
            continue
        old, new = np.load(ROOT / f)[key], np.load(NEW / f)[key]
        o, n = band_means(old)[band], band_means(new)[band]
        passed = abs(o - n) <= TOL
        ok &= passed
        rows.append({"array": key, "band": band, "old": round(o, 4), "new": round(n, 4), "diff": round(n - o, 4),
                     "max_elementwise_diff": round(float(np.abs(old - new).max()), 4), "pass": passed})
    report = {"tolerance": TOL, "pass": bool(ok), "checks": rows}
    (NEW / "regression_check.json").write_text(json.dumps(report, indent=1))
    for r in rows:
        print(r)
    print("REGRESSION", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
