"""Layer bands and summary helpers (numpy only, so reports run anywhere)."""
import numpy as np


def bands(n: int) -> dict[str, tuple[int, int]]:
    """Inclusive layer ranges defined as fractions of depth, so they transfer
    across models. For n = 36 they are exactly the 29 Oct bands: early 1-5,
    early-middle 6-22, middle third 12-23, late 23-31, last 32-35."""
    return {
        "early": (1, round(0.15 * n)),
        "early_middle": (round(n / 6), round(0.62 * n)),
        "middle": (n // 3, 2 * n // 3 - 1),
        "late": (2 * n // 3 - 1, round(0.87 * n)),
        "last": (n - round(0.1 * n), n - 1),
    }


def band_means(H: np.ndarray) -> dict[str, float]:
    """Mean off-diagonal value of a layer x layer matrix within each band,
    plus the adjacent-pair mean."""
    n = H.shape[0]
    out = {}
    for name, (a, b) in bands(n).items():
        idx = np.arange(a, b + 1)
        sub = H[np.ix_(idx, idx)]
        out[name] = float(sub[~np.eye(len(idx), dtype=bool)].mean())
    out["adjacent"] = float(np.mean(np.diagonal(H, 1)))
    return out


def floor_to_tied(value: float, floor: float, tied: float = 1.0) -> float:
    """Position on the floor (0) to tied-model (1) scale; NaN when the floor
    is already at the tied value (the scale is undefined)."""
    if abs(tied - floor) < 1e-9:
        return float("nan")
    return float((value - floor) / (tied - floor))
