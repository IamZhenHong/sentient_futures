"""Direction-blind comparisons of what two layers do (round 4).

Rounds 1-3 compared layers by cosines in the residual basis every block
shares, so a layer that repeats another's step along *different* directions
would have scored as different. These measures ignore direction:

* ``debiased_cka``: do two layers treat the same prompts as alike, whichever
  way their changes point? Linear CKA with the unbiased HSIC estimator (Song et
  al. 2012), so it is ~0 for unrelated changes even with fewer prompts than
  dimensions. Invariant to rotations and isotropic scaling of either side.
* ``procrustes_score``: fit the best rotation from one layer's changes to the
  other's on a fitting half of the prompts, inside each layer's top-k PCA
  directions (k = 128, or a quarter of the fitting half when that is smaller,
  so the rotation cannot memorise), and score the match on the held-out half
  (matrix cosine). Rotating either side changes nothing.
* ``energy_curve`` / ``profile_distance``: a rule-out on the reaction maps
  (update Jacobians with the uniform shrink tau*I removed). A map turned to new
  directions, Q^T U Q, keeps its singular values, so its share-of-energy curve
  is identical; a large distance rules a rotated repeat out. Unrelated maps can
  share a curve, so a small distance proves nothing by itself. The curve is
  read on a grid of fractions of d, so models of different width compare.

Floors. The shuffled floor pairs each prompt with another prompt's change.
It is easy to beat: two layers doing *different* things to the same prompt
content also score high, because both changes carry that content (a random
linear map of the same latent content scores CKA ~0.9 in the synthetic test).
So pairs are also scored against a content floor: layer a's change against
an arbitrary random linear map of layer b's own input, i.e. "some unrelated
operation on the same content". A repeated step should beat both. Intervals use
half-sampling without replacement (duplicated rows would bias the unbiased
HSIC), which is conservative.

numpy/torch only: runs on the Mac.
"""
import math

import numpy as np
import torch

PROC_K = 128
GRID = 200


def _f64(x):
    return torch.as_tensor(x).to(torch.float64)


def hsic_u(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC of two symmetric Gram matrices (n >= 4)."""
    n = K.shape[0]
    K = K.clone()
    L = L.clone()
    K.fill_diagonal_(0)
    L.fill_diagonal_(0)
    t1 = (K * L).sum()
    t2 = K.sum() * L.sum() / ((n - 1) * (n - 2))
    t3 = 2.0 * (K.sum(0) @ L.sum(1)) / (n - 2)
    return (t1 + t2 - t3) / (n * (n - 3))


def centred(X):
    X = _f64(X)
    return X - X.mean(0)


def gram(X):
    X = centred(X)
    return X @ X.T


def debiased_cka(X, Y) -> float:
    """X [n, d1], Y [n, d2], rows paired. 1 = same geometry up to rotation/scale.
    Columns are centred first, so constant offsets (e.g. massive activations
    that barely vary) do not count as shared structure."""
    K, L = gram(X), gram(Y)
    kl, kk, ll = hsic_u(K, L), hsic_u(K, K), hsic_u(L, L)
    den = (kk * ll).clamp_min(1e-300).sqrt()
    return float(kl / den)


def cka_from_grams(K, L) -> float:
    kl, kk, ll = hsic_u(K, L), hsic_u(K, K), hsic_u(L, L)
    return float(kl / (kk * ll).clamp_min(1e-300).sqrt())


def proc_k(n_fit: int, k: int = PROC_K) -> int:
    return max(2, min(k, n_fit // 4))


class PCA:
    """Centre and top-k basis fitted on rows ``fit_idx``."""

    def __init__(self, X, fit_idx, k):
        X = _f64(X)
        self.mu = X[fit_idx].mean(0)
        _, _, Vh = torch.linalg.svd(X[fit_idx] - self.mu, full_matrices=False)
        self.V = Vh[:k].T  # [d, k]

    def __call__(self, X, idx):
        return (_f64(X)[idx] - self.mu) @ self.V


def procrustes_fit(a_fit, b_fit):
    """Orthogonal R minimising ||a R - b||."""
    U, _, Vh = torch.linalg.svd(a_fit.T @ b_fit)
    return U @ Vh


def matrix_cos(a, b) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300))


def procrustes_score(X, Y, fit_idx, test_idx, k=None, pca_x=None, pca_y=None) -> float:
    """Held-out matrix cosine after the best rotation (rows of X and Y paired)."""
    k = k or proc_k(len(fit_idx))
    px = pca_x or PCA(X, fit_idx, k)
    py = pca_y or PCA(Y, fit_idx, k)
    R = procrustes_fit(px(X, fit_idx), py(Y, fit_idx))
    return matrix_cos(px(X, test_idx) @ R, py(Y, test_idx))


def split(n: int, seed: int = 0):
    g = np.random.default_rng(seed)
    perm = g.permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def shuffled(n: int, seed: int):
    """A permutation with no fixed points (derangement by retry)."""
    g = np.random.default_rng(seed)
    while True:
        p = g.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


def pair_scores(X, Y, seed=0, n_floor=3, k=None):
    """CKA and held-out rotation match for one pair, with shuffled floors."""
    n = X.shape[0]
    fit, test = split(n, seed)
    out = {"cka": debiased_cka(X, Y), "proc": procrustes_score(X, Y, fit, test, k)}
    cf, pf = [], []
    for r in range(n_floor):
        p = shuffled(n, 1000 + seed * 31 + r)
        Ys = _f64(Y)[p]
        cf.append(debiased_cka(X, Ys))
        pf.append(procrustes_score(X, Ys, fit, test, k))
    out["cka_floor"], out["proc_floor"] = float(np.mean(cf)), float(np.mean(pf))
    return out


def random_map(x_dim: int, seed: int, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(x_dim, x_dim, generator=g, dtype=torch.float64) / x_dim ** 0.5).to(device)


def layer_matrices(Xs, layers, seed=0, n_floor=2, k=None, device="cpu", inputs=None, n_content=2):
    """All-pairs CKA / rotation-match matrices (and floors) over ``layers``.

    ``Xs`` [n_prompts, n_layers, d] (any float dtype) are the changes. With
    ``inputs`` (same shape: each layer's input at the same position) the
    content floor is added: change of layer a against G x_b for random
    Gaussian G (``n_content`` draws). Gram matrices and PCA bases are computed
    once per layer."""
    n = Xs.shape[0]
    L = len(layers)
    fit, test = split(n, seed)
    k = k or proc_k(len(fit))
    grams, pcas, cols = [], [], []
    for l in layers:
        X = centred(Xs[:, l]).to(device)
        grams.append(X @ X.T)
        pcas.append(PCA(X, fit, k))
        cols.append(X)
    perms = [shuffled(n, 2000 + r) for r in range(n_floor)]
    names = ["cka", "proc", "cka_floor", "proc_floor"] + (["cka_content", "proc_content"] if inputs is not None else [])
    M = {name: np.full((L, L), np.nan) for name in names}
    if inputs is not None:
        d_in = inputs.shape[-1]
        content = []  # per layer b: list of (gram, pca, cols) of G x_b
        for l in layers:
            x = centred(inputs[:, l]).to(device)
            draws = []
            for r in range(n_content):
                Y = x @ random_map(d_in, 5000 + r, device).T
                draws.append((Y @ Y.T, PCA(Y, fit, k), Y))
            content.append(draws)
    for a in range(L):
        for b in range(L):
            if a == b:
                continue
            M["cka"][a, b] = cka_from_grams(grams[a], grams[b])
            M["proc"][a, b] = procrustes_score(cols[a], cols[b], fit, test, k, pcas[a], pcas[b])
            cf, pf = [], []
            for p in perms:
                pt = torch.as_tensor(p, device=grams[b].device)
                cf.append(cka_from_grams(grams[a], grams[b][pt][:, pt]))
                Yb = cols[b][pt]
                pf.append(procrustes_score(cols[a], Yb, fit, test, k))
            M["cka_floor"][a, b], M["proc_floor"][a, b] = np.mean(cf), np.mean(pf)
            if inputs is not None:
                M["cka_content"][a, b] = np.mean([cka_from_grams(grams[a], g) for g, _, _ in content[b]])
                M["proc_content"][a, b] = np.mean([procrustes_score(cols[a], Y, fit, test, k, pcas[a], p)
                                                   for _, p, Y in content[b]])
    return M, k


def near_mean(M, max_sep=3):
    """Mean over ordered pairs within ``max_sep`` positions of each other (both
    directions, since the rotation match is not symmetric)."""
    L = M.shape[0]
    vals = [M[a, b] for a in range(L) for b in range(L) if a != b and abs(a - b) <= max_sep]
    return float(np.nanmean(vals))


def remove_shrink(U: torch.Tensor) -> torch.Tensor:
    """U - (tr U / d) I."""
    d = U.shape[-1]
    tau = torch.diagonal(U, dim1=-2, dim2=-1).sum(-1) / d
    R = U.clone()
    R.diagonal(dim1=-2, dim2=-1).sub_(tau[..., None] if U.dim() > 2 else tau)
    return R


def energy_curve(U: torch.Tensor, grid: int = GRID) -> np.ndarray:
    """Cumulative share of ||U||^2 in the top fraction u of directions, u on a
    grid of (0, 1]. Pass U with the shrink already removed."""
    s2 = torch.linalg.svdvals(_f64(U)).pow(2)
    if not torch.isfinite(s2).all():  # seen on CUDA for Huginn's 5280-wide maps; LAPACK on the CPU is robust
        s2 = torch.linalg.svdvals(_f64(U).cpu()).pow(2)
    c = torch.cumsum(s2, 0) / s2.sum()
    d = len(s2)
    u = torch.arange(1, grid + 1, dtype=torch.float64) / grid
    idx = (u * d).ceil().long().clamp(1, d) - 1
    return c[idx.to(c.device)].cpu().numpy()


def profile_distance(c1, c2) -> float:
    """Largest gap between two energy curves (0 = same profile)."""
    return float(np.max(np.abs(np.asarray(c1) - np.asarray(c2))))


def half_sample_ci(stat_fn, n: int, n_draws: int = 200, seed: int = 0, q=(2.5, 97.5)):
    """Percentile interval of ``stat_fn(idx)`` over random halves (no replacement)."""
    g = np.random.default_rng(seed)
    vals = [stat_fn(np.sort(g.choice(n, n // 2, replace=False))) for _ in range(n_draws)]
    vals = np.asarray([v for v in vals if not math.isnan(v)])
    return [float(np.percentile(vals, q[0])), float(np.percentile(vals, q[1]))] if len(vals) else [math.nan] * 2


def random_rotation(d: int, seed: int = 0, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=dtype))
    return Q * torch.sign(torch.diagonal(R))[None, :]


def rotated_copy_check(X, U=None, seed=0):
    """Sanity check: a layer against a randomly rotated copy of itself must
    score as identical (CKA 1, rotation match 1, profile distance 0)."""
    X = _f64(X)
    Q = random_rotation(X.shape[1], seed).to(X.device)
    n = X.shape[0]
    fit, test = split(n, seed)
    out = {"cka": debiased_cka(X, X @ Q), "proc": procrustes_score(X, X @ Q, fit, test)}
    if U is not None:
        U = _f64(U).to(Q.device)
        out["profile_distance"] = profile_distance(energy_curve(U), energy_curve(Q.T @ U @ Q))
    return out
