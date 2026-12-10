"""Weighted k-means in the rank space (numpy only), with k chosen by stability (owner 2026-12-11).

k in ks (30..60 step 5): the k whose labels agree best across `seeds` runs (mean pairwise adjusted Rand index), ties to the
smaller k. Clusters under min_share of the weight are dissolved into the nearest remaining centroid (smallest first,
centroids refitted), so no cluster is a handful of units; the final k can therefore be below the chosen one.
"""
from __future__ import annotations

import numpy as np

CHUNK = 8192


def _dist2(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.maximum((X * X).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2 * X @ C.T, 0)


def assign(X: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(nearest centroid, distance) per row."""
    lab, d = np.empty(len(X), np.int64), np.empty(len(X))
    for i in range(0, len(X), CHUNK):
        D = _dist2(X[i:i + CHUNK], C)
        k = D.argmin(1)
        lab[i:i + CHUNK], d[i:i + CHUNK] = k, np.sqrt(D[np.arange(len(k)), k])
    return lab, d


def _centroids(X, w, lab, C):
    n = np.bincount(lab, weights=w, minlength=len(C))
    out = np.stack([np.bincount(lab, weights=w * X[:, j], minlength=len(C)) for j in range(X.shape[1])], 1)
    return np.where(n[:, None] > 0, out / np.maximum(n[:, None], 1e-300), C)


def kmeans(X: np.ndarray, w: np.ndarray, k: int, seed: int, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ start (weighted), Lloyd iterations. -> (labels, centroids)."""
    rng = np.random.default_rng(seed)
    p = w / w.sum()
    C = X[[rng.choice(len(X), p=p)]]
    d2 = _dist2(X, C)[:, 0]
    for _ in range(1, k):
        q = w * d2
        i = rng.choice(len(X), p=q / q.sum()) if q.sum() > 0 else rng.choice(len(X), p=p)
        C = np.vstack([C, X[i]])
        d2 = np.minimum(d2, _dist2(X, X[[i]])[:, 0])
    lab = None
    for _ in range(iters):
        new, _ = assign(X, C)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        C = _centroids(X, w, lab, C)
    return lab, C


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    M = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(np.float64)

    def c2(x):
        return (x * (x - 1) / 2).sum()
    n = len(a)
    s, sa, sb, t = c2(M), c2(M.sum(1)), c2(M.sum(0)), n * (n - 1) / 2
    exp = sa * sb / t
    top = 0.5 * (sa + sb)
    return float((s - exp) / (top - exp)) if top != exp else 1.0


def dissolve_small(X, w, C, min_share: float):
    """Remove the smallest cluster under min_share, reassign, refit; repeat. -> (labels, centroids)."""
    while True:
        lab, _ = assign(X, C)
        C = _centroids(X, w, lab, C)
        lab, _ = assign(X, C)
        share = np.bincount(lab, weights=w, minlength=len(C)) / w.sum()
        i = int(share.argmin())
        if share[i] >= min_share or len(C) == 1:
            return lab, C
        C = np.delete(C, i, 0)


def fit(X: np.ndarray, w: np.ndarray, ks=range(30, 61, 5), seeds: int = 5, min_share: float = 0.003, log=lambda s: None):
    """-> (labels, centroids, info{k_chosen, k_final, stability {k: mean ARI}})."""
    stab, runs = {}, {}
    for k in ks:
        k = min(int(k), len(X))
        r = [kmeans(X, w, k, s) for s in range(seeds)]
        stab[k] = float(np.mean([adjusted_rand(r[i][0], r[j][0]) for i in range(seeds) for j in range(i + 1, seeds)]))
        runs[k] = r
        log(f"  k={k}: stability (mean adjusted Rand over {seeds} seeds) {stab[k]:.3f}")
    best = min(stab, key=lambda k: (-stab[k], k))
    inertia = [float((w * assign(X, C)[1] ** 2).sum()) for _, C in runs[best]]
    _, C = runs[best][int(np.argmin(inertia))]
    lab, C = dissolve_small(X, w, C, min_share)
    return lab, C, dict(k_chosen=best, k_final=len(C), stability=stab)
