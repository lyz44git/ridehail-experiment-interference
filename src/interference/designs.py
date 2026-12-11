"""Treatment assignment for the three designs, as treated-rider shares of shape (T, Z) or scalars."""

from __future__ import annotations

import numpy as np


def rider_level(p_treat: float = 0.5) -> float:
    """Riders are randomised individually; every zone and period holds both arms in proportion p_treat."""
    return p_treat


def cluster_assignment(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Complete randomisation of half of the clusters to treatment. Returns the (K,) cluster arm vector."""
    K = int(labels.max()) + 1
    w = np.zeros(K, dtype=np.int64)
    w[rng.choice(K, K // 2, replace=False)] = 1
    return w


def cluster_share(labels: np.ndarray, w_cluster: np.ndarray, T: int) -> np.ndarray:
    return np.broadcast_to(w_cluster[labels].astype(np.float64)[None, :], (T, labels.size))


def switchback_points(T: int, m: int) -> np.ndarray:
    """Randomisation points (0-indexed) of the Bojinov-Simchi-Levi-Zhao optimal design for T = n*m, n >= 4:
    {1, 2m+1, 3m+1, ..., (n-2)m+1} in 1-indexed form. The first and last blocks last 2m periods."""
    if m == 0:
        return np.arange(T)
    n = T // m
    if n * m != T or n < 4:
        raise ValueError("T must be a multiple of m with T/m >= 4")
    return np.concatenate([[0], np.arange(2, n - 1) * m])


def switchback_path(T: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """Period-level assignment W_t in {0, 1} from fair coins at the randomisation points."""
    pts = switchback_points(T, m)
    coins = rng.integers(0, 2, pts.size)
    ends = np.append(pts[1:], T)
    W = np.empty(T, dtype=np.int64)
    for a, b, c in zip(pts, ends, coins):
        W[a:b] = c
    return W


def switchback_share(W: np.ndarray, Z: int) -> np.ndarray:
    return np.broadcast_to(W.astype(np.float64)[:, None], (W.size, Z))
