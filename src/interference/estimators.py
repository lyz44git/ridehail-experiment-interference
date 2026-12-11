"""Estimators of the relative effect on a total (completed trips or gross bookings), with standard errors.

Every estimator returns (estimate, standard error, degrees of freedom or None). The estimate is a proportional
effect: 0.05 means +5% against control.
"""

from __future__ import annotations

import numpy as np


def rider_level(total_by_arm: np.ndarray, p_treat: float = 0.5) -> tuple[float, float, None]:
    """Ratio of per-rider totals in the two arms. total_by_arm = (control, treated) summed over the window.

    The standard error treats each arm's count as Poisson (delta method on the log ratio), which is what a
    rider-level analysis with independent riders delivers.
    """
    c0, c1 = float(total_by_arm[0]), float(total_by_arm[1])
    r = (c1 / p_treat) / (c0 / (1 - p_treat))
    se = r * np.sqrt(1.0 / c1 + 1.0 / c0)
    return r - 1.0, se, None


def cluster_ratio(y_z: np.ndarray, f_z: np.ndarray, labels: np.ndarray, w_cluster: np.ndarray) -> tuple[float, float, int]:
    """Ratio estimator for cluster randomisation.

    y_z: (Z,) observed totals by zone; f_z: (Z,) pre-experiment baseline by zone; labels: (Z,) cluster ids;
    w_cluster: (K,) arms. The effect is (sum_T y / sum_T f) / (sum_C y / sum_C f) - 1. Its variance is a
    linearised Neyman variance over clusters, with t reference distribution on K - 2 degrees of freedom.
    """
    K = w_cluster.size
    yk = np.bincount(labels, y_z, K)
    fk = np.bincount(labels, f_z, K)
    out = {}
    for a in (0, 1):
        sel = w_cluster == a
        n = sel.sum()
        r = yk[sel].sum() / fk[sel].sum()
        e = (yk[sel] - r * fk[sel]) / fk[sel].mean()
        var = (e ** 2).sum() / (n * (n - 1))
        out[a] = (r, var)
    (r0, v0), (r1, v1) = out[0], out[1]
    ratio = r1 / r0
    se = ratio * np.sqrt(v1 / r1 ** 2 + v0 / r0 ** 2)
    return ratio - 1.0, se, K - 2


def _window_probs(W: np.ndarray, points: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For t = p..T-1 (0-indexed): indicator that W is constant at 1 (or 0) on [t-p, t] and its probability
    under fair coins at the randomisation points: (1/2) ** (number of blocks the window touches)."""
    T = W.size
    block = np.searchsorted(points, np.arange(T), side="right") - 1
    t = np.arange(p, T)
    nblocks = block[t] - block[t - p] + 1
    prob = 0.5 ** nblocks
    if p == 0:
        all1 = W[t] == 1
        all0 = W[t] == 0
    else:
        cs = np.concatenate([[0], np.cumsum(W)])
        s = cs[t + 1] - cs[t - p]
        all1 = s == p + 1
        all0 = s == 0
    return all1, all0, prob


def switchback_ht(
    y_t: np.ndarray, f_t: np.ndarray, W: np.ndarray, points: np.ndarray, m: int, p: int
) -> tuple[float, float, None]:
    """Horvitz-Thompson estimator of the lag-p effect (Bojinov, Simchi-Levi and Zhao, eq. 4), applied to the
    residual y_t - f_t (f_t a fixed pre-experiment baseline, which leaves the estimator unbiased) and converted
    to a proportional effect by the estimated control mean.

    Variance:
      p == m (optimal design with T = n*m): conservative estimator of Corollary 1,
          (1/(T-m)^2) {8 Y_0^2 + sum_{k=1}^{n-3} 32 Y_k^2 1[W_{km} = W_{(k+1)m}] + 8 Y_{n-2}^2},
          Y_k the residual sum over periods (k+1)m .. (k+2)m - 1 (0-indexed).
      p == 0: each block is an independent unit; the conservative Neyman bound (1/T^2) sum_b 4 Y_b^2.
    """
    T = y_t.size
    r = y_t - f_t
    all1, all0, prob = _window_probs(W, points, p)
    rr = r[p:]
    n_eff = T - p
    delta = (rr * all1 / prob).sum() / n_eff - (rr * all0 / prob).sum() / n_eff
    mu0 = f_t[p:].mean() + (rr * all0 / prob).sum() / n_eff
    if p == 0:
        bsum = np.add.reduceat(r, points)
        var = 4.0 * (bsum ** 2).sum() / T ** 2
    elif p == m:
        n = T // m
        Yk = np.array([r[(k + 1) * m:(k + 2) * m].sum() for k in range(n - 1)])
        same = np.array([W[k * m] == W[(k + 1) * m] for k in range(1, n - 2)])
        var = (8 * Yk[0] ** 2 + 32 * (Yk[1:n - 2] ** 2 * same).sum() + 8 * Yk[n - 2] ** 2) / (T - m) ** 2
    else:
        raise ValueError("variance implemented for p == 0 and p == m")
    return delta / mu0, np.sqrt(var) / mu0, None
