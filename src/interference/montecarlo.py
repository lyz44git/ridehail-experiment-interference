"""Monte Carlo comparison of designs for one parameter cell."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
from scipy import stats

from . import designs, estimators
from .calibration import Calibration
from .simulator import Params, simulate

CLUSTER_KS = (6, 24, 72)
SWITCH_BLOCKS = (6, 12, 24)  # 1, 2 and 4 hours of 10-minute periods
OUTCOMES = ("trips", "bookings")

_BASE_CACHE: dict = {}


def baseline(cal: Calibration, p: Params) -> dict:
    """Pre-experiment baseline: expected status-quo outcomes by period and by zone (noise-free control path)."""
    key = (id(cal),) + p.reference_key()
    if key not in _BASE_CACHE:
        rec = simulate(cal, replace(p, noise=False, discount=0.0, supply_elasticity=0.0), 0.0, seed=0)
        _BASE_CACHE[key] = {
            "trips_t": rec.completed_t.sum(1),
            "bookings_t": rec.bookings_t.sum(1),
            "trips_z": rec.completed_z.sum(1),
            "bookings_z": rec.bookings_z.sum(1),
        }
    return _BASE_CACHE[key]


def global_effect(cal: Calibration, p: Params, seeds) -> dict:
    """Global treatment effect: ratio of expected totals under all-treated and all-control, same seeds."""
    tot = {o: np.zeros(2) for o in OUTCOMES}
    for s in seeds:
        for a in (0, 1):
            rec = simulate(cal, p, float(a), seed=int(s))
            tot["trips"][a] += rec.completed_t.sum()
            tot["bookings"][a] += rec.bookings_t.sum()
    return {o: tot[o][1] / tot[o][0] - 1.0 for o in OUTCOMES}


def one_rep(cal: Calibration, p: Params, seed: int) -> list[dict]:
    """All design runs for one replication. Designs share the demand-shock seed."""
    T = p.n_days * 144
    base = baseline(cal, p)
    rng = np.random.default_rng([seed, 99])
    rows = []

    rec = simulate(cal, p, designs.rider_level(0.5), seed=seed)
    for o, arr in (("trips", rec.completed_t), ("bookings", rec.bookings_t)):
        est, se, df = estimators.rider_level(arr.sum(0), 0.5)
        rows.append(dict(design="rider", variant="p=0.5", outcome=o, est=est, se=se, df=df))

    for K in CLUSTER_KS:
        lab = cal.clusters[K]
        wc = designs.cluster_assignment(lab, rng)
        rec = simulate(cal, p, designs.cluster_share(lab, wc, T), seed=seed)
        for o, yz in (("trips", rec.completed_z.sum(1)), ("bookings", rec.bookings_z.sum(1))):
            est, se, df = estimators.cluster_ratio(yz, base[f"{o}_z"], lab, wc)
            rows.append(dict(design="cluster", variant=f"K={K}", outcome=o, est=est, se=se, df=df))

    for m in SWITCH_BLOCKS:
        W = designs.switchback_path(T, m, rng)
        pts = designs.switchback_points(T, m)
        rec = simulate(cal, p, designs.switchback_share(W, cal.Z), seed=seed)
        for o, yt in (("trips", rec.completed_t.sum(1)), ("bookings", rec.bookings_t.sum(1))):
            for lag in (0, m):
                est, se, df = estimators.switchback_ht(yt, base[f"{o}_t"], W, pts, m, lag)
                rows.append(dict(design="switchback", variant=f"block={m * 10}min,lag={lag * 10}min",
                                 outcome=o, est=est, se=se, df=df))
    for r in rows:
        r["seed"] = seed
    return rows


def summarise(rows, gte: dict, alpha: float = 0.05):
    """Bias, RMSE, CI coverage of the global effect and rejection rate of H0: effect = 0, per design variant."""
    import pandas as pd

    df = pd.DataFrame(rows)
    out = []
    for (d, v, o), g in df.groupby(["design", "variant", "outcome"], sort=False):
        tau = gte[o]
        dof = g["df"].iloc[0]
        crit = stats.norm.ppf(1 - alpha / 2) if pd.isna(dof) else stats.t.ppf(1 - alpha / 2, dof)
        err = g.est - tau
        out.append(dict(
            design=d, variant=v, outcome=o, reps=len(g), gte=tau, mean_est=g.est.mean(),
            bias=err.mean(), rel_bias=err.mean() / tau if tau != 0 else np.nan,
            sd=g.est.std(ddof=1), rmse=np.sqrt((err ** 2).mean()), mean_se=g.se.mean(),
            coverage=(np.abs(err) <= crit * g.se).mean(), power=(np.abs(g.est) > crit * g.se).mean(),
        ))
    return pd.DataFrame(out)


def params_dict(p: Params) -> dict:
    return asdict(p)
