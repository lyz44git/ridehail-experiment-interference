import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from interference import Params, load_calibration, simulate  # noqa: E402
from interference import designs, estimators  # noqa: E402

SHORT = Params(n_days=2, utilization=0.5)


@pytest.fixture(scope="module")
def cal():
    return load_calibration()


def test_same_seed_reproduces_path(cal):
    a = simulate(cal, SHORT, 0.5, seed=11)
    b = simulate(cal, SHORT, 0.5, seed=11)
    c = simulate(cal, SHORT, 0.5, seed=12)
    np.testing.assert_array_equal(a.completed_t, b.completed_t)
    np.testing.assert_array_equal(a.supply_t, b.supply_t)
    assert not np.array_equal(a.completed_t, c.completed_t)


def test_flows_are_feasible(cal):
    rec = simulate(cal, SHORT, 0.5, seed=3)
    assert (rec.completed_t >= 0).all()
    assert (rec.completed_t.sum(1) <= rec.requests_t + 1e-6).all()
    assert (rec.busy_t <= rec.supply_t + 1e-6).all()
    assert np.isclose(rec.completed_z.sum(), rec.completed_t.sum())


def test_no_discount_means_no_effect(cal):
    p = replace(SHORT, discount=0.0, noise=False)
    a = simulate(cal, p, 0.0, seed=0)
    b = simulate(cal, p, 1.0, seed=0)
    np.testing.assert_allclose(a.completed_t, b.completed_t[:, [1, 0]])  # same path, arms relabelled


def test_no_interference_case_recovers_demand_lift(cal):
    """With abundant idle drivers and near-frictionless matching, every request is served, drivers do not respond,
    and the global effect, the rider-level estimate and the switchback estimate all equal the demand lift."""
    p = replace(SHORT, utilization=0.03, matching_curvature=60.0, supply_elasticity=0.0, noise=False)
    lift = p.demand_multiplier() - 1.0
    ctrl = simulate(cal, p, 0.0, seed=0)
    trt = simulate(cal, p, 1.0, seed=0)
    gte = trt.completed_t.sum() / ctrl.completed_t.sum() - 1.0
    assert abs(gte - lift) < 2e-3
    rider = simulate(cal, p, 0.5, seed=0)
    est, _, _ = estimators.rider_level(rider.completed_t.sum(0))
    assert abs(est - gte) < 1e-3


def test_rider_level_overstates_when_supply_binds(cal):
    """Shared idle drivers: treated riders crowd out control riders, so the rider-level contrast exceeds the
    global effect when supply cannot expand (supply elasticity zero)."""
    p = replace(SHORT, supply_elasticity=0.0, noise=False)
    ctrl = simulate(cal, p, 0.0, seed=0)
    trt = simulate(cal, p, 1.0, seed=0)
    gte = trt.completed_t.sum() / ctrl.completed_t.sum() - 1.0
    rider = simulate(cal, p, 0.5, seed=0)
    est, _, _ = estimators.rider_level(rider.completed_t.sum(0))
    assert gte < p.demand_multiplier() - 1.0
    assert est > gte + 0.005


def test_switchback_points_match_optimal_design():
    # Bojinov et al. Table 1 example: T = 12, m = 2 -> {1, 5, 7, 9} (1-indexed)
    np.testing.assert_array_equal(designs.switchback_points(12, 2) + 1, [1, 5, 7, 9])


def test_switchback_ht_unbiased_by_enumeration():
    """Exact expectation over all assignment paths equals the lag-m effect under m-carryover outcomes."""
    T, m = 12, 2
    pts = designs.switchback_points(T, m)
    rng = np.random.default_rng(0)
    base = 100 + rng.normal(0, 5, T)
    eff = 3.0

    def outcome(W):
        # outcome depends on current and previous m assignments
        y = base.copy()
        for t in range(T):
            lo = max(0, t - m)
            y[t] += eff * W[lo:t + 1].mean()
        return y

    ests = []
    for coins in product([0, 1], repeat=pts.size):
        W = np.empty(T, dtype=int)
        for a, b, c in zip(pts, np.append(pts[1:], T), coins):
            W[a:b] = c
        y = outcome(W)
        all1, all0, prob = estimators._window_probs(W, pts, m)
        delta = ((y[m:] * all1 / prob) - (y[m:] * all0 / prob)).sum() / (T - m)
        ests.append(delta)
    assert abs(np.mean(ests) - eff) < 1e-9


def test_cluster_estimator_recovers_constant_effect():
    rng = np.random.default_rng(1)
    Z, K = 120, 24
    lab = np.arange(Z) % K
    f = rng.uniform(50, 500, Z)
    wc = designs.cluster_assignment(lab, rng)
    y = f * (1 + 0.04 * wc[lab])
    est, se, df = estimators.cluster_ratio(y, f, lab, wc)
    assert abs(est - 0.04) < 1e-12
    assert df == K - 2
