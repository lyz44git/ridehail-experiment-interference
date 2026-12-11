"""Noise-free decomposition of cluster-design bias: switch off repositioning and/or cross-zone matching.
Writes results/cluster_mechanisms.csv. Uses 20 random cluster assignments per K, supply elasticity 0 and 1.2."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from interference import Params, designs, estimators, load_calibration, simulate  # noqa: E402
from interference.montecarlo import baseline  # noqa: E402


def main():
    cal = load_calibration()
    rows = []
    for eta in (0.0, 1.2):
        for name, kw in [("full model", {}), ("no repositioning", {"reposition_rate": 0.0}),
                         ("no cross-zone matching", {"cross_zone_matching": False}),
                         ("neither", {"reposition_rate": 0.0, "cross_zone_matching": False})]:
            p = replace(Params(utilization=0.5, supply_elasticity=eta, noise=False), **kw)
            ctrl = simulate(cal, p, 0.0, 0)
            gte = simulate(cal, p, 1.0, 0).completed_t.sum() / ctrl.completed_t.sum() - 1
            base = baseline(cal, p)
            T = p.n_days * 144
            for K in (6, 24, 72):
                lab = cal.clusters[K]
                rng = np.random.default_rng(K)
                ests = []
                for _ in range(20):
                    wc = designs.cluster_assignment(lab, rng)
                    rec = simulate(cal, p, designs.cluster_share(lab, wc, T), 0)
                    ests.append(estimators.cluster_ratio(rec.completed_z.sum(1), base["trips_z"], lab, wc)[0])
                rows.append(dict(supply_elasticity=eta, model=name, K=K, gte=gte, mean_est=np.mean(ests),
                                 rel_bias=np.mean(ests) / gte - 1))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "cluster_mechanisms.csv", index=False)


if __name__ == "__main__":
    main()
