"""Monte Carlo over the sensitivity grid and the supplementary cells.

Grid (assumed parameters): demand elasticity x supply elasticity x supply-response lag. Cells with supply
elasticity 0 do not depend on the lag and are run once. Supplementary cells at the central point: market
tightness (utilisation 0.4 and 0.6), a price cut passed fully to driver pay, and an A/A run (no discount).

    python -I scripts/02_run_grid.py [--reps 200] [--gte-seeds 40] [--workers 30]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from interference import Params, load_calibration  # noqa: E402
from interference import montecarlo as mc  # noqa: E402

EPS = (0.3, 0.6, 1.0)
ETA = (0.0, 0.5, 1.2)
TAU = (0.5, 2.0, 8.0)
CENTRAL = Params(demand_elasticity=0.6, supply_elasticity=0.5, supply_lag_hours=2.0, utilization=0.5)

_CAL = None


def _init():
    global _CAL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _CAL = load_calibration()


def _rep(cell_id, pdict, seed):
    return cell_id, mc.one_rep(_CAL, Params(**pdict), seed)


def _gte(cell_id, pdict, seeds):
    return cell_id, mc.global_effect(_CAL, Params(**pdict), seeds)


def cells():
    out = {}
    for e in EPS:
        for h in ETA:
            for tau in (TAU if h > 0 else (2.0,)):
                cid = f"grid_eps{e}_eta{h}_tau{tau}"
                out[cid] = replace(CENTRAL, demand_elasticity=e, supply_elasticity=h, supply_lag_hours=tau)
    out["tight_u0.4"] = replace(CENTRAL, utilization=0.4)
    out["tight_u0.6"] = replace(CENTRAL, utilization=0.6)
    out["pricecut_passthrough1"] = replace(CENTRAL, pay_pass_through=1.0)
    out["aa_no_discount"] = replace(CENTRAL, discount=0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--gte-seeds", type=int, default=40)
    ap.add_argument("--workers", type=int, default=30)
    args = ap.parse_args()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    cs = cells()
    t0 = time.time()
    rows, gtes = [], {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex:
        futs = []
        for cid, p in cs.items():
            pd_ = asdict(p)
            gseeds = [10_000_000 + s for s in range(args.gte_seeds)]
            chunk = max(1, args.gte_seeds // 4)
            for i in range(0, args.gte_seeds, chunk):
                futs.append(ex.submit(_gte, cid, pd_, gseeds[i:i + chunk]))
            for r in range(args.reps):
                futs.append(ex.submit(_rep, cid, pd_, 1_000 + r))
        gparts = {}
        for n, f in enumerate(as_completed(futs)):
            cid, res = f.result()
            if isinstance(res, dict):
                gparts.setdefault(cid, []).append(res)
            else:
                for row in res:
                    row["cell"] = cid
                rows.extend(res)
            if n % 500 == 0:
                print(f"{n}/{len(futs)} tasks, {time.time() - t0:.0f}s", flush=True)
    # each chunk returns a ratio over equal-size seed sets; with a common baseline the totals differ by <0.1%,
    # so the mean of chunk ratios is used; chunks are reported for the Monte Carlo error.
    for cid, parts in gparts.items():
        gtes[cid] = {o: float(sum(p[o] for p in parts) / len(parts)) for o in mc.OUTCOMES}
        gtes[cid].update({f"{o}_chunk_sd": float(pd.Series([p[o] for p in parts]).std()) for o in mc.OUTCOMES})

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "replications.csv.gz", index=False)
    summ = []
    for cid, g in raw.groupby("cell"):
        s = mc.summarise(g.to_dict("records"), gtes[cid])
        p = cs[cid]
        s.insert(0, "cell", cid)
        for k in ("demand_elasticity", "supply_elasticity", "supply_lag_hours", "utilization", "pay_pass_through",
                  "discount"):
            s[k] = getattr(p, k)
        summ.append(s)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "gte.json").write_text(json.dumps(gtes, indent=2))
    (out_dir / "run_config.json").write_text(json.dumps(
        {"reps": args.reps, "gte_seeds": args.gte_seeds, "cells": {k: asdict(v) for k, v in cs.items()},
         "seconds": time.time() - t0}, indent=2))
    print(f"done in {time.time() - t0:.0f}s; {len(raw)} estimate rows")


if __name__ == "__main__":
    main()
