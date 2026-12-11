"""Calibrate the simulator primitives from one month of NYC TLC HVFHV trip records.

The trip records are used only for: zone-by-hour request rates, destination shares,
driver busy times, zone-to-zone travel times, trip flows (for clustering), the size of
demand shocks, and the number of drivers on a trip at each time of the week.
They carry no information on unfilled requests, idle drivers, prices faced by riders,
or driver responses to incentives; those quantities are assumptions of the simulator.

Run (from the repository root, isolated mode because the parquet file is downloaded data):
    python -I scripts/01_calibrate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import SpectralClustering

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

MONTH_START = pd.Timestamp("2024-10-01")
MONTH_END = pd.Timestamp("2024-11-01")
PERIOD_MIN = 10
PER_DAY = 24 * 60 // PERIOD_MIN  # 144
N_DAYS = 31
MIN_PICKUPS = 31 * 20  # keep zones with at least ~20 pickups a day on average
CLUSTER_KS = (6, 24, 72)
NEIGHBOR_MINUTES = 12.0  # zones within this median trip time are neighbours for matching/repositioning
SHRINK = 30.0  # pseudo-count for shrinking sparse hour-level shares to all-day shares


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    cols = [
        "request_datetime",
        "dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_time",
        "base_passenger_fare",
        "driver_pay",
    ]
    tbl = pq.read_table(RAW / "fhvhv_tripdata_2024-10.parquet", columns=cols)
    df = tbl.to_pandas()
    n_raw = len(df)
    log(f"raw rows: {n_raw:,}")

    df = df[(df.request_datetime >= MONTH_START) & (df.request_datetime < MONTH_END)]
    busy = (df.dropoff_datetime - df.request_datetime).dt.total_seconds() / 60.0
    df = df.assign(busy_min=busy.values)
    ok = (
        df.PULocationID.between(1, 263)
        & df.DOLocationID.between(1, 263)
        & (df.busy_min > 2)
        & (df.busy_min < 180)
        & (df.trip_time > 60)
        & (df.base_passenger_fare > 0)
    )
    df = df[ok]
    log(f"rows after validity filters: {len(df):,} ({len(df)/n_raw:.4f} of raw)")

    pu_counts = df.PULocationID.value_counts()
    keep_ids = np.sort(pu_counts[pu_counts >= MIN_PICKUPS].index.values)
    in_set = df.PULocationID.isin(keep_ids) & df.DOLocationID.isin(keep_ids)
    log(f"zones kept: {len(keep_ids)}; trips with both ends in kept zones: {in_set.mean():.4f}")
    df = df[in_set]
    n_used = len(df)

    Z = len(keep_ids)
    idx = np.full(266, -1, dtype=np.int64)
    idx[keep_ids] = np.arange(Z)
    o = idx[df.PULocationID.values]
    d = idx[df.DOLocationID.values]

    t_req = ((df.request_datetime - MONTH_START).dt.total_seconds() // (PERIOD_MIN * 60)).astype(np.int64).values
    t_drop = ((df.dropoff_datetime - MONTH_START).dt.total_seconds() // (PERIOD_MIN * 60)).astype(np.int64).values
    T = N_DAYS * PER_DAY
    day = t_req // PER_DAY
    # 2024-10-01 is a Tuesday; Monday = 0
    dow = (day + 1) % 7
    hod = (t_req % PER_DAY) // 6
    how = dow * 24 + hod

    # ---- request rates by hour of week and zone (per 10-minute period) ----
    day_dow = (np.arange(N_DAYS) + 1) % 7
    n_days_dow = np.bincount(day_dow, minlength=7)
    cnt_how_z = np.bincount(how * Z + o, minlength=168 * Z).reshape(168, Z).astype(float)
    periods_per_how = np.repeat(n_days_dow, 24) * 6.0
    lam = cnt_how_z / periods_per_how[:, None]

    # ---- destination shares by hour of day, shrunk to all-day shares ----
    od_all = np.bincount(o * Z + d, minlength=Z * Z).reshape(Z, Z).astype(float)
    p_all = od_all / od_all.sum(1, keepdims=True)
    od_h = np.bincount((hod * Z + o) * Z + d, minlength=24 * Z * Z).reshape(24, Z, Z).astype(float)
    n_h = od_h.sum(2, keepdims=True)
    P = (od_h + SHRINK * p_all[None]) / (n_h + SHRINK)

    # ---- driver busy time (request to drop-off) by hour of day and destination ----
    bsum_all = np.bincount(d, weights=df.busy_min.values, minlength=Z)
    bn_all = np.bincount(d, minlength=Z).astype(float)
    bmean_all = bsum_all / bn_all
    bsum = np.bincount(hod * Z + d, weights=df.busy_min.values, minlength=24 * Z).reshape(24, Z)
    bn = np.bincount(hod * Z + d, minlength=24 * Z).reshape(24, Z).astype(float)
    busy_mean = (bsum + SHRINK * bmean_all[None]) / (bn + SHRINK)

    # ---- zone-to-zone median in-vehicle time (minutes) ----
    tt = pd.DataFrame({"k": o * Z + d, "m": df.trip_time.values / 60.0})
    g = tt.groupby("k").m.agg(["median", "size"])
    g = g[g["size"] >= 10]
    travel = np.full(Z * Z, np.nan)
    travel[g.index.values] = g["median"].values
    travel = travel.reshape(Z, Z)
    travel = np.fmin(travel, travel.T)  # symmetric: faster direction
    np.fill_diagonal(travel, 0.0)
    nbr = np.nan_to_num(travel, nan=np.inf) <= NEIGHBOR_MINUTES
    np.fill_diagonal(nbr, False)
    log(f"neighbours per zone (<= {NEIGHBOR_MINUTES} min): median {np.median(nbr.sum(1)):.0f}, "
        f"min {nbr.sum(1).min()}, max {nbr.sum(1).max()}")

    # ---- fares by origin zone ----
    fare = np.bincount(o, weights=df.base_passenger_fare.values, minlength=Z) / np.bincount(o, minlength=Z)
    pay = np.bincount(o, weights=df.driver_pay.values, minlength=Z) / np.bincount(o, minlength=Z)

    # ---- drivers on a trip at each 10-minute mark, averaged by period of week ----
    starts = np.bincount(np.clip(t_req, 0, T - 1), minlength=T).astype(float)
    ends = np.bincount(np.clip(t_drop, 0, T + 200), minlength=T + 201)[:T].astype(float)
    on_trip = np.cumsum(starts - ends)  # trips in progress at the end of period t
    pow_idx = ((np.arange(T) // PER_DAY + 1) % 7) * PER_DAY + np.arange(T) % PER_DAY
    use = np.arange(T) >= PER_DAY  # drop day 1: trips requested on 30 Sep are not in the file
    busy_pow = np.bincount(pow_idx[use], weights=on_trip[use], minlength=7 * PER_DAY) / np.bincount(
        pow_idx[use], minlength=7 * PER_DAY
    )

    # ---- demand shocks ----
    daily = np.bincount(day, minlength=N_DAYS).astype(float)
    ld = np.log(daily)
    X = np.eye(7)[day_dow]
    beta, *_ = np.linalg.lstsq(X, ld, rcond=None)
    res_day = ld - X @ beta
    sd_day = float(np.sqrt(res_day @ res_day / (N_DAYS - 7)))

    zd = np.bincount(day * Z + o, minlength=N_DAYS * Z).reshape(N_DAYS, Z).astype(float)
    big = zd.mean(0) >= 200
    lzd = np.log(zd[:, big])
    # two-way demeaning: zone x day-of-week means, then day means
    lzd_r = lzd.copy()
    for k in range(7):
        rows = day_dow == k
        lzd_r[rows] -= lzd[rows].mean(0, keepdims=True)
    lzd_r -= lzd_r.mean(1, keepdims=True)
    n_obs = lzd_r.size
    n_par = 7 * big.sum() + N_DAYS
    var_zd = (lzd_r ** 2).sum() / (n_obs - n_par) - np.mean(1.0 / zd[:, big])
    sd_zd = float(np.sqrt(max(var_zd, 0.0)))

    hourly = np.bincount(t_req // 6, minlength=N_DAYS * 24).astype(float).reshape(N_DAYS, 24)
    lh = np.log(hourly)
    hw = day_dow[:, None] * 24 + np.arange(24)[None, :]
    lh_r = lh.copy()
    for k in range(168):
        m = hw == k
        lh_r[m] -= lh[m].mean()
    lh_r -= lh_r.mean(1, keepdims=True)
    dof = lh_r.size - 168 - N_DAYS + 7
    sd_hour = float(np.sqrt((lh_r ** 2).sum() / dof))
    x0 = lh_r[:, :-1].ravel()
    x1 = lh_r[:, 1:].ravel()
    rho_hour = float((x0 @ x1) / (x0 @ x0))

    # ---- graph clusters of zones from symmetrised trip flows ----
    A = od_all + od_all.T
    np.fill_diagonal(A, 0.0)
    A = A / A.max()
    clusters = {}
    for k in CLUSTER_KS:
        sc = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=0, assign_labels="cluster_qr")
        lab = sc.fit_predict(A)
        clusters[k] = lab
        within = sum(od_all[np.ix_(lab == c, lab == c)].sum() for c in range(k)) / od_all.sum()
        sizes = np.bincount(lab, minlength=k)
        log(f"K={k}: share of trips staying within cluster {within:.3f}; zones per cluster "
            f"min {sizes.min()} median {np.median(sizes):.0f} max {sizes.max()}")

    lookup = pd.read_csv(RAW / "taxi_zone_lookup.csv")
    lookup = lookup.set_index("LocationID").loc[keep_ids].reset_index()

    np.savez_compressed(
        OUT / "calibration.npz",
        zone_ids=keep_ids,
        lam=lam.astype(np.float32),
        P=P.astype(np.float32),
        busy_mean=busy_mean.astype(np.float32),
        travel=np.nan_to_num(travel, nan=np.inf).astype(np.float32),
        nbr=nbr,
        fare=fare.astype(np.float32),
        pay=pay.astype(np.float32),
        busy_pow=busy_pow.astype(np.float32),
        od_all=od_all.astype(np.float32),
        **{f"cluster_{k}": v.astype(np.int16) for k, v in clusters.items()},
    )
    within_share = {
        int(k): float(sum(od_all[np.ix_(v == c, v == c)].sum() for c in range(k)) / od_all.sum())
        for k, v in clusters.items()
    }
    summary = {
        "source": "NYC TLC High Volume FHV trip records, 2024-10 (fhvhv_tripdata_2024-10.parquet)",
        "rows_raw": int(n_raw),
        "rows_used": int(n_used),
        "zones": int(Z),
        "trips_per_day_mean": float(daily.mean()),
        "requests_per_period_mean": float(lam.sum(1).mean()),
        "busy_minutes_mean": float(df.busy_min.mean()),
        "busy_minutes_median": float(df.busy_min.median()),
        "on_trip_drivers_mean": float(busy_pow.mean()),
        "on_trip_drivers_min": float(busy_pow.min()),
        "on_trip_drivers_max": float(busy_pow.max()),
        "fare_mean": float(df.base_passenger_fare.mean()),
        "driver_pay_mean": float(df.driver_pay.mean()),
        "sd_log_day": sd_day,
        "sd_log_zone_day": sd_zd,
        "sd_log_hour": sd_hour,
        "rho_hour": rho_hour,
        "neighbor_minutes": NEIGHBOR_MINUTES,
        "neighbors_median": float(np.median(nbr.sum(1))),
        "cluster_within_trip_share": within_share,
        "period_minutes": PERIOD_MIN,
    }
    (OUT / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    lookup.assign(**{f"cluster_{k}": v for k, v in clusters.items()}).to_csv(OUT / "zones.csv", index=False)
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
