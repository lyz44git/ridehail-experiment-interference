"""Load the primitives produced by scripts/01_calibrate.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PERIOD_MIN = 10
PER_DAY = 144
PER_WEEK = 7 * PER_DAY

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


@dataclass
class Calibration:
    zone_ids: np.ndarray  # (Z,) TLC LocationID of each simulated zone
    lam: np.ndarray  # (168, Z) expected requests per 10-minute period, by hour of week (Monday 00h = 0)
    P: np.ndarray  # (24, Z, Z) destination shares by hour of day
    busy_mean: np.ndarray  # (24, Z) mean driver busy minutes (request to drop-off), by hour and destination
    busy_pow: np.ndarray  # (1008,) drivers on a trip, by 10-minute period of week
    fare: np.ndarray  # (Z,) mean base passenger fare by origin zone
    travel: np.ndarray  # (Z, Z) median in-vehicle minutes between zones (inf if unobserved)
    clusters: dict  # K -> (Z,) cluster labels
    shocks: dict  # sd_log_day, sd_log_zone_day, sd_log_hour, rho_hour
    neighbor_minutes: float

    @property
    def Z(self) -> int:
        return self.lam.shape[1]


def load_calibration(path: Path | str | None = None) -> Calibration:
    d = Path(path) if path is not None else DEFAULT_DIR
    z = np.load(d / "calibration.npz")
    summ = json.loads((d / "calibration_summary.json").read_text())
    clusters = {int(k.split("_")[1]): z[k].astype(np.int64) for k in z.files if k.startswith("cluster_")}
    return Calibration(
        zone_ids=z["zone_ids"],
        lam=z["lam"].astype(np.float64),
        P=z["P"].astype(np.float64),
        busy_mean=z["busy_mean"].astype(np.float64),
        busy_pow=z["busy_pow"].astype(np.float64),
        fare=z["fare"].astype(np.float64),
        travel=z["travel"].astype(np.float64),
        clusters=clusters,
        shocks={k: summ[k] for k in ("sd_log_day", "sd_log_zone_day", "sd_log_hour", "rho_hour")},
        neighbor_minutes=float(summ["neighbor_minutes"]),
    )
