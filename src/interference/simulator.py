"""Zone-level ride-hailing market with stochastic demand and fluid driver flows.

One period is 10 minutes. In each period and zone:

1. Requests arrive as Poisson counts. The mean is the calibrated hour-of-week rate times log-normal city, day and
   zone-day shocks. Riders in the treated arm face a price multiplier (1 - discount) and request
   (1 - discount) ** (-demand_elasticity) times as often.
2. Busy drivers finish trips at their destination at the calibrated busy-time rate.
3. Active supply moves toward target = baseline(period of week) * A_t. A_t responds with a lag to driver earnings per
   active driver: the supply response and the carryover.
4. Requests are matched to idle drivers in the zone by a CES matching function. Unmatched requests are then matched
   to idle drivers in neighbouring zones (within the neighbour travel-time radius).
5. Matched drivers become busy and are routed by the calibrated destination shares.
6. A share of idle drivers relocates toward neighbouring zones with more requests per idle driver.

The two arms in a zone share the same drivers. Their matches are proportional to their requests.
Treatment enters through `share`, the treated share of riders in each (period, zone):
  - 1 / 0 everywhere for the global policies;
  - 0.5 for rider-level randomisation;
  - 0 / 1 by cluster or by time block for the other designs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .calibration import PER_DAY, PER_WEEK, PERIOD_MIN, Calibration

POW_SUNDAY = 6 * PER_DAY  # burn-in starts Sunday 00:00; the experiment starts Monday 00:00


@dataclass(frozen=True)
class Params:
    demand_elasticity: float = 0.6  # epsilon: requests scale with (price multiplier) ** -epsilon
    supply_elasticity: float = 0.5  # eta: active supply scales with (earnings per active driver) ** eta
    supply_lag_hours: float = 2.0  # tau: time constant of the supply response (carryover length)
    discount: float = 0.10  # rider price cut in the treated arm
    pay_pass_through: float = 0.0  # share of the cut passed to driver pay (0 = platform-funded rider incentive)
    utilization: float = 0.6  # baseline drivers on a trip / active drivers, sets the size of the idle pool
    matching_curvature: float = 3.0  # k in M = (R^-k + I^-k)^(-1/k); large k approaches min(R, I)
    reposition_rate: float = 0.25  # share of idle drivers re-choosing a zone each period
    kernel_minutes: float = 4.0  # neighbour weights exp(-travel / kernel_minutes)
    neighbor_minutes: float = 12.0
    cross_zone_matching: bool = True  # match leftover requests to idle drivers in neighbouring zones
    n_days: int = 14  # experiment length
    burn_in_days: int = 1
    noise: bool = True

    def demand_multiplier(self) -> float:
        return (1.0 - self.discount) ** (-self.demand_elasticity)

    def reference_key(self) -> tuple:
        """Parameters that determine the global-control reference path (not the treatment response)."""
        return (self.utilization, self.matching_curvature, self.reposition_rate, self.kernel_minutes,
                self.neighbor_minutes, self.cross_zone_matching, self.n_days, self.burn_in_days)


@dataclass
class Record:
    """Outcomes over the experiment window (burn-in excluded)."""

    completed_t: np.ndarray  # (T, 2) completed trips per period, by arm (0 = control, 1 = treated)
    bookings_t: np.ndarray  # (T, 2) rider-paid gross bookings per period, by arm
    completed_z: np.ndarray  # (Z, 2) completed trips by origin zone and arm, summed over the window
    bookings_z: np.ndarray  # (Z, 2)
    requests_t: np.ndarray  # (T,)
    supply_t: np.ndarray  # (T,) active drivers
    busy_t: np.ndarray  # (T,) drivers on a trip
    earnings_t: np.ndarray  # (T,) driver pay units per active driver (reference for supply response)
    extra: dict = field(default_factory=dict)


class _Network:
    """Sparse neighbour structure, cached per (calibration, radius, kernel)."""

    def __init__(self, cal: Calibration, radius: float, kernel: float):
        tr = cal.travel
        Z = cal.Z
        mask = np.isfinite(tr) & (tr <= radius)
        np.fill_diagonal(mask, False)
        src, dst = np.nonzero(mask)
        self.src, self.dst = src, dst
        self.w = np.exp(-tr[src, dst] / kernel)
        # repositioning edges include staying put (weight 1)
        self.rsrc = np.concatenate([src, np.arange(Z)])
        self.rdst = np.concatenate([dst, np.arange(Z)])
        self.rw = np.concatenate([self.w, np.ones(Z)])


_NET_CACHE: dict = {}
_REF_CACHE: dict = {}


def _network(cal: Calibration, p: Params) -> _Network:
    key = (id(cal), p.neighbor_minutes, p.kernel_minutes)
    if key not in _NET_CACHE:
        _NET_CACHE[key] = _Network(cal, p.neighbor_minutes, p.kernel_minutes)
    return _NET_CACHE[key]


def _ces(R: np.ndarray, S: np.ndarray, k: float) -> np.ndarray:
    # (R^-k + S^-k)^(-1/k) = min * (1 + (min/max)^k)^(-1/k), written to avoid overflow for large k
    lo = np.minimum(R, S)
    hi = np.maximum(R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hi > 0, lo / hi, 0.0)
    return lo * (1.0 + ratio ** k) ** (-1.0 / k)


def demand_shocks(cal: Calibration, p: Params, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return log-normal multipliers: city (T_all,) by period and zone-day (D_all, Z); both have mean one."""
    T_all = (p.burn_in_days + p.n_days) * PER_DAY
    D_all = p.burn_in_days + p.n_days
    Z = cal.Z
    if not p.noise:
        return np.ones(T_all), np.ones((D_all, Z))
    s = cal.shocks
    rho = s["rho_hour"] ** (1.0 / 6.0)
    sd_h = s["sd_log_hour"]
    e = np.empty(T_all)
    e[0] = rng.normal(0, sd_h)
    innov = rng.normal(0, sd_h * np.sqrt(1 - rho ** 2), T_all)
    for t in range(1, T_all):
        e[t] = rho * e[t - 1] + innov[t]
    day = rng.normal(0, s["sd_log_day"], D_all)
    zd = rng.normal(0, s["sd_log_zone_day"], (D_all, Z))
    city = np.exp(e - 0.5 * sd_h ** 2 + np.repeat(day - 0.5 * s["sd_log_day"] ** 2, PER_DAY))
    zone_day = np.exp(zd - 0.5 * s["sd_log_zone_day"] ** 2)
    return city, zone_day


def reference_earnings(cal: Calibration, p: Params) -> np.ndarray:
    """Earnings per active driver along the noise-free global-control path (no supply response)."""
    key = (id(cal),) + p.reference_key()
    if key not in _REF_CACHE:
        q = replace(p, noise=False, supply_elasticity=0.0, discount=0.0)
        rec = simulate(cal, q, share=None, seed=0, _reference=np.ones(_t_all(p)))
        _REF_CACHE[key] = rec.extra["earnings_all"]
    return _REF_CACHE[key]


def _t_all(p: Params) -> int:
    return (p.burn_in_days + p.n_days) * PER_DAY


def simulate(
    cal: Calibration,
    p: Params,
    share: np.ndarray | float | None,
    seed: int,
    _reference: np.ndarray | None = None,
) -> Record:
    """Run one market path.

    share: treated share of riders, either a scalar or an array of shape (T, Z) over the experiment window.
    The burn-in day always runs under control. seed fixes the demand shocks and the Poisson draws.
    """
    Z = cal.Z
    T = p.n_days * PER_DAY
    B0 = p.burn_in_days * PER_DAY
    T_all = B0 + T
    net = _network(cal, p)
    ref = _reference if _reference is not None else reference_earnings(cal, p)

    rng = np.random.default_rng(seed)
    city, zone_day = demand_shocks(cal, p, rng)
    prng = np.random.default_rng([seed, 1])

    if share is None:
        share = 0.0
    share_arr = np.asarray(share, dtype=np.float64)
    scalar_share = share_arr.ndim == 0

    m1 = p.demand_multiplier()
    pay1 = 1.0 - p.pay_pass_through * p.discount
    price1 = 1.0 - p.discount
    k = p.matching_curvature
    q_fin = 1.0 - np.exp(-PERIOD_MIN / cal.busy_mean)  # (24, Z)
    N0 = cal.busy_pow / p.utilization  # baseline active drivers by period of week
    kappa = 1.0 - np.exp(-PERIOD_MIN / (60.0 * p.supply_lag_hours))
    eta = p.supply_elasticity

    # initial state: baseline drivers spread like demand, nobody on a trip
    pow0 = POW_SUNDAY
    lam0 = cal.lam[pow0 // 6]
    I = N0[pow0] * lam0 / lam0.sum()
    B = np.zeros(Z)
    s_sig = 1.0
    A = 1.0

    completed_t = np.zeros((T, 2))
    bookings_t = np.zeros((T, 2))
    completed_z = np.zeros((Z, 2))
    bookings_z = np.zeros((Z, 2))
    requests_t = np.zeros(T)
    supply_t = np.zeros(T)
    busy_t = np.zeros(T)
    earnings_t = np.zeros(T)
    earnings_all = np.zeros(T_all)

    src, dst, w = net.src, net.dst, net.w
    rsrc, rdst, rw = net.rsrc, net.rdst, net.rw
    fare = cal.fare

    for t in range(T_all):
        pw = (pow0 + t) % PER_WEEK
        how = pw // 6
        hod = how % 24
        lam = cal.lam[how] * city[t] * zone_day[t // PER_DAY]
        if t < B0:
            a = 0.0
        elif scalar_share:
            a = float(share_arr)
        else:
            a = share_arr[t - B0]
        mu1 = lam * a * m1
        mu0 = lam * (1.0 - a)
        if p.noise:
            R1 = prng.poisson(mu1).astype(np.float64)
            R0 = prng.poisson(mu0).astype(np.float64)
        else:
            R1 = mu1 * np.ones(Z)
            R0 = mu0 * np.ones(Z)
        R = R1 + R0

        # trips finishing
        fin = B * q_fin[hod]
        B -= fin
        I += fin

        # supply adjustment toward the target
        N = I.sum() + B.sum()
        target = N0[pw] * A
        delta = target - N
        if delta > 0:
            ent = cal.lam[how]
            I += delta * ent / ent.sum()
        else:
            tot = I.sum()
            if tot > 0:
                I *= max(0.0, 1.0 + delta / tot)
        N_act = I.sum() + B.sum()

        # matching within zone
        M1 = _ces(R, I, k)
        U = R - M1
        V = I - M1
        # matching with idle drivers in neighbouring zones
        ku = w * U[dst]
        den = np.bincount(src, ku, Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            O = np.where(den[src] > 0, V[src] * ku / den[src], 0.0)
        S = np.bincount(dst, O, Z)
        M2 = _ces(U, S, k) if p.cross_zone_matching else np.zeros(Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(S > 0, M2 / S, 0.0)
        used = np.bincount(src, O * frac[dst], Z)
        M = M1 + M2
        I = V - used
        np.maximum(I, 0.0, out=I)

        with np.errstate(divide="ignore", invalid="ignore"):
            fill = np.where(R > 0, M / R, 0.0)
        C1 = R1 * fill
        C0 = R0 * fill

        # matched drivers start trips
        B += M @ cal.P[hod]

        # repositioning toward zones with more requests per idle driver
        press = (R + 1.0) / (I + 1.0)
        rwe = rw * press[rdst]
        rden = np.bincount(rsrc, rwe, Z)
        flow = p.reposition_rate * I[rsrc] * rwe / rden[rsrc]
        I = (1.0 - p.reposition_rate) * I + np.bincount(rdst, flow, Z)

        # supply response to earnings per active driver
        earn = (C1.sum() * pay1 + C0.sum()) / max(N_act, 1e-9)
        earnings_all[t] = earn
        g = earn / ref[t] if ref[t] > 0 else 1.0
        s_sig += (g - s_sig) * kappa
        A = max(s_sig, 1e-6) ** eta

        if t >= B0:
            j = t - B0
            c1, c0 = C1.sum(), C0.sum()
            completed_t[j] = (c0, c1)
            bookings_t[j] = ((C0 * fare).sum(), (C1 * fare).sum() * price1)
            completed_z[:, 0] += C0
            completed_z[:, 1] += C1
            bookings_z[:, 0] += C0 * fare
            bookings_z[:, 1] += C1 * fare * price1
            requests_t[j] = R.sum()
            supply_t[j] = N_act
            busy_t[j] = B.sum()
            earnings_t[j] = earn

    return Record(
        completed_t=completed_t,
        bookings_t=bookings_t,
        completed_z=completed_z,
        bookings_z=bookings_z,
        requests_t=requests_t,
        supply_t=supply_t,
        busy_t=busy_t,
        earnings_t=earnings_t,
        extra={"earnings_all": earnings_all},
    )
