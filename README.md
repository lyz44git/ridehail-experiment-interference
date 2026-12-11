# Rider, Cluster and Switchback Randomization in a Ride-Hailing Market: A Simulation Calibrated to NYC Trip Records

## Abstract

This study uses simulation to ask when three common experiment designs misestimate the market-wide effect of a
rider incentive in a ride-hailing market. The simulated market has 255 New York City taxi zones and is calibrated to
18.9 million ride-hailing trips from the NYC TLC trip records for October 2024. The trip records fix demand by zone
and hour, busy times, destinations and demand shocks. Rider demand elasticity, driver supply elasticity and the lag
of the supply response are not identified by the records; they are assumed and varied over a 27-cell grid. In each
cell the global effect of a 10% platform-funded discount is computed from the assumed model. Rider-level, geographic
cluster and switchback designs are each run 300 times on simulated 14-day experiments.

Rider-level randomization overstates the global effect on completed trips by 5% to 16% of its size in every cell.
Its intervals almost never cover the global effect (coverage 0.00 to 0.34), because treated riders take idle
drivers from control riders and the sampling error is small. Cluster randomization on trip-flow clusters is biased
by −10% to +5%. The sign depends on two opposing driver flows: trips that carry drivers out of treated clusters, and
repositioning and dispatch across cluster boundaries. With six clusters the nominal 5% test rejects a true zero
effect 12% of the time. Switchbacks on the design of Bojinov, Simchi-Levi and Zhao (2023) have relative bias between
−9% and +0.4% and coverage of 0.91 to 0.98, but at the central assumptions a standard deviation 2.5 to 9 times that of the cluster designs. The
carryover-robust lag-*m* analysis roughly doubles the standard deviation, and its power at the central assumptions
falls from 0.91 with one-hour blocks to 0.45 with four-hour blocks. Under the calibrated busy times and the assumed
elasticities the supply response adds 0.2 to 0.9 percentage points to a global effect of 2.8% to 10.5%. Slowing
it from half an hour to eight hours therefore moves switchback bias by at most about four percentage points of the
effect.

## 1. Motivation and related work

A platform that changes rider prices or offers a rider incentive wants the effect of applying the policy to the
whole market: the global treatment effect. A randomized experiment estimates this effect only if the outcomes of one
experimental unit do not depend on the treatment of others. In a two-sided market this condition fails. Treated and
control riders draw on the same idle drivers, drivers carried by trips cross the boundaries of geographic units,
and drivers respond to earnings with a lag, so the state of the market in one period depends on the treatment in
earlier periods.

Blake and Coey (2014) document test-control interference in an online auction marketplace: treated buyers
compete with control buyers for the same items, and the treatment-control contrast overstates the effect of
a global launch. Johari, Li, Liskovich and Weintraub (2022) model the bias of customer-side and supplier-side
randomization in a two-sided market and show that its sign and size depend on the balance of supply and demand.
Wager and Xu (2021) analyse experiments run in equilibrium, where a price perturbation affects the market as a
whole. For the ride-hailing setting, Chamandy (2016) discusses interference across the network in Lyft's
marketplace experiments. Kastelman and Ramesh (2018) describe switchback testing for delivery logistics at
DoorDash.

Two design responses follow. The first randomizes larger units: clusters of the interference graph (Ugander,
Karrer, Backstrom and Kleinberg, 2013; Aronow and Samii, 2017) or geographic clusters of listings (Holtz, Lobel,
Lobel, Liskovich and Aral, 2025). Larger clusters reduce the share of interactions that cross arms but leave fewer
units for inference. The second randomizes time. Bojinov, Simchi-Levi and Zhao (2023) give the minimax-optimal
switchback design and a Horvitz–Thompson estimator under a known carryover order *m*, with a conservative variance
estimator. They show that the estimator remains unbiased when *m* is overstated and is biased when it is
understated. Hu and Wager (2022) study switchbacks when carryover decays geometrically rather than ending at a
fixed lag. Glynn, Johari and Rasouli (2020) and Farias, Li, Peng and Zheng (2022) treat temporal interference as a
Markov chain. Li, Johari, Kuang and Wager (2026) study experiments in congested queueing systems. Bajari et al.
(2021) propose randomizing both sides of the market at once.

This study compares the three designs on one calibrated market. The aim is to ask under which assumed market
responses each design misestimates the global effect, and by how much relative to its sampling error. The
simulator is calibrated to the timing and geography of ride-hailing trips in New York City. Demand
elasticity, supply elasticity and the speed of the supply response are not identified by trip records and enter as
a sensitivity grid.

## 2. Question

When do rider-level randomization, geographic cluster randomization and temporal switchback randomization
misestimate the market-wide effect of a 10% rider incentive on completed trips and on rider-paid gross bookings,
and how do their bias, root mean squared error, confidence-interval coverage and power compare across assumed
demand elasticities, supply elasticities and supply-response lags?

## 3. Data

The calibration uses the NYC Taxi and Limousine Commission (TLC) High Volume For-Hire Vehicle trip records for
October 2024 (NYC TLC, Trip Record Data). The file contains 20,028,282 trips dispatched by high-volume bases. After
removing trips with request times outside the month, unknown zones, busy times outside 2–180 minutes or in-vehicle
times under one minute, and zones with fewer than 20 pickups a day, 18,940,954 trips in 255 taxi zones remain. The
retained zones contain 99.2% of the valid trips. The records cover both high-volume platforms and are pooled as one
market.

The records describe completed trips only. They identify neither unfilled requests nor idle drivers, the prices
riders saw, or any response of riders or drivers to prices or incentives. They are used for the following
quantities and nothing else:

| Primitive | Construction from the records |
|---|---|
| Request rate by zone and hour of week | Trips per 10-minute period by pickup zone and hour of week (168 × 255), averaged over the weeks of the month; 4,267 per period on average, 724 to 7,782 across hours |
| Destination shares | Share of trips from each pickup zone to each drop-off zone by hour of day, shrunk toward the all-day share with 30 pseudo-trips |
| Driver busy time | Mean minutes from request to drop-off by drop-off zone and hour of day (mean 24.3, median 21.0) |
| Neighbouring zones | Zone pairs with median in-vehicle time ≤ 12 minutes (median 9 neighbours per zone) |
| Baseline supply | Trips in progress at each 10-minute mark by period of week (10,340 on average), divided by an assumed utilization |
| Demand shocks | Standard deviation of log daily trips after day-of-week effects (0.045); of log zone-day trips after zone × day-of-week and day effects, net of Poisson noise (0.076); of log hourly trips after hour-of-week and day effects (0.055), with first-order autocorrelation across hours 0.74 |
| Clusters | Spectral clustering of the symmetrized zone-to-zone trip-flow matrix into 6, 24 and 72 clusters, which keep 73.4%, 43.1% and 20.6% of trips within a cluster |
| Fares | Mean base passenger fare by pickup zone (mean $24.60) |

The raw file is stored under `data/raw/` with its SHA-256 hash and is read only by `scripts/01_calibrate.py`.

## 4. Simulation design

### 4.1 Market

Time runs in 10-minute periods; each simulated experiment lasts 14 days (2,016 periods) after a one-day burn-in
under control. In each period and zone:

1. **Requests.** Requests are Poisson with mean equal to the calibrated rate times log-normal city-period
   (AR(1)), day and zone-day shocks. Riders offered the incentive pay 90% of the fare and request
   (0.9)^(−ε) times as often, where ε is the demand elasticity.
2. **Trip completions.** Busy drivers finish trips at their drop-off zone at the calibrated busy-time rate.
3. **Supply.** Active drivers move toward a target equal to baseline supply times a multiplier *A*. *A* responds to
   earnings per active driver relative to the status-quo path, with elasticity η. The earnings signal is smoothed
   with time constant τ (the supply-response lag). With the incentive funded by the platform, driver pay per trip is
   unchanged and drivers respond only to the number of trips per active driver.
4. **Matching.** Requests are matched to idle drivers in the same zone through the matching function
   *M* = (*R*^−3 + *I*^−3)^−1/3, which approaches min(*R*, *I*) and has frictions near balance. Unmatched requests
   are then matched to the remaining idle drivers in neighbouring zones, weighted by exp(−travel minutes / 4).
   Treated and control riders in a zone are served in proportion to their requests.
5. **Routing.** Matched drivers become busy and travel to drop-off zones drawn from the calibrated destination
   shares.
6. **Repositioning.** A quarter of idle drivers re-choose a zone each period among their own zone and its
   neighbours, in proportion to travel-time weights times requests per idle driver.

Drivers are modelled as continuous flows and requests as Poisson counts. With baseline utilization set to 0.5 the
simulated status-quo market has 60% of active drivers on a trip, close to the 58% reported for Uber and Lyft in New
York in the second half of 2017 (Parrott and Reich, 2018), and serves 96.9% of requests.

### 4.2 Assumed parameters

| Parameter | Grid | Basis |
|---|---|---|
| Demand elasticity ε | 0.3, 0.6, 1.0 | Spans the range in which most of the surge-pricing estimates of Cohen, Hahn, Hall, Levitt and Metcalfe (2016) fall (between −0.4 and −0.6) |
| Supply elasticity η | 0, 0.5, 1.2 | 1.2 is the order of the intertemporal substitution elasticity of Uber drivers in Angrist, Caldwell and Hall (2021) |
| Supply-response lag τ | 0.5, 2, 8 hours | Assumed; from within-shift response to day-level response |
| Discount | 10%, funded by the platform | Fixed |
| Baseline utilization | 0.5 (0.4 and 0.6 as supplementary cells) | Matched to the reported utilization |

When η = 0 the lag is irrelevant, so the grid has 21 distinct cells. Four supplementary cells at the central
values (ε = 0.6, η = 0.5, τ = 2 h) vary market tightness, pass the full price cut on to driver pay, and set the
discount to zero (an A/A run).

### 4.3 Estimand

The global treatment effect (GTE) is the ratio of expected totals over the 14-day window when every rider receives
the incentive and when no rider does, minus one. It is computed from 40 paired runs with common demand shocks and
is a property of the assumed data-generating process.

### 4.4 Designs and estimators

All three designs analyse the same simulated 14-day window. Each replication draws one demand-shock path, which
all designs share.

- **Rider-level randomization.** Half of the riders are treated in every zone and period. The estimate is the
  ratio of completed trips per rider in the two arms; the standard error treats arm totals as Poisson counts.
- **Geographic cluster randomization.** Half of the *K* ∈ {6, 24, 72} flow-based clusters are treated for the whole
  window. The estimate is a ratio estimator normalised by each cluster's status-quo baseline. The standard error is
  a linearized Neyman variance over clusters, with t intervals on *K* − 2 degrees of freedom.
- **Switchback.** The whole market switches between arms on the minimax-optimal design of Bojinov, Simchi-Levi and
  Zhao (2023) for *m* ∈ {1, 2, 4} hours: fair coins at periods 1, 2*m*+1, 3*m*+1, …, so that the first and last
  blocks last 2*m*. The estimate is their Horvitz–Thompson estimator of the lag-*p* effect, applied to the
  residual from the status-quo baseline and divided by the estimated control mean. Two analyses are reported:
  *p* = 0, which ignores carryover, and *p* = *m*, with the conservative variance estimator of their
  Corollary 1. For *p* = 0 each block is an independent unit and the variance bound is 4 Σ_b *Y*_b² / *T*².

For each design the study reports bias relative to the GTE, standard deviation and RMSE across replications, the
coverage of the GTE by nominal 95% intervals, and the rate of rejecting a zero effect at the 5% level. The
rejection rate equals power only when the design is unbiased. A biased design rejects for the wrong reason.

## 5. Results

All results are from simulations of an assumed market. The tables report completed trips unless stated
otherwise; `results/tables.md` holds every table, and `results/summary.csv` holds every design, cell and outcome.
With 300 replications, the Monte Carlo standard error of a reported bias is the reported SD divided by 17.3. It is
below 0.03 percentage points for the rider-level and cluster designs and 0.05 to 0.24 percentage points for the
switchbacks.

### 5.1 The global effect

The global effect of the discount on completed trips ranges from 2.85% (ε = 0.3, η = 0) to 10.47% (ε = 1.0,
η = 1.2). It is smaller than the demand response alone (a 3.2%, 6.5% and 11.1% rise in requests for the three
elasticities) because the extra requests meet a fixed pool of idle drivers and some go unserved. A supply response
recovers part of the gap. Moving η from 0 to 1.2 adds 0.19, 0.44 and 0.85 percentage points for the three demand
elasticities. Rider-paid gross bookings fall by 4.66% at the central values because the price cut outweighs the
extra trips.

### 5.2 Central assumptions (ε = 0.6, η = 0.5, τ = 2 h): global effect +6.00% on completed trips

| Design | Mean estimate (%) | Bias (pp) | Relative bias (%) | SD (pp) | RMSE (pp) | Coverage | Rejection rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rider-level | 6.52 | +0.53 | +9 | 0.08 | 0.53 | 0.00 | 1.00 |
| Cluster, K=72 | 5.99 | -0.01 | -0 | 0.37 | 0.37 | 0.95 | 1.00 |
| Cluster, K=24 | 5.66 | -0.34 | -6 | 0.35 | 0.49 | 0.89 | 1.00 |
| Cluster, K=6 | 5.59 | -0.41 | -7 | 0.41 | 0.58 | 0.83 | 1.00 |
| Switchback 1 h, lag 0 | 5.87 | -0.13 | -2 | 0.94 | 0.95 | 0.94 | 1.00 |
| Switchback 1 h, lag 1 h | 5.90 | -0.10 | -2 | 1.85 | 1.85 | 0.94 | 0.91 |
| Switchback 2 h, lag 0 | 5.79 | -0.21 | -4 | 1.19 | 1.21 | 0.95 | 1.00 |
| Switchback 2 h, lag 2 h | 5.74 | -0.26 | -4 | 2.30 | 2.31 | 0.97 | 0.67 |
| Switchback 4 h, lag 0 | 5.87 | -0.13 | -2 | 1.70 | 1.70 | 0.94 | 0.94 |
| Switchback 4 h, lag 4 h | 5.91 | -0.09 | -2 | 3.26 | 3.25 | 0.96 | 0.45 |

![Estimates at the central assumptions](figures/fig1_central_estimates.png)

*Figure 1. Mean and central 95% of 300 estimates per design; dashed line: global effect.*

Gross bookings, global effect −4.66%:

| Design | Mean estimate (%) | Bias (pp) | Relative bias (%) | SD (pp) | RMSE (pp) | Coverage | Rejection rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rider-level | -4.13 | +0.53 | -11 | 0.08 | 0.53 | 0.00 | 1.00 |
| Cluster, K=72 | -4.71 | -0.05 | +1 | 0.37 | 0.37 | 0.92 | 1.00 |
| Cluster, K=24 | -5.02 | -0.37 | +8 | 0.35 | 0.51 | 0.85 | 1.00 |
| Cluster, K=6 | -5.02 | -0.36 | +8 | 0.40 | 0.54 | 0.80 | 1.00 |
| Switchback 1 h, lag 0 | -4.76 | -0.11 | +2 | 0.81 | 0.81 | 0.96 | 1.00 |
| Switchback 1 h, lag 1 h | -4.60 | +0.05 | -1 | 1.58 | 1.58 | 0.97 | 0.82 |
| Switchback 2 h, lag 0 | -4.81 | -0.15 | +3 | 1.07 | 1.08 | 0.98 | 0.99 |
| Switchback 2 h, lag 2 h | -4.72 | -0.06 | +1 | 2.12 | 2.12 | 0.97 | 0.56 |
| Switchback 4 h, lag 0 | -4.87 | -0.21 | +5 | 1.54 | 1.56 | 0.96 | 0.88 |
| Switchback 4 h, lag 4 h | -5.03 | -0.38 | +8 | 2.85 | 2.87 | 0.98 | 0.33 |

### 5.3 Across the grid

Relative bias (% of the global effect):

| eps | eta | tau (h) | GTE (%) | Rider-level | Cluster, K=72 | Cluster, K=6 | Switchback 1 h, lag 1 h | Switchback 2 h, lag 2 h | Switchback 4 h, lag 4 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.0 | - | 2.85 | +13 | +4 | -4 | -0 | -7 | -6 |
| 0.3 | 0.5 | 0.5 | 2.97 | +8 | -0 | -7 | -0 | -7 | -6 |
| 0.3 | 0.5 | 2.0 | 2.97 | +8 | -0 | -7 | -1 | -7 | -6 |
| 0.3 | 0.5 | 8.0 | 2.97 | +8 | -0 | -7 | -3 | -9 | -7 |
| 0.3 | 1.2 | 0.5 | 3.05 | +5 | -2 | -9 | -1 | -7 | -6 |
| 0.3 | 1.2 | 2.0 | 3.04 | +6 | -2 | -9 | -1 | -7 | -6 |
| 0.3 | 1.2 | 8.0 | 3.04 | +6 | -2 | -9 | -4 | -9 | -7 |
| 0.6 | 0.0 | - | 5.73 | +14 | +4 | -3 | -1 | -4 | -1 |
| 0.6 | 0.5 | 0.5 | 6.00 | +9 | -0 | -7 | -1 | -4 | -1 |
| 0.6 | 0.5 | 2.0 | 6.00 | +9 | -0 | -7 | -2 | -4 | -2 |
| 0.6 | 0.5 | 8.0 | 6.00 | +9 | -0 | -7 | -4 | -6 | -3 |
| 0.6 | 1.2 | 0.5 | 6.17 | +6 | -3 | -9 | -1 | -4 | -1 |
| 0.6 | 1.2 | 2.0 | 6.17 | +6 | -3 | -9 | -2 | -4 | -1 |
| 0.6 | 1.2 | 8.0 | 6.17 | +6 | -3 | -9 | -5 | -7 | -3 |
| 1.0 | 0.0 | - | 9.61 | +16 | +5 | -4 | -1 | -3 | +0 |
| 1.0 | 0.5 | 0.5 | 10.14 | +10 | -0 | -7 | -1 | -3 | +0 |
| 1.0 | 0.5 | 2.0 | 10.14 | +10 | -0 | -7 | -2 | -3 | +0 |
| 1.0 | 0.5 | 8.0 | 10.14 | +10 | -0 | -7 | -4 | -5 | -1 |
| 1.0 | 1.2 | 0.5 | 10.47 | +6 | -3 | -9 | -1 | -3 | +0 |
| 1.0 | 1.2 | 2.0 | 10.47 | +6 | -3 | -10 | -2 | -3 | +0 |
| 1.0 | 1.2 | 8.0 | 10.46 | +6 | -3 | -9 | -5 | -6 | -1 |

Coverage of the global effect by nominal 95% intervals:

| eps | eta | tau (h) | Rider-level | Cluster, K=72 | Cluster, K=6 | Switchback 1 h, lag 1 h | Switchback 2 h, lag 2 h | Switchback 4 h, lag 4 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.0 | - | 0.00 | 0.93 | 0.88 | 0.94 | 0.98 | 0.97 |
| 0.3 | 0.5 | 0.5 | 0.08 | 0.94 | 0.88 | 0.94 | 0.98 | 0.96 |
| 0.3 | 0.5 | 2.0 | 0.08 | 0.93 | 0.88 | 0.94 | 0.98 | 0.97 |
| 0.3 | 0.5 | 8.0 | 0.07 | 0.93 | 0.88 | 0.94 | 0.98 | 0.96 |
| 0.3 | 1.2 | 0.5 | 0.34 | 0.93 | 0.84 | 0.94 | 0.98 | 0.96 |
| 0.3 | 1.2 | 2.0 | 0.32 | 0.93 | 0.85 | 0.94 | 0.98 | 0.96 |
| 0.3 | 1.2 | 8.0 | 0.32 | 0.93 | 0.84 | 0.94 | 0.98 | 0.96 |
| 0.6 | 0.0 | - | 0.00 | 0.86 | 0.88 | 0.94 | 0.97 | 0.96 |
| 0.6 | 0.5 | 0.5 | 0.00 | 0.95 | 0.83 | 0.94 | 0.97 | 0.96 |
| 0.6 | 0.5 | 2.0 | 0.00 | 0.95 | 0.83 | 0.94 | 0.97 | 0.96 |
| 0.6 | 0.5 | 8.0 | 0.00 | 0.95 | 0.83 | 0.93 | 0.97 | 0.96 |
| 0.6 | 1.2 | 0.5 | 0.00 | 0.91 | 0.77 | 0.94 | 0.97 | 0.96 |
| 0.6 | 1.2 | 2.0 | 0.00 | 0.90 | 0.77 | 0.93 | 0.97 | 0.96 |
| 0.6 | 1.2 | 8.0 | 0.00 | 0.91 | 0.77 | 0.93 | 0.97 | 0.96 |
| 1.0 | 0.0 | - | 0.00 | 0.76 | 0.86 | 0.94 | 0.97 | 0.96 |
| 1.0 | 0.5 | 0.5 | 0.00 | 0.94 | 0.75 | 0.94 | 0.97 | 0.96 |
| 1.0 | 0.5 | 2.0 | 0.00 | 0.94 | 0.75 | 0.94 | 0.97 | 0.96 |
| 1.0 | 0.5 | 8.0 | 0.00 | 0.94 | 0.74 | 0.93 | 0.96 | 0.96 |
| 1.0 | 1.2 | 0.5 | 0.00 | 0.85 | 0.63 | 0.94 | 0.97 | 0.96 |
| 1.0 | 1.2 | 2.0 | 0.00 | 0.86 | 0.62 | 0.94 | 0.97 | 0.96 |
| 1.0 | 1.2 | 8.0 | 0.00 | 0.85 | 0.62 | 0.92 | 0.95 | 0.96 |

![Bias against supply lag](figures/fig2_bias_vs_supply_lag.png)

*Figure 2. Relative bias against the supply-response lag at ε = 0.6.*

**Rider-level randomization** overstates the global effect in all 21 cells, by 0.17 to 1.49 percentage points or
5% to 16% of the effect. Treated and control riders in a zone share the same idle drivers. The contrast between
them recovers the full demand response (6.52% at ε = 0.6), while in the market as a whole part of that demand goes
unserved. The bias is largest when supply cannot respond (13% to 16% at η = 0). A supply response raises the
global effect without changing the contrast, which narrows the gap. The rider-level standard error (0.08
percentage points) is a fraction of the bias, so coverage is below 0.01 in 15 of 21 cells and at most 0.34.

**Cluster randomization** is biased by −3% to +5% with 72 clusters, −8% to −2% with 24, and −10% to −3% with 6.
Coverage falls to 0.62 for six clusters at high elasticities. Two features cause this, both visible in the grid:

- A cluster experiment exposes only half the market to treatment, so drivers respond to half the change in
  earnings. The extra drivers spread over both arms. This understates the supply component of the effect, and the
  bias of every cluster size falls by five to eight percentage points of the effect as η rises from 0 to 1.2.
- With three clusters per arm the t interval on four degrees of freedom is too narrow for between-cluster
  heterogeneity: the A/A run rejects a true zero effect in 12% of replications (Section 5.5).

### 5.4 Mechanisms behind the cluster bias

The sign of the cluster bias depends on how freely drivers move across cluster boundaries. A noise-free
decomposition averages 20 random assignments per cluster size and switches off the two cross-boundary channels in
turn (`scripts/05_cluster_mechanisms.py`). It reports relative bias in %:

| Model | η | K = 6 | K = 24 | K = 72 |
|---|---:|---:|---:|---:|
| Full model | 0 | −3 | −3 | +2 |
| No repositioning | 0 | −10 | −10 | −0 |
| No cross-zone matching | 0 | −11 | −13 | −5 |
| Neither | 0 | −36 | −49 | −56 |
| Full model | 1.2 | −9 | −8 | −4 |
| No repositioning | 1.2 | −18 | −18 | −9 |
| No cross-zone matching | 1.2 | −23 | −24 | −17 |
| Neither | 1.2 | −46 | −57 | −63 |

Without repositioning and cross-zone matching, the cluster design understates the effect by a third to almost
two thirds. The extra trips in treated clusters carry drivers to drop-off points in control clusters, so
treatment drains supply from treated areas and feeds control areas. The drain grows as clusters shrink and more
trips cross boundaries (26.6% of trips leave their cluster at K = 6, 79.4% at K = 72). Repositioning toward unmet
demand and dispatch across zone boundaries pull drivers back toward treated clusters and offset most of the drain.
The near-zero bias of the 72-cluster design under the central assumptions is therefore a cancellation of two large
spillovers, not an absence of interference. A market with less driver mobility than assumed here would show a large
negative bias.

### 5.5 Switchbacks

The switchback designs are biased by −9% to +0.4% of the effect across the grid, and their intervals cover the
global effect in 91% to 98% of replications. The relative biases at ε = 0.3 have Monte Carlo standard errors of
up to about 4.5 percentage points of the effect, so differences of this size between block lengths are not
distinguishable from simulation noise. Slower supply responses bias the switchbacks downward: at η = 1.2 and
ε = 0.6, moving τ from 0.5 to 8 hours moves the relative bias of the one-hour lag-*m* analysis from −1% to −5%.
Each block is too short for drivers to finish adjusting, and the adjustment carries into the next block (Figure 4).
The effect stays small because the supply response is a small share of the global effect in this calibration.
Mechanical carryover from trips in progress ends within the 21-minute median busy time, inside the shortest block.

![Carryover paths](figures/fig4_carryover_paths.png)

*Figure 4. Active drivers relative to global control under a two-hour switchback, noise-free, η = 1.2.*

The cost is precision. The whole market is one unit observed over 2,016 periods, and the hour-to-hour demand shock
(standard deviation 0.055, autocorrelation 0.74 per hour) enters both arms one block at a time. The standard
deviation of the estimate is 0.8 to 4.1 percentage points, against 0.3 to 0.6 for cluster designs. The lag-*m*
estimator discards every period whose window spans a switch to the other arm, which doubles the standard deviation.
At the central assumptions the rejection rate of a zero effect is 0.91, 0.67 and 0.45 for blocks of one, two and
four hours with the lag-*m* analysis, and 1.00, 1.00 and 0.94 with the lag-0 analysis. Here the lag-0 analysis has
nearly the same bias, because carryover beyond one block is small in this calibration. Bojinov, Simchi-Levi and Zhao
(2023) show the lag-0 analysis is biased when carryover exceeds the block, and the simulated carryover is too short
to show it.

![Bias against standard deviation](figures/fig3_bias_vs_sd.png)

*Figure 3. Bias and standard deviation at the central assumptions.*

### 5.6 Supplementary cells

| Cell | Global effect | Design | Mean estimate (%) | Bias (pp) | Relative bias (%) | SD (pp) | RMSE (pp) | Coverage | Rejection rate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Looser market (utilization 0.4) | 6.29% | Rider-level | 6.52 | +0.23 | +4 | 0.08 | 0.25 | 0.13 | 1.00 |
| Looser market (utilization 0.4) | 6.29% | Cluster, K=72 | 6.28 | -0.01 | -0 | 0.38 | 0.38 | 0.93 | 1.00 |
| Looser market (utilization 0.4) | 6.29% | Cluster, K=6 | 6.08 | -0.21 | -3 | 0.42 | 0.47 | 0.89 | 1.00 |
| Looser market (utilization 0.4) | 6.29% | Switchback 1 h, lag 1 h | 6.20 | -0.10 | -2 | 1.94 | 1.94 | 0.94 | 0.90 |
| Looser market (utilization 0.4) | 6.29% | Switchback 4 h, lag 4 h | 6.19 | -0.10 | -2 | 3.43 | 3.42 | 0.96 | 0.44 |
| Tighter market (utilization 0.6) | 5.45% | Rider-level | 6.52 | +1.08 | +20 | 0.08 | 1.08 | 0.00 | 1.00 |
| Tighter market (utilization 0.6) | 5.45% | Cluster, K=72 | 5.52 | +0.07 | +1 | 0.36 | 0.37 | 0.92 | 1.00 |
| Tighter market (utilization 0.6) | 5.45% | Cluster, K=6 | 4.78 | -0.67 | -12 | 0.50 | 0.84 | 0.68 | 1.00 |
| Tighter market (utilization 0.6) | 5.45% | Switchback 1 h, lag 1 h | 5.29 | -0.16 | -3 | 1.66 | 1.67 | 0.94 | 0.91 |
| Tighter market (utilization 0.6) | 5.45% | Switchback 4 h, lag 4 h | 5.37 | -0.07 | -1 | 2.95 | 2.94 | 0.96 | 0.45 |
| Price cut passed to driver pay | 5.48% | Rider-level | 6.52 | +1.05 | +19 | 0.08 | 1.05 | 0.00 | 1.00 |
| Price cut passed to driver pay | 5.48% | Cluster, K=72 | 5.95 | +0.47 | +9 | 0.38 | 0.61 | 0.71 | 1.00 |
| Price cut passed to driver pay | 5.48% | Cluster, K=6 | 5.47 | -0.01 | -0 | 0.48 | 0.48 | 0.90 | 1.00 |
| Price cut passed to driver pay | 5.48% | Switchback 1 h, lag 1 h | 5.50 | +0.03 | +0 | 1.80 | 1.80 | 0.94 | 0.89 |
| Price cut passed to driver pay | 5.48% | Switchback 4 h, lag 4 h | 5.39 | -0.09 | -2 | 3.17 | 3.17 | 0.96 | 0.41 |
| A/A (no discount) | 0.00% | Rider-level | 0.00 | +0.00 | n/a | 0.06 | 0.06 | 0.97 | 0.03 |
| A/A (no discount) | 0.00% | Cluster, K=72 | 0.01 | +0.01 | n/a | 0.33 | 0.33 | 0.94 | 0.06 |
| A/A (no discount) | 0.00% | Cluster, K=6 | -0.04 | -0.04 | n/a | 0.35 | 0.35 | 0.88 | 0.12 |
| A/A (no discount) | 0.00% | Switchback 1 h, lag 1 h | 0.02 | +0.02 | n/a | 1.54 | 1.54 | 0.94 | 0.06 |
| A/A (no discount) | 0.00% | Switchback 4 h, lag 4 h | -0.28 | -0.28 | n/a | 2.75 | 2.76 | 0.97 | 0.03 |

**Tightness.** Market tightness scales the rider-level bias: +4% of the effect when idle drivers are plentiful
(simulated utilization 0.49), +9% at the central value (0.60) and +20% when they are scarce (0.70).

**Price cut.** When the price cut is passed on to driver pay, drivers earn less per trip and supply contracts. The
global effect falls to 5.48% and the rider-level bias rises to +19%. The 72-cluster design now overstates the
effect (+9%), so the sign of its bias also depends on how the treatment reaches drivers.

**A/A run.** With no discount every design is centred on zero. The rider-level, 24- and 72-cluster and all
switchback analyses reject a zero effect in 3% to 8% of replications. The six-cluster design rejects in 12%.

## 6. Discussion

The results answer the question in three parts. Rider-level experiments misestimate the global effect whenever idle
drivers are scarce enough that treated and control riders compete for them. The error is always upward for a demand
stimulus, grows with market tightness and demand elasticity, and is concealed by a standard error several times
smaller than the bias. This is the test-control interference of Blake and Coey (2014) and the demand-side bias
analysed by Johari, Li, Liskovich and Weintraub (2022), here in a spatial market calibrated to trip records.

Geographic cluster experiments misestimate the effect when drivers cross cluster boundaries in a direction tied to
treatment. In a ride-hailing market the trips themselves move drivers between clusters, so the share of trips that
stay within a cluster is the main determinant. With the cluster sizes available in New York City (73% of trips
within cluster at K = 6), clusters large enough to contain most trips leave too few units for reliable intervals.
The bias-variance trade-off documented for graph cluster randomization (Ugander, Karrer, Backstrom and Kleinberg,
2013) and for Airbnb pricing (Holtz, Lobel, Lobel, Liskovich and Aral, 2025) is sharper here: the bias depends on
an unmeasured quantity, driver mobility, that can make it change sign.

Switchback experiments misestimate the effect when carryover lasts longer than the block. Under the calibrated busy
times the mechanical carryover lasts well under an hour, and the assumed supply response accounts for less than a
tenth of the global effect. Switchbacks are therefore close to unbiased throughout the grid. They pay for this with
a standard deviation 2.5 to 9 times that of a cluster design at the central assumptions, which leaves the carryover-robust analysis
underpowered for a 6% effect over two weeks once blocks exceed two hours. Bojinov, Simchi-Levi and Zhao (2023)
derive the design for a known carryover order. In this market the order is short for trip dynamics and long for
labour supply. A design tuned to the first carries a small bias from the second. A design tuned to the second
(eight-hour blocks) would leave about 40 independent blocks in two weeks.

For the policy studied here, an incentive whose effect runs mainly through rider demand, the switchback's bias stays
small under every assumed driver behaviour, at a large cost in precision. A cluster design is far more precise, but
its bias rests on assumed driver mobility. A rider-level experiment serves only as an upper bound. These conclusions depend on the assumed elasticities,
matching frictions and driver mobility, not on the trip records.

## 7. Limitations

- **Simulation.** Every effect, bias and coverage figure comes from an assumed data-generating process. The trip
  records fix the timing, geography and noise of demand and the duration of trips; they contain no information on
  rider price responses, unfilled requests, idle drivers or driver responses to earnings. No experiment on any
  platform was designed, run or analysed.
- **One market and one month.** Both high-volume platforms are pooled into one market, and seasonality beyond
  October 2024 is not represented.
- **Simplified dynamics.** Drivers are continuous flows; repositioning is instantaneous within the neighbour
  radius; pickup times do not lengthen when idle drivers are scarce; riders whose request is not matched leave
  rather than retry; the supply response is city-wide with one time constant.
- **Idealized baseline.** The status-quo baseline used to normalize cluster outcomes and to residualize switchback
  outcomes is the expected path of the simulated market under control, a best case for a forecast built from
  pre-period data. It affects variance, not bias.
- **Scope of designs.** Two-sided and multiple randomization designs (Bajari et al., 2021), cluster-by-time
  switchbacks, bias-correcting estimators and adaptive designs are not evaluated.
- **Variance approximations.** The rider-level standard error treats arm totals as Poisson counts, and the cluster
  standard error is a linearized Neyman variance; both are approximate in finite samples, as the A/A results show
  for six clusters.

## 8. Reproduction

```bash
pip install -r requirements.txt
mkdir -p data/raw && curl -o data/raw/fhvhv_tripdata_2024-10.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-10.parquet
curl -o data/raw/taxi_zone_lookup.csv https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
python -I scripts/01_calibrate.py            # about 10 s
python -I -m pytest -q tests                  # 8 tests
python -I scripts/02_run_grid.py --reps 300   # about 16 min on 30 cores
python -I scripts/03_tables_figures.py
python -I scripts/04_carryover_paths.py
python -I scripts/05_cluster_mechanisms.py
```

| Path | Content |
|---|---|
| `src/interference/simulator.py` | Market simulator |
| `src/interference/designs.py` | Rider, cluster and switchback assignment, including the optimal switchback randomization points |
| `src/interference/estimators.py` | Rider ratio, cluster ratio and Horvitz–Thompson switchback estimators with variances |
| `src/interference/montecarlo.py` | Global effect, replications and summaries |
| `tests/test_simulator.py` | Reproducibility, feasibility, no-interference recovery, unbiasedness of the switchback estimator by exact enumeration |
| `results/` | Replication-level estimates, summaries, tables, global effects |
| `data/processed/` | Calibrated primitives and zone-to-cluster map |


## References

- Angrist, J. D., Caldwell, S., and Hall, J. V. (2021). Uber versus taxi: A driver's eye view. *American Economic
  Journal: Applied Economics*, 13(3), 272–308.
- Aronow, P. M., and Samii, C. (2017). Estimating average causal effects under general interference, with
  application to a social network experiment. *Annals of Applied Statistics*, 11(4), 1912–1947.
- Bajari, P., Burdick, B., Imbens, G. W., Masoero, L., McQueen, J., Richardson, T., and Rosen, I. M. (2021).
  Multiple randomization designs. arXiv:2112.13495.
- Blake, T., and Coey, D. (2014). Why marketplace experimentation is harder than it seems: The role of test-control
  interference. *Proceedings of the Fifteenth ACM Conference on Economics and Computation (EC '14)*, 567–582.
- Bojinov, I., Simchi-Levi, D., and Zhao, J. (2023). Design and analysis of switchback experiments. *Management
  Science*, 69(7), 3759–3777.
- Chamandy, N. (2016). Experimentation in a ridesharing marketplace. Lyft Engineering blog (three-part series).
- Cohen, P., Hahn, R., Hall, J., Levitt, S., and Metcalfe, R. (2016). Using big data to estimate consumer surplus:
  The case of Uber. NBER Working Paper 22627.
- Farias, V., Li, A., Peng, T., and Zheng, A. (2022). Markovian interference in experiments. *Advances in Neural
  Information Processing Systems 35*.
- Glynn, P. W., Johari, R., and Rasouli, M. (2020). Adaptive experimental design with temporal interference: A
  maximum likelihood approach. *Advances in Neural Information Processing Systems 33*.
- Holtz, D., Lobel, F., Lobel, R., Liskovich, I., and Aral, S. (2025). Reducing interference bias in online
  marketplace experiments using cluster randomization: Evidence from a pricing meta-experiment on Airbnb.
  *Management Science*, 71(1), 390–406.
- Hu, Y., and Wager, S. (2022). Switchback experiments under geometric mixing. arXiv:2209.00197.
- Johari, R., Li, H., Liskovich, I., and Weintraub, G. Y. (2022). Experimental design in two-sided platforms: An
  analysis of bias. *Management Science*, 68(10), 7069–7089.
- Kastelman, D., and Ramesh, R. (2018). Switchback tests and randomized experimentation under network effects at
  DoorDash. DoorDash Engineering blog, 13 February 2018.
- Li, S., Johari, R., Kuang, X., and Wager, S. (2026). Experimenting under stochastic congestion. *Management
  Science* (online first); arXiv:2302.12093.
- New York City Taxi and Limousine Commission. TLC Trip Record Data, High Volume For-Hire Vehicle trip records,
  October 2024. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Parrott, J. A., and Reich, M. (2018). An earnings standard for New York City's app-based drivers. Report for the
  New York City Taxi and Limousine Commission, The New School and UC Berkeley.
- Ugander, J., Karrer, B., Backstrom, L., and Kleinberg, J. (2013). Graph cluster randomization: Network exposure
  to multiple universes. *Proceedings of the 19th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*,
  329–337.
- Wager, S., and Xu, K. (2021). Experimenting in equilibrium. *Management Science*, 67(11), 6694–6715.
