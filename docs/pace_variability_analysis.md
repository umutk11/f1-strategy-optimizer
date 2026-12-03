# Pace Variability: the Time Structure of a Driver's Deviation

Purpose: decide how a driver's lap times wander around the clean-air pace model in the simulator, and replace the race-long pace offset (`NoiseModel.pace_offset_std` = 0.33 s/lap, Monza 2024) with a process measured on many races. Code: `src/pace_variability.py` (`python -m src.pace_variability` prints every table below and writes `config/pace_variability.json`). The simulator uses it from Phase 6c (section 7).

## 1. Data and the in-sample trap

- **Laps.** `data/processed/pit_laps_2023_2024.csv.gz` (OpenF1, 2023–2024). Clean-air laps as in `overtake_data.clean_air_laps`: green or local-yellow racing laps, no lap 1 or restart lap, no in/out laps, no wet laps, dry compounds, no car within 3.0 s ahead, within 107% of the race median. Laps more than 2.0 s from the fit (1.2%: mistakes, lifts, yellows) are dropped, because a few of them would set a Gaussian likelihood. That leaves **17,844 laps in 45 races and 747 driver-race series** (at least 5 laps).
- **Residual.** For each race, `overtake_data.fit_race_pace`: driver + compound + compound degradation × tyre life + lap slope (fuel and track), fitted on these laps. The residual is lap time minus this fit.
- **The trap.** The driver term is the driver's race mean, so in-sample residuals average zero per driver. Any part of the deviation that is constant over the race, and most of a slow drift, is absorbed. Window sums of in-sample residuals then look far too calm. On the same forecast windows as §3 (rms of the summed error, s):

  | Window | 5 laps | 8 | 15 | 25 | rest of race |
  |---|---|---|---|---|---|
  | Honest (pace from the laps before the origin) | 1.66 | 2.38 | 3.95 | 5.66 | 6.39 |
  | In-sample residual sum | 1.31 | 1.72 | 2.36 | 2.67 | 2.53 |

  Two honest tools are used instead:
  1. **REML** (restricted likelihood). Each series' mean is integrated out of the Gaussian likelihood, so the fit uses only differences between a driver's laps. A race-constant offset is not identifiable this way, by construction.
  2. **Rolling-origin forecast windows.** The driver's pace is the mean of its clean laps up to an origin (every 5 laps from lap 10, at least 8 training laps). The error is the summed residual over the next 5, 8, 15 or 25 clean laps, or over the rest of the race. With weights `a = 1[window] − n_window/n_train × 1[train]`, the error is `a·r` and its variance under a process is `aᵀCa`. This counts the error of the estimated pace too, which `estimate_pace_offset_std` did not. A race-constant offset cancels in `a`. The processes are fitted on one season and scored on the other (2023 ↔ 2024).

## 2. Candidate processes

All candidates have AR(1) lap noise (`lap_std`, `lap_autocorrelation`). The slow parts:

| Name | Extra component | Covariance added |
|---|---|---|
| `constant` | (a) a race-constant offset, the current model | `n² κ²` on an n-lap window, κ from 8-lap windows as in `estimate_pace_offset_std` |
| `stint` | (b) independent offset per stint | `σ_s²` if same stint |
| `ou` | (c) Ornstein–Uhlenbeck drift | `τ² exp(−Δlap / L)` |
| `random_walk` | (d) random walk from lap 0 | `q min(lap, lap')` |
| `driver_slope` | (e) the driver's own degradation slope, held for the race | `σ_b² × tyre_life × tyre_life'` |
| `stint_slope` | (e') the same, redrawn per stint | as (e), same stint only |
| `ou_driver_slope`, `ou_stint_slope` | combinations | sums |

`ou` + stint offset and `ou` + random walk were also fitted. Both extra terms went to zero, so they are not listed.

## 3. Results

### 3.1 REML fit on all 45 races

| Process | lap std (s) | lap AR(1) | slow part | log-lik | AIC |
|---|---|---|---|---|---|
| `lap_only` | 0.498 | 0.564 | — | −10194.9 | 20393.8 |
| `stint` | 0.496 | 0.561 | σ_s 0.059 s | −10194.5 | 20395.0 |
| `random_walk` | 0.453 | 0.482 | step 0.070 s/√lap | −10156.8 | 20319.6 |
| `stint_slope` | 0.481 | 0.534 | σ_b 0.0089 s/lap per lap | −10169.3 | 20344.7 |
| **`driver_slope`** | **0.481** | **0.534** | **σ_b 0.0136 s/lap per lap** | −10152.5 | 20311.0 |
| `ou` | 0.290 | 0.126 | τ 0.422 s, L 4.4 laps | −10067.4 | 20142.7 |
| `ou_stint_slope` | 0.286 | 0.116 | τ 0.415, L 4.1, σ_b 0.0062 | −10062.3 | 20134.7 |
| `ou_driver_slope` | 0.289 | 0.120 | τ 0.406, L 4.1, σ_b 0.0124 | −10042.3 | 20094.6 |

By the in-race likelihood, the deviation has a fast part and a part that lasts about 4 laps (OU), plus a driver-specific degradation slope. A stint offset is close to zero: **new tyres do not reset the driver's level**. The degradation slope is better as a driver effect held over the race than as one redrawn per stint (log-lik −10152.5 vs −10169.3).

**Semivariogram** (half the mean squared difference of two laps of the same driver-race, s²; a driver constant drops out):

| Laps apart | 1 | 2 | 3 | 5 | 8 | 13 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|
| Measured | 0.101 | 0.129 | 0.155 | 0.184 | 0.206 | 0.236 | 0.228 | 0.222 |
| `lap_only` | 0.108 | 0.169 | 0.203 | 0.233 | 0.245 | 0.247 | 0.248 | 0.248 |
| `ou` | 0.110 | 0.148 | 0.172 | 0.205 | 0.233 | 0.253 | 0.260 | 0.262 |
| `driver_slope` | 0.108 | 0.166 | 0.198 | 0.226 | 0.239 | 0.246 | 0.249 | 0.251 |

The OU shape fits the climb over 2–8 laps best, which is where the REML gain comes from. But the measured curve is flat at about 0.22–0.24 s² from 10 laps on, below every model, and OU has the highest plateau. A window total depends on the integrated covariance, so the plateau matters more for the simulator than the shape at 2–5 laps.

### 3.2 Forecast windows (fit on one season, score the other)

Mean log predictive density per window (higher is better), share of the 80% intervals that hold the real error, and rms of the z-score (1 = calibrated, < 1 = too wide):

| Process | 5 laps | 8 laps | 15 laps | 25 laps | rest of race |
|---|---|---|---|---|---|
| windows | 2262 | 2292 | 1816 | 1307 | 1849 |
| `constant` (current approach) | −1.914 / 84.1% / 0.96 | −2.251 / 82.9% / 0.99 | −2.753 / 80.7% / 1.03 | −3.125 / 81.9% / 1.03 | −3.136 / 80.3% / 1.04 |
| `lap_only` | −1.914 / 84.1% / 0.96 | −2.251 / 82.9% / 0.99 | −2.753 / 80.7% / 1.03 | −3.125 / 81.9% / 1.03 | −3.136 / 80.3% / 1.04 |
| `stint` | −1.918 / 84.3% / 0.96 | −2.257 / 83.1% / 0.99 | −2.763 / 81.0% / 1.02 | −3.139 / 82.6% / 1.02 | −3.150 / 81.1% / 1.03 |
| `random_walk` | −1.921 / 85.5% / 0.92 | −2.261 / 85.8% / 0.93 | −2.775 / 86.3% / 0.89 | −3.170 / 88.8% / 0.82 | −3.194 / 88.7% / 0.83 |
| `ou` | −1.920 / 85.3% / 0.91 | −2.259 / 86.4% / 0.91 | −2.766 / 86.6% / 0.89 | −3.145 / 87.7% / 0.86 | −3.152 / 86.3% / 0.87 |
| `stint_slope` | −1.914 / 84.4% / 0.94 | −2.250 / 83.7% / 0.97 | −2.750 / 82.9% / 0.97 | −3.122 / 84.6% / 0.93 | −3.138 / 84.1% / 0.93 |
| **`driver_slope`** | **−1.907** / 84.7% / 0.94 | **−2.241** / 83.9% / 0.96 | **−2.737** / 82.1% / 0.98 | **−3.103** / 83.1% / 0.96 | **−3.121** / 82.6% / 0.96 |
| `ou_driver_slope` | −1.917 / 86.1% / 0.89 | −2.255 / 87.4% / 0.89 | −2.760 / 86.7% / 0.86 | −3.137 / 88.4% / 0.83 | −3.151 / 87.7% / 0.83 |

- **`driver_slope` has the best log score at every horizon**, and its z-scores are within 6% of 1 at all of them. Coverage is 82–85% for a nominal 80%, so it is slightly wide, about as much as the plain AR(1) model is at 5–8 laps.
- **OU and random walk are too wide at every horizon** (86–89% coverage, z 0.82–0.91), and it gets worse with the horizon. The 4-lap OU part that REML likes does not carry over to window totals, so it is not used.
- **The race-constant offset is not supported by 45 races.** With the current estimator (8-lap excess over AR(1) noise, now with the error of the estimated pace counted), the fitted offset is 0.013 s/lap (fit on 2024) and 0.000 s/lap (fit on 2023), so `constant` equals `lap_only`. An extra constant on top of `driver_slope`, chosen by the window likelihood, is 0.000 s/lap. The Monza 2024 value of 0.33 s/lap came from one race, an in-sample lap autocorrelation of 0.30 (REML says 0.53, so 8-lap sums are wider than that model assumed), and no allowance for the error of the estimated pace. Its 8-lap "excess" was short-range persistence plus estimation error, not a driver offset.
- Season stability of the chosen fit: lap std 0.494 / 0.465 s, AR(1) 0.518 / 0.553, slope 0.011 / 0.017 s/lap per lap (fit without 2023 / without 2024).

### 3.3 Variance decomposition (chosen process, per lap)

| Component | Variance (s²) | Std |
|---|---|---|
| AR(1) lap noise (φ = 0.53: half-life about 1.1 laps) | 0.231 | 0.481 s |
| Driver degradation slope at tyre life 10 | 0.018 | 0.136 s |
| Driver degradation slope at tyre life 25 | 0.115 | 0.339 s |
| Stint offset (REML, not kept) | 0.003 | 0.059 s |
| Race-constant driver offset (out of sample, not kept) | 0 | 0.000–0.013 s |

Who shares it (correlation of two drivers' residuals in the same race, relative to the mean square):

| | Teammates | Other drivers |
|---|---|---|
| Same lap | 0.106 | 0.056 |
| 1 lap apart | 0.084 | 0.044 |
| 3 laps apart | 0.057 | 0.011 |
| 5-lap block means | 0.130 | 0.068 |

- About **6% of the deviation is common to the whole field** (track, wind, local yellows) and about **5–6% more is shared by teammates (the car)**. The rest, about 88%, is the driver's own. A field-wide part does not change gaps between cars. The car part is small enough to leave out, so the process is drawn independently per driver.
- **Degradation slope, per stint** (least squares on stints with at least 8 clean laps, 943 stints; the std includes sampling noise): Hard 0.041, Medium 0.052, Soft 0.051 s/lap per lap. Correlation of the slope deviations of two stints: same driver, other stint 0.031; teammate, same compound 0.028; other driver, same compound 0.005. Single-stint slopes are noisy, so these are weak. The REML comparison (driver-level slope better than per-stint, and better than none) is the stronger evidence that part of the degradation error stays with the driver for the race. There is too little evidence for a per-compound or per-car slope, so one pooled `driver_slope_std` is used.

### 3.4 Traffic

The same process fitted on all racing laps (laps behind another car kept in, 40,605 laps): lap std 0.533 s, AR(1) 0.523, slope 0.0109, against 0.481 s, 0.534 and 0.0136 on clean-air laps. Traffic adds about (0.533² − 0.481²) = 0.053 s² per lap, a quarter of the clean-air lap variance. **The simulator models traffic explicitly** (`resolve_traffic`), so it must use the clean-air values. The all-laps fit is saved only for comparison (`all_racing_laps_components`).

### 3.5 Per circuit

The time structure (AR(1) and the slope-to-lap ratio) is pooled. One REML scale factor on every std is fitted per circuit and shrunk toward 1 on the log scale with weight `laps / (laps + k)`. The shrinkage k was chosen by cross-season prediction (a scale from one season scored by the REML likelihood of the other season's race at the same circuit): k = 0 → −9912.8, 250 → −9442.5, **1000 → −9365.1**, 4000 → −9380.6, pooled only → −9400.7. So **k = 1000 laps**: a circuit scale helps, but about half of it is noise.

| Circuit | Shrunk scale | Raw | Laps |
|---|---|---|---|
| Spielberg (lowest) | 0.925 | 0.865 | 1160 |
| **Monza** | **0.978** | 0.952 | 810 |
| Monte Carlo (highest) | 1.123 | 1.300 | 798 |

Monza by season (raw): 2023 0.888 on 338 laps, 2024 0.994 on 472 laps. Monza 2023 + 2024 with its own REML fit: lap std 0.472 s, AR(1) 0.582, slope 0.0172. That is within the season-to-season spread of the pooled fit, so the shrunk pooled values are used: **Monza lap std 0.470 s, AR(1) 0.534, slope 0.0133 s/lap per lap.** All circuits are in `config/pace_variability.json` under `circuit_scale` (OpenF1 circuit names, the same as `pit_model_circuit` in `config/circuits.json`).

### 3.6 Per driver

The same scale, fitted per driver (all circuits, time structure pooled) and shrunk the same way (`choose_shrinkage(..., by="driver")`). Cross-season REML log-likelihood of the other season's laps by k: 0 → −9954.4, 250 → −9771.5, **500 → −9756.8**, 1000 → −9782.0, 4000 → −9874.8, no driver scale → −9947.9. So **k = 500 laps**, and a driver scale predicts the other season better than none (+191). A one-off check on the forecast windows (scale from one season, windows of the other) agrees: 80% coverage moves from 82.9% to 81.5% and z_rms from 0.955 to 0.999. The raw scales are stable across seasons (VER 0.76 / 0.71, NOR 0.83 / 0.82, SAR 1.33 / 1.48). Shrunk scales go from VER 0.791, SAI 0.870, PER 0.872, NOR 0.877, RUS 0.882 to BOT 1.179 and SAR 1.207. They are in `config/pace_variability.json` under `driver_scale` and multiply the circuit-scaled stds (`sample_pace_deviation(..., scale)`). This keeps the driver-specific spread that TUM uses (section 6), now measured out of sample.

## 4. Chosen process

```text
deviation[lap] = ar1[lap] + degradation_slope × tyre_life[lap]
ar1[lap]       = 0.534 × ar1[lap − 1] + innovation,   stationary std 0.481 s × circuit scale
degradation_slope ~ Normal(0, 0.0136 × circuit scale) s/lap per lap, drawn once per driver and race
```

There is no race-constant offset and no stint offset. Why:

1. It has the best out-of-sample log score at 5, 8, 15 and 25 laps and over the rest of the race, and it is close to calibrated at all of them (z 0.94–0.98). The task asked for a process that holds at every horizon, not only at 8 laps. The OU and random-walk processes do not.
2. Its slow part grows with tyre life, so it is small on fresh tyres (early in a stint and early in the race) and larger late in a long stint. That matches the measured semivariogram inside a stint and the fact that new tyres do not reset the level.
3. It is simple to sample. The slope is known only up to the tyre life, so it is applied at run time, after the pit decisions.

## 5. What it means for the simulator

Std of one car's mean deviation over a stretch of laps at Monza (s/lap). "Current" is the Monza 2024 `NoiseModel` (lap std 0.547, AR(1) 0.304, offset 0.332). "New" is the Monza parameters above:

| Stretch | Current | New | Difference of two cars, current → new |
|---|---|---|---|
| Laps 2–19 | 0.374 | 0.238 | 0.529 → 0.336 |
| Laps 2–53, stop after lap 20 | 0.348 | 0.229 | 0.492 → 0.323 |

Std of a summed n-lap total (s), the quantity `total_time_std` gives:

| n laps | 5 | 8 | 15 | 25 | race (52 laps, one stop) |
|---|---|---|---|---|---|
| Current | 2.28 | 3.34 | 5.73 | 9.08 | 18.1 |
| New | 1.63 | 2.26 | 3.61 | 6.22 | 11.9 |

- **Early in the race, the pace spread between two cars falls by about a third** (0.53 → 0.34 s/lap over laps 2–19). In Phase 6b, removing the offset alone gave 27% (from 38%) of early battles within 1 s with an attacker more than 0.3 s/lap faster (real 14%, pooled 33%), 13.6 (from 15.8) early passes and 7.8 (from 8.9) s of traffic per car. The new process should land close to that, since the slope part is small on early, fresh tyres. The lap part is a little more persistent (AR(1) 0.53 against 0.30), which the integration run should check.
- Race-time spread per car falls from 18.1 to 11.9 s. This should narrow the winner distribution and reduce reshuffling against the grid order.
- The rest of the gap to the real early-battle numbers is from lap-1 noise and Monza's slipstream (README, Phase 6b), not from the pace noise.

## 6. Literature

- **TUM race simulation** (Heilmeier, Graf, Betz, Lienkamp, *Applied Sciences* 10(12), 4229, 2020, doi 10.3390/app10124229; code: github.com/TUMFTM/race-simulation). Lap-time variability is an independent Gaussian draw on every lap, `random.gauss(0, t_lap_var_sigma)`, with a **driver-specific sigma** (`pars_mcs.ini`, for example 0.46 s for Hamilton and Vettel, 0.53 s for Leclerc, 0.60 s for Norris, 0.63 s for an unknown driver). The start performance is a separate Gaussian per driver (mean and sigma about 0.1–0.25 s), and pit-stop variability is a team-specific Fisk (log-logistic) distribution. There is no race-level pace offset and no lap-to-lap correlation. Our lap std (0.48 s) is in the same range. Our finding that laps are correlated (AR(1) 0.53), and that independent laps give 80% intervals for multi-lap totals that are far too narrow (`pace_validation`), is the main difference.
- **Bekker and Lotz** (2009), "Planning Formula One race strategies using discrete-event simulation", *J. Oper. Res. Soc.* 60, 952–961: the first strategy simulator, sector-based, with random car failures, passing and pit stops. Their lap-time noise model could not be checked from the available sources.
- **Bell, Smith, Sabel and Jones** (2016), "Formula for success: multilevel modelling of Formula One driver and constructor performance, 1950–2014", *J. Quant. Anal. Sports* 12(2): on race results, team effects outweigh driver effects. Here, inside a race and around a fitted per-driver pace, the deviation is mostly the driver's own, and teammates share only about 5%. The two results measure different things: car speed is in the pace model, not in the noise.

## 7. Integration (Phase 6c)

- `race_simulator.build_setup` loads `circuit_params(load_params(), circuit["pit_model_circuit"])` (Monza: lap std 0.470, AR(1) 0.534, slope 0.0133) and `driver_scale(params, driver)` for each car (section 3.6). The Monza 2024 `fit_noise_model` / `estimate_pace_offset_std` are no longer used by the simulator. `pace_model.sample_lap_noise` was removed. `NoiseModel`, `estimate_pace_offset_std` and `total_time_std` remain for the legacy rows of `pace_validation` and the comparison in section 5.
- `simulate_race` draws `sample_pace_deviation(components, total_laps, rng, scale)` per driver. `raw_lap_time` adds `deviation.at(lap_number, tyre_life)` with the tyre life that `predict_lap_time` uses on that lap (the old set on an out-lap). Lap 1 keeps the start model.
- **The draw is centred on its race mean** (`centred_deviation`: `noise.mean() + degradation_slope × mean tyre life`, the mean `TyreLife` of the race's clean laps, 13.4 at Monza 2024). The integration note proposed keeping that mean as the driver's `form` in the expected lap. But the simulator's pace model is fitted on the same race, so its driver term already holds the realised race mean, exactly as the per-race fit behind the battle data's `pace_advantage_s` does. A new race mean would count the race-level spread twice. With centring, the expected lap needs no form, and the pace advantage is the per-race fit's. Over 60 races the centred draw lowers the top-6 bias from +9.2 to +7.8 s and the share of early fast attackers from 32% to 25%. A forecast of a race not yet run (pace from other data) must draw the race mean, plus the error of the estimated pace (the forecast-window variance `aᵀCa`, section 1).
- `relative_lap_rank` uses lap std × √(scale_att² + scale_def²).
- `pace_validation.interval_coverage` scores `total_std(components, n, tyre_life, driver scale)` as a fourth variant. On Monza 2024 (76 windows) it gives 69.7%, against 75.0% for the legacy offset, which was measured on that race's own windows. Both count only lap noise.
- `total_std(components, n_laps, tyre_life=None, scale=1.0)` replaces `total_time_std` wherever the std of a multi-lap total is needed (strategy risk, Phase 8).
