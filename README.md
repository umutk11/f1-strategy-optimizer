# F1 Pit Strategy Optimizer

A ML-informed race strategy simulator for Formula 1.

This project explores how tyre degradation, pit-stop loss, traffic, and Safety Car scenarios affect race strategy decisions. Its goal is to simulate a full F1 grid and recommend the most effective race strategy for a target driver.

> **Project status:** Work in progress — development has started.

## Problem Statement

Pit-stop strategy is not only about choosing the fastest tyre compound. A good decision also depends on:

- Tyre degradation over a stint
- Pit-lane time loss
- Traffic after rejoining the circuit
- Gaps to the leader and the car ahead
- DRS and overtaking opportunities
- Safety Car scenarios
- Strategies used by the other cars on the grid

This project models these factors to compare possible race strategies and identify the best expected outcome.

## First Case Study: 2024 Italian Grand Prix

The first backtesting case for this project is the **2024 Italian Grand Prix at Monza**.

| Item | Value |
|---|---|
| Circuit | Monza |
| Race length | 53 laps |
| Target driver | Charles Leclerc |
| Main question | Can the simulator identify why a one-stop strategy was competitive against two-stop alternatives? |

This race is a useful first case because it provides a meaningful comparison between Ferrari's successful one-stop approach and McLaren's more conservative two-stop strategy.

## V1 Scope

The first version focuses on dry-weather race simulations.

Planned capabilities:

- Simulate a 20-car F1 grid
- Model driver and team pace
- Model Soft, Medium, and Hard tyre compounds
- Estimate tyre degradation during each stint
- Simulate pit-stop loss and pit-lane rejoin position
- Track live race order, gap to leader, and interval to the car ahead
- Apply simplified traffic, DRS, and overtaking logic
- Generate Safety Car scenarios
- Compare one-stop, two-stop, and three-stop strategies automatically
- Run Monte Carlo simulations to account for uncertainty
- Display results in a Streamlit dashboard

## Out of Scope for V1

The following features are intentionally excluded from the first version:

- Wet and intermediate tyres
- Red flags and Virtual Safety Car
- Mechanical failures and DNFs
- Team orders
- Driver mistakes
- Real-time live race strategy recommendations
- Corner-by-corner physics simulation

## Simulation Design

For each race scenario, every car has its own state:

```text
driver
team
position
lap
sector
total race time
distance completed
tyre compound
tyre age
pit-stop count
planned strategy
race status
```

The simulator updates the grid over time and calculates:

```text
predicted lap time
+ tyre degradation
+ traffic penalty
+ pit-stop loss
+ Safety Car effects
= estimated race outcome
```

The target driver's strategies are scored using expected race time and risk:

```text
strategy_score = expected_race_time + risk_weight × result_variance
```

The strategy with the lowest score is recommended.

## Data

The project uses historical Formula 1 timing data, including:

- Lap and sector times
- Tyre compounds and tyre life
- Stint information
- Pit-stop events
- Grid and finishing positions
- Track status and Safety Car periods
- Weather data when available

The primary data source will be [FastF1](https://github.com/theOehrly/Fast-F1), a Python package for accessing Formula 1 timing, telemetry, and session data.

## EDA Findings (Monza 2024)

From `notebooks/01_eda.ipynb`:

- **Clean, dry race:** no rainfall, no Safety Car, VSC or yellow-flag laps (all 1,008 laps have track status 1), and no zero, negative or unrealistic lap times. The only missing values are `PitInTime` / `PitOutTime`, which are expected to be empty outside pit laps. One driver retired (TSU); the other 19 were classified.
- **Hard-dominated race:** 686 clean Hard laps and 240 Medium laps, but only one Soft lap. Soft is therefore too small a sample to model for this race.
- **Medium was slower than Hard:** the average clean Medium lap was about 0.6 s slower than the average Hard lap (85.25 s vs 84.66 s), which supports a one-stop Medium → Hard strategy at Monza.
- **Fuel burn hides tyre degradation:** raw median lap times barely rise with tyre age, and Hard laps after 30+ laps are even faster. Lap times must be fuel-corrected before degradation can be measured.
- **Pace order:** by median clean lap, McLaren (PIA 83.47 s, NOR 83.59 s) was fastest, then VER, HAM and LEC. Leclerc won while being only the fifth fastest on median pace, but with the most consistent laps among the front-runners (std 0.63 s). This suggests that strategy and track position mattered more than raw pace.

## Pace Model Assumptions

`src/pace_model.py` is an explainable baseline without machine learning:

```text
predicted_lap_time = driver_base_pace
                   + compound_offset
                   + degradation_rate × tyre_life
                   + fuel_s_per_kg × fuel_on_board
```

- **Clean laps only:** lap 1, pit-in/pit-out laps, Safety Car laps, inaccurate laps, retired drivers and laps slower than 107% of the driver's median are removed.
- **Fuel effect:** 0.03 s per kg with 110 kg at the start, burned linearly (about 0.062 s/lap at Monza). This is a rough engineering rule of thumb, not an official figure. A free fit on the Monza data gives 0.060 s/lap, which supports the value.
- **Joint fit:** driver pace, compound offset and per-compound degradation are estimated together with least squares after fuel correction. Hard is the reference compound.
- **Tyre life** uses FastF1 `TyreLife`, which includes use before the race.
- **Soft is not modelled:** Monza 2024 has only one clean Soft lap.
- **Dirty air:** `GapAhead` is the gap to the car directly ahead on the road when the lap starts, taken from `LapStartTime`. A lap started less than 1.0 s behind another car gets a fitted `dirty_air_penalty`. At Monza this is +0.23 s, so dirty air outweighs the DRS gain. `predict_lap_time(..., gap_ahead=None)` means clean air.
- **Result (Monza 2024):** in-sample MAE 0.40 s on 921 laps. Hard degrades 0.052 s/lap and Medium 0.045 s/lap, and Medium is 0.29 s slower than Hard (graining on the Medium was reported in this race). Without the dirty-air term, the Medium gap was 0.39 s: 33% of Medium laps were in dirty air against 17% of Hard laps, so part of the "slow Medium" was really traffic. The worst predictions are all slower-than-predicted laps in traffic or at the end of the race.

### Pace Uncertainty

The simulator needs a spread of lap times, not only a mean. Residuals from the pace model are modelled in three parts:

```text
lap_noise[t] = pace_offset + ar1[t]
ar1[t]       = autocorrelation × ar1[t-1] + innovation
```

- **Driver lap noise:** std per driver, shrunk toward the grid value for drivers with few laps. It ranges from 0.38 s (LEC) to 0.77 s (HUL).
- **Lap-to-lap correlation:** 0.30 inside a stint, so a slow lap is often followed by another slow lap.
- **Pace offset:** a driver's average pace over the coming laps drifts from the fitted pace by 0.33 s/lap (std). This drift cannot be seen in-sample, because the driver term absorbs it. It is measured by refitting on earlier laps and predicting later ones, and it is drawn once per driver per scenario.

`sample_lap_noise(noise_model, driver, n_laps, rng)` draws this noise for the Monte Carlo runs, with a seeded `numpy` generator.

**Validation** (`python -m src.pace_validation`): rolling-origin splits after laps 30, 35, 40 and 45. Each split trains on the laps before it and tests on the next 8 laps.

| Check | Result |
|---|---|
| Lap MAE, without / with dirty-air term | 0.474 s / 0.473 s |
| 80% interval coverage, single laps | 76.5% |
| 80% interval coverage, 8-lap total, independent laps | 32.9% |
| 80% interval coverage, 8-lap total, + AR(1) | 50.0% |
| 80% interval coverage, 8-lap total, + AR(1) + pace offset | **75.0%** |

- The mean lap time is close to the noise limit. The white-noise part of the residual has a std of about 0.45 s. Weighting recent laps, quadratic degradation, team-level degradation, team or driver compound offsets and robust fitting were all tried, and none of them improved the rolling-origin MAE.
- **The main gain is the uncertainty:** with independent lap noise, an 8-lap total would fall outside the 80% range two times out of three. This would make risky strategies look safe. The full noise model is close to the target.
- The dirty-air term barely changes out-of-sample MAE. It is kept because it corrects the compound estimates and gives the traffic model in Phase 6 a measured value.

## ML Pace Model Check

`src/ml_pace_model.py` compares the baseline with scikit-learn's `HistGradientBoostingRegressor` (no new dependency, unlike XGBoost).

- **Time-based split:** train on laps 2–42 (first 80% of the race), test on laps 43–53. Random splits would leak future laps into training.
- **Features:** driver, team, compound, tyre life, lap number and circuit. Circuit has a single value until more races are added.
- **Result (Monza 2024, clean laps):**

| Model | Train MAE | Test MAE |
|---|---|---|
| Baseline | 0.368 s | **0.507 s** |
| HistGradientBoosting | 0.184 s | 0.687 s |

- **Decision: keep the baseline.** The ML model fits the training laps better but is worse on future laps, so no model file is saved. There are two reasons:
  - Tree models cannot extrapolate. Lap number and tyre life in the test laps go beyond the training range, so the model's prediction stays the same after lap 42 and misses the fuel burn-off. On average it predicts the test laps 0.44 s too slow, while the baseline's bias is -0.01 s.
  - With about 720 training laps from a single race, the model overfits (train 0.18 s vs test 0.69 s).
- Reconsider ML when several races are available and the target is fuel-corrected.

Run: `python -m src.ml_pace_model`

## Race State and Timing

`src/models.py` holds the race state (`CarState`, `RaceState`) and the timing rules:

- Cars are ordered by `distance_completed` (laps), then by `total_time`; retired cars are placed last.
- `gap_to_leader` and `interval_to_ahead` compare cars when they cross the same line, so they are never negative.
- A car is shown as `+1 LAP` when it is at least one leader lap behind.
- A car's planned pit-in laps are stored in `CarState.pit_laps`; `pit_in` is set for the lap just completed when it is one of them (the replay takes them from `IsPitInLap`).
- **Pit stop:** `apply_pit_stop(car, new_compound, in_lap_loss, out_lap_loss)` is called at the end of the in-lap, after `complete_lap`. The car stands still while the clock runs, so only time is added, never distance. `in_lap_loss` goes onto the in-lap, and `out_lap_loss` is added by `complete_lap` to the next lap, which is flagged `pit_out`. The new compound is fitted, `tyre_age` is reset to 0 (so the out-lap shows 1, like FastF1 `TyreLife`), and `pit_stops` goes up by one.
- **In/out split:** `split_pit_loss(circuit, loss)` in `src/pit_model.py` puts `pit_loss_in_lap_s` (5.0 s at Monza, in `config/circuits.json`) on the in-lap and the rest (20.0 s for a typical stop) on the out-lap. The split comes from the model-free Monza 2024 check below (+5.0 s in-lap, +20.2 s out-lap; the pit lane is mostly after the line). The random stationary time from `sample_pit_loss` therefore lands on the out-lap.
- **Rejoin:** `update_timing` re-sorts the field after each lap, so the stopping car drops behind cars that were closer than the loss. `record_rejoins(race)`, called after `update_timing`, adds one entry per stop to `RaceState.pit_log` at the end of the out-lap: lap, driver, old/new compound, loss, position before/after, and the cars just ahead and behind on the road (`rejoin_ahead`, `rejoin_behind`, `gap_ahead`, `gap_behind`). These come from the other cars' line-crossing times on any lap, so a lapped car can be the neighbour.
- The replay feeds real lap times, which already contain the pit loss, so it never calls `apply_pit_stop`; it only sets `pit_out` from `IsPitOutLap`.
- A timing snapshot is saved after every lap to `outputs/timing_snapshots.csv` (with `pit_in`, `pit_out` and `traffic_penalty` columns; the replay's `traffic_penalty` is 0, since real lap times already contain traffic).

Check: `python -m src.models` replays the real Monza 2024 lap times through the timing system. Gaps match the official result for every car except MAG and RIC, which differ by exactly their 10 s and 15 s time penalties (penalties are not in the lap data).

## Pit Model

`src/pit_model.py` measures the normal (green-flag) pit loss from the race data:

```text
pit_loss = (in_lap_time + out_lap_time)
         - (predicted in-lap + predicted out-lap without stopping)
```

- **No-stop laps** come from the pace model: same driver, old compound, tyre one lap older on the out-lap, fuel for that lap, clean air. So tyre age and fuel burn are already removed from the loss.
- **Stops used:** every green-flag stop of a classified driver. TSU retired and the race had no Safety Car, so 30 stops are used.
- **Result (Monza 2024):** median **24.98 s**, IQR 24.26–25.88 s. The mean (26.46 s) and std (4.09 s) are pulled up by a few slow stops (HUL 39.3 s and 35.4 s, RUS 34.3 s, RIC 32.3 s, STR 33.0 s on lap 50), so the median is used.
- **Sanity check:** the median time between `PitInTime` and `PitOutTime` is 24.78 s, close to the measured loss.
- **Config:** `config/circuits.json` stores `"pit_loss_s": 25.0` for Monza, and the simulator reads it from there.

**Stationary-time randomness.** `sample_pit_loss(circuit, rng)` draws the loss for one stop:

```text
pit_loss = pit_loss_s + (stationary - 2.5 s)
stationary = max(Normal(2.5 s, 0.3 s), 1.8 s) + slow-stop delay
slow-stop delay = Uniform(5, 15) s with probability 10%, else 0
```

- Only the stationary part is random; pit-lane travel is fixed. `pit_loss_s` already contains a typical 2.5 s stop, so only the deviation from it is added and the median stays at 25.0 s.
- The parameters are module constants in `src/pit_model.py`, not in `circuits.json`: stationary time depends on the crew, not the circuit.
- **Rationale:** normal stops are ~2–3 s (1.8 s is about the fastest ever). In the Monza data 4 of 30 stops lost 7–14 s more than the median (HUL x2, RUS, RIC); STR's 33.0 s came from out-lap traffic, so 10% slow stops with a 5–15 s delay is used.
- **Check (10k draws, seed 0):** median 25.04 s, mean 26.05 s (measured mean 26.46 s), 10.3% of stops above 30 s.
- Randomness comes from a passed-in seeded `numpy.random.Generator`, so the same seed gives the same stops.

Run: `python -m src.pit_model`

**Is 25 s too high?** TUM reports 20.6 s at Monza (2018–19) [`docs/pit_strategy_research.md`]. `measure_pit_losses` does not double count: it only compares lap times, and the pit-lane time is printed but never added. A model-free check (in-lap + out-lap minus the driver's own laps around the stop) gives a median of 25.9 s, and the loss splits into +5.0 s on the in-lap and +20.2 s on the out-lap. The two numbers mean different things. TUM timed the drive through the pit lane from cockpit videos, and their pit-stop variability is a separate term added on top. Our value is the full race-time cost, including the stationary time (~2.5 s), the slow in-lap and the cold-tyre out-lap. That it equals the pit-lane time (24.8 s) is a coincidence: the track distance that the pit lane bypasses roughly cancels the extra in-lap and out-lap time. The value is unchanged.

## Pit Decision Model

`src/pit_decision.py` decides **when** a car pits and **which tyre** it fits. Following the TUM "virtual strategy engineer", there are two stages: a per-lap logistic regression for P(pit at the end of this lap | state), then a compound table. It is trained on the 44,460 dry model laps (1,237 stops, 41 races, 2023–2024) from `docs/pit_stop_analysis.md`, and the fitted model is in `config/pit_decision_model.json` (coefficients, term definitions, targets, compound table).

**Tyre life is relative to a target.** `target_laps` is the median tyre life at green-flag stops for each compound and circuit, pulled toward the all-circuit median (S 14, M 18, H 22.5) with a weight of 10 stops. For Monza this gives M 16.9 and H 22.8. Using `life = tyre_life / target_laps` makes the model transfer across circuits.

**What drives a stop** (Monza Medium, 30 laps to go, P5, first stint; per-lap probability):

| Tyre life | Green | SC lap 1 | VSC lap 1 | Car behind pitted last lap | Car ahead pitted | Pace drop > 1 s |
|---|---|---|---|---|---|---|
| 8 laps (life 0.5) | 1.0% | 16% | 6% | 2.8% | 1.4% | 2.7% |
| 12 laps (0.7) | 2.3% | 41% | 15% | 6.5% | 3.4% | 6.3% |
| 17+ laps (≥ 1.0) | 6.5% | 78–89% | 35–38% | 17% | 9% | 16% |

- **Tyre life** sets the base hazard. It is a piecewise-linear curve in `life` that rises steeply up to the target and is flat after it.
- **Safety Car** is the strongest trigger: the first two SC laps give odds ×8 plus ×6 per unit of `life`, so old tyres almost always come in. Later SC laps give ×3.9. A VSC gives ×5.9.
- **Rivals:** if the car behind pitted last lap, the odds rise ×2.9 (covering the undercut). If the car ahead pitted, ×1.5. A rival stop two laps ago gives ×1.4, and a teammate stop last lap gives ×3.2. These mix reactions with shared timing, so they are upper bounds.
- **End of race:** with 12 or fewer laps left the odds fall ×0.09. In the last 10% of laps, a green-flag top-10 car with a gap behind larger than the pit loss gets ×9.9 (the "free stop" for Softs and the fastest lap).
- **Pace drop** (fuel-corrected): ×1.6 for 0.5–1 s and ×2.9 for more than 1 s. Each stop already made gives ×0.7. Soft gives ×1.5 and Hard ×0.56 against Medium at the same `life`.
- **Hard constraints** apply on top of the probability. There is never a stop on lap 1 or on the final lap. A stop is forced when the two-compound rule (or an optional event `min_stops`) would otherwise be broken, that is, when stops still needed ≥ laps remaining. A stop is also forced at an optional event `max_stint_laps` (both are `None` at Monza).
- **Compound choice** (`choose_compound`): the table counts which compound teams fitted, by current compound and laps remaining (0–10, 11–20, 21–35, 36+), and the choice is sampled from those counts. If only one dry compound has been used, the current compound is excluded. Softs dominate late stops, and Medium → Hard dominates early ones.
- `decide_pit(state, model, rng)` and `pit_probability(state, model)` take one car (dict) or many (DataFrame / arrays) and use a seeded `numpy.random.Generator`.

**Feature selection (grouped 5-fold CV by race; no race is split between train and test).** Every group in the table above raises the CV log-loss when it is dropped. The largest increases (×1000) come from SC +3.2, race end +2.9, tyre life +2.4, pace drop +2.3, compound +1.6, rivals +1.5 and VSC +1.1. Some terms were tried and dropped because they made CV no better or worse: "one compound used × race fraction" (the hard rule covers it), a top-3 position flag, a Hard-first-stint flag, gap-filtered rival stops, rival × tyre-life interactions and an extra life knot at 1.5. The two-stage end-of-race term (`laps_remaining ≤ 12` plus "current tyres can reach the flag") beat the variants tried with 3, 5, 8, 10 and 15 laps and with relative versions.

| Model (CV) | Log-loss | Brier |
|---|---|---|
| Constant rate | 0.1271 | 0.02705 |
| Tyre life + compound only | 0.1162 | 0.02651 |
| **Full model** | **0.0993** | **0.02432** |

Calibration by decile of predicted risk (CV): 0.1/0.1, 0.9/1.2, 2.9/3.1, 5.9/6.0 and 16.6/14.4% (predicted/observed). The top decile is slightly over-predicted.

**Simulation check.** For each held-out race (dry, no red flag, 37 races, all classified drivers), the model re-runs every driver 100 times from the real starting tyre. It uses the real SC/VSC laps, gaps, position, rival and teammate stops. The simulation picks the stops and compounds itself, and the pace drop is drawn from its observed spread at the simulated tyre life.

| | Simulated | Real |
|---|---|---|
| 1 / 2 / 3+ stops | 41 / 49 / 9% | 41 / 49 / 9% |
| First stop, race fraction p25 / median / p75 | 0.21 / 0.29 / 0.38 | 0.19 / 0.28 / 0.39 |
| Stops under SC / VSC | 10.3 / 4.6% | 10.4 / 3.9% |
| Median tyre life at stop S / M / H | 14 / 18 / 22 | 14 / 17.5 / 22 |
| Monza 2023: 1 / 2 stops, mean stops | 68 / 30%, 1.33 | 67 / 33%, 1.33 |
| Monza 2024: 1 / 2 stops, mean stops | 65 / 34%, 1.36 | 47 / 47%, 1.58 |

Monza 2024 had more two-stoppers than the model expects, because Medium graining cut the Medium stint to 15 laps against a target of 20 learned from 2023. The simulation also fits Softs at Monza, which teams did not use. That is because the compound table is pooled over all circuits.

**SC pit loss.** Measured against the field's own lap times on the same two laps, an SC stop costs a median 0.64× the green loss (IQR 0.45–0.91, n = 119, no Monza SC in 2023–24), and a VSC stop 0.79×. TUM gives 0.49× for Monza. The decision model learns the SC effect from the stop rates directly and does not need a pit-loss factor, so none was added to `circuits.json`. The Safety Car phase should use about 0.5–0.65 × `pit_loss_s`.

Run: `python -m src.pit_decision` (fits, saves the JSON, prints CV, calibration, ablation and the simulation check; about 75 s)

## Stint Limits and Strategy Validity

**Maximum stint length** is the 97.5th percentile of the set's age (`tyre_life`) at the end of completed stints. It comes from 1,853 dry stints in 40 dry races (OpenF1 2023–2024). A completed stint ends with a strategy stop or at the flag. Stints that end in a retirement, a red flag, a same-set stop or a lap 1–2 damage stop are left out. So are stints that start on a red-flag or lap 1–2 change, because those sets are stretched to the flag (Monaco 2024 ran 77 laps on one set). Each circuit's value is pulled toward the global one with a weight of 10 stints, as for `target_laps`.

| Compound | Global (median / p95 / **p97.5**) | Monza stints (max, raw p97.5) | **Monza limit** |
|---|---|---|---|
| Soft | 15 / 26 / **28** | 1 (2 laps) | **26** |
| Medium | 18 / 33 / **35** | 44 (28, 24) | **26** |
| Hard | 26 / 43 / **48** | 47 (43, 39) | **41** |

- **Why p97.5:** the limit should reject only strategies that are not realistic. It should not reject the longer stints teams really run. At p95, 1 real stint in 20 would be invalid. At p97.5 it is 1 in 40 (40 stints above the global limit, 15 of them with 3+ SC/VSC laps), and these are SC-stretched or low-wear races. The soft tail has 272 stints, which is enough to estimate this quantile.
- Monza has no soft stints except one 2-lap stint, so its soft limit is mostly the global value.
- The values are stored in `config/pit_decision_model.json` under `max_stint_laps` (global plus one entry per circuit). `python -m src.strategy` recomputes them from the data (deterministic), and `python -m src.pit_decision` writes the same table.
- **In the simulation:** `with_max_stint_limits(model, "Monza")` sets the circuit's per-compound limits as `constraints.max_stint_laps`. `forced_and_blocked` then forces a stop when `tyre_life` reaches the limit for the current compound. A scalar event mandate still works and wins if it is stricter.

**Strategy validity** (`src/strategy.py`). A strategy is a list of stints `(compound, laps, start_age=0)`. `validate_strategy(strategy, total_laps, max_stint_laps=None, require_two_compounds=True)` returns readable violations, and an empty list means the strategy is valid. `is_valid_strategy` returns a bool. The rules:

- at least one stint, and only known compounds (Soft, Medium, Hard, Intermediate, Wet);
- each stint is at least 1 lap, and the stints add up to the race distance, so there is no stop after the final lap;
- the first stop is not at the end of lap 1;
- `start_age + laps` is no more than the compound's maximum;
- a dry race uses at least two different dry compounds (FIA Art. 30.5). Using an Intermediate or Wet waives this automatically, and `require_two_compounds=False` waives it for a declared wet race.

`pit_laps(strategy)` gives the in-laps for `CarState.pit_laps`. `strategy_from_pit_log(driver, start_compound, laps_completed, race.pit_log, start_tyre_age)` rebuilds a simulated car's stints so they can be checked.

## Race Simulator

`src/race_simulator.py` runs a full race lap by lap from the models above. `build_setup("monza")` fits the pace, noise and start models on Monza 2024 and loads the pit decision model with Monza's stint limits, the overtaking model and the driver profiles. `simulate_race(setup, rng, forced_strategies=None, retirements=None)` returns the final `RaceState`, the per-lap timing snapshots, the pit log, the overtake log, each classified car's strategy and any strategy-rule violations.

**Inputs.** The grid comes from the official `GridPosition`, and pit-lane starters go to the back. Starting compounds and tyre age come from the real lap 1 (age = `TyreLife` − 1, so ALO, STR, BOT and ZHO start on used sets). `forced_strategies={driver: [Stint, ...]}` makes a car run fixed pit laps and compounds while the rest use the decision model. Phase 8 will use this to score a chosen strategy. `retirements={driver: lap}` retires a car at the end of that lap. TSU has no clean laps (he was out on lap 7), so he has no pace and is left out: 19 cars are simulated.

**One lap** (all running cars, in step):

```text
clean-air lap = predict_lap_time(compound, tyre_age + 1, lap_number)   # fuel included, no dirty air
              + lap noise                                              # AR(1) + per-race pace offset, drawn up front
final lap     = resolve_traffic(clean-air laps)                         # dirty air, hold-ups and passes
```

- **Out-lap:** the base lap uses the old set, one lap older, plus the out-lap share of the pit loss. That is how the pit loss was measured (against staying out), so the new tyre's benefit is not counted twice.
- Order of operations: start-of-lap order, clean-air laps, `resolve_traffic`, `complete_lap`, `update_timing`, `record_rejoins` (for cars that just did an out-lap), then the pit decisions, `apply_pit_stop`, `update_timing` again, and a `timing_snapshot`. Traffic is resolved before the line, so the rejoin log sees the final order.
- **Finish:** the race ends when the leader completes lap 53. A car whose last crossing came after that has finished one lap down, as in a real race.

**Start model (lap 1).** The pace model excludes lap 1, so the start is fitted separately. FastF1 times lap 1 from the start for every car, so the lap-1 time already includes the standing start, the grid stagger and the first-lap bunching. The excess over the predicted lap 1 (fresh-fuel pace, same tyre) is regressed on the grid slot (0 = pole), using the 19 Monza 2024 drivers:

```text
lap_1 = predicted lap 1 + 3.27 s + 0.380 s × grid_slot + Normal(0, 1.00 s)
```

The grid term spreads P1 to P19 by 6.8 s, and pace differences add the rest. The real line-crossing spread after lap 1 was 9.1 s. The largest residuals are HUL (+2.5 s) and RUS (+2.1 s), who lost places on lap 1. The 1.0 s noise is the residual std (ddof 2).

**Pit flow.** At the end of each lap, the running cars that are not forced get one vectorised `decide_pit` call. The features are built from the simulated state, the same way `pit_data` builds them for real races:

- position, the cars ahead and behind, and `gap_behind` are taken at the start of the lap, in same-lap classification order;
- `ahead/behind_pitted_lag1/lag2` and `teammate_pitted_last_lap` come from the stops made at the end of earlier laps;
- `stops_so_far`, `dry_compounds_used` (including the current set) and `pit_loss_s` (25.0 s from the config) are read from the state and the config;
- `track_status = "green"` and `neutral_lap_count = 0`. This is the hook for Phase 7.
- **`pace_drop_s` is computed, not sampled.** It is the rolling 3-lap mean of the car's own simulated, fuel-corrected clean laps in this stint, minus its best value so far. It uses only earlier laps, which is the `pit_data.add_pace_drop` definition. The simulator has lap times, unlike the decision model's simulation check, so there is no need to draw this from its observed spread.
- **Lapped cars:** `laps_remaining` counts to the car's own flag lap (one lap early when lapped), as in the dataset. This keeps the "two compounds before the flag" constraint in step with the finish rule.

A car that pits gets a compound from `choose_compound`, a loss from `sample_pit_loss`, split by `split_pit_loss`, and `apply_pit_stop`. The pooled compound table can pick Softs, but the Monza 2024 pace model has no Soft data (one clean lap), so `restrict_compound_choice` gives Softs a weight of zero. A stop is forced at Monza's maximum stint (M 26, H 41) and to satisfy the two-compound rule. The circuit name used by the pit models is in `config/circuits.json` (`"pit_model_circuit": "Monza"`).

**Timing fix.** At the flag, `update_timing` now counts laps down from lap counts (`leader.lap - car.lap`). Before, a finished car whose gap was more than one leader lap (after a stop on the last lap, for example) showed one lap too many: `+1 LAP` on the lead lap, or `+2 LAPS` when only one lap down. The replay output (`outputs/timing_snapshots.csv`) is unchanged.

**Traffic and overtaking (Phase 6).** `resolve_traffic(setup, race, lap_times, form, rng)` turns the clean-air laps into final ones, using the overtaking model and the driver profiles below:

- **Who fights whom.** Cars on the same lap are taken front to back in road order at the start of the lap. Each car fights the car directly ahead of it (the defender). The gap is the start-of-lap interval.
- **Pace advantage** = defender's expected clean-air lap − attacker's: `predict_lap_time` without noise, plus each driver's mean noise over the race. That mean is the driver's form in this race, like the per-race clean-air fit behind the battle data's `pace_advantage_s`.
- **Pass chance** (gap ≤ 2.5 s): `overtake_probability` with the gap, pace advantage, tyre-age difference, `drs_available(gap, lap, season)`, the circuit's `overtake_factor` and `battle_ratings`. DRS enters here: it is locked on lap 1 (the racing-lap index is the lap number until Phase 7 adds restarts), and within 1 s it is in the measured gap curve (×1.9 odds against a locked DRS).
- **Pass or not.** The pass happens when the *rank* of the attacker's lap noise against the defender's, Φ((noise_att − noise_def) / sd), is below the pass chance. The rank is uniform, so the pass rate is the model's. But passes fall on the laps where the attacker is relatively quick, as in the data (the passed defender lost 1.1 s on that lap, a held one 0.1 s). With an independent draw, traffic per car was 19.0 s instead of 15.7 s (60-race check, earlier variant), because a pass could happen on a lap where the attacker was relatively slow. Without lap noise (unit tests) it is a plain `rng` draw.
- **Pass:** the attacker gains at most one place, and the defender crosses the line behind it.
- **No pass:** the attacker crosses the line behind every car that was ahead of it. A faster car therefore loses its pace advantage there.
- **Every attacker** gets the dirty-air part of `traffic_penalty` (0.61 s × (1 − gap/1.0)). A car that is not faster and not too close loses only this.
- **Order floor.** A car may not cross the line closer than the smallest measured gap behind the car it has not passed. One that would is placed at a gap drawn from the measured distribution: `FOLLOW_GAP_QUANTILES_S` (gap after a held-up lap, p5 0.20, p25 0.42 = `MIN_FOLLOW_GAP_S`, median 0.56 s) or `PASS_GAP_QUANTILES_S` (attacker ahead after a pass, p5 0.30, median 1.24 s). A fixed 0.42 s floor put 139 battle-laps per race at exactly 0.42 s (real: 2 in 0.40–0.42 s), and each of these laps then got a high pass chance.
- **Recorded:** `CarState.traffic_penalty` and the snapshot column `traffic_penalty` hold the time traffic added to the lap (final − clean-air, 0 in clean air). This includes a defender pushed back by a pass. `RaceState.overtake_log` / `SimulatedRace.overtake_log` (`outputs/simulated_overtake_log.csv`) has one row per battle within 2.5 s: lap, attacker, defender, gap, pace advantage, DRS, probability, success.
- **Rules.**
  - Lap 1 has no battles, since the start model already holds the first-lap bunching.
  - Only same-lap cars fight. A lapped car neither defends nor holds a leader up (blue flags), and it races other lapped cars on its own lap. Unlapping is not modelled.
  - A car on its **out-lap** neither fights nor holds anyone up. It is in the pit lane at the line, and the measured pit loss already holds out-lap traffic. From the next lap it is a normal car, so a car that rejoins behind a train pays for it.
  - **In-laps** fight normally, because the stop is decided at the end of the lap. The battle data leaves both kinds of lap out.
- **RNG.** Pass and gap draws use their own stream, seeded from the race `rng`. A different number of battles therefore does not shift the start and pit-stop draws. The same seed gives the same race.

**Double counting: how traffic is applied.** The pace model's dirty-air term (+0.23 s below 1 s, from the Monza 2024 fit) is no longer used. The clean-air lap uses `gap_ahead=None`, and all following costs come from `resolve_traffic`. On Monza 2024's held-up laps under 1 s, the measured loss is 0.25 s against 0.35 s from the pooled `traffic_penalty` (pooled data: 0.46 vs 0.46 s). The second double count was larger. `traffic_penalty`'s held-up term (1.01 × pace advantage, nose to tail) is the measured *average* of being stuck behind, and the order floor is that same hold-up done mechanically. With both applied (60 races), the loss on held-up laps was too high:

| Held-up laps, gap bin (s) | 0–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.5 |
|---|---|---|---|---|---|
| Measured, attacker faster (pooled battles) | 0.95 | 0.62 | 0.47 | 0.35 | 0.25 |
| Sim, full `traffic_penalty` + floor | 1.23 | 0.97 | 0.61 | 0.35 | 0.19 |
| **Sim, dirty air + floor (used)** | **0.98** | **0.77** | **0.42** | **0.16** | **0.07** |
| Measured, attacker not faster | 0.55 | 0.10 | 0.04 | −0.02 | −0.02 |
| Sim, dirty air + floor (used) | 0.91 | 0.47 | 0.15 | 0.07 | 0.04 |

With both applied, the bias of the official top 6 was +12.0 s and the lead-lap bias +6.8 s. So the simulator uses the dirty-air term plus the floor. It is closest where most of the time is lost (under 1.5 s), and it misses the measured approach loss at 1.5–2.75 s.

**Rejoining into traffic costs time (checkpoint).**

- **Controlled test** (`test_rejoining_into_a_train_costs_race_time`): the same seed (so the same pit loss) is run twice. A car 1 s/lap faster stops on lap 21 and rejoins within 1 s of a four-car train. In the second run the train is retired on lap 2, so the car rejoins in clean air. The race time difference equals the summed `traffic_penalty`: mean **2.1 s** over 20 seeds (0–8 s; 0 when a long stop drops the car 9 s behind the train). The same test with a car 4.5 s/lap faster costs 8.0 s.
- **At Monza** (100 races, 2,758 stops): traffic in the 5 laps after the out-lap is 2.7 s (median 2.0) after a rejoin less than 1 s behind a car, 2.2 s at 1–2.5 s, 1.4 s at 2.5–5 s, and 0.3 s with more than 5 s of clear road. That is about **2.4 s** for rejoining into traffic.

**Validation** (`python -m src.race_simulator`, 200 seeded races, 29.8 s (Phase 5: 12.6 s). The real values are the real lap times run through the same timing code, so MAG's 10 s and RIC's 15 s time penalties are not included. Passes are from the battle dataset, both cars racing):

| | Phase 5 (no traffic) | **Phase 6 (traffic + passes)** | Real Monza 2024 |
|---|---|---|---|
| Winner | PIA 34%, NOR 26%, LEC 24% | PIA 34%, NOR 32%, LEC 20%, SAI 6% | LEC |
| Winner race time, median (p10–p90) | 4467.7 s (4448.9–4482.1) | 4474.6 s (4455.3–4491.4) | 4480.7 s |
| Race time bias per driver, official top 6 (sim median − real) | +1.4 s | +9.0 s | — |
| Race time bias per driver, all lead-lap drivers | −5.5 s (MAE 7.5 s) | +3.2 s (MAE 6.7 s) | — |
| P1 → P10 gap, median (p10–p90) | 69.0 s (52.4–79.3) | 70.3 s (54.7–79.9) | 67.5 s |
| Finishing order vs official: Spearman / mean abs. position error | 0.84 / 2.4 places | 0.84 / 2.4 places | 1.00 / 0.2 (penalties) |
| On-track passes per race | 0 | 45.0 | 32 (2023: 21) |
| Traffic time per car | 0 | 12.1 s | ≈ 3.6 s (see below) |
| 1 / 2 / 3+ stops | 54 / 44 / 2% | 57 / 41 / 2% | 47 / 47 / 5% |
| Mean stops | 1.48 | 1.45 | 1.58 |
| First stop lap p25 / median / p75 | 15 / 19 / 24 | 16 / 20 / 25 | 13 / 15 / 19 |
| Invalid strategies | 0% | 0% | 0% |

- **Midfield fixed, front now too slow.** Per driver (sim median − real): ALO −19 → −3.7 s, RIC −23 → −10.9 s, COL −14 → −0.7 s. The front got slower: LEC +2.9 → +15.5, SAI +17.2, PIA +6.8, HAM +7.5, NOR +2.3, VER +4.6 s. Midfield time MAE improved, but the field as a whole now loses too much time in traffic.
- **Root cause: too much traffic.** On Monza 2024's real held-up laps (within 2.75 s), the measured loss is 1.7 s per car. The pooled `traffic_penalty` on those same laps gives 3.5 s, because Monza's slipstream offsets dirty air. Passed defenders lose another ≈ 1.9 s per car, which gives the ≈ 3.6 s above. The simulator gives 12.1 s.
- **Where the extra time comes from.** The sim has about twice as many battle-laps under 0.5 s as reality (107 vs 53 per race). Its cars are also more evenly matched there: mean pace advantage 0.3–0.4 s, against 0.65–0.85 s in reality. Cars of equal pace sit too close too long, mostly in the first stint. Passes on laps 1–19 are 17 per race in the sim against 5 in reality. From lap 20 on they match (26 vs 27). Two likely causes are measurable but not modelled:
  - a DRS train, where the defender also has DRS from the car ahead, which the model has no feature for;
  - lap times of a car that follows closely move with the car ahead. The relative noise is 0.52 s within 1 s against 0.68 s apart. Coupling this (×0.77) moved the lead-lap bias by ≈ 2 s and the top-6 bias by 0.3 s, so it was left out.
- **The pit decision model still behaves.** Stops shift slightly toward one-stops (57/41% vs 54/44%), and the first stop is one lap later. No strategy is invalid. `pace_drop_s` uses the final lap times, including traffic, as `pit_data` does on real laps.
- **LEC's one-stop win is not more likely yet** (20% vs 24%). Traffic costs the front-runners more than it rewards track position. The real race had fewer early battles.
- **Nothing was tuned toward these numbers.** Every rule above comes from the battle data. The one choice made after seeing the validation is the double-counting fix. It was checked against the measured held-up loss in the table, not against race times.

**Limitations (Phase 6):**

- Traffic is too costly at Monza (12 s vs ≈ 3.6 s per car). The next step is a per-circuit traffic scale, measured on the battle data with shrinkage like the overtake factor, plus a DRS-train feature in the pass model.
- The 1.5–2.75 s approach loss of a faster car is not applied (see the double-counting table).
- At most one place is gained per car per lap. A chain of passes in one lap can leave a car behind one it has just passed, which is rare.
- In-laps fight because stops are decided at the end of the lap. Out-lap traffic sits inside the pit loss.
- There are no Safety Car or VSC periods: the status is always green. The hooks are `track_status` / `neutral_lap_count` and the racing-lap index for DRS (Phase 7).
- One race at a time: Monte Carlo is a loop over seeds (Phase 9).
- No penalties, damage or random retirements. A car more than one lap down is treated as finishing one lap down (rare: about 1 race in 200 here).
- The out-lap and cold tyres are inside the pit loss. There is no separate warm-up model.

Outputs: `outputs/simulated_race_snapshots.csv` (with `traffic_penalty`), `outputs/simulated_pit_log.csv` and `outputs/simulated_overtake_log.csv` (seed 0).

## Overtaking Model

`src/overtake_data.py` builds the battle dataset and `src/overtake_model.py` fits and serves the model. The research and the measurements are in `docs/overtaking_research.md`. `resolve_traffic` in the simulator uses them (see Race Simulator).

**Data.** A battle is a lap that a car starts no more than 5 s behind the car directly ahead on the same lap. The data is the 2023–2024 OpenF1 laps, giving 21,418 battles from 45 races (Brazil 2024 is wet and has none), stored in `data/processed/overtake_battles_2023_2024.csv.gz`. These laps are left out: lap 1, restart laps, SC/VSC/red laps, in/out laps of either car, wet laps and incident laps. A battle counts as a pass when the follower crosses the line ahead. OpenF1's `overtakes` endpoint confirms 98% of these passes on 12 races. `pace_advantage_s` is the gap between the two cars' expected clean-air laps, from a per-race fit on laps with no car within 3 s ahead. A follower's battle laps are never in its own fit.

**Measured thresholds.**

| Constant | Value | Meaning |
|---|---|---|
| `DRS_GAP_S` | 1.0 s | sporting rule. DRS opens after 2 racing laps (2023) or 1 lap (2024+) after the start or a restart |
| `DIRTY_AIR_GAP_S` | 1.0 s | a car that is not faster loses time only below this gap |
| `TRAFFIC_GAP_S` | 2.75 s | a car 0.5 s/lap faster loses ≥ 0.1 s from this gap in |
| `MIN_FOLLOW_GAP_S` | 0.42 s | gap at the line after a lap stuck behind (lower quartile, median 0.56 s) |
| `MAX_ATTACK_GAP_S` | 2.5 s | no pass from further back (0.1% of laps at 2–2.5 s) |
| `FOLLOW_GAP_QUANTILES_S` | 0.20, 0.34, 0.42, … 1.18 s | gap at the line after a held-up lap at p5, p15, …, p95 (`held_up_gaps`) |
| `PASS_GAP_QUANTILES_S` | 0.30, 0.63, 0.81, … 2.87 s | attacker ahead at the line after a pass, same levels (`passed_gaps`; median 1.24 s) |

`traffic_penalty(gap_s, pace_advantage_s)` = 0.61 s × max(1 − gap/1.0, 0) + 1.01 × max(pace advantage, 0) × max(1 − gap/2.75, 0). This is the time lost on a lap without a pass. Nose to tail, a faster car loses all of its advantage. At 1.5 s it loses 45% of it.

**Pass probability.** `overtake_probability(features, model)` is a per-lap logistic regression. It is fitted on 14,460 battles within 2.5 s (1,077 passes) and stored in `config/overtake_model.json`.

| Term | Coefficient (± se) | Odds ratio |
|---|---|---|
| `gap_s` | −4.35 ± 0.19 | ×0.013 per s below 1 s |
| `max(gap_s − 1, 0)` | +1.94 ± 0.40 | slope −2.41 per s above 1 s |
| within 1 s but DRS locked out | −0.64 ± 0.24 | DRS = ×1.9 |
| `pace_advantage_s` (clip ±3) | +1.33 ± 0.06 | ×3.8 per s/lap |
| `tyre_age_diff` / 10 (clip ±30 laps) | +0.84 ± 0.06 | ×2.3 per 10 laps fresher |
| circuit | log(`overtake_factor`) | shrunk, Normal(0, 0.5) prior |
| intercept | −0.35 ± 0.12 | |

The gap curve is learned on laps with DRS, so it already includes DRS. The lockout term is the loss when DRS is still off. The data cannot separate DRS from the gap any further, since the line gap has no step at 1.0 s. Compound difference made the CV no better and is left out, because the pace advantage already includes it.

At Monza (factor 0.91), with equal tyres, the chance of a pass per lap is 8.4% at 0.6 s with a 0.5 s/lap faster car, and 25% at 0.3 s with the same car (40% if it is 1 s/lap faster). At Monaco the same cases give 0.5%, 1.8% and 3.5%.

**Circuit factors** are odds multipliers against the average circuit and are stored per circuit in the model JSON. Monza's value is also in `config/circuits.json` as `overtake_factor`. Monaco 0.05 (lowest), Singapore 0.34, Montreal 0.35, Hungaroring 0.57, **Monza 0.91**, Bahrain 2.03, Las Vegas 2.61 and Abu Dhabi 3.07 (highest). An unseen circuit counts as 1.0.

**Validation (grouped 5-fold CV by race).**

| Model | Log-loss | Brier |
|---|---|---|
| Constant rate | 0.2656 | 0.0690 |
| Gap + DRS | 0.1952 | 0.0553 |
| **Full model** | **0.1474** | **0.0433** |

Calibration by decile (CV, predicted/observed): 0.6/0.6, 1.2/1.0, 2.5/2.0, 5.5/5.3, 13.7/15.6 and 52.1/49.4%. The ablation reports the rise in CV log-loss ×1000 when a group is dropped: gap +50.4, pace advantage +15.3, circuit factor +9.9, tyre age +5.3, DRS lockout +0.1. The DRS lockout term is kept because of its effect (2.7 se) and because the simulator needs the rule. The circuit prior sd (0.5) is the smallest of 0.25, 0.5, 1 and 2 within 1e-4 of the best CV log-loss.

**API.** These functions are for the integration and driver-profile phases:

- `overtake_probability(features, model)` takes scalars or arrays: `gap_s`, `pace_advantage_s`, `tyre_age_diff`, `drs_available`. Optional inputs are `circuit_overtake_factor` (default 1), `attacker_rating` and `defender_rating`. The two ratings are logit offsets that default to 0 and are where driver profiles plug in. It returns 0 beyond 2.5 s.
- `load_overtake_model()`, `circuit_overtake_factor(model, circuit)`, `drs_available(gap_s, racing_lap_index, season=2024)`, `traffic_penalty(gap_s, pace_advantage_s)`, `sample_gap(quantiles, rng)` (one draw from the gap quantiles above).

**Limitations.**

- Passes are seen only at the timing line, once per lap. A pass that is taken back within the lap counts as no pass (about 1%).
- The line gap is only a proxy for the gap at the DRS detection point.
- The pace advantage comes from a whole-race fit, so form changes within a race are noise.
- Team orders, defending style and damage are not modelled, beyond leaving out laps more than 5 s slow.
- Each circuit factor comes from 2 races, and Shanghai and Imola from 1. Baku 2023 has a local yellow that is never cleared, so its laps count as yellow, and yellow laps are treated as racing.

Run: `python -m src.overtake_data` (builds the dataset in about 2 s), then `python -m src.overtake_model` (measurements, fit, CV and ablation; writes the JSON and `circuits.json`; about 10 s)

## Driver Profiles

`src/driver_profiles.py` gives each driver an attack and a defence rating for the overtaking model, plus a readable role. The research and the full results are in `docs/driver_profiles_research.md`. The ratings are stored in `config/driver_profiles.json`.

**Method.** The pass log-odds become `base logit + attack[attacker] − defence[defender]`. The base logit is the overtake model's out-of-fold prediction (grouped by race), used as a fixed offset. It already holds gap, DRS, pace advantage, tyre age and circuit, so the ratings only explain passes that pace and tyres do not. The ratings are a penalised logistic regression with a Normal(0, sd) prior per rating, and each sd is chosen by race-grouped CV. Team-mate battles are left out of the fit because of team orders. Two kinds of entity are tested: the driver, and the car (team lineage per season).

**Validation (grouped 5-fold CV by race, 14,460 battles).**

| Model | Log-loss | Brier |
|---|---|---|
| Base overtake model | 0.14743 | 0.04325 |
| + driver ratings (sd 0.05) | 0.14735 | 0.04323 |
| + car ratings (sd 0.3) | **0.14516** | **0.04224** |
| + car + driver (sd 0.3, 0.025), stored | 0.14518 | 0.04225 |
| ablation: car attack only / car defence only | 0.14621 / 0.14644 | 0.04266 / 0.04276 |

The **car** effect is real and both of its sides help. A **driver-specific** effect beyond the car is not supported by CV: the drivers' own parts shrink to about ±0.01 logit. A driver's rating is therefore their latest car's rating plus a near-zero own part. With more seasons, CV will widen the driver prior on its own. Low-data drivers (BEA, DOO, COL, LAW) have own parts of about 0. A car rating fitted on 2023 does not predict 2024, which is why cars are kept per season.

**Profiles (2024 cars; logit ± posterior sd; battles / passes).**

| Driver | Car | Attack | Defence | Attack battles / passes made | Defence battles / passes conceded | Role |
|---|---|---|---|---|---|---|
| SAI, LEC | Ferrari 2024 | +0.17 ± 0.17 | +0.09 ± 0.20 | 557/49, 626/47 | 584/35, 657/37 | Aggressive attacker |
| NOR, PIA | McLaren 2024 | +0.14 ± 0.17 | +0.38 ± 0.21 | 543/40, 795/73 | 426/23, 702/26 | Strong defender |
| VER, PER | Red Bull 2024 | +0.13 ± 0.17 | +0.26 ± 0.20 | 380/64, 710/107 | 512/10, 650/23 | Strong defender |
| HUL, MAG, BEA | Haas 2024 | +0.10 ± 0.17 | −0.04 ± 0.16 | 707/44, 693/44, 30/7 | 814/76, 599/72, 20/2 | Balanced |
| ALO, STR | Aston Martin 2024 | −0.01 ± 0.17 | −0.19 ± 0.16 | 650/54, 631/63 | 714/52, 613/44 | Passive |
| TSU, RIC, LAW | RB 2024 | −0.22 ± 0.18 | +0.01 ± 0.17 | 612/30, 356/24, 176/7 | 740/69, 305/27, 175/22 | Passive |
| DEV | RB 2023 | −0.22 ± 0.18 | −0.24 ± 0.16 | 203/6 | 182/12 | Passive |
| BOT, ZHO | Kick Sauber 2024 | −0.29 ± 0.20 | +0.18 ± 0.16 | 666/21, 634/27 | 687/96, 663/75 | Strong defender |
| GAS, OCO, DOO | Alpine 2024 | −0.31 ± 0.18 | +0.06 ± 0.15 | 697/50, 653/42, 20/1 | 676/46, 633/77, 12/4 | Passive |
| HAM, RUS | Mercedes 2024 | −0.42 ± 0.17 | +0.55 ± 0.20 | 646/64, 630/66 | 584/27, 729/30 | Strong defender |
| ALB, SAR, COL | Williams 2024 | −0.78 ± 0.18 | +0.17 ± 0.17 | 773/36, 447/22, 158/10 | 688/53, 494/46, 134/14 | Strong defender |

Roles come from the shrunk rating against its posterior sd (`ROLE_Z = 1`). A rating ≥ 1 se is a strength. Both strengths give `All-rounder`, attack only gives `Aggressive attacker`, and defence only gives `Strong defender`. With no strength, a weakness ≤ −1 se gives `Passive`, and everything else is `Balanced`. The roles describe the driver in their car. Several ratings are close to the line, so the simulator uses the numbers and the labels are only descriptive. Only attack − defence enters a battle, so the ratings are relative.

**Research check.** Reputations from pundits and the F1 24 game (Sainz and Alonso as top defenders, Pérez with the most passes in 2023, Verstappen's racecraft) are not confirmed at the driver level once pace and car are accounted for. Pérez's 107 passes and Verstappen's 10 passes conceded are explained by Red Bull's pace. The car picture is plausible: Red Bull 2023 was strong both ways and Williams 2024 is hard to pass but rarely passes. Aggression and incident risk are not modelled, because the battle data has no contact or penalty labels (future work: OpenF1 race-control messages).

**Example.** Monza (factor 0.91), gap 0.6 s, attacker 0.5 s/lap faster, equal tyres, DRS:

| Battle | attacker_rating | defender_rating | Pass chance per lap |
|---|---|---|---|
| average vs average | 0 | 0 | 8.4% |
| LEC (top attacker) vs average | +0.17 | 0 | 9.8% |
| average vs RUS (top defender) | 0 | +0.56 | 5.0% |
| LEC vs RUS | +0.17 | +0.56 | 5.8% |
| ALB (weakest attacker) vs average | −0.78 | 0 | 4.0% |
| ALB vs RUS | −0.78 | +0.56 | 2.3% |
| SAI vs LEC (team-mates: own parts only) | +0.004 | −0.000 | 8.4% |

**API.**

- `load_driver_profiles()` loads the profiles.
- `driver_ratings(profiles, driver)` returns `(attack, defence)` in logit units, and `(0, 0)` for an unknown driver.
- `battle_ratings(profiles, attacker, defender)` returns `(attacker_rating, defender_rating)`. Between team-mates in the same car it uses only their own parts.
- `driver_role(profiles, driver)` returns the role label.

Pass the ratings as `attacker_rating` / `defender_rating` to `overtake_probability`.

**Limitations.** There are only two seasons of data. Driver and car can only be separated by comparing team-mates in the same car, across their battles with other cars. With two drivers per car this contrast is noisy, so small driver effects (below about 0.15 logit) cannot be seen. Ratings are averages over the season and do not follow upgrades within a season. The car term may also absorb part of a pace-estimate bias. A driver's rating uses their latest car in the data. A 2025 driver or car is unknown and gets 0.

Run: `python -m src.driver_profiles` (CV, fit, diagnostics; writes `config/driver_profiles.json`; about 10 s)

## Tech Stack

- Python 3.11+
- FastF1
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Plotly
- Streamlit
- Pytest

## Limitations

This is a portfolio and learning project, not a professional F1 strategy system. Real-world race strategy depends on many unpredictable factors, including accidents, reliability issues, team orders, driver decisions, changing weather, and tyre condition details that may not be publicly available.

The goal is to build a transparent and explainable decision-support simulator rather than reproduce real race results perfectly.

## Future Improvements

- Dynamic strategy updates during a live race
- Rain and wet-tyre modelling
- Virtual Safety Car and red-flag scenarios
- Circuit-specific overtaking and pit-loss models
- More advanced tyre-degradation models
- Historical backtesting across multiple seasons
- Interactive strategy comparison dashboard

## Author

[Umut Kahraman](https://github.com/umutk11)
