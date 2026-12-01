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
- A car's planned pit-in laps are stored in `CarState.pit_laps`; `pit_in` is set for the lap just completed when it is one of them (the replay takes them from `IsPitInLap`). Pit loss and tyre change are not applied yet.
- A timing snapshot is saved after every lap to `outputs/timing_snapshots.csv` (with a `pit_in` column).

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
