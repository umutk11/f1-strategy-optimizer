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
- **No traffic model yet:** laps behind other cars count as clean-air laps; traffic is added in a later phase.
- **Result (Monza 2024):** in-sample MAE 0.40 s on 921 laps. Hard degrades 0.049 s/lap, Medium 0.034 s/lap, and Medium is 0.39 s slower than Hard (graining on the Medium was reported in this race). The worst predictions are all slower-than-predicted laps in traffic or at the end of the race.

## ML Pace Model Check

`src/ml_pace_model.py` compares the baseline with scikit-learn's `HistGradientBoostingRegressor` (no new dependency, unlike XGBoost).

- **Time-based split:** train on laps 2–42 (first 80% of the race), test on laps 43–53. Random splits would leak future laps into training.
- **Features:** driver, team, compound, tyre life, lap number and circuit. Circuit has a single value until more races are added.
- **Result (Monza 2024, clean laps):**

| Model | Train MAE | Test MAE |
|---|---|---|
| Baseline | 0.371 s | **0.517 s** |
| HistGradientBoosting | 0.184 s | 0.687 s |

- **Decision: keep the baseline.** The ML model fits the training laps better but is worse on future laps, so no model file is saved. There are two reasons:
  - Tree models cannot extrapolate. Lap number and tyre life in the test laps go beyond the training range, so the model's prediction stays the same after lap 42 and misses the fuel burn-off. On average it predicts the test laps 0.44 s too slow, while the baseline's bias is 0.01 s.
  - With about 720 training laps from a single race, the model overfits (train 0.18 s vs test 0.69 s).
- Reconsider ML when several races are available and the target is fuel-corrected.

Run: `python -m src.ml_pace_model`

## Race State and Timing

`src/models.py` holds the race state (`CarState`, `RaceState`) and the timing rules:

- Cars are ordered by `distance_completed` (laps), then by `total_time`; retired cars are placed last.
- `gap_to_leader` and `interval_to_ahead` compare cars when they cross the same line, so they are never negative.
- A car is shown as `+1 LAP` when it is at least one leader lap behind.
- A timing snapshot is saved after every lap to `outputs/timing_snapshots.csv`.

Check: `python -m src.models` replays the real Monza 2024 lap times through the timing system. Gaps match the official result for every car except MAG and RIC, which differ by exactly their 10 s and 15 s time penalties (penalties are not in the lap data).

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
