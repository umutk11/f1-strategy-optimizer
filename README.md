# F1 Pit Strategy Optimizer

[![tests](https://github.com/umutk11/f1-strategy-optimizer/actions/workflows/tests.yml/badge.svg)](https://github.com/umutk11/f1-strategy-optimizer/actions/workflows/tests.yml)

An ML-informed race strategy simulator for Formula 1.

It simulates a full F1 grid lap by lap (pace, tyre degradation, pit stops, traffic and overtaking, Safety Cars) and searches every sensible pit-stop plan for one target driver in a Monte Carlo run, then recommends the plan with the best expected result. All models are fitted on public timing data, and their checks are in this README.

> **Project status:** V1 complete, and the V2 reactions work is done: a stop gain (undercut, overcut, cover, SC/VSC) for every car, one new data-fitted SC/VSC term in the pit model, and reactive pit policies for the target car (see [Reactions (V2)](#reactions-v2) and [Future improvements](#future-improvements)). V3 adds track position: traffic calibration, a rejoin projection in the pit model and projection rules for the target ([Track Position (V3)](#track-position-v3)). V4 is calibration work: the pit-decision inputs now use the pit-lane time the model was fitted on, the race simulation is faster with identical results, and the SC call-lap gain shapes and the SC stop excess were measured; the V4 validation reruns (simulator, reactions, final Monte Carlo, backtest) are done ([Calibration (V4)](#calibration-v4)). V5 checks the pace fit: two changes to the tyre terms were tested and rejected, the uncertainty of the best stop lap is measured, and the SC stop share is compared like for like ([Pace uncertainty (V5)](#pace-uncertainty-v5)). V6 works on realism: a scorecard against the real race, and each race replayed with its own tyre life, which fixes the one-stop share ([Realism (V6)](#realism-v6)). V7 makes the final Monte Carlo run 22% faster with the same result: a sequential final stage and faster helpers ([Runtime and consistency (V7)](#runtime-and-consistency-v7)). V8 fixes the follow model the simulator ran, finds and fixes a gap in the policy search, brings the final run under 10 minutes and adds a strategy robustness report and a cleaner dashboard ([Accuracy, runtime and features (V8)](#accuracy-runtime-and-features-v8)). V9 cuts the final run to about 3.5 minutes with identical results, measures where the race-time bias and the late first stop come from, and adds a pit-window chart and a one-page strategy brief ([Runtime, accuracy and features (V9)](#runtime-accuracy-and-features-v9)). V12 gives every driver research- and data-based traits, and V13 measures them on track (a Drivers tab), adds a per-driver stint length, makes the search about 2.1× faster with identical results, and adds two pass-model terms and a converged pit-model fit; every stored output is regenerated on the final V13 model ([V13 summary](#v13-summary)). V14 counts the passes like for like, lets the pass draw and the rejoin projection read the pace advantage on the measured scale with a fitted saturating pace term, takes another 13–18% of CPU off a race with identical results, and adds in-race re-optimisation, a new search from the decision lap after an SC, a rival's stop or a pace change ([In-race re-optimisation (V14)](#in-race-re-optimisation-v14)), and reactive rivals as an optional scenario mode ([Reactive rivals (V14)](#reactive-rivals-v14)); every stored output is regenerated on the final V14 model ([V14 summary](#v14-summary)). The simulator, the strategy optimiser, the Monte Carlo run, the Streamlit dashboard and a backtest on two past races are finished and tested. The project is calibrated for one circuit (Monza, with the 2024 Italian Grand Prix as the main case). See [Assumptions and V1 limits](#assumptions-and-v1-limits) and [Future improvements](#future-improvements).

![Dashboard: recommended plan and top 5 plans for LEC at Monza 2024 (10 simulated races)](docs/images/dashboard.png)

## Contents

- [Problem Statement](#problem-statement)
- [First Case Study: 2024 Italian Grand Prix](#first-case-study-2024-italian-grand-prix)
- [V1 Scope](#v1-scope)
- [Architecture](#architecture)
- [Installation](#installation)
- [Running the Dashboard and the CLIs](#running-the-dashboard-and-the-clis)
- [Example Output](#example-output)
- [Data Sources and Usage Notes](#data-sources-and-usage-notes)
- [Model Metrics](#model-metrics)
- [Backtest](#backtest)
- [Assumptions and V1 limits](#assumptions-and-v1-limits)
- [Testing](#testing)
- [Future improvements](#future-improvements)
- [Model details](#model-details)
- [License](#license)

## Problem Statement

Pit-stop strategy is not only about choosing the fastest tyre compound. A good decision also depends on:

- Tyre degradation over a stint
- Pit-lane time loss
- Traffic after rejoining the circuit
- Gaps to the leader and the car ahead
- DRS and overtaking opportunities
- Safety Car and Virtual Safety Car scenarios
- Strategies used by the other cars on the grid

This project models these factors, races every candidate plan against the same simulated grid many times, and identifies the plan with the best expected outcome and its risk.

## First Case Study: 2024 Italian Grand Prix

The first backtesting case for this project is the **2024 Italian Grand Prix at Monza**.

| Item | Value |
|---|---|
| Circuit | Monza |
| Race length | 53 laps |
| Target driver | Charles Leclerc |
| Main question | Can the simulator identify why a one-stop strategy was competitive against two-stop alternatives? |

This race is a useful first case because it provides a meaningful comparison between Ferrari's successful one-stop approach and McLaren's more conservative two-stop strategy. The [Backtest](#backtest) adds Monza 2023 (VER, SAI).

## V1 Scope

V1 simulates dry races. Its capabilities:

- Simulate the F1 grid (19 cars at Monza 2024: TSU retired on lap 7 and has no clean laps)
- Model driver and team pace, fuel burn and lap-to-lap variability
- Model the dry compounds the race's data supports (Medium and Hard at Monza 2024, which had only one clean Soft lap)
- Estimate tyre degradation during each stint
- Simulate pit-stop loss (with random stationary time) and the pit-lane rejoin position
- Track live race order, gap to leader and interval to the car ahead
- Apply traffic, DRS, DRS trains and a data-driven overtaking model with car ratings
- Sample Safety Car and Virtual Safety Car periods from a model fitted on 41 dry races
- Let every other car choose its own stops with a pit decision model fitted on 41 races
- Compare one-stop, two-stop and three-stop strategies automatically
- Run Monte Carlo simulations on a process pool to account for uncertainty
- Display results in a Streamlit dashboard
- Backtest the simulator and the optimiser against two real races

## Architecture

Solid arrows are the main Python imports (`from src.x import ...`); dotted arrows are data files one module writes and another reads. The fitted models also write their parameters to `config/*.json`, which the race simulator loads through the same modules.

```mermaid
flowchart LR
    subgraph data["Data"]
        RAW[("data/raw<br/>FastF1, Monza 2024<br/>notebooks/01_eda.ipynb")]
        OF1[("OpenF1 API 2023–2024<br/>data/cache/openf1")]
        REF[("data/reference (in git)<br/>Monza 2024 results,<br/>Monza 2023 OpenF1 race")]
        DP["src/data_processing"]
        PD["src/pit_data"]
        OD["src/overtake_data"]
        CF["src/circuit_features"]
    end

    subgraph models["Models"]
        PM["pace_model"]
        PV["pace_variability"]
        PIT["pit_model"]
        PDEC["pit_decision"]
        STR["strategy"]
        OM["overtake_model"]
        DPR["driver_profiles"]
        SC["safety_car"]
    end

    subgraph sim["Simulation and search"]
        RSTATE["models<br/>(race state, timing)"]
        RS["race_simulator"]
        SG["strategy_generator"]
        OPT["optimizer"]
        MC["monte_carlo"]
    end

    subgraph out["Outputs"]
        DASH["dashboard"]
        APP["app/streamlit_app.py<br/>app/dashboard_page.py"]
        BT["backtest"]
    end

    RAW -.-> DP
    DP -. "data/processed/monza_2024_laps.csv" .-> PM
    RAW -. "copy" .-> REF
    OF1 -. "copy" .-> REF
    REF -. "race results" .-> RS
    REF -. "Monza 2023 race" .-> BT
    OF1 -.-> PD
    OF1 -.-> CF
    PD --> OD
    PD --> PDEC
    PD --> PV
    PD --> SC
    PD --> STR
    OD --> PV
    OD --> OM
    OD --> DPR
    CF --> OM
    OM --> DPR
    PM --> PIT
    PM --> OM
    PDEC --> STR

    PM --> RS
    PV --> RS
    PIT --> RS
    PDEC --> RS
    STR --> RS
    OM --> RS
    DPR --> RS
    SC --> RS
    CF --> RS
    RSTATE --> RS

    PDEC --> SG
    STR --> SG
    RS --> OPT
    SG --> OPT
    OPT --> MC
    RS --> MC

    MC --> DASH
    RS --> DASH
    SG --> DASH
    DASH --> APP
    RS --> APP
    SG --> APP

    DP --> BT
    PD --> BT
    RS --> BT
    SG --> BT
    OPT --> BT
    MC --> BT
```

| Layer | Modules | Role |
|---|---|---|
| Data | `data_processing`, `pit_data`, `overtake_data`, `circuit_features` | clean the Monza 2024 laps; build the 2023–2024 lap, pit-stop and battle datasets and the circuit covariates from OpenF1 |
| Models | `pace_model`, `pace_variability`, `pit_model`, `pit_decision`, `strategy`, `overtake_model`, `driver_profiles`, `safety_car` | lap time, lap-to-lap noise, pit loss, when to pit and which tyre, strategy rules and stint limits, passing and following, car ratings, SC/VSC periods |
| Simulation | `models`, `race_simulator` | race state and timing; one full race lap by lap |
| Search | `strategy_generator`, `optimizer`, `monte_carlo` | candidate plans, successive-halving search with common random numbers, process-pool runs |
| Outputs | `dashboard` + `app/`, `backtest` | Streamlit app; comparison with real races |

Supporting checks: `pace_validation` (rolling-origin pace check), `ml_pace_model` (ML comparison), `pit_analysis` (pit-stop statistics).

## Installation

Python 3.11 (the project is developed on 3.11.7). Run the commands from the repository root.

**Windows PowerShell:**

```powershell
git clone https://github.com/umutk11/f1-strategy-optimizer.git
cd f1-strategy-optimizer
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first, or call `.venv\Scripts\python.exe` directly.

**bash (Linux, macOS, Git Bash):**

```bash
git clone https://github.com/umutk11/f1-strategy-optimizer.git
cd f1-strategy-optimizer
python3.11 -m venv .venv
source .venv/bin/activate        # Git Bash on Windows: source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

**Data:** a fresh clone needs no download. Everything the simulator, the optimiser, the Monte Carlo run, the dashboard, the backtest and the test suite read is in git: the processed datasets in `data/processed`, the fitted models in `config/`, and in `data/reference` the official Monza 2024 classification (`monza_2024_race_results.csv`, a copy of the FastF1 file) and the OpenF1 files of the Monza 2023 backtest race (`openf1/9157`). Only the commands that rebuild a dataset or refit a model from every race need data that is not in git (see [Data Sources and Usage Notes](#data-sources-and-usage-notes)):

- `python -m src.data_processing` rebuilds `data/processed/monza_2024_laps.csv` from the Monza 2024 FastF1 files in `data/raw`. Run `notebooks/01_eda.ipynb` once first to download them (network; Jupyter is not in `requirements.txt`, so open the notebook in VS Code or install Jupyter separately).
- `python -m src.safety_car` and `python -m src.circuit_features` read every 2023–2024 race from `data/cache/openf1`. Run `python -m src.pit_data` once first (network; long on the first run because of the API rate limit). It also rebuilds the committed lap and pit-stop datasets.

Without these files the commands stop with a message that names the missing path and the command to run.

## Running the Dashboard and the CLIs

**Dashboard** (opens at `http://localhost:8501`; details in [Dashboard (Phase 10)](#dashboard-phase-10)):

```
streamlit run app/streamlit_app.py
```

**Command-line tools** (all from the repository root, inside the virtual environment):

| Command | What it does | Time (development machine) |
|---|---|---|
| `python -m src.monte_carlo --driver LEC --mode debug --workers 8` | Monte Carlo strategy search, 10 scenarios; `--mode quick` 100, `--mode final` 1000; saves `outputs/mc_*` | ≈ 35–70 s (debug), ≈ 1.5–3 min (quick) in V1; ≈ 8–9 min with 12 workers (final, V2); ≈ 3.5 min with 8 workers (final, V9); 31 s (quick) and 44 s (final) with 8 workers (V13); 46 s (quick) and 84 s (final) with 8 workers (V14, on an idle machine on 2026-12-30, where the V13 code took 51 s and 109 s) |
| `python -m src.optimizer --driver LEC --scenarios 200` | the Phase 8 search in one process; saves `outputs/strategy_top5_<driver>.csv` | ≈ 15 min for 200 scenarios (V2); 8,240 races in 502 s (V13, while the test suite ran); 8,070 races in 792 s (V14, idle machine) |
| `python -m src.backtest --workers 8` | Monza 2024 and 2023 backtest (`--races monza_2024 monza_2023`, `--scenarios`, `--sim-races`, `--seed`); saves `outputs/backtest_*.csv` | ≈ 10 min (614 s with `--workers 12`, V2); 105 s with `--workers 8` (V13); 167 s (V14, idle machine) |
| `python -m src.race_simulator` | 200 seeded races of Monza 2024 with the validation tables | ≈ 25–45 s (V2); ≈ 13 s (V13); 16.5 s (V14, idle machine; the V13 code 16.9 s the same day) |
| `python -m src.realism` | realism scorecard: simulated races against the real race, metric by metric with tolerances, each row the mean of 4 seeds (`--seeds`, `--workers`; [`docs/realism.md`](docs/realism.md)) | ≈ 30–40 s (V10); ≈ 12 s (V13); 13 s (V14, idle machine) |
| `python -m src.race_life` | each race's own tyre life from its stops; writes `config/race_tyre_life.json` | ≈ 5 s |
| `python -m src.start_order` | lap-1 reordering, real races against the start model; writes `data/reference/lap1_order_2023_2024.csv` (needs the OpenF1 cache) | ≈ 20 s |
| `python -m src.sensitivity --driver LEC --scenarios 100 --workers 4` | strategy robustness (V8): re-ranks a short list of plans (the best 3, the best of each stop count, rank 1 with its first stop moved ±3 / ±6 laps) under one-at-a-time changes: SC ×0 / ×2, pit loss ±2 s, degradation ×0.8 / ×1.2, prior tyre life; writes `outputs/sensitivity_LEC.csv` ([`docs/sensitivity.md`](docs/sensitivity.md)) | ≈ 5 min (V8); 90 s with `--workers 8` (V13); 164 s with `--workers 8` (V14, idle machine) |
| `python -m src.pit_window --driver LEC --scenarios 200 --workers 4` | pit window (V9): every one-stop M-H / H-M plan, fixed and with the SC rule, at every first-stop lap, on the same fresh races; gap to the best lap with its paired SE; writes `outputs/pit_window_LEC.csv` ([`docs/pit_window.md`](docs/pit_window.md)) | ≈ 6 min (4 workers, V9); 52 s (4 workers, V13); 66 s (4 workers, V14, idle machine) |
| `python -m src.brief --driver LEC` | strategy brief: a one-page Markdown summary of the stored run (the recommended plan in words, the gap to the next plans with its SE, the near tie, the extrapolation warning, the stored robustness check and pit window when they belong to the plan, the assumptions and short caveats); writes `outputs/brief_LEC.md` ([`docs/brief.md`](docs/brief.md)) | ≈ 2 s |
| `python -m src.driver_character --races 1000 --workers 8` | driver character (V13): the same green races with the driver traits on and off, each driver's measured signature with a bootstrap SE; writes `outputs/driver_character.csv`, read by the dashboard's Drivers tab ([`docs/driver_character.md`](docs/driver_character.md)) | ≈ 40 s (8 workers, V13); 86 s (8 workers, V14, idle machine) |
| `python -m src.live_strategy --driver LEC --at-lap 20 --event sc --workers 4` | in-race re-optimisation (V14): a new search from the decision lap after an event (`--event sc/vsc/rival/pace/none`, `--rival`, `--pace-delta`, `--degradation-delta`, `--plan`), against continuing the pre-race plan on fresh seeds; writes `outputs/live_LEC_<event>_L<lap>.csv`; `--study` runs the study and writes `outputs/live_study_LEC.csv` ([`docs/live_strategy.md`](docs/live_strategy.md)) | 29–57 s at 100 scenarios (3–4 workers); 25 s with 8 workers on the final V14 model (idle machine); the study about 20 min (3 workers, V14) |
| `python -m src.rival_response --driver LEC --workers 8` | reactive rivals (V14): the stored search's top policies and a one-stop grid against the data-model rivals and against direct rivals that cover, undercut and overcut LEC by stop-gain rules, on common seeds; writes `outputs/rival_response_LEC.csv` ([`docs/rival_response.md`](docs/rival_response.md)) | 35 min with 8 workers (58,400 races, final V14 model); ≈ 45 min of compute with 3 workers in the first V14 run (62,400 races) |
| `python -m src.data_processing` | rebuilds `data/processed/monza_2024_laps.csv` from `data/raw` | a few seconds |
| `python -m src.pit_data` | downloads (cached) the 2023–2024 OpenF1 races and builds the lap and pit-stop datasets | long on the first run (API rate limit) |
| `python -m src.overtake_data` | builds the battle dataset from the lap dataset | ≈ 2 s |

`python -m src.monte_carlo --help` (and the same for `optimizer` and `backtest`) lists every option. The model-fitting CLIs (`pit_decision`, `overtake_model`, `driver_profiles`, `safety_car`, `pace_variability`, `pace_validation`, `ml_pace_model`, `pit_model`, `strategy`, `circuit_features`) are described in their sections under [Model details](#model-details).

## Example Output

The screenshot at the top is the dashboard after **Run simulation** with LEC, Monza 2024, any starting tyre, Safety Car likelihood 1x, 10 simulated races and 8 parallel processes (1,360 races; 53 s on a machine shared with other jobs): the recommended plan M24 → H29 as a compound-coloured stint bar with its near-tie badge (one stop, average finish P2.3, P(win) 20%, P(podium) 90%; at this tiny size 7 other plans are within 0.5 s or 2 SE) and the top 5 plans, all one-stops. Below that the app replays a typical race with the plan: the final classification in timing-screen format, gap and interval charts, every car's position and the tyre stints. The same run from the command line (`python -m src.monte_carlo --mode debug --workers 8`) gives the same table.

With 10 races this is a smoke run, and the screenshot is from V1 (fixed plans). The V2 result is the 1000-scenario run in [Monte Carlo Run (Phase 9)](#monte-carlo-run-phase-9): rank 1 `M-H_p25~w2c0u0.5n0` (M25 → H28 with cover, undercut and SC/VSC rules), with the top 5 policies of `M-H_p25` a statistical tie, and the best 2-stop 18.6 s slower (V1: `M-H_p23`, 16.0 s). In V3 rank 1 is `M-H_p25~w2c0n0a0t1` (the same M25 → H28 with the projection rules), again tied with the other top policies, and the best 2-stop is 18.3 s slower ([Track Position (V3)](#track-position-v3)). In V4 the base plan moves to M23 → H30 (`M-H_p23~w0n0`, the SC/VSC rule only, tied with the other top policies) and the best 2-stop is 18.1 s slower ([Calibration (V4)](#calibration-v4)). Since V8, and again on the final V13 and V14 models, rank 1 is M26 → H27 with the SC/VSC rule (`M-H_p26~w0n0`; V14: average finish P1.83, P(win) 47%, P(podium) 95%; V13 P1.89, 44%, 94%). In V14 it is a near tie with the same rule on laps 23–25 (within 0.3 s), and the best 2-stop is 16.7 s slower (V13: tied with seven M25 → H28 policies, 2-stop +17.5 s; [V14 summary](#v14-summary)).

## Data Sources and Usage Notes

| Source | Used for | How it is obtained |
|---|---|---|
| [FastF1](https://github.com/theOehrly/Fast-F1) 3.9 | Monza 2024 laps, results, weather and event data (the main case) | `notebooks/01_eda.ipynb` downloads them to `data/raw` (git-ignored); `python -m src.data_processing` checks and cleans them into `data/processed/monza_2024_laps.csv` |
| [OpenF1](https://openf1.org) API | 2023–2024 laps, stints, pit stops, race control (SC/VSC), position and car data for the multi-race models, and the Monza 2023 backtest race | `python -m src.pit_data` downloads every race once into `data/cache/openf1` (git-ignored) and builds the datasets; `python -m src.overtake_data` builds the battle dataset; `python -m src.circuit_features` the circuit covariates |

**What is committed and what is not:**

- **In git:** the processed datasets in `data/processed` (`monza_2024_laps.csv`, `pit_laps_2023_2024.csv.gz`, `pit_stops_2023_2024.csv`, `overtake_battles_2023_2024.csv.gz`), the fitted models and circuit data in `config/*.json`, and the result files in `outputs/` that the README quotes. So the multi-race models can be refitted without downloading anything.
- **In git, in `data/reference`** (about 0.6 MB): the inputs of the simulator and the backtest that come from the git-ignored folders, copies with the same content (the CSV is stored with LF line endings): `monza_2024_race_results.csv` (the official Monza 2024 classification from `data/raw`, 5.8 KB) and `openf1/9157/*.json` (the nine OpenF1 endpoints of the Monza 2023 race the backtest reads, from `data/cache/openf1`; `laps.json` is 516 KB). The simulator and the backtest read these copies and fall back to `data/raw` and `data/cache/openf1` if they are missing. They hold public timing and classification data only (driver names, teams, lap times, race-control messages, weather). The files in `data/reference` are F1 timing data from FastF1/OpenF1 and are not covered by the MIT license; F1 data belongs to its owners.
- **Not in git** (`.gitignore`): `data/raw` (the FastF1 files), `data/cache` (the FastF1 and OpenF1 HTTP caches, about 50 MB), `.venv` and `.env`.
- `tests/test_data_processing.py` skips its raw-data rebuild check when `data/raw` is missing (see [Installation](#installation)).
- Column definitions: `docs/data_dictionary.md` and `docs/data_frames.md`.

**Usage notes:**

- The data is used for a non-commercial portfolio project. FastF1 and OpenF1 are unofficial sources and are not associated with Formula 1; F1 data and trademarks belong to their owners.
- FastF1 3.9 needs an F1 account for live-timing downloads of some sessions: a FastF1 download of Monza 2023 failed during the backtest, which therefore reads the race from the OpenF1 cache (`docs/backtest.md`).
- OpenF1 has no sector or pit-lane times, so OpenF1 laps mark pit laps only, and lap 1 is timed about 0.4 s longer than in FastF1 (the start model absorbs it).
- Lap data has no time penalties, so real reference times leave them out (MAG 10 s and RIC 15 s at Monza 2024).

## Model Metrics

The key validated numbers, each from the section linked in the last column. All cross-validation is grouped by race (no race is split between training and test).

| Model | Check | Result | Details |
|---|---|---|---|
| Pace model (Monza 2024) | in-sample MAE / rolling-origin MAE (next 8 laps) / test MAE on laps 43–53 | 0.40 s / 0.473 s / 0.507 s (HistGradientBoosting 0.687 s, not used) | [Pace Model Assumptions](#pace-model-assumptions), [ML Pace Model Check](#ml-pace-model-check) |
| Pace variability (45 races) | 80% interval coverage of forecast windows, other season / Monza 2024 8-lap totals | 82–85% / 69.7% | [Pace Uncertainty](#pace-uncertainty), [Pace Variability](#pace-variability) |
| Pit loss (Monza 2024) | median green-flag loss (30 stops) | 24.98 s (config 25.0 s) | [Pit Model](#pit-model) |
| Pit decision (41 races, 44,460 laps) | per-lap CV log-loss (held-out race at its average tyre life) / race log-likelihood per lap with the race tyre life integrated out | V2 (`sc_gain`): 0.0999 / 0.0922 (Phase 7c 0.1007 / 0.0924; constant rate 0.1271) | [Pit Decision Model](#pit-decision-model), [`docs/stop_gain_model.md`](docs/stop_gain_model.md) |
| Pit decision, simulation check (37 held-out races) | 1 / 2 / 3+ stops; SC stops on the call lap | V2: 43 / 46 / 11% (real 41 / 49 / 9%); 60% (Phase 7c 58%, real 72%) | [Pit Decision Model](#pit-decision-model) |
| Overtaking (45 races, 14,460 battles) | pass model CV log-loss / Brier; with car ratings | 0.1408 / 0.0411 (constant 0.2656 / 0.0690); 0.1383 | [Overtaking Model](#overtaking-model), [Driver Profiles](#driver-profiles) |
| Following model | CV RMSE of time lost on held-up laps within 2.5 s (race CV / cross-season / leave-circuit-out) | V8: 0.4458 / 0.4447 / 0.4467 (as simulated before V8: 0.4484 / 0.4477 / 0.4493; unconditional penalty 0.565 s on all held-up laps) | [Overtaking Model](#overtaking-model), [Accuracy, runtime and features (V8)](#accuracy-runtime-and-features-v8) |
| Safety Car model (41 dry races) | P(≥ 1 SC) / P(≥ 1 VSC) per race, model vs observed | 0.51 / 0.29 vs 0.49 / 0.32 (Monza 0.49 / 0.28) | [Safety Car Model](#safety-car-model) |
| Race simulator (Monza 2024, 200 races, V14) | green races: Spearman / position error vs official; 1 / 2 / 3+ stops (green; all races) vs real; SC stops on the call lap; stops under SC (at the real SC mix); traffic per car | 0.88 / 2.08 places; 45 / 53 / 2% green and 38 / 56 / 6% all vs 47 / 47 / 5%; 74.7% (real 73.7%); 10.1% (real 10.4%); 7.8 s in green races (V13 8.5 s; V6 6.3 s; real ≈ 3.6 s at Monza 2024, see V8). V13: 0.88 / 2.11, 45 / 52 / 3% and 39 / 56 / 6%, 74.7%, 9.9%. V8: 0.87 / 2.16, 46 / 51 / 3% and 40 / 55 / 6%, 75.9%, 10.05% | [Race Simulator](#race-simulator) |
| Optimiser (LEC, 1000 scenarios, V14) | recommended plan; gain of its reactions on fresh seeds; gap of the best 2-stop / 3-stop | `M-H_p26~w0n0` (one-stop M26 → H27 with the SC/VSC rule, the same as V8 and V13; V7 M20 → H33), a near tie with the same rule on laps 23–25 (+0.11 to +0.28 s, SE 0.08–0.11); +2.92 s (SE 0.65) over the fixed `M-H_p26`; +16.7 s (SE 1.8) / +38.2 s (SE 3.4) on the 30 scenarios they ran. V13: 7 tied M25 policies, +2.90 s (SE 0.63), +17.5 / +39.2 s. V8: 11 tied one-stops, +2.79 s (SE 0.60), +14.7 / +40.5 s | [Accuracy, runtime and features (V8)](#accuracy-runtime-and-features-v8) |
| Monte Carlo runtime (V14) | 1000 scenarios, `--workers 8` (11,600 races: the search keeps 5 finalists) | 84 s (search 83 s, 0.007 s per race) on an idle machine on 2026-12-30; the V13 code the same day 109 s for 14,360 races (search 108 s, 0.008 s per race), so V14 is 23% faster per run and 5% per race; V13 on 2026-12-29 44 s (that day the machine ran about 1.5x faster: the race simulator CLI took 11.2 s against 16.9 s); V9 ≈ 206 s for 18,570 races (193 / 219 s), V8 568 s, V7 723 s, V6 924 s, V4 1,219 s | [Runtime, accuracy and features (V9)](#runtime-accuracy-and-features-v9) |
| Realism scorecard (4 seeds × (40 green + 60 SC/VSC races), V14) | simulated vs real, each metric with a tolerance | V14 §2 (the final V14 model; rerun on 2026-12-30 with the same table): 22 of 22 in tolerance (race time bias +4.27 s, 16-seed mean 4.15 s; MAE 7.7 s; passes 31.6 vs 32); the 3 known gaps outside (first stop lap 18.5 vs 15, early passes 11.4 vs 5, front-runner close laps 70 vs 36). V14: 22 of 22 in tolerance (race time bias +3.94 s, 16-seed mean 4.10 s; MAE 7.5 s; passes 31.7 vs 32, counted like for like since V14, without in-lap battles); the 3 known gaps outside (first stop lap 18.5 vs 15, early passes 11.4 vs 5, front-runner close laps 69 vs 36). V13: 22 of 22 in tolerance (green lap median 84.89 vs 84.85 s, 1-stop share 47.5 vs 47.4%, race time bias +4.06 s (tolerance 5; 16-seed mean 4.30 s), MAE 7.2 s, passes 33.2 vs 32, SC stops 10.2 vs 10.4%); the 3 known gaps outside (first stop lap 18.5 vs 15, early passes 12.0 vs 5, front-runner close laps 73 vs 36). V8, seed 0: 22 of 22 checks in tolerance (green lap median 84.91 vs 84.85 s, 1-stop share 46 vs 47%, race time bias +4.5 s (tolerance 5), MAE 7.6 s, passes 32.1 vs 32, SC stops 9.4 vs 10.4%); 3 known gaps outside (first stop lap 19 vs 15, early passes 11.7 vs 5, front-runner close laps 71 vs 36; V6 81). V9: the 40-race bias varies between seeds (sd 0.89 s, 16-seed mean 4.31 s; 3 of 16 seeds ≥ 5 s) | [`docs/realism.md`](docs/realism.md), [`docs/realism_gaps.md`](docs/realism_gaps.md) |
| Backtest (Monza 2024, 2023, V14) | Spearman / position error with real strategies forced; with the pit model; recommended first stop vs the teams' | 0.96 / 1.1–1.2 places; 0.86–0.88 / 2.0–2.1 places; LEC +11, VER +5, SAI +6 laps (V13 +10 / +6 / +6; V8 +11 / +5 / +5; V6 +5 / +4 / +5): since the V8 SC-rule sweep the recommendation sits at or next to the Medium stint bound, see V8 | [Backtest](#backtest), [Accuracy, runtime and features (V8)](#accuracy-runtime-and-features-v8) |

## Backtest

Backtest (`python -m src.backtest`, details in [`docs/backtest.md`](docs/backtest.md)): the simulator and the optimiser were run on Monza 2024 (target LEC) and Monza 2023 (VER, SAI; OpenF1 data, same circuit models), both dry with no SC. **Final V14 model** (167 s with 8 workers): with the pit model Spearman 0.88 / 0.86 and 2.05 / 2.03 places (2024 / 2023), the 2024 favourite still PIA (41%, LEC 22%); with the real strategies forced 0.96 / 0.96, LEC wins 76%. Recommendations: LEC `M-H_p26~w0n0` (M26 → H27, **+11 laps** on the real stop, the same plan as the 1000-scenario run), VER `M-H_p25~w2c0n0a0t1` (+5), SAI `M-H_p25~w2c0n0a0t1` (+6); the real plans lose 3.5–6.9 s (SE 0.6–1.0), and in the 2023 green scenarios alone they are within noise ([`docs/backtest.md`](docs/backtest.md), V14). V13: LEC +10, VER +6, SAI +6 laps, real plans 4.0–7.3 s slower, LEC wins 70% forced. The numbers below are V4; the V6 rerun (each race's own tyre life) is in [Realism (V6)](#realism-v6) and moves LEC's recommendation from lap 23 to lap 20 (V4: V3 track position plus the V4 calibration: the rivals' pit decisions use the 24.6 s pit-lane time the pit model was fitted on). With every car forced onto its real strategy, the simulated finishing order matches the official one closely: Spearman 0.96 and about 1.1 places mean error in both races, and LEC wins 70% of the 2024 races. When the pit model chooses every car's strategy, the error grows to Spearman 0.86–0.88 and 2.0–2.1 places, and the 2024 favourite becomes PIA (40%, LEC 23%), because the model gives the two-stopping McLarens a one-stop. Race times: the lead-lap bias is −0.6 s (MAE 4.2 s) in 2024 but +9–11 s in 2023, where the front-runners come out 10–19 s too slow (traffic cost; the config pit loss is 25.0 s against 23.2 s measured). The optimiser gets the stop count right for all three targets (one stop), and every recommendation is a reactive policy of a lap-23 or lap-25 one-stop. **It still recommends stopping 5–8 laps later than the teams did** (LEC +8, VER +5, SAI +6 laps; V3 +10 / +4 / +6; see Known limitations). On the same 100 seeds the real plans, run as fixed plans, lose 3.7–7.9 s (5–10 paired SE; 1.6–6.0 s in the green scenarios alone) and rank 11th–15th of 12–16 finalists. The V4 pit-loss fix moved LEC's first stop two laps earlier; the gap to the teams remains. The pit model is in-sample for Monza (both races are in its 41 training races), but no parameter was chosen by a backtest outcome. Each race's pace is fitted on its own laps, so this backtest tests the strategy, start, traffic and pit models given the real pace; it is not a pre-race forecast.

| Race | Mode | Spearman | Mean abs. position error | Sim winner (share) | Lead-lap time bias / MAE |
|---|---|---|---|---|---|
| Monza 2024 | pit model (free) | 0.88 | 2.01 | PIA 40% (LEC 23%) | −0.6 / 4.2 s |
| Monza 2024 | real strategies forced | 0.96 | 1.09 | LEC 70% | +4.9 / 6.1 s |
| Monza 2023 | pit model (free) | 0.86 | 2.07 | VER 52% | +9.5 / 10.7 s |
| Monza 2023 | real strategies forced | 0.96 | 1.14 | VER 62% | +11.1 / 11.1 s |

| Target | Real plan (finish) | Recommended (V4) | Real plan's rank | Race-time gap of the real plan (paired SE) | V3 recommended, gap | V2 recommended, gap | V1 recommended, gap |
|---|---|---|---|---|---|---|---|
| Monza 2024, LEC | M15 → H38 (P1) | `M-H_p23~w0n0` (M23 → H30, SC/VSC rule) | 15 of 16 | +7.9 s (0.8) | `M-H_p25~w2c0u0sn0`, +7.9 s (0.9) | `M-H_p25~w4c0u0.5n0`, +8.8 s (0.8) | H27 → M26, +6.6 s (1.1) |
| Monza 2023, VER | M20 → H31 (P1) | `M-H_p25~w4c0u0sn0` (M25 → H26, cover, undercut, stay out, SC/VSC, window 4) | 14 of 15 | +3.7 s (0.8) | `M-H_p24~w2c0u0.5n0`, +3.8 s (0.8) | `M-H_p25~w0n0`, +3.8 s (0.7) | M25 → H26, +2.0 s (0.8) |
| Monza 2023, SAI | M19 → H32 (P3) | `M-H_p25~w0n0` (M25 → H26, SC/VSC rule) | 11 of 12 | +4.3 s (0.7) | `M-H_p25~w0n0`, +4.4 s (0.7) | `M-H_p25~w0n0`, +4.9 s (0.7) | H26 → M25, +2.5 s (0.8) |

The real plan runs as a fixed plan and the recommendation reacts, so part of the larger V2–V4 gap is the SC/VSC rule in the sampled SC scenarios. The tables are from `outputs/backtest_summary.csv` and `outputs/backtest_strategies.csv`.

## Assumptions and V1 limits

This is a portfolio and learning project, not a professional F1 strategy system. Real-world race strategy depends on many unpredictable factors, including accidents, reliability issues, team orders, driver decisions, changing weather, and tyre condition details that may not be publicly available. The goal is a transparent and explainable decision-support simulator rather than a perfect reproduction of real race results.

**Main assumptions:**

- **Replay, not forecast.** The pace model is fitted on the race being simulated (Monza 2024), and the pace deviations are centred on each driver's race mean. A recommendation is therefore "the best plan (since V2 possibly a reactive policy) given this race's pace", not a pre-race forecast ([Race Simulator](#race-simulator), Pace deviation).
- **One circuit.** Every circuit-specific input (pit loss, stint limits, overtaking factor, SC hazards) exists for Monza only; the dashboard offers Monza 2024 only.
- **A plan with reaction rules (V2).** The target's base plan is chosen before the start; since V2 it can be a reactive policy that moves the next stop by fixed rules (cover, undercut, stay out, SC/VSC call lap) from the stop gain, with thresholds searched by the optimiser. It does not re-optimise during the race. The other cars use the pit decision model, which reacts to SCs (scaled by the stop gain on the call lap since V2) and to rival stops on average, but does not optimise ([Strategy Optimiser](#strategy-optimiser-phase-8), [Reactions (V2)](#reactions-v2)).
- **Pit loss** is the measured full race-time cost of a stop (25.0 s at Monza), with a random stationary time and 10% slow stops; ×0.64 under SC and ×0.79 under VSC ([Pit Model](#pit-model), [Safety Car Model](#safety-car-model)).

**Out of scope for V1:**

- Wet and intermediate tyres (the strategy rules know them, but there is no wet pace or weather model)
- Red flags as their own event: they are folded into the SC hazard and run as SCs, without the free tyre change or the standing restart (Virtual Safety Cars *are* modelled)
- Mechanical failures, crashes, DNFs and driver mistakes (retirements only when forced; no SC is called for a simulated incident)
- Team orders and time penalties
- Re-optimising the strategy during the race (V2 adds fixed reaction rules for the target, not an in-race search)
- Corner-by-corner physics; passes are decided once per lap at the timing line
- Soft tyres at Monza 2024 (one clean lap in the data)

**Known limitations, measured:**

- Traffic costs about 8.2 s per car in V3 (6.5 s in the green races; V2 7.7 s) against ≈ 3.6 s in the real race; the V3 rejoin term lowered it by 0.3 s ([Track Position (V3)](#track-position-v3), [Race Simulator, Limitations (Phase 6)](#race-simulator)).
- The simulated first stops come later than in the real race: median lap 18 in the V6 green races against 15 (lap 21 before V6, when the race tyre life was drawn from the prior). Even on the real race states the pit model stops at lap 17 ([`docs/realism_gaps.md`](docs/realism_gaps.md); Phase 5b in [Race Simulator](#race-simulator)) V14 §3: the real leaders stop no earlier than the rest (median 15.5 for both), and no position or stop-cascade term holds out of sample. Two race-phase terms in the pit model (a first stint's hazard higher before half distance, a later stint's lower after 60%) are better out of sample (+37 ± 8 held-out log-likelihood) and bring the first stop 0.8 laps earlier (18.5 → 17.75 on the scorecard). They are not adopted, because the pit model's replay then gives too few two-stops (3.5 points beyond its rule).
- **Too many early passes and close front-runners (V6 scorecard):** 12.4 passes in laps 1–19 against 5, and 81 laps of the official top 6 within 1 s of the car ahead against 36 (43 real races: mean 38.5, max 73). V14, counted like for like (no in-lap battles): 11.4 and 69. Lap 1 is not the cause, nor the lap-rank pass draw (V14 §2: a plain draw takes at most 1 and 4 of them out); the front-runner excess is after lap 10 (44 laps per race against 13), 42% of it behind cars outside the top 6 on other strategies; with every real strategy forced, 9 of its 31 excess laps go (V14 §3), so it is mostly not the stop plans (the start model reorders 27 real grids like the real races). The excess builds up after the stops, among equal-pace pairs that the real teams split onto different stop counts. A wider dirty-air reach, a per-set pace offset and a speed-dependent tow were tested and rejected ([`docs/realism_gaps.md`](docs/realism_gaps.md)).
- **The recommended first stop is later than the teams' (V14: LEC +11, VER +5, SAI +6 laps; V13 +10 / +6 / +6; V8 +11 / +5 / +5; V6 +5 / +4 / +5; V4 +8 / +5 / +6).** Since the V8 SC-rule sweep the best plans wait for an SC/VSC up to the Medium's maximum observed stint (lap 26), a data bound the optimum sits on. V6's race tyre life brought the rivals' stops forward, and the target's best stop followed (LEC M23 → M20). The V3 rejoin projection and projection rules did not move it; the V4 pit-loss fix moved LEC's stop two laps earlier. Diagnosis: the Monza 2024 pace fit has low, linear degradation (Medium 0.045, Hard 0.052 s/lap, Medium only +0.29 s slower than Hard per lap), which puts the best lap for a one-stop M → H at about lap 25; the race's sampling error does not explain the gap (80% interval lap 23-29 for LEC, [`docs/stop_window_analysis.md`](docs/stop_window_analysis.md)); and the undercut pressure from rivals is near zero in the simulator (in-sample, rank 1 gains about 0.1 s from its cover and undercut rules over the SC/VSC rule alone). This is a model limitation, not a bug.
- **Late first stop at the stint bound (V8).** The optimiser's best plan stops on lap 26, the Medium max-stint bound, against LEC's real lap 15 (VER and SAI also about 5 laps earlier). The Monza 2024 lap data give the Medium and the Hard the same degradation (0.055 / 0.056 s/lap with a free slope, Medium +0.26 s), so the tyre time is lowest near mid-race (lap 24–26), and the SC window (a 15% chance of an SC/VSC between laps 15 and 26, a stop under it saves 36% of the pit loss, ≈ 1.4 s expected) moves the plan from lap 25 to the bound. No measured effect explains the teams' earlier stops: old-tyre pace in long stints shows no fall-off (the last lap before a stop is 0.15–0.20 s slow whatever the stop lap, so it does not move the timing), the undercut matches the tyre model at Monza, and there is no failure rate to fit. Monza 2024's longest Medium stint was 21 laps, so plans beyond it rely on the linear tyre rate ([`docs/realism_gaps.md`](docs/realism_gaps.md), V8 §8). The optimiser's explanation and the dashboard flag it: when a stint of the recommended plan ends on a set older than any set of that compound in the fitted race's laps (`strategy.fitted_race_tyre_life`: Medium 21, Hard 43 laps at Monza 2024), `explain` adds "Its Medium stint of 26 laps on the set is longer than any Medium stint in the race data (21): the tyre model is extrapolated there.", and the dashboard card shows the same line and hatches those laps on the stint bar.
- **Race time and traffic (V9 diagnosis).** The lead-lap race-time bias (+4.5 s at seed 0, tolerance 5) is all on the racing laps behind other cars; strategy, pit laps and lap 1 add −0.7 s. Counted the same way for both (V10 §2–3), the simulated field is not closer than the pooled real races (faster-follower laps 5.3 against 5.1 per car, laps under 1 s 10.3 against 9.9; Monza 2024 has fewer, 2.7 and 9.0), and post-stop rejoins land behind a car as often as real ones; the V9 comparison was biased by the battle data's coverage. What remains: the real pass chance is highest in a pair's first laps within 1 s and falls after, while the simulated one is flat, and the simulator's held-up floor throws a closing follower back about 0.6 s (V10 §5–6). A battle-duration term and a rejoin pass term are better out of sample but did not lower the bias, so neither was adopted ([`docs/realism_gaps.md`](docs/realism_gaps.md), V9 §1–10, V10 §1–6). That bias has a between-seed sd of 0.89 s on 40 races, so since V10 the scorecard test scores the mean of four seeds (+4.1 s).
- **Stops under SC (explained in V5, not a decision error):** at the real races' SC frequency the share is 10.0% against 10.4% real. The raw figures are 14.2% of all stops in the V3 and V4 200-race validations (V2 15.0%, before V2 13.6%), against 10.4% real. The extra stops all come on the call lap: the `sc_gain` term is linear and too steep at a high gain (Monza ≈ 9.5 s); on the call laps in its top quartile, 41% of the cars stopped against 57% predicted ([`docs/stop_gain_model.md`](docs/stop_gain_model.md)). A later V4 diagnosis traces the excess mainly to SC exposure (0.655 sampled SCs per race against 0.46 in the 37 replay races), not to the pit decision ([`docs/sc_stop_share_diagnosis.md`](docs/sc_stop_share_diagnosis.md)).
- **Cover's slope against the gap is inverted in the simulator** (V3 Monza 2024: 0.28 / 0.22 / 0.19 at 0–1 / 1–2 / 2–3 s, data 0.18 / 0.26 / 0.30); undercut success at 0–1 s is too low in the simulator and at 3–5 s too high ([Reactions (V2)](#reactions-v2), [Track Position (V3)](#track-position-v3)).
- **Two pit-loss values at Monza (V4):** the pit-decision features use `pit_model_pit_lane_s` 24.6 s, the value the model was fitted on; the race-time cost of a stop and the reactive target's policy keep the physical `pit_loss_s` 25.0 s. The validation numbers above were measured before this change.
- **A fresh clone runs the simulator, the optimiser, the Monte Carlo run, the dashboard, the backtest and the tests without a download;** only rebuilding `data/processed/monza_2024_laps.csv` (needs `data/raw`) and refitting the Safety Car model and the circuit covariates (need the full OpenF1 cache) need the download steps in [Installation](#installation).

The detailed limitation lists are in [Race Simulator](#race-simulator) (Phase 6 and 7b), [Overtaking Model](#overtaking-model), [Driver Profiles](#driver-profiles), [Strategy Optimiser](#strategy-optimiser-phase-8), [Dashboard](#dashboard-phase-10) and [`docs/backtest.md`](docs/backtest.md).

## Testing

The suite has **889 tests** in `tests/` (one file per module, plus the Streamlit app through `streamlit.testing`). Run it from the repository root:

```
python -m pytest -q
```

It takes about 4–5 minutes in one process on the development machine, and about 1.5 minutes when the test files run as separate processes at the same time. `python scripts/run_tests.py` does the latter: one pytest process per test file (`--workers N`, default all cores; other arguments go to pytest), a one-line result per file and the full output of any file that fails. GitHub Actions runs it on every push to `main` and on pull requests (`.github/workflows/tests.yml`). The three golden-output tests in `tests/test_golden.py` compare bit-exact hashes captured on Windows and are skipped on other systems, where numpy's float rounding differs in the last bits. It needs no download: in a fresh clone without `data/raw` and `data/cache` one test is skipped (last checked in V4); the skipped test rebuilds `data/processed/monza_2024_laps.csv` from `data/raw` (see [Installation](#installation)). Run one module with, for example, `python -m pytest tests/test_race_simulator.py -q`.

`tests/test_realism.py` checks the simulator against the real race ([`docs/realism.md`](docs/realism.md)): every row of the realism scorecard must stay within its tolerance, and the three known gaps are strict xfails that fail as XPASS once a change closes one. Each row is the mean over four seeds of 40 green and 60 SC/VSC races (seeds 0, 1000, 2000, 3000) with the single-seed tolerances, so one seed's noise (the race-time bias has a 0.89 s between-seed sd) does not decide a check near its edge; the four seeds run in parallel processes (about 30–40 s). `tests/test_race_invariants.py` checks the physics of full races with sampled SC/VSC periods (valid order on every lap, forward time, lap times within the real race's bounds, tyre ageing, pit losses, two compounds).

## Future improvements

Grounded in the limitations above. Status after the V2 reactions work (spec `docs/superpowers/specs/2026-12-08-pit-reactions-design.md`, plan `docs/superpowers/plans/2026-12-08-pit-reactions.md`):

- **Done in V2: undercut, overcut, cover and SC/VSC logic.** A deterministic stop gain for every car and lap (`src/stop_gain.py`); stop-gain terms tested in the pit model, with only the SC/VSC call-lap gain adopted (`sc_gain`); the simulator feeds it to every car; the target runs a reactive policy searched by the optimiser; reaction statistics in the data and the simulator ([Reactions (V2)](#reactions-v2)). The backtest's late first stop is not fixed by it (see Known limitations).
- **Done in V2 (measured, not adopted): the fresh-tyre advantage.** A new set's first laps were measured against the pace model; both held-out checks got worse with the delta, so the linear degradation stays ([`docs/fresh_tyre_analysis.md`](docs/fresh_tyre_analysis.md)).
- **Done in V3: track position** (traffic calibration, rejoin projection in the pit model, projection rules for the target; the strategist layer for the rivals is fitted but ships off). See [Track Position (V3)](#track-position-v3).
- **Done in V14: in-race re-optimisation** (a new search from the decision lap after an SC/VSC call, a rival's stop or a pace change; [In-race re-optimisation (V14)](#in-race-re-optimisation-v14)). **Partly done in V14: rivals that react to the target's plan** (an optional scenario mode, not the default model: the direct rivals cover, undercut and overcut LEC by stop-gain rules; the recommendation holds, see [Reactive rivals (V14)](#reactive-rivals-v14)). **Open:** rivals that optimise their own plans (an equilibrium, not one best response; the live search's rivals still use the pit model), and undercut / cover terms for the rivals that pass the acceptance rule (opportunity, threat, cover and overcut failed it; the opportunity term is confounded with tyre age, `docs/stop_gain_model.md`).
- **Done in V4 (measured, not adopted): SC call-lap gain shapes.** A log form, caps and a squared term were compared with the linear `sc_gain`; none passed the acceptance rule, so it stays ([`docs/stop_gain_model.md`](docs/stop_gain_model.md)). The pit-loss mismatch in the pit-decision inputs is fixed (see Known limitations).
- **More circuits and a pre-race forecast:** `circuits.json` entries with a measured pit loss and stint bounds for other tracks; a pace model fitted on practice or earlier races, drawing each driver's race mean and the error of the estimated pace.
- **Pit-loss calibration per season and circuit** (Monza 2023 measured 23.2 s against the 25.0 s config).
- **Traffic at high-speed circuits:** Monza's slipstream is only partly explained by top speed; the front group follows too closely for too long.
- **Pit timing:** the early-stop cascade and the race tyre life (Monza 2024 was a −0.8 sd race); a per-circuit second-stop compound table.
- **Wet races:** intermediate and wet tyres, crossover timing and weather.
- **Red flags** with the free tyre change and the standing restart.
- **Incidents:** crashes, DNFs, damage and SCs caused by simulated incidents; time penalties.
- **Pass timing (V13–V14 partly closed):** the `drs_laps` term (laps already within 1 s of the same car) moves the simulated pass rate by DRS lap a third of the way to the real one, but the first two DRS laps are still short (0.21 / 0.16 against 0.26 / 0.24). Closing it within the 32-pass budget needs fewer passes elsewhere. V13 §2 found those in equal-pace and slower-attacker pairs (the lap-rank draw passes 1.4x the model there) and added a pace x gap term and a calibrated low-pace term: 16-seed race-time bias −0.44 s (se 0.14) at fewer passes; the first DRS laps stay short. V14 counts the passes like for like (no in-lap battles, as the real rows; 33.2 → 30.7 per race against 32) and lets the pass draw read the true pace advantage on the measured scale the model is fitted on (regression calibration): first DRS laps 0.215 / 0.158 → 0.234 / 0.173 (real 0.257 / 0.242), 16-seed bias −0.20 s (se 0.13) at the same early passes. V14 §2 adds a fitted saturating pace term (`pace_high`, the advantage above 1 s/lap; better out of sample in four of five splits, Monza 2023 worse), puts the rejoin projection's pass rule on the same measured scale and refits the pit model: the simulator now passes at the real rate in every pace band up to 1.5 s/lap, pace-band χ² 47.7 → 39.9, DRS-lap χ² 17.0 → 14.4, 16-seed bias +0.05 s (se 0.15) at the same passes. Still open: the first two DRS laps (0.252 / 0.174 against 0.257 / 0.242) and about 0.7 passes per race above 1.5 s/lap. The battle-duration term within 3 s (V10) stays rejected ([`docs/realism_gaps.md`](docs/realism_gaps.md), V10 §1, V13 §1–2, V14 §1–2).
- **Tyre model:** the out-lap warm-up (still inside the pit loss), less wear on SC laps, and a degradation model that is not linear (the Monza 2024 fit is 0.045–0.052 s/lap, which makes a late stop cheap).
- **Soft tyres and more seasons** for the pace, driver-rating and SC models; more backtest races, including races with an SC.

## Model details

The sections below document every model, its data, the choices that were tested and its checks, in the order of the pipeline. Phase numbers refer to the development plan.

- [Simulation Design](#simulation-design), [Data](#data), [EDA Findings](#eda-findings-monza-2024)
- [Pace Model Assumptions](#pace-model-assumptions) (with [Pace Uncertainty](#pace-uncertainty) and [Pace Variability](#pace-variability)), [ML Pace Model Check](#ml-pace-model-check)
- [Race State and Timing](#race-state-and-timing), [Pit Model](#pit-model), [Pit Decision Model](#pit-decision-model) (with the V2 stop-gain terms), [Stint Limits and Strategy Validity](#stint-limits-and-strategy-validity)
- [Race Simulator](#race-simulator), [Overtaking Model](#overtaking-model), [Driver Profiles](#driver-profiles), [Safety Car Model](#safety-car-model)
- [Strategy Optimiser (Phase 8)](#strategy-optimiser-phase-8), [Monte Carlo Run (Phase 9)](#monte-carlo-run-phase-9), [Reactions (V2)](#reactions-v2), [Dashboard (Phase 10)](#dashboard-phase-10), [Tech Stack](#tech-stack)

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
score = mean race time + risk_weight × std(time vs the median other car)     # risk_weight 0.5
```

The strategy with the lowest score is recommended (see Strategy Optimiser (Phase 8) for the position objective and the search).

## Data

The project uses historical Formula 1 timing data: lap and sector times, tyre compounds and tyre life, stints, pit-stop events, grid and finishing positions, track status and Safety Car periods, race-control messages and weather. Sources, what is committed and how to rebuild the datasets are in [Data Sources and Usage Notes](#data-sources-and-usage-notes).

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

The simulator needs a spread of lap times, not only a mean. A clean-air lap deviates from the pace model by a process measured on 45 races (see Pace Variability below):

```text
deviation[lap]    = ar1[lap] + degradation_slope × tyre_life[lap]
ar1[lap]          = 0.534 × ar1[lap − 1] + innovation      # stationary std 0.481 s × circuit scale × driver scale
degradation_slope ~ Normal(0, 0.0136 × circuit scale × driver scale), drawn once per driver and race
```

- **Monza:** circuit scale 0.978, so the lap std is 0.470 s and the slope std 0.0133 s/lap per lap of tyre life.
- **Driver scale:** a factor on both stds, from 0.79 (VER) to 1.21 (SAR), shrunk toward 1 (k = 500 laps). A scale from one season predicts the other season better than none (see Pace Variability).
- **No race-constant offset.** Until Phase 6b the simulator drew a per-driver offset once per race (`pace_offset_std` 0.33 s/lap from `estimate_pace_offset_std`) on top of AR(1) lap noise fitted on Monza 2024 alone (driver std 0.38–0.77 s, autocorrelation 0.30). Over 45 races this offset is about 0: it came from an in-sample autocorrelation and from ignoring the error of the estimated pace. `NoiseModel`, `estimate_pace_offset_std` and `total_time_std` in `pace_model.py` are kept only for the comparison below.
- `sample_pace_deviation(components, n_laps, rng, scale)` draws the process with a seeded `numpy` generator. `total_std(components, n_laps, tyre_life, scale)` gives the std of an n-lap total.

**Validation** (`python -m src.pace_validation`): rolling-origin splits after laps 30, 35, 40 and 45. Each split trains on the laps before it and tests on the next 8 laps.

| Check | Result |
|---|---|
| Lap MAE, without / with dirty-air term | 0.474 s / 0.473 s |
| 80% interval coverage, single laps | 76.5% |
| 80% interval coverage, 8-lap total, independent laps | 32.9% |
| 80% interval coverage, 8-lap total, + AR(1) | 50.0% |
| 80% interval coverage, 8-lap total, + AR(1) + pace offset (legacy) | 75.0% |
| 80% interval coverage, 8-lap total, multi-race process (AR(1) + driver slope, used by the simulator) | **69.7%** |

- The mean lap time is close to the noise limit. The white-noise part of the residual has a std of about 0.45 s. Weighting recent laps, quadratic degradation, team-level degradation, team or driver compound offsets and robust fitting were all tried, and none of them improved the rolling-origin MAE.
- **The main gain is the uncertainty:** with independent lap noise, an 8-lap total would fall outside the 80% range two times out of three. This would make risky strategies look safe.
- **One race is a small sample.** These are 76 driver windows of one race (±5 points). The legacy offset was measured on this race's own forecast windows, which is why it lands close to the target here. The multi-race process is fitted on 45 races, and on the other season's forecast windows its coverage is 82–85%. On Monza 2024 it is 69.7% (z_rms 1.10, 73.7% without the driver scales). The four variants count only the lap noise, not the error of the estimated pace.
- The dirty-air term barely changes out-of-sample MAE. It is kept because it corrects the compound estimates and gives the traffic model in Phase 6 a measured value.

### Pace Variability

`src/pace_variability.py` (`python -m src.pace_variability`) measures how a driver's clean-air laps wander around the per-race pace fit over 45 dry races (2023–2024 OpenF1, 17,844 clean-air laps, 747 driver-races). The full method and tables are in `docs/pace_variability_analysis.md`. It uses no in-sample residual sums: candidate processes are fitted by REML, with each driver's race mean integrated out. They are scored on rolling-origin forecast windows (5, 8, 15 and 25 laps and the rest of the race) in the season they were not fitted on.

- **Chosen process:** AR(1) lap noise (std 0.481 s, autocorrelation 0.534) plus a driver-specific degradation slope (std 0.0136 s/lap per lap of tyre life), drawn once per driver and race. It has the best out-of-sample log score at every horizon, and its 80% coverage is 82–85%. Ornstein–Uhlenbeck drift (best in-race likelihood) and a random walk are too wide (86–89%). A stint offset is about 0.
- **No race-constant offset:** across 45 races, the current estimator gives 0.000–0.013 s/lap (Monza 2024 alone gave 0.33 s/lap), and adding a constant does not improve the window likelihood.
- **Who shares it:** about 6% of the deviation is common to the field and 5–6% to the car (teammates). The rest is the driver's own. Traffic laps would add 0.05 s² per lap, so the simulator uses the clean-air fit.
- **Per circuit:** one scale on every std, shrunk with k = 1000 laps (chosen by cross-season prediction). Monza is 0.978: lap std 0.470 s, slope 0.0133.
- **Per driver:** the same scale fitted per driver and shrunk with k = 500 laps. A scale from one season, scored on the other season's laps, raises the REML log-likelihood from −9947.9 (no driver scale) to −9756.8. On the forecast windows (a one-off check) it moves the 80% coverage from 82.9% to 81.5% and z_rms from 0.955 to 0.999. The scales are stable across seasons (VER 0.76 / 0.71, NOR 0.83 / 0.82, SAR 1.33 / 1.48 raw). The front-runners vary least (VER 0.79, SAI 0.87, NOR 0.88, PIA 0.92, LEC 0.94).
- **Effect at Monza (forecast):** the std of the difference in mean pace between two cars over laps 2–19 falls from 0.53 to 0.34 s/lap, and a car's race-total std falls from 18.1 to 11.9 s. In the race simulator (a replay of a race whose pace is fitted on it), only the part around each driver's race mean is drawn (see Race Simulator).
- Parameters are in `config/pace_variability.json` (`components`, `circuit_scale`, `driver_scale`). The API is `circuit_params(params, circuit)`, `driver_scale(params, driver)`, `sample_pace_deviation(components, n_laps, rng, scale)` (returns `.noise` and `.degradation_slope`, applied as `.at(lap, tyre_life)`) and `total_std(components, n_laps, tyre_life, scale)`.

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

**Tyre life is relative to a target.** `target_laps` is the median tyre life at green-flag stops for each compound and circuit, pulled toward the all-circuit median (S 14, M 18, H 22.5) with a weight of 10 stops. For Monza this gives M 16.9 and H 22.8. Using `life = tyre_life / target_laps` makes the model transfer across circuits. (A weight of 20 or 40 stops was tried; with the race tyre life below, 10 gives the best held-out race likelihood: 0.09295 against 0.09320 and 0.09335.)

**Race tyre life (Phase 5b).** The same circuit can run very different stints from one year to the next: at Monza the green-flag Medium stops came at a median of 20 laps in 2023 and 15 in 2024. One factor per race, shared by every car and compound, scales the target: `target × exp(u)`. The teams set it from the track, the weather and their own practice running, which the lap data does not show. It is fitted from the data, not tuned:

- `fit_race_life`: for each race, the mean of log(stop life / target) over its green-flag stops, with the target fitted on the *other* races (as for a race not yet run). Their spread less the sampling noise of a race mean gives **sd = 0.29** (log scale; ±34% on the target). The spread of single stops around their race's mean is `noise_var` = 0.144. Compounds move together within a race (correlation of the race means: Soft–Medium 0.81, Medium–Hard 0.55), so one shared factor is used.
- `race_life_offsets`: each training race's own factor is its mean log ratio, shrunk toward 0 by n / (n + noise_var / sd²) for n stops. The hazard is fitted with these per-race targets, so it describes stops *given* the race's tyre life (Monza 2023 +7%, Monza 2024 −13% against the shared Monza target).
- A simulated race draws its factor once from N(0, 0.29) (`sample_race_life_factor`), shared by all cars. The simulation check draws one per race and draw, shared by the drivers of that draw.
- **Why it is in:** without it the hazard is a mix of one-stop and two-stop races, so within a race it spreads the first stops too widely and adds second stops at random. With race-grouped 5-fold CV, the held-out log-likelihood of each race's pit laps (the factor integrated out over its distribution) improves from 0.09932 to **0.09295** per lap (−6.4%, more than any feature group adds). Across seasons it improves from 0.09803 to 0.09308 (train 2023, test 2024) and from 0.09968 to 0.09466 (train 2024, test 2023). An empirical distribution of the race factors (skewed, with a long tail of low-wear races) instead of the normal gave 0.09345, with fewer 3-stop races but a worse 1/2-stop split in the simulation check, so the normal was kept.

**What drives a stop** (Monza Medium, 30 laps to go, P5, first stint; per-lap probability):

| Tyre life | Green | SC lap 1 (call lap) | SC lap 2+ | VSC lap 1 | Car behind pitted last lap | Car ahead pitted | Pace drop > 1 s |
|---|---|---|---|---|---|---|---|
| 8 laps (life 0.5) | 0.8% | 29% | 3.4% | 6% | 2.3% | 1.3% | 1.9% |
| 12 laps (0.7) | 2.2% | 58% | 8.8% | 15% | 6.2% | 3.6% | 5.0% |
| 17+ laps (≥ 1.0) | 7.3% | 87–93% | 25–30% | 37–41% | 19% | 12% | 16% |

(At the race's own tyre life, `u` = 0. Before Phase 5b: 1.0 / 2.3 / 6.5% green. Before Phase 7c, SC laps 1 and 2 shared one term: 18 / 46 / 83–91% on both.)

- **Tyre life** sets the base hazard. It is a piecewise-linear curve in `life` that rises steeply up to the target and is flat after it.
- **Safety Car** is the strongest trigger. The SC call lap (`neutral_lap_count` 1, the car's first lap that overlaps the SC) gives odds ×31 plus ×2.7 per unit of `life` (capped at 1.5), so old tyres almost always come in. Every later SC lap gives ×4.3. A VSC (laps 1–2) gives ×8.2. See "SC call lap (Phase 7c)" below.
- **Rivals:** if the car behind pitted last lap, the odds rise ×2.7 (covering the undercut). If the car ahead pitted, ×1.4. A rival stop two laps ago gives ×1.3, and a teammate stop last lap gives ×3.0. These mix reactions with shared timing, so they are upper bounds.
- **End of race:** with 12 or fewer laps left the odds fall ×0.085. In the last 10% of laps, a green-flag top-10 car with a gap behind larger than the pit loss gets ×10.6 (the "free stop" for Softs and the fastest lap). "Current tyres can reach the flag" (`can_finish`) was ×1.23 before the race tyre life and is now ×0.98: it was standing in for races with long tyre life.
- **Pace drop** (fuel-corrected): ×1.4 for 0.5–1 s and ×2.4 for more than 1 s. Each stop already made gives ×0.67. Soft gives ×1.5 and Hard ×0.58 against Medium at the same `life`.
- **Hard constraints** apply on top of the probability. There is never a stop on lap 1 or on the final lap. A stop is forced when the two-compound rule (or an optional event `min_stops`) would otherwise be broken, that is, when stops still needed ≥ laps remaining. A stop is also forced at the maximum stint (Stint Limits) and at an optional event `max_stint_laps`. In the race simulator the max-stint stop is blocked only on the race's last lap, not on a lapped car's expected flag lap (Phase 5b, see Race Simulator).
- **Compound choice** (`choose_compound`): the table counts which compound teams fitted, by current compound and laps remaining (0–10, 11–20, 21–35, 36+), and the choice is sampled from those counts. If only one dry compound has been used, the current compound is excluded. Softs dominate late stops, and Medium → Hard dominates early ones.
- `decide_pit(state, model, rng, uniforms=None)` and `pit_probability(state, model)` take one car (dict) or many (DataFrame / arrays) and use a seeded `numpy.random.Generator`. `uniforms` passes the cars' own U(0, 1) draws instead (the race simulator's per-car streams, Phase 8).

**Feature selection (grouped 5-fold CV by race; no race is split between train and test).** Every group in the table above raises the CV log-loss when it is dropped. Since Phase 5b the per-lap CV scores a held-out race at `u` = 0 (its factor is unknown), so the largest increases (×1000) are SC +3.4, pace drop +3.0, race end +2.5, compound +2.0, rivals +1.8, VSC +1.3, teammate +1.2 and tyre life +0.9 (before: SC +3.2, race end +2.9, tyre life +2.4, pace drop +2.3). Some terms were tried and dropped because they made CV no better or worse: "one compound used × race fraction" (the hard rule covers it), a top-3 position flag, a Hard-first-stint flag, gap-filtered rival stops, rival × tyre-life interactions and an extra life knot at 1.5. The two-stage end-of-race term (`laps_remaining ≤ 12` plus "current tyres can reach the flag") beat the variants tried with 3, 5, 8, 10 and 15 laps and with relative versions.

Tried in Phase 5b and not adopted (same CV; baseline 0.09932, train 2023 → test 2024 0.09803, 2024 → 2023 0.09968):

- **A race-level tyre-condition signal** a strategist sees: the running race mean of the field's pace drop above the pooled expectation at the same compound and `life` (expectation fitted inside each fold), alone and × `life`: 0.09938 (2023 → 2024 0.09899, worse). At Monza it even points the wrong way: 2024 degraded *less* than expected (−0.15 s), yet its stops came earlier than 2023's. The 2023 Medium pace drop at 12–14 laps was 0.85 s against 0.39 s in 2024.
- **The car's previous stint length / target** (a car that made its tyres last stops less?): 0.09958, and the coefficient has the wrong sign.
- **`can_finish` thresholds** 1.4–2.0 (0.09948–0.09958), a continuous "stint to the flag / target" with knots (0.1016–0.1018), and "stopped × stint to the flag" (0.09920, but the simulation check was unchanged).

| Model (CV) | Log-loss | Brier |
|---|---|---|
| Constant rate | 0.1271 | 0.02705 |
| Tyre life + compound only | 0.1168 | 0.02655 |
| Full model, held-out race at `u` = 0 | 0.1007 | 0.02451 |
| Full model without race tyre life (Phase 5) | 0.0993 | 0.02432 |
| **Full model, race tyre life integrated out** (race log-likelihood per lap) | **0.0930** | — |

Calibration by decile of predicted risk (CV, `u` = 0): 0.1/0.2, 0.8/1.0, 2.9/3.5, 6.2/6.0 and 17.9/13.9% (predicted/observed). The top decile is over-predicted, as a mix over races with unknown tyre life must be (Phase 5: 16.6/14.4%).

**SC call lap (Phase 7c).** Until Phase 7b one term covered SC laps 1 and 2 (`sc_first_2_laps`, × `life`), so the model could not tell the call lap from the next one. In the data they differ by a factor of 7: 86 stops in 311 call-lap rows (27.7%) against 11 in 272 second-lap rows (4.0%); laps 3, 4 and 5+ give 5.4, 1.0 and 1.1%. Most of the gap is not that the cars that stopped on the call lap are gone: among the cars that stayed out, 10 of 191 stop on lap 2 (5.2%). Leaving out the SCs called on race lap 1 (no strategy stop is possible there), it is 86 of 213 on the call lap (40%) against 10 of 105 cars still out on lap 2 (9.5%). Teams stop at the first chance; a lap-2 stop is a late one (for example a car already past the pit entry at the call). The pooled term put the same rate on both laps, so replaying the real races with the model (`simulate_driver`) gave SC laps 1 / 2 / 3+ = 42 / 39 / 19% of SC stops against 72 / 9 / 20% real, and the race simulator 51 / 40 / 9%. The lap definition is the same in the data and the simulator: in `pit_data`, `neutral_lap_count` is 1 on the driver's first lap that overlaps an SC or VSC period, and the decision for the stop at the end of lap N reads lap N's status; in the simulator the call lap (`lap_role` `first`) has count 1 for every car and the stop at its end is decided with it.

Candidate SC / VSC terms, the rest of the model unchanged (`neutral_term_comparison`; race gain = held-out 5-fold race log-likelihood against the 7b terms, with the standard error of the race-level paired difference):

| Terms | CV log-loss (`u` = 0) | Race log-lik, 5-fold | 2023 → 2024 | 2024 → 2023 | Race gain (SE) |
|---|---|---|---|---|---|
| SC laps 1–2 pooled + SC 3+ (7b) | 0.10070 | 0.09295 | 0.09308 | 0.09466 | 0 |
| **SC lap 1 (× life) + SC lap 2+** | 0.10068 | **0.09243** | **0.09228** | **0.09383** | **+23.0 (14.2)** |
| SC lap 1 (× life) + lap 2 + lap 3+ | 0.10058 | 0.09247 | 0.09238 | 0.09408 | +21.4 (13.7) |
| SC lap 1 / 2+ and VSC lap 1 (× life) / 2+ | 0.10042 | 0.09232 | 0.09219 | 0.09361 | +27.9 (15.2) |

- **Chosen: `sc_lap_1`, `sc_lap_1_x_life`, `sc_lap_2+`.** It beats the 7b terms on every held-out score, also with each season held out. The gain is 1.6 SE; the SE is large because SC laps sit in few races, while the call-lap / second-lap contrast itself is 86/311 against 11/272. A separate lap-2 term adds a parameter and scores worse (+21.4).
- **The VSC split is not adopted.** It gains another +4.9 here, but when race lap 1 is left out of the fit (below) it loses 2.3 and the two seasons disagree, so it is not stable. The VSC keeps its pooled lap 1–2 term.
- **Race lap 1 rows** (95 SC call-lap rows on race lap 1, where no strategy stop exists: lap 1–2 stops are early stops and leave the data) were also tried out of the fit. On laps 2+ that scores +3.3 for the chosen terms with the seasons split, so the rows stay.
- The `sc_first_2_laps*` and `vsc_lap_*` terms stay in `TERMS`, so a model file with the 7b terms still loads and predicts (`test_model_with_the_pooled_phase_7b_terms_still_predicts`).

Simulation check, held-out races, 100 draws (below): SC stops on SC lap 1 / 2 / 3+ are **58 / 17 / 25%** (7b: 42 / 39 / 19% with 20 draws; real 72 / 9 / 20%). The call lap is still too low: `sc_lap_2+` pools lap 2 (4.0%) with lap 3 (5.4%, mostly Shanghai 2024, where a VSC became an SC so the SC call shows as lap 3, and Lusail 2023 with its stint mandate), and the replayed cars reach an SC with other tyre ages than the real ones.

**Stop-gain terms (V2 reactions).** Each lap of the pit dataset now carries a deterministic stop gain against the cars directly ahead and behind (`src/stop_gain.py`, `src/stop_gain_data.py`: undercut margin on the car ahead, undercut threat from the car behind, overcut value, and the gain of a stop at the SC/VSC pit loss), computed only from the start-of-lap state. Candidate terms were compared with the Phase 7c model under the acceptance rule of the V2 spec (better held-out race log-likelihood in 5-fold and in both cross-season splits, and a replay check within noise); the full tables are in [`docs/stop_gain_model.md`](docs/stop_gain_model.md).

- **Adopted: `sc_gain` only** = max(neutralised gain, 0) on an SC or VSC call lap. It is the only term that passes on its own, and only marginally: +14.1 (SE 11.3) 5-fold, +5.0 (4.8) 2023 → 2024, +15.1 (11.0) 2024 → 2023, i.e. 1.0–1.4 SE, on splits of the same 41 races.
- **Rejected:** undercut opportunity, undercut threat, cover threat and overcut each lose in at least one split. The opportunity term is confounded: a car with an undercut on the car ahead is itself on the fresher set, so its lower stop rate is tyre age, not a reaction.
- **Fitted on all races:** `sc_gain` +0.263 per s (odds ×1.30 per s); `sc_lap_1` +1.201 (×3.3, Phase 7c ×31), `sc_lap_1_x_life` +1.237 (×3.4, 7c ×2.7), `sc_lap_2+` +1.487 (×4.4, 7c ×4.3).
- **Collinear with `sc_lap_1`.** On a call lap the stop gain is mostly the pit-loss saving (7.7 s on average on SC call laps), so the total call-lap log-odds at `life` 1 is about the same as in 7c (1.20 + 1.24 + 0.263 × 7.7 ≈ 4.5 against 3.43 + 0.98 ≈ 4.4). `sc_gain` does not make the SC reaction stronger; it rescales the call-lap effect by the circuit's pit loss and the car's tyre gain instead of one constant. A caller must feed `neutralised_gain_s` (a missing input raises an error).
- In the replay check (V2 column below) the SC call-lap share rises from 58 to 60%; every other row stays within the noise allowance. In the full race simulator the call-lap share now matches the data, but the overall SC stop share is too high (Race Simulator, "Stop gain in the simulator (V2)").

**Simulation check.** For each held-out race (dry, no red flag, 37 races, all classified drivers), the model re-runs every driver 100 times from the real starting tyre. It uses the real SC/VSC laps, gaps, position, rival and teammate stops. The simulation picks the stops and compounds itself, and the pace drop is drawn from its observed spread at the simulated tyre life. Each draw of a race gets one race tyre life, shared by its drivers.

| | Phase 5 | Phase 5b (race tyre life) | Phase 7c (SC call lap) | **V2 (`sc_gain`)** | Real |
|---|---|---|---|---|---|
| 1 / 2 / 3+ stops | 41 / 49 / 9% | 42 / 46 / 12% | 43 / 46 / 11% | 43 / 46 / 11% | 41 / 49 / 9% (+2% no stop) |
| Mean stops | 1.69 | 1.71 | 1.68 | 1.70 | 1.65 |
| First stop, race fraction p25 / median / p75 | 0.21 / 0.29 / 0.38 | 0.21 / 0.29 / 0.40 | 0.21 / 0.30 / 0.40 | 0.21 / 0.30 / 0.40 | 0.19 / 0.28 / 0.39 |
| Stops under SC / VSC | 10.3 / 4.6% | 10.4 / 4.4% | 9.6 / 4.4% | 9.6 / 4.2% | 10.4 / 3.9% |
| SC stops on SC lap 1 / 2 / 3+ | — | 42 / 39 / 19% (20 draws) | 58 / 17 / 25% | 60 / 16 / 24% | 72 / 9 / 20% |
| Median tyre life at stop S / M / H | 14 / 18 / 22 | 14 / 18 / 22 | 14 / 18 / 22 | 14 / 18 / 22 | 14 / 17.5 / 22 |
| Race-to-race spread (sd) of the two-stop share | 0.22 | 0.28 | | | 0.37 |
| … of the race's median first stop (race fraction) | 0.066 | 0.095 | | | 0.123 |
| Two-stop share vs first stop: slope between races / within a race | −2.14 / −1.09 | −2.44 / −1.06 | | | −2.49 / −0.98 |
| Two-stop share when the first stop is at 35–40% / 40–50% of the race | 47 / 36% | 44 / 31% | | | 31 / 17% |
| Monza 2023: 1 / 2 stops, mean stops | 68 / 30%, 1.33 | 61 / 34%, 1.44 | 61 / 35%, 1.42 | 66 / 31%, 1.39 | 67 / 33%, 1.33 |
| Monza 2024: 1 / 2 stops, mean stops | 65 / 34%, 1.36 | 64 / 33%, 1.40 | 62 / 34%, 1.41 | 64 / 33%, 1.40 | 47 / 47%, 1.58 |

(The spread and slope rows come from a 50-draw run of the same check for Phases 5 and 5b: one value per race and draw in the simulation, one per race in reality; they were not rerun for 7c and V2. The Phase 7c and V2 columns are one run of `pit_decision.simulation_check` with the same seed, 5-fold models and 100 draws; the Phase 7c Monza cells were missing before and come from this run. Neither Monza race had an SC or VSC lap, so `sc_gain` is 0 there and the Monza cells of V2 differ from 7c only through the refit of the other coefficients and the draws.) The whole-field shares were already matched in Phase 5, so they move only within the noise of the real sample (≈ 3 points for 330 drivers, more with races as clusters); 3+ stops rise by 3 points. What changes is how strategies group by race: one-stop races and two-stop races, as in reality. Within a race the link between an early first stop and a second stop was already right (−1.09 against −0.98).

**Why Monza 2024 is still off.** Monza 2024 had more two-stoppers and earlier first stops (Medium stops at a median of 15 laps, 2023: 20). Its race tyre life is −21% against a target fitted without it (log −0.23; −13% in-sample), about 0.8 sd: a likely draw, but not the expected one. No lap-data signal sees it in advance (the 2024 Mediums degraded *less* than in 2023 at the same age, see above), so the race-level draw is the honest model. The simulation also fits Softs at Monza, which teams did not use. That is because the compound table is pooled over all circuits.

**SC pit loss.** Measured against the field's own lap times on the same two laps, an SC stop costs a median 0.64× the green loss (IQR 0.45–0.91, n = 119, no Monza SC in 2023–24), and a VSC stop 0.79×. TUM gives 0.49× for Monza. The decision model learns the SC effect from the stop rates directly and does not need a pit-loss factor, so none was added to `circuits.json`. The Safety Car phase should use about 0.5–0.65 × `pit_loss_s`.

Run: `python -m src.pit_decision` (fits, saves the JSON, prints CV, the race tyre life comparison, calibration, ablation, the stop-gain term comparison and the simulation check; about 17 min since V2, 14 of them for the stop-gain comparison)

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
- **Last lap (Phase 5b).** The race simulator passes `race_laps_remaining` (laps to the race distance). A stop at the limit is then blocked only on the race's last lap, not on a lapped car's expected flag lap: that flag lap is a forecast, and the car can still be un-lapped (see Race Simulator, Pit flow). The dataset check has no such key and is unchanged.

**Strategy validity** (`src/strategy.py`). A strategy is a list of stints `(compound, laps, start_age=0)`. `validate_strategy(strategy, total_laps, max_stint_laps=None, require_two_compounds=True)` returns readable violations, and an empty list means the strategy is valid. `is_valid_strategy` returns a bool. The rules:

- at least one stint, and only known compounds (Soft, Medium, Hard, Intermediate, Wet);
- each stint is at least 1 lap, and the stints add up to the race distance, so there is no stop after the final lap;
- the first stop is not at the end of lap 1;
- `start_age + laps` is no more than the compound's maximum;
- a dry race uses at least two different dry compounds (FIA Art. 30.5). Using an Intermediate or Wet waives this automatically, and `require_two_compounds=False` waives it for a declared wet race.

`pit_laps(strategy)` gives the in-laps for `CarState.pit_laps`. `strategy_from_pit_log(driver, start_compound, laps_completed, race.pit_log, start_tyre_age)` rebuilds a simulated car's stints so they can be checked.

## Race Simulator

`src/race_simulator.py` runs a full race lap by lap from the models above. `build_setup("monza")` fits the pace and start models on Monza 2024. It loads the pace deviation process with Monza's scale and the per-driver scales, the pit decision model with Monza's stint limits, the overtaking model and the driver profiles. It also loads the circuit's SC/VSC model (`setup.safety_car`). `simulate_race(setup, rng, forced_strategies=None, retirements=None, neutralisations=None)` returns the final `RaceState`, the per-lap timing snapshots, the pit log, the overtake log, each classified car's strategy, any strategy-rule violations and the race's SC/VSC periods. `neutralisations=None` samples the periods, `[]` forces a green race and a list of `Neutralisation(kind, start_lap, laps)` forces those periods (see Safety Car and VSC in the race below).

**Inputs.** The grid comes from the official `GridPosition`, and pit-lane starters go to the back. Starting compounds and tyre age come from the real lap 1 (age = `TyreLife` − 1, so ALO, STR, BOT and ZHO start on used sets). `forced_strategies={driver: [Stint, ...]}` makes a car run fixed pit laps and compounds while the rest use the decision model. The strategy optimiser (Phase 8) uses this to score candidate strategies. `retirements={driver: lap}` retires a car at the end of that lap. TSU has no clean laps (he was out on lap 7), so he has no pace and is left out: 19 cars are simulated.

**One lap** (all running cars, in step):

```text
clean-air lap = predict_lap_time(compound, tyre_life, lap_number)      # fuel included, no dirty air
              + deviation.at(lap_number, tyre_life)                    # AR(1) + driver slope × tyre life, centred
final lap     = resolve_traffic(clean-air laps)                         # dirty air, hold-ups and passes
```

- **Pace deviation (Phase 6c).** Each driver's deviation (Pace Uncertainty) is drawn up front for the whole race, with Monza's scale and the driver's scale. It uses the same `tyre_life` as `predict_lap_time` on that lap (the old set on an out-lap). Lap 1 uses the start model instead. The draw is **centred on its race mean** (`centred_deviation`: the mean of the AR(1) part plus the slope × the mean tyre life of the race's clean laps, 13.4 at Monza). The pace model is fitted on this race, so its driver term already holds each driver's realised race mean. Drawing a new one would count the race-level spread twice. That is the quantity the REML fit integrates out, and the per-race fit behind the battle data's `pace_advantage_s` absorbs it in the same way. What is left is the lap-to-lap wander and each driver's own degradation slope around the shared compound rate. Neither is in the pace model, so both are drawn. A forecast of a race not yet run (pace from other data) must draw the race mean too, plus the error of the estimated pace.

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
- `track_status` (`"green"`, `"sc"`, `"vsc"`) and `neutral_lap_count` (1 on the call lap) come from the race's periods (Phase 7b), so the decision model's SC/VSC terms fire.
- **`pace_drop_s` is computed, not sampled.** It is the rolling 3-lap mean of the car's own simulated, fuel-corrected clean laps in this stint, minus its best value so far. It uses only earlier laps, which is the `pit_data.add_pace_drop` definition. The simulator has lap times, unlike the decision model's simulation check, so there is no need to draw this from its observed spread.
- **Lapped cars:** `laps_remaining` counts to the car's own flag lap (one lap early when lapped), as in the dataset. This keeps the "two compounds before the flag" constraint in step with the finish rule.
- **Max stint on the expected last lap (Phase 5b fix).** A lapped car's flag lap comes from its gap now, but the race ends when the leader takes the flag. In Phase 6c two cars were one lap down on lap 52 with their Hards at the 41-lap limit, so the stop was blocked there; a leader's stop on lap 52 then un-lapped them, they ran lap 53 and their Hard stint reached 42 laps (M11 → H42, invalid). Now the stop at the limit is blocked only on the race's last lap (`race_laps_remaining`). Either the car runs lap 53 on a new set, or it takes the flag in the pit lane on its in-lap, and then the stop is not made (`pit_stops`, compound and tyre age are restored). Both strategies are valid. Simpler rules were rejected: blocking voluntary stops on lap 52 does not help (random lap times can also un-lap a car), and a flag lap from the leader's projected finish is still a forecast. `test_lapped_car_at_max_stint_on_its_expected_last_lap_stays_valid` reproduces the M11 → H42 case (10 seeds; with the old rule all 10 are invalid).
- **Race tyre life:** one factor per race is drawn at the start (`sample_race_life_factor`) and multiplies every model-driven car's target (see Pit Decision Model). A race of forced strategies only draws nothing, so its other draws are the same as before.

A car that pits gets a compound from `choose_compound`, a loss from `sample_pit_loss`, split by `split_pit_loss`, and `apply_pit_stop`. The pooled compound table can pick Softs, but the Monza 2024 pace model has no Soft data (one clean lap), so `restrict_compound_choice` gives Softs a weight of zero. A stop is forced at Monza's maximum stint (M 26, H 41) and to satisfy the two-compound rule. The circuit name used by the pit models is in `config/circuits.json` (`"pit_model_circuit": "Monza"`).

**Timing fix.** At the flag, `update_timing` now counts laps down from lap counts (`leader.lap - car.lap`). Before, a finished car whose gap was more than one leader lap (after a stop on the last lap, for example) showed one lap too many: `+1 LAP` on the lead lap, or `+2 LAPS` when only one lap down. The replay output (`outputs/timing_snapshots.csv`) is unchanged.

**Traffic and overtaking (Phase 6).** `resolve_traffic(setup, race, lap_times, form, rng)` turns the clean-air laps into final ones, using the overtaking model and the driver profiles below:

- **Who fights whom.** Cars on the same lap are taken front to back in road order at the start of the lap. Each car fights the car directly ahead of it (the defender). The gap is the start-of-lap interval.
- **Pace advantage** = defender's expected clean-air lap − attacker's: `predict_lap_time` without the deviation. The deviation has no race mean, so this is the per-race clean-air fit behind the battle data's `pace_advantage_s` (until Phase 6b, each driver's mean noise over the race was added here as its form).
- **Pass chance** (gap ≤ 2.5 s): `overtake_probability` with the gap, pace advantage, tyre-age difference, `drs_available(gap, lap, season)`, the circuit's `overtake_factor` and `battle_ratings`. DRS enters here: it is locked on lap 1 and after an SC restart (the racing-lap index counts from the start or the last SC restart lap, Phase 7b), and within 1 s it is in the measured gap curve (×3.0 odds against a locked DRS). If the defender is itself within DRS range of the car ahead of it (a **DRS train**, Phase 6b), the odds are ×0.26.
- **Pass or not.** The pass happens when the *rank* of the attacker's lap deviation against the defender's, Φ((dev_att − dev_def) / sd) with sd = lap std × √(scale_att² + scale_def²), is below the pass chance. The rank is uniform, so the pass rate is the model's. But passes fall on the laps where the attacker is relatively quick, as in the data (the passed defender lost 1.1 s on that lap, a held one 0.1 s). With an independent draw, traffic per car was 19.0 s instead of 15.7 s (60-race check, earlier variant), because a pass could happen on a lap where the attacker was relatively slow. Without lap noise (unit tests) it is a plain `rng` draw.
- **Pass:** the attacker gains at most one place and loses only the direct dirty-air cost (0.24 s × (1 − gap/1.0)). The defender crosses the line behind it.
- **No pass (following model, Phase 6b; circuit-aware since Phase 6d):** the attacker's lap follows the defender's *final* lap, as measured on held-up laps (`follow_loss` with `circuit_follow_params` for the race's circuit and season, see Overtaking Model):

  ```text
  lap = expected lap
      + dirty_air × max(1 − gap/1.0, 0)                               # dirty air, given the defender's lap
      + w × (defender's loss on this lap + max(pace advantage, 0))     # pulled toward the defender's lap
      + 0.488 × max(1 − gap/4.0, 0) × min(pace advantage, 0)           # a slower car is towed along
      + slipstream × max(1 − gap/2.5, 0)                               # circuit tow (< 0) or wake cost (> 0)
      + sqrt(1 − w²) × own lap noise,           w = 0.953 × max(1 − gap/4.0, 0)
  ```

  At Monza 2024 (top speed 339 km/h) dirty_air = 0.545 s and slipstream = −0.112 s; at the average circuit 0.251 s and 0.

  Nose to tail, a faster car takes on its whole pace advantage and almost all of the defender's slow or fast lap, so a train moves with its leader. The defender's loss includes its own hold-up, so the delay is passed back along the train. Then the car crosses the line behind every car that was ahead of it.
- **Order floor.** A car may not cross the line closer than the smallest measured gap behind the car it has not passed. One that would is placed at a gap drawn from the measured distribution: `FOLLOW_GAP_QUANTILES_S` (gap after a held-up lap, p5 0.20, p25 0.42 = `MIN_FOLLOW_GAP_S`, median 0.56 s) or `PASS_GAP_QUANTILES_S` (attacker ahead after a pass, p5 0.30, median 1.24 s). A fixed 0.42 s floor put 139 battle-laps per race at exactly 0.42 s (real: 2 in 0.40–0.42 s), and each of these laps then got a high pass chance.
- **Recorded:** `CarState.traffic_penalty` and the snapshot column `traffic_penalty` hold the time traffic added to the lap (final − clean-air, 0 in clean air). This includes a defender pushed back by a pass. `RaceState.overtake_log` / `SimulatedRace.overtake_log` (`outputs/simulated_overtake_log.csv`) has one row per battle within 2.5 s: lap, attacker, defender, gap, pace advantage, DRS, probability, success.
- **Rules.**
  - Lap 1 has no battles, since the start model already holds the first-lap bunching.
  - Only same-lap cars fight. A lapped car neither defends nor holds a leader up (blue flags), and it races other lapped cars on its own lap. Unlapping by passing on track is not modelled (lapped cars unlap at an SC restart, Phase 7b).
  - A car on its **out-lap** neither fights nor holds anyone up. It is in the pit lane at the line, and the measured pit loss already holds out-lap traffic. From the next lap it is a normal car, so a car that rejoins behind a train pays for it.
  - **In-laps** fight normally, because the stop is decided at the end of the lap. The battle data leaves both kinds of lap out.
- **RNG.** Since Phase 8 each car has its own traffic stream (`CarStreams.traffic`, spawned from the race `rng`): the pass draw (when there is no lap noise) and the held-up gap come from the attacker's stream, and a passed defender's gap from its own. A different number of battles therefore does not shift the start, pit-stop or other cars' draws. The same seed gives the same race. (Before Phase 8 every pass and gap draw came from one shared traffic stream; see Strategy Optimiser, Common random numbers.)

**Double counting (Phase 6).** The pace model's dirty-air term (+0.23 s below 1 s, from the Monza 2024 fit) is not used: the clean-air lap uses `gap_ahead=None`, and all following costs come from `resolve_traffic`. Phase 6 also dropped `traffic_penalty`'s held-up term, because the order floor applies the same hold-up mechanically. Phase 6b (below) found the remaining double count.

**Phase 6b: calibrating the traffic cost.** Phase 6 gave 12.1 s of traffic per car at Monza against ≈ 3.6 s in the real race, a top-6 race-time bias of +9.0 s, and 17 passes on laps 1–19 against 5. The diagnosis compared the simulated battles (60 races, same definitions as the battle dataset) with the real ones.

- **Not the cause (measured):**
  - *Start model.* The field after lap 1 is not too compressed. On lap 2, 15 of 18 simulated pairs are within 1 s (median gap 0.41 s), against 18 of 19 in 2024 (0.43 s) and 18 of 18 in 2023 (0.49 s).
  - *Lap-noise level and shape.* Simulated lap noise is wider than real racing laps (lap-to-lap relative MAD 0.79 s against 0.47 s at 3–5 s gaps). But noise × 0.7 moved traffic only from 11.9 to 10.9 s, and heavy-tailed noise (bootstrapped residuals, kurtosis 4.8) only to 11.2 s.
  - *Traffic laps in the pace fit.* Refitting the pace model on clean-air laps only (> 3 s gap) moves the base paces by −0.31 to +0.15 s/lap (LEC +0.05), which is too small.
  - *A Monza traffic scale.* The two Monza races disagree: the held-up loss is −0.30 (2023) and 0.49 (2024) × the pooled `traffic_penalty`. Other circuits are just as unstable (Silverstone 1.81 / −0.18). With race-grouped CV, a per-circuit scale shrunk toward 1 does not predict a held-out race better: squared error is best with no circuit scale, and the race-total RMSE goes from 69.5 to 69.2 s at best. So no circuit scale was added.
- **Root cause: following was charged twice and only one way.** On held-up laps, the real follower's loss moves with the defender's loss on the same lap, *in both directions*. A slower follower (pooled data, within 1 s) loses −0.47 s when the defender has a quick lap (−0.53 s) and +1.00 s when the defender loses 1.68 s. In Phase 6 the same follower lost +0.23 s and +1.32 s. The order floor passed a slow defender lap back to the follower, but never a fast one. On top of that, the pooled dirty-air term (0.61 s) is an *unconditional* average, so it already holds the losses passed back from defenders. A regression of the follower's loss on the defender's loss and the pace advantage (laps without a pass, losses clipped to ±2 s) shows the gap:

  | Gap (s) | 0–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.75 |
  |---|---|---|---|---|---|
  | Intercept, real (pooled) | 0.15 | −0.10 | −0.02 | −0.03 | −0.04 |
  | Intercept, Phase 6 sim | 0.51 | 0.21 | 0.02 | 0.01 | 0.00 |
  | **Intercept, Phase 6b sim** | **0.16** | **0.02** | **−0.09** | **−0.09** | **−0.10** |
  | Share of the defender's loss, real / Phase 6 / **6b** | 0.75 / 0.56 / **0.83** | 0.74 / 0.55 / **0.76** | 0.58 / 0.37 / **0.63** | 0.47 / 0.19 / **0.51** | 0.33 / 0.09 / **0.38** |
  | Share of the pace advantage, real / Phase 6 / **6b** | 0.87 / 0.73 / **1.01** | 1.02 / 0.74 / **0.92** | 0.74 / 0.60 / **0.81** | 0.59 / 0.36 / **0.68** | 0.41 / 0.13 / **0.51** |

  The fix is the following model above, fitted on these laps. It replaces the dirty-air term for held-up cars and also brings in the 1.5–2.75 s approach loss that Phase 6 did not apply. The order floor stays only as a constraint. On held-up laps of held-out races (race-grouped 5-fold CV), it predicts the time lost with an RMSE of 0.456 s against 0.565 s for `traffic_penalty` (MAE 0.321 vs 0.411 s).
- **DRS trains.** In 23% of battles the defender is itself within DRS range of the car ahead. Within 0.5–1 s these battles end in a pass 2.8% of the time, against 12.1% otherwise. A `drs_train` term in the pass model is −1.35 ± 0.11 logit (odds ×0.26) and lowers the race-grouped CV log-loss from 0.14743 to 0.14079 (see Overtaking Model).

**Rejoining into traffic costs time (checkpoint).**

- **Controlled test** (`test_rejoining_into_a_train_costs_race_time`): the same seed (so the same pit loss) is run twice. A car 1 s/lap faster stops on lap 21 and rejoins in a four-car train (within 2.5 s, 1.4 s on average). In the second run the train is retired on lap 2, so the car rejoins in clean air. The race time difference equals the summed `traffic_penalty`: mean **3.1 s** over 20 seeds (0–7.1 s; 0 when a long stop drops the car well behind the train). Phase 6: 2.1 s.
- **At Monza** (100 races, 2,775 stops): traffic in the 5 laps after the out-lap is 2.6 s (median 2.0) after a rejoin less than 1 s behind a car, 2.4 s at 1–2.5 s, 1.5 s at 2.5–5 s, and 0.2 s with more than 5 s of clear road. That is about **2.5 s** for rejoining into traffic (Phase 6: 2.4 s).

**Validation** (`python -m src.race_simulator`, 200 seeded races, 20–36 s on the same machine across runs (Phase 5b: 36.4 s, and 30.2 s against 29.8 s for Phase 6d in a back-to-back run; Phase 6d: 19.8 s, Phase 6c: 28.8 s, Phase 6: 29.8 s, Phase 5: 12.6 s). The real values are the real lap times run through the same timing code, so MAG's 10 s and RIC's 15 s time penalties are not included. Passes are from the battle dataset, both cars racing):

| | Phase 5 (no traffic) | Phase 6 (traffic + passes) | Phase 6b (following model + DRS trains) | Phase 6c (multi-race pace process) | Phase 6d (circuit-aware following) | **Phase 5b (race tyre life, last-lap rule)** | Real Monza 2024 |
|---|---|---|---|---|---|---|---|
| Winner | PIA 34%, NOR 26%, LEC 24% | PIA 34%, NOR 32%, LEC 20%, SAI 6% | NOR 33%, PIA 30%, LEC 21%, SAI 6% | NOR 38%, PIA 36%, LEC 22%, RUS 2% | PIA 36%, NOR 34%, LEC 23%, RUS 3% | PIA 40%, NOR 34%, LEC 22%, RUS 2% | LEC |
| Winner race time, median (p10–p90) | 4467.7 s (4448.9–4482.1) | 4474.6 s (4455.3–4491.4) | 4474.8 s (4453.9–4487.8) | 4478.6 s (4472.6–4495.2) | 4479.1 s (4473.2–4493.6) | 4479.2 s (4472.7–4494.6) | 4480.7 s |
| Race time bias per driver, official top 6 (sim median − real) | +1.4 s | +9.0 s | +8.0 s | +6.8 s | +6.1 s | +6.2 s | — |
| Race time bias per driver, all lead-lap drivers | −5.5 s (MAE 7.5 s) | +3.2 s (MAE 6.7 s) | +1.9 s (MAE 7.1 s) | +2.5 s (MAE 6.0 s) | +2.1 s (MAE 5.9 s) | +2.2 s (MAE 5.5 s) | — |
| P1 → P10 gap, median (p10–p90) | 69.0 s (52.4–79.3) | 70.3 s (54.7–79.9) | 71.9 s (56.4–81.3) | 70.6 s (53.8–80.3) | 71.2 s (54.0–80.5) | 69.7 s (56.6–79.2) | 67.5 s |
| Finishing order vs official: Spearman / mean abs. position error | 0.84 / 2.4 places | 0.84 / 2.4 places | 0.83 / 2.5 places | 0.87 / 2.1 places | 0.87 / 2.1 places | 0.87 / 2.1 places | 1.00 / 0.2 (penalties) |
| On-track passes per race | 0 | 45.0 | 40.1 | 37.4 | 37.4 | 36.7 | 32 (2023: 21) |
| … on laps 1–19 | 0 | ≈ 17 | 15.1 | 13.6 | 13.1 | 13.2 | 5 (2023: 6) |
| Early battles within 1 s (laps 2–19) with the attacker > 0.3 s/lap faster | — | — | 38% (60 races) | 25% | 25% | 25% | 14% (2023: 14%, all circuits: 33%) |
| Official top 6: laps within 1 s of the car ahead | — | — | — | 84.3 | 86.7 | 85.1 | 36 (battle dataset) |
| Traffic time per car | 0 | 12.1 s | 9.6 s | 7.8 s | 7.7 s | 7.6 s | ≈ 3.6 s |
| 1 / 2 / 3+ stops | 54 / 44 / 2% | 57 / 41 / 2% | 57 / 41 / 2% | 58 / 40 / 2% | 57 / 41 / 2% | 57 / 40 / 3% | 47 / 47 / 5% |
| Mean stops | 1.48 | 1.45 | 1.45 | 1.44 | 1.44 | 1.46 | 1.58 |
| First stop lap p25 / median / p75 | 15 / 19 / 24 | 16 / 20 / 25 | 16 / 19 / 25 | 16 / 20 / 25 | 16 / 20 / 25 | 15 / 20 / 25 | 13 / 15 / 19 |
| Invalid strategies | 0% | 0% | 0% | 0.05% (2 of 3,800 cars) | 0% | 0% (rule fixed) | 0% |
| LEC / SAI two-stop share | — | — | — | ≈ 40% | 36 / 32% | 40 / 38% | 0 / 0% (one-stop) |

- **Phase 6b: better, but traffic is still about 2.7 × the real race.** Traffic per car fell from 12.1 to 9.6 s, passes from 45 to 40, and the lead-lap bias from +3.2 to +1.9 s. Per driver (sim median − real): LEC +12.5, SAI +14.0, HAM +8.1, VER +6.7, PIA +4.5, NOR +2.3 s, so the front is still too slow. `traffic_penalty` in the snapshots is now final − clean-air lap with the follow model, so a towed car can have a negative value.
- **What is left is in the battle states, not in the per-lap cost.** Phase 6b now loses what the pooled data loses for a given gap, pace and defender lap (table above). The pass model is calibrated on the real Monza races: on their battles it predicts 4.8 early passes in 2024 (real 5) and 5.2 in 2023 (real 6). But the simulated early battles have faster attackers. Within 1 s on laps 2–19, the attacker is more than 0.3 s/lap faster in 38% of simulated battles, against 14% in both real Monza races (33% pooled over all circuits). The mean pace advantage in early battles under 0.75 s is +0.2 s in the sim and −0.1 s in reality. Measured contributions (60 races each; the same 60 races with nothing removed give 15.8 early passes and 8.9 s of traffic):
  - **The race-long pace offset** (`pace_offset_std` 0.33 s/lap, one draw per driver per race) reshuffles race pace against the grid order. Without it: 27% faster attackers, 13.6 early passes and 7.8 s of traffic. It was measured as an 8-lap forecast drift from a partial-race fit, which a whole-race fit absorbs, so a race-long constant probably overstates it. This is a noise-model decision for Phase 8/9 and was left unchanged here. (Replaced in Phase 6c, below.)
  - **Lap-1 noise** (1.0 s per car) reorders the field. Without it and without the offset: 18% faster attackers, 12.7 early passes, 7.7 s of traffic.
  - **Monza's slipstream.** At Monza, following is cheaper than the pooled model says: the intercept is −0.03 to −0.18 s/lap at 0.5–2 s, and a held faster car sits closer (median 0.34 s against 0.56 s pooled). The data does not support a stable circuit scale (see above), so this stays pooled.
  - The sim counts passes on in-laps (about 2.6 per race), while the real count leaves them out.
- **The pit decision model still behaves.** Stops are unchanged (57/41/2%), the median first stop moves from lap 20 to 19, and no strategy is invalid.
- **Nothing was tuned toward these numbers.** The following model and the DRS-train term were fitted on the 45-race battle dataset, with race-grouped CV. Monza 2024 enters only as 1 of the 45 races.

**Phase 6c: the multi-race pace process.** The lap noise and race-long offset fitted on Monza 2024 are replaced by the 45-race process (Pace Uncertainty), with per-driver scales, centred on each driver's race mean (see One lap). Nothing was fitted to Monza 2024 here either.

- **Effect.** Early battles with a faster attacker drop from 38% to 25%. Early passes fall from 15.1 to 13.6, traffic from 9.6 to 7.8 s per car, and the top-6 bias from +8.0 to +6.8 s. The per-driver MAE falls from 7.1 to 6.0 s, and Spearman rises from 0.83 to 0.87. The winner time is less spread out (p10 4472.6 against 4453.9 s), because the race-level spread is no longer drawn on top of the fitted pace.
- **Centring, measured** (60 races): drawing the race mean too gives a top-6 bias of +9.2 s, 32% faster attackers and 8.2 s of traffic. The centred draw gives +7.8 s, 25% and 7.7 s. The driver scales barely move these numbers (both drawing the race mean, scale 1: +9.0 s, 32%), but they change who wins (with scale 1, LEC wins 13% of races instead of 25%).
- **Where the remaining top-6 bias comes from** (100 races, mean sim − real per driver, official top 6: +10.3 s; the mean is above the median because of slow outliers):
  - *Lap 1:* +0.5 s.
  - *Strategy:* +2.0 s. The tyre-age and compound pace adds +7.7 s and the pit laps −5.7 s, because the sim makes fewer two-stops than the real McLarens, HAM and VER. The real one-stoppers LEC and SAI get a second stop in about 40% of races: +5.1 and +9.0 s.
  - *Racing laps:* +7.8 s. The sim gives each top-6 car 9.5 s of traffic. Their real racing laps were only +1.4 s above the clean-air prediction in total. In the 2024 battle data, top-6 followers spent 31 laps per race within 1 s of the car ahead and 65 at 1–2 s. They lost +0.13 s/lap at 0.5–1 s and −0.19 s/lap at 1–1.5 s (towed). In the sim (60 races, before centring) they spent 68 laps within 1 s and lost 0.46 and 0.31 s/lap. Monza 2023 shows the same tow (−0.16 to −0.08 s/lap at 0.5–2.5 s). So the front group sits closer for longer than in reality, and the pooled following cost misses Monza's slipstream.
  - *Not the cause:*
    - Lap-1 reordering is realistic: the mean |position after lap 1 − grid slot| is 1.42 places in the sim against 1.37 in the real race, so the 1.0 s start noise is kept. Without it, the top-6 bias would be +5.9 s and faster attackers 17%, but the field would leave lap 1 in grid order more than it really does.
    - The pit decision model's `pace_drop_s` input. Its sim quantiles (p25 / p50 / p75 / p90: 0.13 / 0.56 / 1.04 / 1.49 s) sit between real Monza 2023 (0.20 / 0.68 / 1.31 / 1.91) and 2024 (0.03 / 0.40 / 0.98 / 1.54). Stops are unchanged (58 / 40 / 2%), and the median first stop is lap 20 (Phase 6b: 19). The more persistent lap noise (autocorrelation 0.53 against 0.30) does not change stop timing.
- **Invalid strategies (2 of 3,800 cars), an old rule interaction now hit by other random draws.** A car a lap down by gap has `flag_lap` 52, so its forced stop at the 41-lap Hard limit is blocked on lap 52. A front-runner then makes a voluntary stop at the end of lap 52 (pit model draw, 25–34 s loss), which un-laps the car. It has to run lap 53, and its Hard stint reaches 42 laps (both cases: M11 → H42). Fixed in Phase 5b (Pit flow, "Max stint on the expected last lap").

**Phase 6d: circuit-aware following.** The following cost now depends on the circuit through its top speed (Overtaking Model, `docs/overtaking_research.md` §3). Nothing was fitted to Monza 2024: its two races enter the 45-race fit like any other, through one covariate value each.

- **Effect** (200 races, table above): top-6 bias +6.8 → +6.1 s, lead-lap bias +2.5 → +2.1 s (MAE 6.0 → 5.9 s), traffic 7.8 → 7.7 s per car, early passes 13.6 → 13.1. Small, because the measured circuit effect is small (about −0.05 s/lap at 1–2.5 s at Monza, and more loss nose to tail).
- **Why the front-runners sit within 1 s so long** (new row; 40-race breakdown): of 87.6 laps per race, 35.3 are behind cars outside the top 6, mostly RUS (13.2), who starts P3 with near top-6 race pace. In the real race he was P7 after lap 1 and two-stopped from lap 11, and the top 6 spent only 3 laps within 1 s of a midfield car (all passed on the lap). The other 52.3 are top-6 pairs at equal pace (pass chance 1–5% per lap at 0.5–1 s) against 33 in reality, where the one-stop / two-stop split opened the gaps. So the excess comes from the lap-1 draw and the strategies, not from the following cost. The pass model's Monza factor (0.87) is calibrated on the real Monza battles (4.8 early passes predicted, 5 real), and a Monza held-up gap distribution would put cars even closer (median 0.34 s vs 0.56 s pooled), so neither was changed.
- **For the pit-timing work:** first stop median lap 20 vs 15, fewer two-stops than real (41% vs 47%), the real one-stoppers LEC and SAI get a second stop in about 40% of races, and the `flag_lap` rule (Phase 6c, invalid strategies). The 2 invalid cars of Phase 6c did not occur in this run of 200 races, but the rule is unchanged. (See Phase 5b below.)

**Phase 5b: pit timing and the last-lap rule.** Why the first stop came at lap 20 (real 15) and why the real one-stoppers LEC and SAI got a second stop, measured part by part. "Replay" is the decision model's own check on the real Monza 2024 states (`simulate_driver`, 200 draws per driver, real gaps, rival stops and positions).

- **(a) The pit model itself.** The Phase 5 model replayed on Monza 2024 gives 52 / 45 / 3% stops (mean 1.51), first stop lap 15 / 18 / 24, and LEC / SAI a second stop in 47 / 45% of draws. Held out (Monza 2024 not in training): mean 1.36 and first stop at lap 20. So 3 of the 5 laps are in the model with the race in training, all 5 without it.
- **(b) Simulated vs real inputs** (100 races, laps of the first Medium stint). The sim gives lap 19–20, the replay 18, so about 1.5 laps come from the simulated state. *Pace drop is not the cause:* the sim's is higher early (0.25 / 0.52 / 0.66 s at 5–10 / 10–13 / 13–16 laps of life, real 0.04 / 0.18 / 0.67 s), and the mean predicted hazard by life matches (1.2 / 3.7 / 8.3% vs 1.1 / 3.0 / 10.3%). *Rival reactions are:* in the real race a car at 10–16 laps of life had a neighbour that pitted the lap before on 12–24% of laps, in the sim on 4–9%. The real early stops (HUL lap 5, GAS 10, RUS and RIC 11, ALO 12) set off a cascade. The replay without the reaction terms gives the sim's numbers (median lap 20, mean 1.43). The reaction features are built as in `pit_data` (same start-of-lap order, same lags), so this is the cascade, not a feature mismatch. Position, gap and `track_status` (all green) do not differ in a way that matters.
- **(c) The target and the race's tyre life.** Green-flag stops at Monza: 2023 M 20 / H 24.5 laps, 2024 M 15 / H 22 (pooled Monza target M 16.9 / H 22.8). Replay with 2024-only targets: first stop lap 17, mean 1.56; with 2023-only: lap 20, mean 1.42. This year-to-year difference is the race tyre life, now in the model. Given Monza 2024's own in-sample factor (0.872), the full simulator gives 48 / 49 / 3% stops (real 47 / 47 / 5%), first stop lap 15 / 18 / 23, and LEC / SAI two-stop 46 / 51%. The default drew the factor, because the strategists' knowledge of it is not in the data. Since V6 a replay uses the race's own factor (its posterior given its stops, `src/race_life.py`), because the pace model is fitted on the race too; `build_setup(..., race_life="prior")` keeps the draw ([Realism (V6)](#realism-v6)).
- **(d) Compound choice.** Medium starters always get Hards at the first stop (the two-compound rule and no Softs at Monza), as all 15 real Medium starters did. At the second stop the sim fits Hard 51% / Medium 49%, the real race 7 Hard / 3 Medium. This changes pace, not the number of stops.
- **(e) `can_finish` / `final_laps`.** They hold second stops back, not add them: without them the replay gives 32 / 58 / 10% stops and LEC / SAI two-stop 66 / 68%. Over the held-out races, 10% of simulated second stops fall in the last quarter of the race against 5.5% real. LEC stopped at lap 15 (28% of the race). In the data, 75% of cars with a first stop at 25–30% stop again, so his one-stop was the unlikely outcome. SAI stopped at 36% (real two-stop rate 31% in that bin).
- **Per-car "plan"?** No: within a race the data and the model link an early first stop to a second stop equally (slope −0.98 and −1.09). The gap was *between* races (one-stop races and two-stop races), which the race tyre life now gives (Pit Decision Model, simulation check).
- **Changes:** the race tyre life (fitted on the 41 races, sd 0.29) and the last-lap rule. Nothing was tuned to Monza 2024.
- **Effect at Monza** (200 races, table above): the medians barely move (57 / 40 / 3% stops, first stop 15 / 20 / 25), because the factor is drawn and Monza 2024 is a −0.8 sd race. The range is wider, and LEC / SAI two-stop goes from 36 / 32% to 40 / 38%. Top-6 bias +6.2 s (LEC +11.6, PIA +2.9, NOR +0.7, SAI +11.4, HAM +5.6, VER +4.9 s); lead-lap MAE 5.9 → 5.5 s. No strategy is invalid.

**Safety Car and VSC in the race (Phase 7b).** Each race samples its periods with `sample_neutralisations` (Safety Car Model), from a child stream of the race `rng` (`rng.spawn`). Spawning does not advance `rng`, so a race without periods makes exactly the draws it made before: `neutralisations=[]` over the 200 validation seeds gave the Phase 5b numbers to the last digit, and the green subset below is those same races (Phase 8's per-car streams changed the draws, so the Phase 5b–7c tables are from the old streams). A setup without `safety_car` (the synthetic test setups) samples nothing. `RaceState.track_status` (`GREEN` / `SC` / `VSC`, from the call lap to the period's last lap), `neutral_lap_count` and `racing_start_lap` hold the status. The snapshots gain `track_status` and `neutral_lap_count` as their last two columns, and the pit log the status of each stop's in-lap.

- **Lap time.** On every lap of a period and on its restart lap, `(lap_time_factor − 1) × the car's green pace` (`predict_lap_time` on the tyre it drives) is added to the clean-air lap. The lap noise and, on lap 1, the start model stay on top. The pace process and the tyre age go on as on green laps: the deviation series is indexed by lap number, and `TyreLife` counts SC laps in the data the pace and pit models were fitted on (an SC lap wears the tyre less, which is not modelled). Pace drop for the pit model uses green laps only, as `pit_data.add_pace_drop` does.
- **No racing on neutralised laps.** `resolve_traffic` is skipped: no battles, no dirty air, `traffic_penalty` 0. `neutralised_laps` keeps the order: a car that would come within the smallest held-up gap of the car ahead is put a measured held-up gap behind it (the same floor as `resolve_traffic`). Out-lap cars are in the pit lane and are left out.
- **SC bunching (gradual since Phase 7c).** One process at the line, after `update_timing` and before the lap's stops:
  - the **call lap** keeps its gaps (only the lap-time factor; a fitted call-lap step did not beat unchanged gaps out of sample);
  - each **full SC lap before the in-lap** closes every lead-lap gap to the car ahead with `queue_gaps`: gap → 1.343 + 0.220 × gap, so 78% of the distance to a 1.72 s queue gap goes per lap (fitted on 495 car-laps of the 41 dry races; with a season held out it halves the error of keeping the gaps, Safety Car Model §5);
  - the **in-lap** ends at the restart line-up: `bunch_field` puts every car `sample_restart_gaps` behind the one ahead, in the order at the line. That is the end state of the same queue, not a second reset on top of it.
  - A race that ends under SC finishes with the queue it has; there is no restart.
  - **Lapped cars:** a car lapped at the call (taken from the last green lap's timing, since the slow SC laps hide it from `laps_down`) keeps its interval to the car ahead on the SC laps, so it follows the queue, and unlaps at the restart: the reset puts it at the back of the lead lap.
  - **A stop under SC** is placed by its time: the in-lap share of the ×0.636 loss is added after the lap's bunching step, so the car rejoins where its loss puts it (usually at the back of the queue around it). The next laps then close its gap like any other, so it keeps the places it lost but not the time. With the queue formed, a stop later in the SC costs more places (table below).
  - Under VSC nothing changes: gaps move only by the factor times the pace difference (the data: × 0.97).
- **Pit loss.** The whole loss of a stop at the end of a neutralised lap is × 0.636 (SC) or × 0.795 (VSC); both the in-lap and the out-lap share scale. That ratio is field-relative and measured on stops whose in- and out-lap have the same status. Stops across a period's edge cost a green stop or more in the same data (green in-lap and SC out-lap 1.13×, n = 10; VSC in-lap and green out-lap 1.16×, n = 6), so they get the green loss. A stop on an SC's last lap counts as under SC, since its out-lap starts behind the SC (no SC stop in the data has a green out-lap). A stop on a VSC's last lap gets the green loss.
- **DRS.** `racing_lap_index` counts from lap 1 or the last SC restart lap, so DRS is off from the call lap to `restart_lap + drs_delay_laps − 1` (the overtaking model's lockout: 2 laps in 2023, 1 in 2024; on neutral laps there are no battles anyway). A VSC does not restart the count: DRS is back on the lap after it. The DRS-train term uses the same index.
- **Restart passing.** The overtaking model was not fitted on restart laps. Measured first, without any extra term (80 Monza races with a forced 3–5 lap SC): the bunched restart gaps alone give 1.49× / 1.38× / 1.19× the green-lap pass rate per car on the restart lap and the next two, against 4.87× / 2.27× / 1.27× position swaps in the 41-race data. So `RESTART_PASS_MULTIPLIER` multiplies the pass chance by the ratio of the two, 3.27 on the restart lap and 1.64 on the next (the third lap is within noise). With it: 4.35× / 2.15× / 1.00× (restart lap 0.178 passes per car, data 0.175). Nothing here uses Monza 2024, which had no SC.
- **Red flags** are in the SC hazard and run as SCs: the free tyre change and the standing restart are not simulated.

**Checkpoint (Phase 7).** `test_checkpoint_same_strategy_gives_a_different_result_with_a_safety_car`: the same seed and the same forced LEC strategy (M15 → H38), green against an SC on laps 30–33. Green: LEC P3, 4501.2 s, winner PIA, P1 → P10 74.1 s, no SC stops. With the SC (Phase 7c): LEC P2, 4651.5 s, winner HAM, P1 → P10 32.5 s, 12 of 39 stops under the SC (7b: LEC P5, 4658.6 s, NOR, 32.1 s, 13 of 37). The other new tests check: no position change and no battles on neutralised laps, the restart gaps come from the measured pools, the race can end under SC (no restart, no reset), a lapped car unlaps at the restart, a VSC keeps the gaps, the pit-loss rule above, DRS off for the right laps (2023 and 2024), the restart multiplier, sampled periods reproducible by seed, and a sampled race without periods identical to a forced green one. Phase 7c adds: the gaps follow `queue_gaps` lap by lap and end at the restart pools, a race that ends under SC finishes in a closed-up queue, a lapped car keeps its interval until it unlaps, and a car stopping on the call lap rejoins behind the queue and has its deficit closed before the restart.

**Validation with SC/VSC** (`python -m src.race_simulator`, 200 seeded races in 32.0 s; the forced-green run of the same seeds is Phase 5b exactly). Subsets: no SC/VSC (69 races), at least one SC (106), VSC only (25). Monza 2024 had no SC or VSC, so only the green subset is compared with the real race:

| | Phase 5b (all green) | **7b: all** | **7b: no SC/VSC** | 7b: SC | 7b: VSC only | Real Monza 2024 |
|---|---|---|---|---|---|---|
| Winner | PIA 40%, NOR 34%, LEC 22% | PIA 41%, NOR 28%, LEC 24% | PIA 43%, NOR 26%, LEC 23% | PIA 41%, LEC 25%, NOR 25% | NOR 40%, PIA 36%, LEC 16% | LEC |
| Winner race time, median (p10–p90) | 4479.2 s (4472.7–4494.6) | 4589.3 s (4476.3–4757.6) | 4480.0 s (4473.2–4495.2) | 4689.7 s (4593.1–4813.2) | 4510.8 s (4499.9–4554.0) | 4480.7 s |
| Race time bias, official top 6 / lead-lap drivers (MAE) | +6.2 / +2.2 s (5.5) | — | +8.2 / +3.6 s (6.5) | — | — | — |
| P1 → P10 gap, median (p10–p90) | 69.7 s (56.6–79.2) | 62.1 s (24.4–77.7) | 68.9 s (56.7–79.2) | 51.3 s (14.4–71.4) | 70.3 s (62.1–80.9) | 67.5 s |
| Spearman / mean abs. position error | 0.87 / 2.1 | 0.85 / 2.3 | 0.87 / 2.1 | 0.82 / 2.5 | 0.88 / 2.0 | 1.00 / 0.2 |
| On-track passes per race (laps 1–19) | 36.7 (13.2) | 40.7 (14.0) | 37.7 (13.2) | 44.0 (14.6) | 34.9 (13.6) | 32 (5) |
| 1 / 2 / 3+ stops | 57 / 40 / 3% | 48 / 46 / 5% | 54 / 43 / 3% | 44 / 49 / 7% | 50 / 47 / 3% | 47 / 47 / 5% |
| Mean stops | 1.46 | 1.57 | 1.49 | 1.64 | 1.53 | 1.58 |
| First stop lap p25 / median / p75 | 15 / 20 / 25 | 14 / 19 / 24 | 15 / 20 / 25 | 14 / 18 / 24 | 15 / 19 / 25 | 13 / 15 / 19 |
| Stops under SC / VSC | — | 14.6 / 2.5% | — | 26.5 / 1.4% | 0 / 14.4% | 10.4 / 3.9% (37 races, pit model check) |
| SC stops at the end of the call lap | — | 51% | — | 51% | — | 74% (98 of 133, 2023–24 dry) |
| Traffic time per car | 7.6 s | 9.0 s | 7.8 s | 10.1 s | 7.9 s | ≈ 3.6 s |
| Invalid strategies | 0% | 0% | 0% | 0% | 0% | 0% |

- **The green subset is unchanged.** Its races are the Phase 5b races of the same seeds. It differs from the Phase 5b column only because it is 69 of the 200 races (e.g. NOR wins 26% instead of 34%, top-6 bias +8.2 instead of +6.2 s).
- **SC races** take 3.5 minutes longer (a 4-lap SC adds about 160 s of SC laps), finish closer (P1 → P10 51 s, p10 14 s after a late SC) and in a less predictable order. They have more stops (cheap SC stops: 2-stop 49%) and an earlier first stop, and 6 more passes per race (the restarts).
- **Share of stops under SC: 14.6% against 10.4%.** The real figure pools 37 races at all circuits with the real SC timing. At Monza, with a 25 s stop and a 1–2 stop race, an SC on laps 10–30 catches most of the field due a stop (11–16 stops per SC). The 74% / 51% split of SC stops between the call lap and later was a pit-model limitation, not an integration effect: the model's `sc_first_2_laps` term treated the first two SC laps alike. Replaying the real states with the fitted model (`simulate_driver`, 20 draws) gave 42% / 39% / 19% on SC laps 1 / 2 / 3+, against 72% / 9% / 20% real; the sim gave 51% / 40% / 9%. Fixed in Phase 7c (below).

**SC call-lap refit (Phase 7c).** The pit model now has its own call-lap term (`sc_lap_1`, × `life`) and one term for later SC laps (`sc_lap_2+`); see Pit Decision Model, "SC call lap". Same 200 seeds:

| | 7b: all | **7c: all** | 7c: no SC/VSC | 7c: SC | 7c: VSC only | Real Monza 2024 |
|---|---|---|---|---|---|---|
| Winner | PIA 41%, NOR 28%, LEC 24% | PIA 40%, NOR 28%, LEC 22% | PIA 38%, NOR 35%, LEC 16% | PIA 41%, NOR 26%, LEC 25% | PIA 48%, LEC 24%, NOR 20% | LEC |
| Winner race time, median | 4589.3 s | 4590.3 s | 4480.4 s (4472.9–4495.9) | 4689.4 s | 4511.3 s | 4480.7 s |
| Race time bias, official top 6 / lead-lap drivers (MAE) | — | — | +8.2 / +4.2 s (6.9) | — | — | — |
| P1 → P10 gap, median | 62.1 s | 64.8 s | 68.9 s | 54.4 s | 72.0 s | 67.5 s |
| Spearman / mean abs. position error | 0.85 / 2.3 | 0.85 / 2.3 | 0.87 / 2.1 | 0.82 / 2.5 | 0.88 / 2.1 | 1.00 / 0.2 |
| 1 / 2 / 3+ stops | 48 / 46 / 5% | 48 / 47 / 5% | 53 / 44 / 3% | 45 / 49 / 7% | 49 / 47 / 3% | 47 / 47 / 5% |
| First stop lap p25 / median / p75 | 14 / 19 / 24 | 14 / 19 / 24 | 15 / 19 / 25 | 14 / 19 / 24 | 15 / 19 / 25 | 13 / 15 / 19 |
| Stops under SC / VSC | 14.6 / 2.5% | **13.1 / 2.7%** | — | 24.0 / 1.8% | 0 / 13.8% | 10.4 / 3.9% |
| SC stops at the end of the call lap | 51% | **72%** | — | 72% | — | 74% |
| Passes per race (laps 1–19) | 40.7 (14.0) | 39.8 (13.6) | 37.7 (13.0) | 42.4 (13.8) | 34.8 (13.7) | 32 (5) |
| Traffic time per car | 9.0 s | 8.9 s | 7.8 s | 10.0 s | 7.6 s | ≈ 3.6 s |

- **The call-lap share is fixed:** 72% of SC stops at the end of the call lap (51% before, 74% real), and fewer SC stops a lap late, so the share of stops under SC falls from 14.6% to 13.1%. In the simulator the call lap gives 72% because a Monza SC usually catches cars that are due a stop; in the replay of the 37 real races it is 58% (Pit Decision Model).
- **The green subset changes a little,** because every coefficient moves slightly in the refit (e.g. `life` 3.77 → 3.82, car behind pitted ×2.72 → ×2.92). Against the 7b green subset (PIA 43 / NOR 26 / LEC 23%, 4480.0 s, top 6 +8.2 s, lead-lap +3.6 s (6.5), Spearman 0.87, position error 2.1, stops 54 / 43 / 3%, first stop lap 20): the winner shares move within the noise of 69 races, the top-6 bias is the same and the first stop comes one lap earlier.

**Gradual SC bunching (Phase 7c), same 200 seeds.** It changes only the SC races: the green and VSC-only subsets are identical to the refit table above.

| SC races (106) | Refit only (gaps reset at the restart) | **Gradual bunching** |
|---|---|---|
| Winner | PIA 41%, NOR 26%, LEC 25% | PIA 33%, LEC 31%, NOR 25% |
| Winner race time, median (p10–p90) | 4689.4 s (4594.5–4810.5) | 4688.0 s (4593.4–4804.3) |
| P1 → P10 gap, median (p10–p90) | 54.4 s (12.7–71.9) | 51.8 s (14.0–71.3) |
| Spearman / mean abs. position error | 0.82 / 2.5 | 0.81 / 2.5 |
| 1 / 2 / 3+ stops | 45 / 49 / 7% | 45 / 48 / 7% |
| Stops under SC / VSC | 24.0 / 1.8% | 24.3 / 1.4% |
| SC stops at the end of the call lap | 72% | 72% |
| Passes per race | 42.4 | 44.0 |
| Traffic time per car | 10.0 s | 10.4 s |

All 200 races: stops under SC / VSC 13.3 / 2.5% (real pooled 10.4 / 3.9%), SC stops on the call lap 72% (real 74%), 1 / 2 / 3+ stops 49 / 46 / 5%, first stop lap 14 / 19 / 24, P1 → P10 62.6 s, winner time 4589.7 s.

Places lost per stop (position after the out-lap − before the in-lap), all stops of the 200 races:

| Stop | Refit only: stops / places lost | **Gradual bunching** |
|---|---|---|
| Green | 5,018 / 5.9 | 5,018 / 6.0 |
| End of the SC call lap | 561 / 2.7 | 566 / 2.7 |
| End of a later SC lap | 222 / 6.0 | 225 / **7.2** |
| VSC | 160 / 4.9 | 147 / 4.8 |

- A stop on the call lap still costs few places: the field has not closed up yet. A stop later in the SC now costs more places than one on the call lap (7.2 against 6.0 with the old gaps), because the queue has formed: the same 16 s pit loss now covers more cars. This is the strategic point of bunching: wait one lap and the stop gets more expensive.
- The SC races finish closer (P1 → P10 51.8 s instead of 54.4 s): a race that ends under SC now finishes in a queue, and every SC race reaches the restart with the field already closed up.
- More passes (+1.6 per SC race) and more traffic: the queue releases more cars close together.

**Stop gain in the simulator (V2).** `pit_features` now computes the stop gain of every model-driven car each lap (`stop_gain_inputs`: the first same-lap cars ahead and behind in the start-of-lap order, lapped cars skipped; the expected next compounds from `pit_decision.expected_next_compound`, no draw; the lap's pit loss with its SC/VSC factor; the rejoin gap), and the saved pit model uses its `sc_gain` term on the call laps. The reactive target (Strategy Optimiser) reads the same features. Same 200 seeds, V1 = the code at 489325c (Phase 7c model, per-car streams), all races unless marked:

| 200 races, Monza 2024 | V1 | **V2** | Real |
|---|---|---|---|
| Winner | PIA 42%, NOR 31%, LEC 23% | PIA 41%, NOR 30%, LEC 24% | LEC |
| Spearman / mean abs. position error, green races (69) | 0.88 / 2.10 | 0.87 / 2.12 | 1.00 / 0.2 |
| 1 / 2 / 3+ stops, mean stops | 52 / 43 / 5%, 1.53 | 51 / 43 / 5%, 1.55 | 47 / 47 / 5%, 1.58 |
| First stop lap p25 / median / p75 | 15 / 19 / 25 | 15 / 19 / 25 | 13 / 15 / 19 |
| Stops under SC / VSC | 13.6 / 2.3% | **15.0** / 2.2% | 10.4 / 3.9% (37 races, pit model check) |
| … in the SC races (106) | 24.8% | 27.2% | |
| SC stops at the end of the call lap | 69.2% | **73.6%** | 73.7% (2023–24 dry) |
| Passes per race; traffic per car | 39.6; 9.0 s | 39.3; 8.9 s | 32; ≈ 3.6 s |
| Top-6 race-time bias, green races | +5.8 s | +5.8 s | |
| P1 → P10 gap, median | 64.2 s | 62.7 s | 67.5 s |
| Run time, 200 races (two back-to-back pairs) | 27.8 s | 41.2–41.4 s (1.5×) | |

- The SC call-lap share now matches the data, and nothing else moves beyond the noise of 200 races (no SC or VSC in the green races, where `sc_gain` is 0).
- **Too many SC stops overall** (15.0% against 13.6% and 10.4% real): every extra stop is on the call lap. `sc_gain` is linear, and at Monza the call-lap gain (about 9.5 s) is above the 7.7 s average of the data's SC call laps; on the data's call laps in the top quartile of `sc_gain`, 41% of the cars stopped against 57% predicted. A capped or log form would be a new term and must pass the acceptance rule again; it was not fitted to Monza ([`docs/stop_gain_model.md`](docs/stop_gain_model.md)).
- **Pit loss:** the simulator's stop gain uses `circuits.json` `pit_loss_s` (25.0 s at Monza); the pit dataset, and so the fitted `sc_gain` coefficient, uses `circuit_pit_lane_s` (24.6 s). The small definition differences between the dataset and the simulator (the VSC factor on a VSC's last lap, the same-lap rule, Melbourne 2023 without pace) are listed in the same document.
- `test_runtime_budget` checks the cost: 20 races may take at most 2× the time with the stop-gain features switched off.

**Limitations (Phase 7b):**

- (Fixed in Phase 7c.) The closing up of the field over the SC laps was a single reset at the restart, so a race that ended under SC finished with green gaps. Since 7c the field closes up lap by lap (above); the step is deterministic (no noise per car), and the call lap keeps its gaps although in reality time gaps grow on it (×1.57 median), since no call-lap step beat unchanged gaps with a season held out.
- The factors are field medians: the leader's SC laps (1.60× middle, 1.70× in-lap) are slightly slower than the field's, which is part of how the field closes up.
- Tyres wear on SC laps as on green laps (`tyre_age` + 1 per lap).
- (Fixed in Phase 7c.) The pit model pooled SC laps 1 and 2 (`sc_first_2_laps`), so too many SC stops came a lap late.
- No safety car is called for a simulated incident (there are no simulated incidents); the hazard is per leader lap and global (Monza's diagnostic multiplier 0.67 is not applied).
- Red flags run as SCs. VSC → SC upgrades are SCs from the VSC call.
- `RESTART_PASS_MULTIPLIER` was measured at Monza (80 forced-SC races) against the pooled data ratio; at another circuit the model's own restart pass rate may differ.

**Limitations (Phase 6):**

- Traffic is still too costly at Monza (7.7 s vs ≈ 3.6 s per car), and the front-runners are about 6 s too slow (median). The causes are the front group's close-following laps (RUS in the front group, the strategy split; see Phase 6d) and the strategy of the real one-stoppers. Monza's measured tow is only partly explained by its top speed (about −0.1 s/lap at 0.5–2.5 s is left).
- The pace deviation is centred because the pace model is fitted on the replayed race. A forecast of a race not yet run must also draw each driver's race mean and the error of its estimated pace.
- The following model depends on the circuit only through its top speed. A per-circuit residual does not improve held-out races (see Overtaking Model).
- At most one place is gained per car per lap. A chain of passes in one lap can leave a car behind one it has just passed, which is rare.
- In-laps fight because stops are decided at the end of the lap. Out-lap traffic sits inside the pit loss.
- SC/VSC periods are simulated since Phase 7b (see its limitations below).
- One race at a time per process: Monte Carlo is a loop over seeds, spread over a process pool since Phase 9 (see Monte Carlo Run).
- No penalties, damage or random retirements. A car more than one lap down is treated as finishing one lap down (rare: about 1 race in 200 here).
- Pit strategy: the race tyre life is drawn, so a single known race (Monza 2024, −0.8 sd) is reproduced only on average; the rival-reaction cascade depends on early stops; the second-stop compound mix is pooled (Medium too often at Monza); 3+ stop races are 3 points too common in the held-out check.
- The out-lap and cold tyres are inside the pit loss. There is no separate warm-up model.

Outputs: `outputs/simulated_race_snapshots.csv` (with `traffic_penalty`, and `track_status` / `neutral_lap_count` appended at the end of the columns in Phase 7b), `outputs/simulated_pit_log.csv` and `outputs/simulated_overtake_log.csv` (seed 0).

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

`traffic_penalty(gap_s, pace_advantage_s)` = 0.61 s × max(1 − gap/1.0, 0) + 1.01 × max(pace advantage, 0) × max(1 − gap/2.75, 0). This is the time lost on a lap without a pass. Nose to tail, a faster car loses all of its advantage. At 1.5 s it loses 45% of it. It is an *unconditional* average, so it also holds the time a defender in a train passes back. The simulator uses the following model below instead.

**Following model (Phase 6b).** `follow_loss(gap_s, pace_advantage_s, defender_loss_s)` is the time lost on a lap without a pass, *given the defender's own loss on that lap* (its actual lap minus its expected lap). `fit_follow_model` fits it by least squares on the 20,257 held-up laps with a believable pace estimate, with losses clipped to ±2 s (`CLIP_LOSS_S`) so a few spins and lock-ups do not set the slopes. A constant absorbs the bias of the pace estimate and is not used. The reach (4.0 s) is the value on a 2.5–8 s grid with the smallest squared error. Stored under `"follow"` in the model JSON and as `FOLLOW_PARAMS`:

```text
follow_loss = 0.237 × max(1 − gap/1.0, 0)                                        # dirty air
            + 0.956 × max(1 − gap/4.0, 0) × (defender_loss + max(pace_adv, 0))    # pulled toward the defender's lap
            + 0.486 × max(1 − gap/4.0, 0) × min(pace_adv, 0)                      # a slower car is towed
```

- `follow_weight(gap)` = 0.956 × max(1 − gap/4.0, 0) is the share of the defender's lap a follower takes on: 0.78 at 0.75 s, 0.54 at 1.75 s. Per-gap fits agree (0.83, 0.63, 0.53, 0.37 at 0.5–1, 1–1.5, 1.5–2 and 2–2.75 s). The pull toward the defender's loss and toward the positive pace advantage have the same slope in every gap bin, so the two share one weight.
- The direct dirty-air cost, once the defender's lap is known, is 0.24 s nose to tail (0.61 s unconditional).
- Calibration by pace advantage (held-up laps within 2 s, measured/predicted): −1 to −0.5 s 0.04/0.04, 0 to 0.5 s 0.39/0.29, 0.5 to 1 s 0.57/0.52, 1 to 1.5 s 0.91/0.87, 1.5 to 2 s 1.20/1.13. Below −2 s (89 laps) the tow is overstated (0.05 vs −0.33).
- Race-grouped 5-fold CV of the time lost on held-up laps: RMSE 0.456 s against 0.565 s for `traffic_penalty`, MAE 0.321 vs 0.411 s.

**Circuit-aware following (Phase 6d).** The circuit covariates are in `config/circuit_features.json` (the single source; built by `python -m src.circuit_features` from OpenF1 telemetry of each race's fastest lap and the pole lap, cached, about 25 min the first time because of the API rate limit): full-throttle share (race and qualifying), top speed, lap length, average speed, DRS zones and the DRS share of the lap distance, for all 46 circuit-seasons of 2023–2024 (wet qualifying: DRS values `null`). The measured DRS zone counts match the published ones. `fit_circuit_follow_model` adds two terms, each × z, the circuit-season covariate standardised over the circuit-seasons:

```text
follow_loss = pooled terms (above, refitted: dirty air 0.251, pull 0.953, tow 0.488, reach 4.0 s)
            + 0.160 × z × max(1 − gap/1.0, 0)        # more wake loss nose to tail on fast circuits
            − 0.061 × z × max(1 − gap/2.5, 0)        # slipstream: a gain at 1–2.5 s on fast circuits
            z = (top speed − 313.8 km/h) / 13.7 km/h  (race fastest lap)
```

`circuit_follow_params(follow, circuit, season, features)` folds these into `dirty_air_s` and `slipstream_s` for one circuit. An unknown circuit gets z = 0 (the average circuit), and a season without data uses the circuit's other seasons. Monza 2024: 0.43 s nose to tail, 0.18 s at 0.5 s, −0.07 s at 1 s, −0.05 s at 1.5 s for an equal car (pooled: 0.25, 0.13, 0, 0). Monaco: about 0.07 s from 0 to 1 s, 0.05 s at 1.5 s.

- **Selection** (`choose_follow_model`, rule set before the run): the covariate with the lowest race-CV RMSE among full-throttle share (race, qualifying), DRS share, DRS zones, top speed and average speed is kept only if it beats the pooled model in race CV, cross-season (2023 → 2024 and back) and leave-circuit-out. A shrunk per-circuit residual on the same two shapes (prior sd 0.025–0.2 s) is kept only if it beats the covariate model in race CV and cross-season.
- **Out-of-sample error**, held-up laps within 2.5 s (RMSE / MAE, s; Monza laps RMSE):

  | Model | Race CV | Cross-season | Leave-circuit-out | Monza: race CV / cross-season / LCO |
  |---|---|---|---|---|
  | Pooled (Phase 6b) | 0.4471 / 0.3138 | 0.4465 / 0.3135 | 0.4481 / 0.3145 | 0.4035 / 0.4026 / 0.4044 |
  | **Top speed (chosen)** | **0.4469 / 0.3137** | **0.4455 / 0.3122** | **0.4478 / 0.3142** | 0.4042 / 0.3998 / 0.4042 |
  | Top speed + circuit residual (best, sd 0.025) | 0.4472 / 0.3142 | 0.4458 / 0.3127 | — | 0.4041 / 0.3953 / — |

  The other covariates and prior sds are in `docs/overtaking_research.md` §3.4. The gain is small: in a race-cluster bootstrap the covariate model is better in 63% (race CV), 93% (cross-season) and 71% (leave-circuit-out) of draws, and every 95% interval includes 0. The per-circuit residual fits Monza better as the prior widens, but overall race-CV error rises with every prior sd, so it is not used. The model still over-predicts Monza's held-up loss by 0.11 s/lap: its tow is stable across both seasons (free fit −0.23 s slipstream in 2023 and 2024), but the covariates explain little of it, and most other circuits are unstable between seasons.

**Pass probability.** `overtake_probability(features, model)` is a per-lap logistic regression. It is fitted on 14,460 battles within 2.5 s (1,077 passes) and stored in `config/overtake_model.json`.

| Term | Coefficient (± se) | Odds ratio |
|---|---|---|
| `gap_s` | −4.67 ± 0.19 | ×0.009 per s below 1 s |
| `max(gap_s − 1, 0)` | +2.05 ± 0.41 | slope −2.63 per s above 1 s |
| within 1 s but DRS locked out | −1.09 ± 0.24 | DRS = ×3.0 |
| DRS train: attacker and defender both have DRS (Phase 6b) | −1.35 ± 0.11 | ×0.26 |
| `pace_advantage_s` (clip ±3) | +1.37 ± 0.07 | ×3.9 per s/lap |
| `tyre_age_diff` / 10 (clip ±30 laps) | +0.66 ± 0.06 | ×1.9 per 10 laps fresher |
| circuit | log(`overtake_factor`) | shrunk, Normal(0, 0.5) prior |
| intercept | +0.25 ± 0.13 | |

The gap curve is learned on laps with DRS, so it already includes DRS. The lockout term is the loss when DRS is still off. The data cannot separate DRS from the gap any further, since the line gap has no step at 1.0 s. Compound difference made the CV no better and is left out, because the pace advantage already includes it.

**DRS trains (Phase 6b).** `defender_drs_available` (battle dataset: the defender's own start-of-lap gap `opponent_gap_s` < 1 s with DRS enabled) marks a defender that has DRS from the car ahead of it. In 23% of battles the defender has it. Within 0.5–1 s these battles end in a pass 2.8% of the time, against 12.1% otherwise. With the `drs_train` term, the CV log-loss falls from 0.14743 to 0.14079 and the Brier score from 0.04325 to 0.04110. The other terms move with it: the unconditional DRS gain was partly an average over trains. Compound difference now lowers the CV log-loss by 0.0005. That is within the noise of the other choices, so it is still left out. The input is optional and defaults to False.

At Monza (factor 0.87), with equal tyres and no DRS train, the chance of a pass per lap is 11.8% at 0.6 s with a 0.5 s/lap faster car (3.3% if the defender is in a DRS train), and 35% at 0.3 s with the same car (52% if it is 1 s/lap faster). At Monaco the same cases give 0.9% (0.2%), 3.6% and 6.9%.

**Circuit factors** are odds multipliers against the average circuit and are stored per circuit in the model JSON. Monza's value is also in `config/circuits.json` as `overtake_factor`. Monaco 0.06 (lowest), Singapore 0.37, Imola 0.38, Montreal 0.40, Hungaroring 0.56, **Monza 0.87**, Bahrain 2.04, Las Vegas 2.69 and Abu Dhabi 3.34 (highest). An unseen circuit counts as 1.0.

**Validation (grouped 5-fold CV by race).**

| Model | Log-loss | Brier |
|---|---|---|
| Constant rate | 0.2656 | 0.0690 |
| Gap + DRS | 0.1952 | 0.0553 |
| Full model, Phase 6 | 0.1474 | 0.0433 |
| **Full model + DRS train (Phase 6b)** | **0.1408** | **0.0411** |

Calibration by decile (CV, predicted/observed, %): deciles 1–6 are all under 1.1% (mean 0.35 predicted, 0.32 observed), then 2.2/1.7, 4.8/4.7, 13.1/14.0 and 53.4/52.2. The ablation reports the rise in CV log-loss ×1000 when a group is dropped: gap +56.9, pace advantage +15.0, circuit factor +9.6, DRS train +6.6, tyre age +2.5, DRS lockout +0.8. The DRS lockout term is kept because of its effect (4.5 se) and because the simulator needs the rule. The circuit prior sd (0.5) is the smallest of 0.25, 0.5, 1 and 2 within 1e-4 of the best CV log-loss.

**API.** These functions are for the integration and driver-profile phases:

- `overtake_probability(features, model)` takes scalars or arrays: `gap_s`, `pace_advantage_s`, `tyre_age_diff`, `drs_available`. Optional inputs are `defender_drs_available` (default False), `circuit_overtake_factor` (default 1), `attacker_rating` and `defender_rating`. The two ratings are logit offsets that default to 0 and are where driver profiles plug in. It returns 0 beyond 2.5 s.
- `load_overtake_model()`, `circuit_overtake_factor(model, circuit)`, `drs_available(gap_s, racing_lap_index, season=2024)`, `traffic_penalty(gap_s, pace_advantage_s)`, `follow_loss(gap_s, pace_advantage_s, defender_loss_s, params)`, `circuit_follow_params(follow, circuit, season, features)`, `follow_weight(gap_s)`, `sample_gap(quantiles, rng)` (one draw from the gap quantiles above).

**Limitations.**

- Passes are seen only at the timing line, once per lap. A pass that is taken back within the lap counts as no pass (about 1%).
- The line gap is only a proxy for the gap at the DRS detection point.
- The pace advantage comes from a whole-race fit, so form changes within a race are noise.
- Team orders, defending style and damage are not modelled, beyond leaving out laps more than 5 s slow.
- The following model depends on the circuit only through its top speed (Phase 6d), and that gain is within the noise. Monza follows about 0.1 s/lap more cheaply at 0.5–2.5 s than the covariate says. A per-circuit residual does not improve held-out races.
- Each circuit factor comes from 2 races, and Shanghai and Imola from 1. Baku 2023 has a local yellow that is never cleared, so its laps count as yellow, and yellow laps are treated as racing.

Run: `python -m src.overtake_data` (builds the dataset in about 2 s), then `python -m src.overtake_model` (measurements, fit, CV and ablation, follow-model comparison; writes the JSON and `circuits.json`; about 70 s). The circuit covariates come from `python -m src.circuit_features`.

## Driver Profiles

`src/driver_profiles.py` gives each driver an attack and a defence rating for the overtaking model, plus a readable role. The research and the full results are in `docs/driver_profiles_research.md`. The ratings are stored in `config/driver_profiles.json`.

**Method.** The pass log-odds become `base logit + attack[attacker] − defence[defender]`. The base logit is the overtake model's out-of-fold prediction (grouped by race), used as a fixed offset. It already holds gap, DRS, pace advantage, tyre age and circuit, so the ratings only explain passes that pace and tyres do not. The ratings are a penalised logistic regression with a Normal(0, sd) prior per rating, and each sd is chosen by race-grouped CV. Team-mate battles are left out of the fit because of team orders. Two kinds of entity are tested: the driver, and the car (team lineage per season).

**Validation (grouped 5-fold CV by race, 14,460 battles).** Refitted in Phase 6b on the base model with the DRS-train term:

| Model | Log-loss | Brier |
|---|---|---|
| Base overtake model (with DRS train) | 0.14079 | 0.04110 |
| + driver ratings (sd 0.025) | 0.14078 | 0.04110 |
| + car ratings (sd 0.3) | **0.13833** | **0.03995** |
| + car + driver (sd 0.3, 0.025), stored | 0.13834 | 0.03996 |
| ablation: car attack only / car defence only | 0.13987 / 0.13929 | 0.04057 / 0.04039 |

The **car** effect is real and both of its sides help. A **driver-specific** effect beyond the car is not supported by CV: the drivers' own parts shrink to about ±0.01 logit. A driver's rating is therefore their latest car's rating plus a near-zero own part. Since V12 the simulator replaces these near-zero own parts with research-based ones inside the range the data cannot rule out (±0.15 logit attack, ±0.2 defence; [Driver traits (V12)](#driver-traits-v12)); the stored file and its CV are unchanged. With more seasons, CV will widen the driver prior on its own. Low-data drivers (BEA, DOO, COL, LAW) have own parts of about 0. A car rating fitted on 2023 does not predict 2024, which is why cars are kept per season.

**Profiles (2024 cars; logit ± posterior sd; battles / passes).**

| Driver | Car | Attack | Defence | Attack battles / passes made | Defence battles / passes conceded | Role |
|---|---|---|---|---|---|---|
| VER, PER | Red Bull 2024 | +0.09 ± 0.17 | +0.30 ± 0.20 | 380/64, 710/107 | 512/10, 650/23 | Strong defender |
| HUL, MAG, BEA | Haas 2024 | +0.08 ± 0.17 | +0.01 ± 0.17 | 707/44, 693/44, 30/7 | 814/76, 599/72, 20/2 | Balanced |
| SAI, LEC | Ferrari 2024 | +0.08 ± 0.17 | +0.14 ± 0.21 | 557/49, 626/47 | 584/35, 657/37 | Balanced |
| ALO, STR | Aston Martin 2024 | +0.05 ± 0.17 | −0.25 ± 0.17 | 650/54, 631/63 | 714/52, 613/44 | Passive |
| NOR, PIA | McLaren 2024 | +0.01 ± 0.17 | +0.44 ± 0.21 | 543/40, 795/73 | 426/23, 702/26 | Strong defender |
| BOT, ZHO | Kick Sauber 2024 | −0.18 ± 0.21 | +0.11 ± 0.16 | 666/21, 634/27 | 687/96, 663/75 | Balanced |
| DEV | RB 2023 | −0.24 ± 0.19 | −0.27 ± 0.17 | 203/6 | 182/12 | Passive |
| TSU, RIC, LAW | RB 2024 | −0.26 ± 0.19 | +0.05 ± 0.17 | 612/30, 356/24, 176/7 | 740/69, 305/27, 175/22 | Passive |
| GAS, OCO, DOO | Alpine 2024 | −0.29 ± 0.18 | +0.00 ± 0.16 | 697/50, 653/42, 20/1 | 676/46, 633/77, 12/4 | Passive |
| HAM, RUS | Mercedes 2024 | −0.39 ± 0.17 | +0.58 ± 0.20 | 646/64, 630/66 | 584/27, 729/30 | Strong defender |
| ALB, SAR, COL | Williams 2024 | −0.72 ± 0.18 | +0.15 ± 0.17 | 773/36, 447/22, 158/10 | 688/53, 494/46, 134/14 | Passive |

Phase 6b changes: Ferrari 2024's attack fell from +0.17 to +0.08 (Aggressive attacker → Balanced). Kick Sauber and Williams lost their Strong defender label. Part of the old ratings was the DRS-train effect, which the base model now holds.

Roles come from the shrunk rating against its posterior sd (`ROLE_Z = 1`). A rating ≥ 1 se is a strength. Both strengths give `All-rounder`, attack only gives `Aggressive attacker`, and defence only gives `Strong defender`. With no strength, a weakness ≤ −1 se gives `Passive`, and everything else is `Balanced`. The roles describe the driver in their car. Several ratings are close to the line, so the simulator uses the numbers and the labels are only descriptive. Only attack − defence enters a battle, so the ratings are relative.

**Research check.** Reputations from pundits and the F1 24 game (Sainz and Alonso as top defenders, Pérez with the most passes in 2023, Verstappen's racecraft) are not confirmed at the driver level once pace and car are accounted for. Pérez's 107 passes and Verstappen's 10 passes conceded are explained by Red Bull's pace. The car picture is plausible: Red Bull 2023 was strong both ways and Williams 2024 is hard to pass but rarely passes. Aggression and incident risk are not modelled, because the battle data has no contact or penalty labels (future work: OpenF1 race-control messages).

**Example.** Monza (factor 0.87), gap 0.6 s, attacker 0.5 s/lap faster, equal tyres, DRS, no DRS train:

| Battle | attacker_rating | defender_rating | Pass chance per lap |
|---|---|---|---|
| average vs average | 0 | 0 | 11.8% |
| PER (top attacker) vs average | +0.10 | 0 | 12.9% |
| average vs RUS (top defender) | 0 | +0.58 | 7.0% |
| PER vs RUS | +0.10 | +0.58 | 7.6% |
| ALB (weakest attacker) vs average | −0.73 | 0 | 6.1% |
| ALB vs RUS | −0.73 | +0.58 | 3.5% |
| SAI vs LEC (team-mates: own parts only) | +0.004 | +0.001 | 11.8% |

**API.**

- `load_driver_profiles()` loads the profiles.
- `driver_ratings(profiles, driver)` returns `(attack, defence)` in logit units, and `(0, 0)` for an unknown driver.
- `battle_ratings(profiles, attacker, defender)` returns `(attacker_rating, defender_rating)`. Between team-mates in the same car it uses only their own parts.
- `driver_role(profiles, driver)` returns the role label.

Pass the ratings as `attacker_rating` / `defender_rating` to `overtake_probability`.

**Limitations.** There are only two seasons of data. Driver and car can only be separated by comparing team-mates in the same car, across their battles with other cars. With two drivers per car this contrast is noisy, so small driver effects (below about 0.15 logit) cannot be seen. Ratings are averages over the season and do not follow upgrades within a season. The car term may also absorb part of a pace-estimate bias. A driver's rating uses their latest car in the data. A 2025 driver or car is unknown and gets 0.

Run: `python -m src.driver_profiles` (CV, fit, diagnostics; writes `config/driver_profiles.json`; about 1 min)

## Safety Car Model

`src/safety_car.py` (`python -m src.safety_car`, about 30 s) builds every SC and VSC period from the OpenF1 race-control messages of the **41 dry 2023–2024 races**. The 5 wet races (Monaco 2023, Zandvoort 2023, Montreal 2024, Silverstone 2024, Interlagos 2024) are left out. The model is written to `config/safety_car_model.json`, and the full method and tables are in `docs/safety_car_research.md`. The lap loop uses it since Phase 7b (Race Simulator, "Safety Car and VSC in the race").

- **Laps are leader laps.** A period called on `start_lap` and ending (SC in-lap / VSC ending) on `end_lap` covers `laps = end_lap − start_lap + 1` laps. The call lap is only partly neutralised, and `end_lap + 1` is the green restart lap.
- **Call hazard per lap:** SC 0.226 on lap 1 and 0.0079 on later laps; VSC 0.036 and 0.0058. A third of all SCs start on lap 1. Race-phase bins, a post-restart bump, empirical-Bayes circuit multipliers and a street-circuit flag were tested with leave-one-race-out and season-held-out log-likelihood. None beat the single global rate by more than noise (e.g. circuit EB −0.4 ± 1.0, street +1.2 ± 2.7), so one global hazard is used. The circuit multipliers are kept as diagnostics (Monza 0.67, not applied).
- **Per race:** P(≥1 SC) = 0.51 and P(≥1 VSC) = 0.29 for a typical race (observed 0.49 / 0.32). At **Monza (53 laps)** they are 0.49 and 0.28. Fitted on one season, the model predicts 8.9 races with an SC in 2023 (12 observed) and 12.5 in 2024 (8 observed); pooled, 21.4 against 20. Two or more SCs in a race happen at the rate the independent hazard implies.
- **Duration (laps covered):** SC P(3, 4, 5, 6, 7) = 0.42, 0.20, 0.24, 0.11, 0.02 (empirical, mean 4.1). VSC is 1 + Poisson(0.67): P(1, 2, 3) = 0.51, 0.34, 0.11. 18% of VSCs turn into an SC, and these count as SCs.
- **Red flags** (7 in dry races) are folded into the SC. The free tyre change is not modelled.
- **Lap time / the car's green pace:** SC call lap 1.31, full SC laps 1.56, in-lap 1.52, restart lap 1.02. VSC call lap 1.26, one-lap VSC 1.18, ending lap 1.09, next lap 1.00.
- **Gaps:** by the SC restart the field is fully bunched, at any SC length. The gap to the car ahead is a median 0.68 s for P2 and 0.44–0.48 s behind (`sample_restart_gaps`). Before that, each full SC lap closes a gap as gap → 1.343 + 0.220 × gap, toward a 1.72 s queue gap (`queue_gaps`, Phase 7c). A VSC keeps gaps (after / before 0.97). No car was ever lapped at a restart: lapped cars unlap, so the simulator moves them to the back of the lead lap.
- **Pit loss:** ×0.64 under SC and ×0.79 under VSC (reuses `pit_decision.pit_loss_by_status`).
- **DRS** is off for 2 laps after an SC restart in 2023 and for 1 lap in 2024 (every restart and every start). After a VSC it is back about 16 s after the VSC ends.
- **Passing:** the SC restart lap has 4.9× the position swaps of a green lap, the next lap 2.3×.
- **API:** `load_safety_car_model()`, `circuit_sc_params(model, "monza")`, `sample_neutralisations(params, total_laps, rng)` (returns `Neutralisation(kind, start_lap, laps)`), `lap_role(periods, lap)`, `lap_time_factor(params, kind, role)`, `pit_loss_factor(params, kind)`, `queue_gaps(gaps, params)`, `sample_restart_gaps(n_cars, rng, params)` and `drs_delay_laps(params, season)`.

## Strategy Optimiser (Phase 8)

`src/strategy_generator.py` builds the candidate strategies and `src/optimizer.py` scores them for one target driver in the Monte Carlo race simulator. The user does not choose a stop count: 1-, 2- and 3-stop candidates are compared together.

**Candidates** (`generate_strategies(total_laps, bounds, start_age=0)`):

- Every compound order of 2, 3 or 4 sets (1–3 stops) that uses at least two dry compounds, from the compounds the race's pace model knows (Medium and Hard at Monza 2024, which had no Soft running).
- **Stint bounds** (`setup_bounds`, `{compound: (min laps, max set age)}`): the maximum is the simulator's own limit (`setup.pit_model["constraints"]["max_stint_laps"]`: the Stint Limits table for the circuit, or a stricter event mandate), so the candidates use the limit the race is checked with. The minimum is the 5th percentile of the length of green (no SC/VSC lap), non-final completed stints, shrunk toward the global value in the same way (`fit_min_stint_laps`). Final stints are left out: the short ones are fastest-lap runs. Monza: Medium 10–26, Hard 13–41 laps (global minimum Soft 5, Medium 8, Hard 13). A stop earlier or later than the bounds allow is not generated. The first set's `start_age` counts toward its maximum.
- Pit laps are on a 3-lap grid (`PIT_LAP_STEP`, lap % 3 = 0), and every candidate passes `is_valid_strategy`. Monza: **136 candidates** (10 one-stop, 104 two-stop, 22 three-stop); a 1-lap grid would give 3,177.
- **Id:** compound initials and pit laps, e.g. `M-H_p15`, `H-M-H_p21-39`, unique per strategy. `Candidate(id, stints)` has `stops`, `pit_laps` and `compounds`.

**One strategy in one scenario** (`run_strategy(setup, driver, strategy, seed)`): the race of `seed` with the target forced onto the strategy (`forced_strategies`); every other car uses the pit decision model and the SC/VSC periods are sampled. Per scenario: race time (a lapped car gets one leader lap per lap down), time vs the median other classified car, finishing position, summed `traffic_penalty`, the race kind (green / sc / vsc only) and strategy validity. An invalid scenario is still scored, but `invalid_share` flags it in the table and `explain` adds a warning. `evaluate_strategy` runs a list of seeds, and `summarise` gives the mean and std of the race time, mean time vs the field, its std (the time risk), mean traffic loss, mean and std of the position, P(win), P(podium) and the SC share.

**Score** (lower is better): `score = expected value + risk_weight × risk`, `risk_weight` = 0.5 by default.

- `--objective time` (default): mean race time + 0.5 × std of the time vs the field. The raw race time's std is mostly the time the whole field loses to an SC (≈ 100 s against ≈ 26 s at Monza), which no strategy changes, so the risk is measured against the field.
- `--objective position`: mean position + 0.5 × std of the position.

**Common random numbers (per-car streams).** Every candidate runs on the same seeds. The seed fixes the SC/VSC periods (drawn first), the pace deviations, the start and the race tyre life. Each car also has its own streams (`CarStreams`): one U(0, 1) per lap for its pit decision (`decide_pit(..., uniforms=...)`), one stream per stop number for the compound choice and the pit loss, and one for its traffic gaps. Before this, one shared stream was used, so changing the target's strategy shifted every later draw of every car, and the paired differences carried that noise. Now a rival in the same situation makes the same decision, and two strategies on one seed differ mainly by the strategy. This changed the draws of every race: `python -m src.race_simulator` on the same 200 seeds gives 1 / 2 / 3+ stops 52 / 43 / 5% (before 49 / 46 / 5%), stops under SC / VSC 13.6 / 2.3%, SC stops on the call lap 69%, winner PIA 42%, NOR 31%, LEC 23%, P1 → P10 64.2 s, and in the green subset a top-6 race time bias of +5.8 s. The subsets keep the same races (69 green, 106 SC, 25 VSC only), and the tables in the sections above are from the old streams.

**Search** (`search`, successive halving on cumulative seeds 0–9, 0–29, 0–89, then all):

- Each stage keeps the best third by score (at least 5), every candidate within 2 paired standard errors of the best, and the best of each stop count, so 1-, 2- and 3-stop options all reach the final table. The paired SE is that of the per-seed difference in the value (race time or position); the risk term's sampling error is not in it, so with `risk_weight` > 0 the guard is a little narrow. A one-seed stage has no SE and keeps every candidate.
- **Refine** after the 30-seed stage: the top 8 get their neighbours (one pit lap moved by up to `step // 2` laps, `neighbours`), so the final pit laps are not limited to the grid. With the default 3-lap grid that is ±1 lap; with `--step 1` there is nothing to refine. Below 31 scenarios there is no refine stage.
- Results are cached per candidate and seed (`Evaluations`), so a later stage only runs the new seeds.
- Only the finalists run all N scenarios, and only they are in the final table (and its top 5); a candidate dropped at an earlier stage is not ranked on the full count. This is deliberate: it keeps the cost near 5,000 races instead of 136 × 200 = 27,200, and the guard and the best of each stop count stop a close or the only 2- or 3-stop option from being dropped by noise.
- `rank` orders the finalists by score on all seeds and adds the paired gap to rank 1 (race time and position) with its SE. `subset_table` ranks them again on the green and the SC scenarios. `explain` writes the text: the chosen strategy, the best option of each other stop count (paired gaps, traffic, risk, and its gap in the green and SC scenarios), the leader of each subset and the runner-up.

**Reactive policies (V2 reactions).** A candidate can also be a policy: a base plan plus reaction rules (`strategy_generator.Reaction`) that move its next planned stop during the race. The simulator (`race_simulator.TargetPolicy`) applies them each lap from the target's own stop gain (`src/stop_gain.py`), deterministically, so they consume no rival's random draw:

- **cover**: stop now if the car directly behind (same lap) stopped last lap and its undercut threat on that lap was above the threshold;
- **undercut**: stop now if the undercut margin on the car ahead is above the threshold;
- **stay out**: on and after the planned lap, stay out while the overcut value is positive;
- these three move a stop at most `window` laps from its planned lap;
- **SC/VSC**: stop at the end of an SC or VSC call lap if the plan-aware gain (the pit-loss saving minus the tyre time of moving the stop from its planned lap, `policy_sc_gain`) is above the threshold. It needs at least 7 laps since the last stop: `sc_stop_min_laps`, the 5th percentile of the stint length at the 125 dry call-lap stops of 2023–24. It may move the stop by more than the window as long as the rest of the plan can still be run; the stint limits and the two-compound rule still hold.
- **Id:** `<base>~w<window>[c<cover>][u<undercut>][s][n<SC/VSC>]`, the base plan's id, `~` and the rules that are on, thresholds in seconds: `M-H_p25~w2c0u0.5n0` is window 2, cover above 0 s, undercut above 0.5 s, SC/VSC above 0 s; `s` is stay out. `dashboard.strategy_stints` parses it.
- **Grid** (`POLICY_GRID`, 14 reactions per base plan): cover, undercut 0, undercut 0.5 and stay out, each alone at windows 2 and 4; the SC/VSC rule alone at thresholds 0 and 2 s; and cover + undercut 0.5 + SC/VSC and cover + undercut 0 + stay out + SC/VSC at windows 2 and 4. After stage 2 (and the refine), the top 3 base plans (`POLICY_TOP`) get these policies, which run on the stage 2 seeds and then go through the later stages like any candidate.
- **Honest gain** (`fresh_policy_gain`): when rank 1 is a policy, it and its base plan run again on 200 fresh seeds (10000–10199) not used in the search, and the table gets the paired race-time gain (`fresh_gain_s`, `fresh_gain_se_s`). The in-sample gap to the base plan is biased in the policy's favour, because the policy was selected on those seeds.

**Run:** `python -m src.optimizer` (`--driver LEC --circuit monza --scenarios 200 --seed 0 --risk-weight 0.5 --objective time --step 3`). It prints the top 5, the best of each stop count, the top 5 of the green and SC scenarios and the explanation, and saves `outputs/strategy_top5_<driver>.csv`. Before the Phase 9 speed-ups, about 0.19–0.20 s per race on the development machine: `--scenarios 10` ran 1,360 races in 271 s, `--scenarios 90` 3,890 races in 733 s. For current run times (one process and a process pool) see the table in Monte Carlo Run (Phase 9).

**Monza 2024, LEC, default run, V2 (reactive policies)** (200 scenarios, seeds 0–199, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 18 kept) → + 42 policies of the top 3 plans, 23 kept → 10 finalists; 6,890 races (with the 400 fresh-seed races) in 874–912 s in one process (two runs with identical output; 0.127–0.132 s per race; V1 measured 0.084 s per race, see Monte Carlo Run).

| Rank | Strategy | Score | Mean race time | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) | Time risk | Traffic |
|---|---|---|---|---|---|---|---|---|
| 1 | `M-H_p25~w2c0u0.5n0` (M25 → H28; cover, undercut 0.5 s, SC/VSC, window 2) | 4613.03 | 4602.2 s | 0 | 1.92 | 45.5 / 93.5% | 21.7 s | 8.2 s |
| 2 | `M-H_p25~w4c0u0.5n0` (the same, window 4) | 4613.07 | 4602.2 s | +0.1 s (0.1) | 1.94 | 43.5 / 93.5% | 21.7 s | 8.1 s |
| 3 | `M-H_p25~w2c0u0sn0` (cover, undercut 0 s, stay out, SC/VSC, window 2) | 4613.08 | 4602.2 s | +0.1 s (0.05) | 1.92 | 45.5 / 93.5% | 21.7 s | 8.2 s |
| 4 | `M-H_p25~w0n0` (SC/VSC rule only) | 4613.17 | 4602.3 s | +0.1 s (0.1) | 1.97 | 43 / 93% | 21.7 s | 8.3 s |
| 5 | `M-H_p25~w4c0u0sn0` (as rank 3, window 4) | 4613.34 | 4602.5 s | +0.3 s (0.2) | 1.96 | 42 / 93.5% | 21.6 s | 8.3 s |
| best 2-stop | `H-H-M_p18-39` (fixed) | 4632.94 | 4621.4 s | +19.2 s (0.9) | 4.52 | 9 / 38% | 23.0 s | 15.1 s |
| best 3-stop | `H-H-M-M_p15-30-42` (fixed) | 4654.75 | 4644.7 s | +42.5 s (1.2) | 8.00 | 0.5 / 5% | 20.2 s | 19.2 s |

- **All top 5 are policies of one base plan, `M-H_p25`,** and they are a tie: their mean race times are within 0.3 s, with paired SEs of 0.05–0.16 s. On the 200 fresh seeds the best policy gains **2.55 s (paired SE 0.59 s)** over `M-H_p25` run as a fixed plan. Almost all of it comes from the SC/VSC rule: the policy with only that rule (`~w0n0`) is 0.15 s (SE 0.11) behind rank 1 on the search seeds, so cover, undercut and stay out add about 0.1 s together (in-sample).
- The one-stop is still clearly best: the best 2-stop loses 19.2 s and 2.6 places, the best 3-stop 42.5 s (optimiser stdout; `strategy_top5_LEC.csv` holds the top 5 only).
- The base plan moved from lap 21–24 (V1) to lap 25: the recommendation is still later than the teams' first stops (see [Known limitations](#assumptions-and-v1-limits) and the Backtest).
- **V13 rerun** (same command, final V13 model): rank 1 `M-H_p25~w2c0n0a0t1` (M25 → H28 with cover, undercut, the traffic delay and the SC/VSC rule), then `M-H_p25~w2c0n0a0` and `M-H_p26~w0n0` (+0.28 s, SE 0.22; the 1000-scenario rank 1), all a tie; mean position 1.91, P(win) 41%, P(podium) 94%; reactions +2.56 s (SE 0.60) on fresh seeds; best 2-stop `M-H-H_p15-36` +20.4 s (SE 0.8), best 3-stop +45.0 s (SE 1.2). 8,240 races in 502 s in one process (0.061 s per race, with the test suite running alongside; V2 0.127–0.132 s).
- **V14 rerun** (same command, final V14 model): rank 1 `M-H_p26~w0n0`, now the same plan as the 1000-scenario run, then `M-H_p25~w0n0` (+0.08 s, SE 0.14) and `M-H_p24~w0n0` (+0.20 s, SE 0.22), all a tie; mean position 1.82, P(win) 46%, P(podium) 95%; reactions +2.92 s (SE 0.65) on fresh seeds; best 2-stop `H-H-M_p18-39` +18.3 s (SE 0.9), best 3-stop `M-M-H-H_p12-24-39` +44.4 s (SE 1.2). 8,070 races in 792 s in one process (0.098 s per race, timed alone on an idle machine; the first V14 run, 1,247 s, shared the machine with other reruns).

**Monza 2024, LEC, default run, V1 (fixed plans)** (200 scenarios, seeds 0–199, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 19 kept) → 11 finalists, 5,100 races in 530 s (0.10 s per race on a quieter machine than the runs above).

| Rank | Strategy | Score | Mean race time | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) | Time risk | Traffic |
|---|---|---|---|---|---|---|---|---|
| 1 | `M-H_p21` (M21 → H32) | 4618.43 | 4606.4 s | 0 | 2.35 | 37 / 83% | 24.1 s | 11.0 s |
| 2 | `H-M_p27` (H27 → M26) | 4618.48 | 4605.2 s | −1.2 s (0.9) | 2.55 | 34 / 82% | 26.6 s | 10.3 s |
| 3 | `M-H_p23` (M23 → H30) | 4618.53 | 4606.1 s | −0.3 s (0.5) | 2.42 | 37 / 82% | 24.9 s | 11.2 s |
| 4 | `H-M_p28` (H28 → M25) | 4618.70 | 4605.3 s | −1.1 s (0.9) | 2.62 | 34 / 82% | 26.9 s | 10.2 s |
| 5 | `M-H_p24` (M24 → H29) | 4618.73 | 4606.1 s | −0.2 s (0.6) | 2.46 | 34 / 82% | 25.2 s | 11.2 s |
| best 2-stop | `H-H-M_p18-39` | 4632.61 | 4621.1 s | +14.8 s (0.8) | 4.41 | 10 / 42% | 23.0 s | 15.0 s |
| best 3-stop | `H-H-M-M_p15-30-42` | 4654.48 | 4644.4 s | +38.0 s (1.2) | 7.99 | 0 / 6% | 20.2 s | 19.3 s |

- **One stop is clearly best** at Monza: the best 2-stop loses 14.8 s and 2.1 places (15.6 s in the 69 green scenarios, 15.0 s in the 106 SC ones), the best 3-stop 38 s. The extra stops cost pit loss and 4–8 s more traffic, and their lower risk does not make up for it. The real race was won by LEC on a one-stop (M15 → H38).
- **The top 5 are a tie** within 0.3 s of score. The Hard-first plans (`H-M_p27`, `H-M_p28`) have the lowest mean race time (−1.2 s, about 1.3 SE) and lead the green scenarios; `M-H_p21` ranks first on the risk term (24.1 s against 26.6 s) and leads the SC scenarios. A different seed range or risk weight can reorder them; with 10 scenarios `M-H_p21` also came first, with 90 `H-M_p27`.

**Limitations:**

- One target driver at a time; the rivals do not react to the target's plan beyond the pit model's rival terms, and they do not optimise their own strategies.
- (V1: the strategy was fixed before the start, with no reaction to an SC.) Since V2 a candidate can be a reactive policy, but its rules and thresholds are still fixed before the start and come from a small grid (14 reactions for the top 3 base plans); there is no new search during the race. The rules see only the cars directly ahead and behind.
- Monza 2024 only, with its pace model (no Soft), so the result is a replay-based recommendation, not a forecast (see Race Simulator, Pace deviation).
- The pit-lap grid and the refine around the top 8 (±1 lap at the default step) can miss a pit lap far from the leading candidates; the guard SE ignores the risk term's noise.
- The candidate set is small at Monza (136); the run time grows with the candidate count, and the first stage runs every candidate on 10 seeds.

## Monte Carlo Run (Phase 9)

`src/monte_carlo.py` runs the Phase 8 search (`optimise`, same stages, guard and refine) at a fixed scenario count, on a process pool, and saves one row per scenario and the outcome distributions.

**Modes** (`MODES`, `scenario_count(mode, n_scenarios)`; an explicit `--scenarios N` wins, the default is `quick`):

| Mode | Scenarios | Use |
|---|---|---|
| `debug` | 10 | a smoke run: one stage, every candidate is a finalist |
| `quick` | 100 | a check: all stages, 11 finalists on 100 seeds |
| `final` | 1000 | the reported result (V1, then V2) |

**Reproducibility.** Scenario `i` is seed `seed + i` (seeds `seed` … `seed + N − 1`), and the seed fixes the whole race (SC/VSC periods, pace, every car's own streams, see Strategy Optimiser). A race depends only on (setup, candidate, seed), so the same driver, circuit, N, seed, objective and risk weight give the same table and scenario rows with any number of workers. The 10-scenario run gives byte-identical CSVs with `--workers 1` and `--workers 8`, and its table equals the Phase 8 `optimise` table on the same seeds.

**Parallel runs** (`--workers W`). `optimizer.Evaluations` now fills a whole stage in one batch (`fill`) through a runner. `run_monte_carlo` passes a `ProcessPoolExecutor`: the missing (candidate, seed) pairs of a stage are split into chunks of 10 seeds of one candidate, run in any order and put back in candidate and seed order. Windows starts workers with spawn, so the setup is pickled (35 kB) once per worker through the pool initializer; a custom `setup` reaches the workers unchanged. `--workers 1` runs in-process (and uses `optimizer.evaluate_strategy`, as before).

**Outputs** (`save_results`, `plot_distributions`, in `outputs/`):

- `mc_table_<driver>_<N>.csv`: the ranked finalists (the optimiser's `rank` table) with `p_top10` added after `p_podium`.
- `mc_scenarios_<driver>_<N>.csv`: one row per finalist and seed: `id, seed, race_time, time_vs_field, position, traffic_s, kind, valid`.
- `mc_distributions_<driver>_<N>.png`: the top 5 and the best of each other stop count: the share of scenarios at each finishing position, and the cumulative distribution of the time vs the median other car.

**Probabilities** (`outcome_probabilities(rows)`): P(win) = share of scenarios with position 1, P(podium) ≤ 3, P(top 10) ≤ 10, per strategy on all N seeds.

**Progress.** With `progress=True` every stage logs a line such as `stage 4: 3240/10010 races, ETA 106 s` at most every 10 s, and a closing `stage 4: 10010/10010 races in <s> s`, through `log` (no new dependency). The clock starts when the stage's batch starts (the runners report 0 races first), so the rate, the ETA and the closing time include the pool start-up and the first chunk.

**Run time** (Monza, LEC, development machine with 16 logical CPUs, other jobs running):

| Scenarios | Races | Workers | Time | Per race (wall) |
|---|---|---|---|---|
| 10 (`debug`) | 1,360 | 1 | 114 s | 0.084 s |
| 10 (`debug`) | 1,360 | 8 | 33 s | 0.024 s |
| 100 (`quick`) | 4,000 | 8 | 87 s | 0.022 s |
| 1000 (`final`) | 13,900 | 12 | 243 s | 0.017 s |
| 1000 (`final`), estimate | 13,900 | 1 | ≈ 20 min | 0.084 s |
| **V2:** 200 (`python -m src.optimizer`) | 6,890 | 1 | 874 s; 912 s in a second run with identical output | 0.127–0.132 s |
| **V2:** 1000 (`final`) | 14,890 | 12 | 462 s; 532 s (search 531 s) in a second run with identical output | 0.031–0.036 s |
| **V3:** 1000 (`final`) | 18,400 | 12 | 1,897 s (loaded machine, see [Track Position (V3)](#track-position-v3)) | 0.103 s |
| **V4:** 1000 (`final`) | 21,670 | 12 | 1,219 s (see [Calibration (V4)](#calibration-v4)) | 0.056 s |
| **V13:** 100 (`quick`) | 6,740 | 8 | 28 s (31 s with the setup) | 0.004 s |
| **V13:** 1000 (`final`) | 14,360 | 8 | 42 s (44 s with the setup; see [V13 summary](#v13-summary)) | 0.003 s |
| **V14:** 10 (`debug`) | 1,360 | 1 | 100 s (idle machine, 2026-12-30, as all V14 rows) | 0.074 s |
| **V14:** 100 (`quick`) | 6,670 | 1 | 603 s | 0.090 s |
| **V14:** 100 (`quick`) | 6,670 | 8 | 46 s (the V13 code the same day: 6,740 races in 50 s) | 0.007 s |
| **V14:** 1000 (`final`) | 11,600 | 8 | 83 s (84 s with the setup; the V13 code the same day: 14,360 races in 108 s; see [V14 summary](#v14-summary)) | 0.007 s |

The rows above the V2 rows are V1 (fixed plans, no stop gain). A run of N > 90 scenarios needed 3,890 staged races plus 11 finalists × (N − 90) in V1 (`estimate_races`; the CLI prints the 1000-scenario estimate at the measured rate, `estimate_runtime(seconds_per_race, races)`). In V2 the 42 policies add 1,260 races on the stage 2 seeds and the fresh-seed check 400 races: the 1000-scenario run is 5,390 staged races plus 10 finalists × 910 and the 400 fresh-seed races. Starting the pool costs about 10–15 s, so small runs gain less. **Target:** the 1000-scenario `final` run in under 10 minutes with the pool; it took 4 minutes with 12 workers in V1 and **7.7–8.9 minutes** in V2. A V2 race costs 1.5–1.6× a V1 race in one process (0.127–0.132 against 0.084 s) and 1.8–2.1× with 12 workers (0.031–0.036 against 0.017 s); the stop gain of every car each lap and the reactive target are the extra work.

**Profiling** (cProfile, 10 races): the time is in `resolve_traffic` (≈ 58%: scalar NumPy calls in the overtaking model) and `choose_stops` (≈ 27%). Two per-call costs were removed without changing any draw: `laps_remaining_bucket` called `pd.cut` once per stop (≈ 8% of a race) and is now a plain bin lookup with the same right-closed bins, and `drs_enabled` used `np.vectorize` for one season per battle (≈ 10%) and now has a scalar path. A race is 17–28% faster (0.18–0.21 → 0.15 s on a loaded machine). The race snapshots, pit and overtake logs of seeds 0, 1 and 7, 40 forced-strategy rows (8 candidates × 5 seeds) and the 10-scenario optimiser table are byte-identical before and after.

**Monza 2024, LEC, `final` run, V2** (1000 scenarios, seeds 0–999, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 18 kept) → + 42 policies of the top 3 plans, 23 kept → 10 finalists; 376 green, 486 SC and 138 VSC-only scenarios; no invalid strategy. Files: `outputs/mc_table_LEC_1000.csv`, `mc_scenarios_LEC_1000.csv`, `mc_distributions_LEC_1000.png`.

| Rank | Strategy | Score | Mean race time | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) / P(top 10) | Time risk |
|---|---|---|---|---|---|---|---|
| 1 | `M-H_p25~w2c0u0.5n0` (M25 → H28; cover, undercut 0.5 s, SC/VSC, window 2) | 4602.58 | 4592.0 s | 0 | 1.91 | 43.4 / 93.9 / 100% | 21.2 s |
| 2 | `M-H_p25~w2c0u0sn0` (cover, undercut 0 s, stay out, SC/VSC, window 2) | 4602.59 | 4592.0 s | −0.0 s (0.03) | 1.91 | 43.6 / 94.1 / 100% | 21.2 s |
| 3 | `M-H_p25~w0n0` (SC/VSC rule only) | 4602.69 | 4592.1 s | +0.1 s (0.05) | 1.94 | 41.9 / 93.4 / 100% | 21.2 s |
| 4 | `M-H_p25~w4c0u0.5n0` (as rank 1, window 4) | 4602.85 | 4592.1 s | +0.2 s (0.08) | 1.93 | 43.2 / 93.6 / 100% | 21.4 s |
| 5 | `M-H_p25~w4c0u0sn0` (as rank 2, window 4) | 4602.91 | 4592.2 s | +0.2 s (0.09) | 1.92 | 43.2 / 93.9 / 100% | 21.5 s |
| best 2-stop | `H-H-M_p18-39` (fixed) | 4621.98 | 4610.6 s | +18.6 s (0.4) | 4.56 | 8.3 / 41.4 / 94.4% | 22.7 s |
| best 3-stop | `H-H-M-M_p15-30-42` (fixed) | 4643.87 | 4633.9 s | +41.9 s (0.5) | 7.92 | 0.3 / 4.4 / 79.3% | 19.9 s |

The other finalists are `M-H_p25~w0n2` (+0.4 s), `M-H_p21~w0n0` (+1.1 s) and `M-H_p21~w0n2` (+1.3 s): every one-stop finalist is a policy with the SC/VSC rule. The best policy gains **2.55 s (paired SE 0.59 s)** over its base plan `M-H_p25` run as fixed, on the 200 fresh seeds 10000–10199 (`fresh_gain_s` in the table; the same seeds and value as in the 200-scenario run, since the check does not depend on N). The best 2-stop is 18.6 s and 2.64 places behind (16.8 s in the green and 20.7 s in the SC scenarios), the best 3-stop 41.9 s. P(win) of the recommendation is 43.4% against 39.7% for the V1 rank 1.

**Monza 2024, LEC, `final` run, V1 (fixed plans)** (1000 scenarios, seeds 0–999, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 19 kept) → 11 finalists; 376 green, 486 SC and 138 VSC-only scenarios; no invalid strategy.

| Rank | Strategy | Score | Mean race time | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) / P(top 10) | Time risk |
|---|---|---|---|---|---|---|---|
| 1 | `M-H_p23` (M23 → H30) | 4606.39 | 4594.4 s | 0 | 2.27 | 39.7 / 85.7 / 99.8% | 24.0 s |
| 2 | `H-M_p27` (H27 → M26) | 4606.49 | 4593.8 s | −0.6 s (0.3) | 2.45 | 36.2 / 84.7 / 98.8% | 25.3 s |
| 3 | `M-H_p21` (M21 → H32) | 4606.56 | 4594.8 s | +0.4 s (0.2) | 2.24 | 38.9 / 86.5 / 99.9% | 23.5 s |
| 4 | `H-M_p28` (H28 → M25) | 4606.60 | 4593.9 s | −0.5 s (0.3) | 2.48 | 36.0 / 84.5 / 99.0% | 25.4 s |
| 5 | `M-H_p24` (M24 → H29) | 4606.67 | 4594.5 s | +0.1 s (0.1) | 2.35 | 36.4 / 85.6 / 99.6% | 24.3 s |
| best 2-stop | `H-H-M_p18-39` | 4621.86 | 4610.5 s | +16.0 s (0.4) | 4.52 | 8.3 / 43.2 / 94.0% | 22.8 s |
| best 3-stop | `H-H-M-M_p15-30-42` | 4643.41 | 4633.5 s | +39.1 s (0.5) | 7.86 | 0.2 / 4.8 / 80.4% | 19.8 s |

The 1000-scenario run confirms the Phase 8 result: one stop, with the best 2-stop 16.0 s and 2.25 places behind (17.1 s in the green and 15.5 s in the SC scenarios) and the best 3-stop 39.1 s behind. The top 5 one-stops are a **statistical tie**: their scores are within 0.3, and their race-time gaps to rank 1 are 0.1–0.6 s, within about 1–2.5 paired SE (0.14–0.27 s), with the risk term's noise not counted. `M-H_p23` ranks first, not a clear winner; the Hard-first `H-M_p27` has the lowest mean race time and leads the green scenarios, and `M-H_p21` leads the SC scenarios. With 100 scenarios `H-M_p27` came first, with 200 (Phase 8) `M-H_p21`.

**Run:** `python -m src.monte_carlo --driver LEC --mode debug|quick|final [--scenarios N] [--seed 0] [--workers W] [--objective time|position] [--risk-weight 0.5]`. It prints the top 5 (with P(top 10)), the best of each stop count, the explanation, the best strategy's P(win) / P(podium) / P(top 10), the run time and the 1000-scenario estimate, and saves the two CSVs and the PNG. From Python: `run_monte_carlo(driver, circuit="monza", mode=None, n_scenarios=None, seed=0, objective="time", risk_weight=0.5, workers=1, progress=True, setup=None, log=print)` returns a `MonteCarloResult` (`driver, circuit, n_scenarios, seed, table, scenarios, races, elapsed`, and `by_kind` for `explain`).

## Reactions (V2)

`src/reaction_stats.py` measures how cars react to each other's stops, with the same functions on the 2023–24 pit dataset (46 races) and on simulated races (`sim_to_laps` turns the snapshots and the pit log into the same layout). Neighbours and gaps are taken at the start of the lap, in race order, so a lapped car never counts. Laps with an SC, VSC, red flag or wet running anywhere in the field, and stops on laps 1–2, are left out.

- **Cover:** car C stops at the end of lap L while the car D directly ahead is within 3 s (and D has not just stopped itself); D covers if it stops on lap L + 1 or L + 2. The **base rate** is the same pairs, gap and window when C did *not* stop: how often D stops then anyway.
- **Undercut:** car A stops first and the car B directly ahead stops 1–3 laps later; success if A is ahead after both out-laps. **Overcut** is the mirror: the car ahead stops first, the car behind stays out and stops 1–3 laps later.

`python -m src.reaction_stats` (about 40–70 s): data against 100 simulated races each of Monza 2024 and Monza 2023 (seeds 0–99, sampled SC/VSC, every car on the pit model). The simulations cover only Monza, the data all 46 races.

| Statistic | Data: attempts, rate | Sim Monza 2024 | Sim Monza 2023 |
|---|---|---|---|
| Cover, gap 0–3 s | 379, **0.245** | 1,020, 0.180 | 1,080, 0.230 |
| … base rate (no stop behind) | 20,576, **0.057** | 47,854, 0.058 | 46,140, 0.066 |
| Cover, gap 0–1 / 1–2 / 2–3 s | 0.177 / 0.260 / 0.303 | 0.222 / 0.157 / 0.147 | 0.266 / 0.206 / 0.207 |
| Base rate, gap 0–1 / 1–2 / 2–3 s | 0.061 / 0.057 / 0.049 | 0.060 / 0.057 / 0.055 | 0.067 / 0.065 / 0.063 |
| Undercut success, all gaps | 178, 0.320 | 277, 0.422 | 359, 0.532 |
| … gap 0–1 / 1–2 / 2–3 / 3–5 s | 0.839 / 0.395 / 0.263 / 0.061 | 0.600 / 0.389 / 0.289 / 0.242 | 0.669 / 0.563 / 0.483 / 0.226 |
| Overcut success, all gaps | 133, 0.188 | 259, 0.162 | 333, 0.162 |
| … gap 0–1 / 1–2 / 2–3 / 3–5 s | 0.357 / 0.211 / 0.087 / 0.000 | 0.222 / 0.189 / 0.100 / 0.067 | 0.273 / 0.119 / 0.044 / 0.073 |

- **Cover is a real reaction in the data:** a car whose follower stopped stops in the next two laps in 24.5% of cases, against 5.7% when the follower did not stop. In the data it gets *stronger* with the gap (0.18 at 0–1 s, 0.30 at 2–3 s).
- **In the simulations cover is weaker** (0.18 at Monza 2024, 0.23 at Monza 2023) and its gap slope is **inverted** (highest at 0–1 s). The rivals' only cover term is the pit model's "car behind pitted last lap" (×3.0 in the saved model), which knows neither the gap nor the threat; the stop-gain cover terms did not pass the acceptance rule (Pit Decision Model).
- **Undercut success** falls with the gap in both, but the simulations are too low at 0–1 s (0.60–0.67 against 0.84) and too high at 3–5 s (0.23–0.24 against 0.06). **Overcut** is close to the data overall (0.16 against 0.19).
- The base rates match (0.058–0.066 against 0.057), so the simulated stop timing is right on average; the gap is in how stops react to each other.
- The data mixes 46 circuits with other pit losses and tyre wear; the simulations are one circuit. The comparison is a check, not a fit: nothing was tuned to it.

## Track Position (V3)

Spec `docs/superpowers/specs/2026-12-10-track-position-design.md`, plan `docs/superpowers/plans/2026-12-10-track-position.md`. Every number below is measured; details are in the linked docs.

- **Traffic** ([`docs/traffic_calibration.md`](docs/traffic_calibration.md)): a rejoin term in `follow_loss` (−0.239 × the pace advantage, in the 5 laps after an out-lap), fitted on the 45-race battle dataset. Over 200 paired races traffic per car falls from 8.91 to 8.61 s, a significant drop; Spearman, position MAE, top-6 bias and early passes stay within noise. It is still above the real Monza value (about 3.6 s).
- **Rejoin projection** (`src/rejoin.py`): where a car would rejoin if it stopped now, and what the traffic, DRS trains and tow would cost it there. Deterministic and vectorised.
- **Pit model** ([`docs/rejoin_model.md`](docs/rejoin_model.md)): three projection terms pass the per-feature rule and are adopted: `rejoin_traffic_cost_s` (2.2 / 2.8 / 1.8 SE), `rejoin_positions_lost` (weak pass) and `rejoin_clear_air`.
- **Strategist layer** ([`docs/strategist_calibration.md`](docs/strategist_calibration.md)): fitted, but it **ships switched off** (`strength` 0 in `config/strategist.json`). It does not generalise: in 4 of 5 held-out folds it moved the statistics away from the data.
- **Target policy rules**: `Reaction` gains `undercut_attempt` (stop when the projection puts the target ahead of the car ahead after its stop) and `avoid_traffic` (wait for clear air within the window). `POLICY_GRID` adds two policies with them.

**Monza 2024, LEC, `final` run, V3** (`python -m src.monte_carlo --driver LEC --mode final --workers 12`; 1000 scenarios, seeds 0–999, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 20 kept) → + 48 policies of the top 3 plans, 33 kept → 13 finalists. Files: `outputs/mc_table_LEC_1000.csv`, `mc_scenarios_LEC_1000.csv`, `mc_distributions_LEC_1000.png`.

| Rank | Strategy | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) | Traffic |
|---|---|---|---|---|---|
| 1 | `M-H_p25~w2c0n0a0t1` (M25 → H28; cover, projected undercut 0 s, avoid traffic 1 s, SC/VSC, window 2) | 0 | 2.07 | 37.2 / 91.2% | 8.5 s |
| 2 | `M-H_p25~w2c0u0sn0` (V2 rules: cover, undercut 0 s, stay out, SC/VSC) | +0.00 s (0.04) | 2.06 | 37.6 / 91.5% | 8.5 s |
| 3 | `M-H_p25~w2c0u0.5n0` (V2 rank 1) | +0.00 s (0.04) | 2.07 | 37.4 / 91.3% | 8.6 s |
| 4 | `M-H_p25~w2c0n0a0` (projected undercut, no traffic rule) | +0.00 s (0.03) | 2.07 | 37.3 / 91.3% | 8.6 s |
| 5 | `M-H_p25~w0n0` (SC/VSC rule only) | +0.14 s (0.05) | 2.09 | 36.3 / 91.2% | 8.7 s |
| best 2-stop | `H-H-M_p18-39` (fixed) | +18.3 s (0.4) | 4.76 | 6.3 / 36.5% | 14.6 s |
| best 3-stop | `M-M-H-H_p12-24-39` (fixed) | +46.6 s (0.6) | 8.40 | 0.0 / 1.1% | 26.2 s |

- **The projection rules tie with the V2 rules.** A V3 policy is rank 1, but ranks 1–4 are within 0.005 s (SE 0.03–0.04): the projection adds no measurable gain over the stop-gain rules. The plan itself is unchanged (one stop, M25 → H28). Rank 1's reactions save **2.88 s (SE 0.62)** over the fixed `M-H_p25` on the 200 fresh seeds 10000–10199 (V2: 2.55 s, SE 0.59).
- **Simulator validation** (`python -m src.race_simulator`, 200 races, 59 s): green races Spearman 0.88, position error 2.0 places; 1 / 2 / 3+ stops 51 / 44 / 5% (real 47 / 47 / 5%); first stop median lap 19 (real 15); stops under SC 14.2% (V2 15.0%, real 10.4%), 75.2% of them on the call lap; traffic 8.2 s per car (6.5 s in green races).
- **Reactions** (`python -m src.reaction_stats`, 100 races each): cover 0.233 / 0.227 at Monza 2024 / 2023 (data 0.245; V2 0.180 / 0.230), but its gap slope is still inverted (Monza 2024: 0.28 / 0.22 / 0.19 at 0–1 / 1–2 / 2–3 s, data 0.18 / 0.26 / 0.30). Undercut success 0.48 / 0.54 (data 0.32; V2 0.42 / 0.53), still too low at 0–1 s (0.70 / 0.75 against 0.84) and too high at 3–5 s (0.26 / 0.21 against 0.06). Overcut 0.18 / 0.13 (data 0.19).
- **Backtest**: see [Backtest](#backtest); the recommended first stop is still 4–10 laps after the teams'.
- **Runtime:** the `final` run took 1,897 s for 18,400 races (0.103 s per race, 12 workers), above the 10-minute target; the backtest took 2,071 s. The machine was loaded: with the strategist off, the code costs the same per race as before V3 (paired serial benchmark 1.01×, [`docs/strategist_calibration.md`](docs/strategist_calibration.md)). The extra races (18,400 against 14,890) come from the larger policy grid and more finalists.

## Calibration (V4)

Spec `docs/superpowers/specs/2026-12-15-calibration-design.md`, plan `docs/superpowers/plans/2026-12-15-calibration.md`. V4 changes no strategy rule; it makes the simulation faster and the pit-model inputs consistent, and measures the SC stop excess.

- **Runtime:** the race simulation is 1.70× faster in a paired serial benchmark, with identical results on the same seeds (a golden test checks one seeded race and a small optimiser / Monte Carlo run).
- **SC call-lap gain shapes** (measured, not adopted): a log form, caps at 4 and 6 s and a squared term were compared with the linear `sc_gain`; none passed the acceptance rule ([`docs/stop_gain_model.md`](docs/stop_gain_model.md)).
- **Pit-loss consistency:** the pit-decision inputs of every car use `pit_model_pit_lane_s` (24.6 s, the pit-lane time the model was fitted on); the race-time cost and the target policy keep `pit_loss_s` (25.0 s). The SC stop excess comes mainly from SC exposure (0.655 sampled SCs per race against 0.46 in the replay races), not from the pit decision ([`docs/sc_stop_share_diagnosis.md`](docs/sc_stop_share_diagnosis.md)).
- **Simulator validation** (`python -m src.race_simulator`, 200 races, 35 s; V3 59 s on a loaded machine): green races Spearman 0.88, position error 2.1 places; 1 / 2 / 3+ stops 51 / 44 / 5% (real 47 / 47 / 5%); first stop median lap 19 (real 15); stops under SC 14.2% (V3 14.2%, real 10.4%), 74.5% of them on the call lap (real 73.7%); traffic 8.2 s per car (6.6 s in green races). The pit-loss fix moves these numbers only within noise.
- **Reactions** (`python -m src.reaction_stats`, 100 races each, 53 s): cover 0.236 / 0.221 at Monza 2024 / 2023 (data 0.245; V3 0.233 / 0.227), gap slope still inverted (Monza 2024: 0.28 / 0.21 / 0.21 at 0–1 / 1–2 / 2–3 s, data 0.18 / 0.26 / 0.30). Undercut success 0.48 / 0.55 (data 0.32), still too low at 0–1 s (0.69 / 0.74 against 0.84) and too high at 3–5 s (0.29 / 0.26 against 0.06). Overcut 0.17 / 0.17 (data 0.19).

**Monza 2024, LEC, `final` run, V4** (`python -m src.monte_carlo --driver LEC --mode final --workers 12`; 1000 scenarios, seeds 0–999, time score, risk weight 0.5): 136 → 47 → 17 (+15 refined, 23 kept) → + 48 policies of the top 3 plans, 42 kept → 16 finalists; 376 green, 486 SC and 138 VSC-only scenarios. Files: `outputs/mc_table_LEC_1000.csv`, `mc_scenarios_LEC_1000.csv`, `mc_distributions_LEC_1000.png`.

| Rank | Strategy | Gap to rank 1 (paired SE) | Mean position | P(win) / P(podium) | Traffic |
|---|---|---|---|---|---|
| 1 | `M-H_p23~w0n0` (M23 → H30; SC/VSC rule only) | 0 | 2.05 | 38.4 / 91.5% | 8.6 s |
| 2 | `M-H_p23~w2c0n0a0t1` (cover, projected undercut 0 s, avoid traffic 1 s, SC/VSC, window 2; V3 rank 1 rules) | +0.02 s (0.07) | 2.06 | 38 / 92% | 8.5 s |
| 3 | `M-H_p23~w2c0n0a0` (projected undercut, no traffic rule) | +0.06 s (0.06) | 2.05 | 38 / 92% | 8.5 s |
| 4 | `M-H_p23~w2c0u0.5n0` (V2 rank 1 rules) | +0.10 s (0.06) | 2.06 | 38 / 91% | 8.6 s |
| 5 | `M-H_p23~w2c0u0sn0` (cover, undercut 0 s, stay out, SC/VSC) | +0.17 s (0.07) | 2.07 | 38 / 91% | 8.6 s |
| best 2-stop | `H-H-M_p18-39` (fixed) | +18.1 s (0.4) | 4.77 | 7 / 36% | 14.6 s |
| best 3-stop | `M-M-M-H_p12-24-39` (fixed) | +48.6 s (0.6) | 8.74 | 0 / 1% | 25.3 s |

- **The base plan moves two laps earlier: M23 → H30** (V3: M25 → H28). The only model change between the runs that touches the strategy is the pit-loss input of the rivals' pit decisions (24.6 s instead of 25.0 s), so the rivals' stops shift and the target's best stop follows. The top 5 are again a statistical tie (within 0.17 s, SE 0.06–0.07); the SC/VSC rule alone is rank 1, the V3 projection rules rank 2. Rank 1's reactions save **2.45 s (SE 0.57)** over the fixed `M-H_p23` on the 200 fresh seeds 10000–10199 (V3: 2.88 s, SE 0.62).
- **Runtime:** 1,219 s for 21,670 races (0.056 s per race, 12 workers; V3 0.103 s per race on a loaded machine). The race is faster, but the run has more races (16 finalists against 13, 42 policies kept against 33), so the `final` run is still about twice the 10-minute target.
- **Backtest** (`python -m src.backtest --workers 12`, 1,078 s; V3 2,071 s on a loaded machine): the whole-field numbers move only within noise; LEC's recommendation moves from lap 25 to lap 23 (first stop +8 laps after the real one, V3 +10), VER +5 and SAI +6 laps. See [Backtest](#backtest) and [`docs/backtest.md`](docs/backtest.md).

## Pace uncertainty (V5)

Spec `docs/superpowers/specs/2026-12-18-pace-uncertainty-design.md`; the adoption rules were written before the measurements. The simulated races are unchanged, so every V4 number still holds.

- **Tyre prior from other races** (`python -m src.pace_prior`; measured, not adopted): shrinking the degradation rates and compound offsets toward the other 2023–2024 races lowers the held-out lap MAE from 0.532 to 0.481 s over 44 races, but that gain is under 2 SE and Monza 2024 gets slightly worse (0.473 to 0.475 s). It may suit a forecast from little data ([`docs/pace_prior_analysis.md`](docs/pace_prior_analysis.md)).
- **Robust tyre terms** (`python -m src.robust_pace`; measured, not adopted): a Huber fit gains 0.009 s (1.8 SE) and is worse on Monza 2024.
- **Stop window** (`python -m src.stop_window`): on tyre time alone the best one-stop lap is 25, with an 80% interval of 23–29 (LEC 2024) and 24–26 (VER, SAI 2023). Every lap from 21 to 29 (2024) is within 1 s. No resample is as early as the teams' stops, so sampling error is not why the recommendation is late ([`docs/stop_window_analysis.md`](docs/stop_window_analysis.md)).
- **SC stops, like for like:** the validation now also reports the share at the real races' SC frequency: 10.0% against 10.4% real (raw 14.2%), and 6.3 stops per SC against 6.5.
- **Fewer races in the `final` run:** a pruning stage at 300 scenarios. Replayed on the saved V4 run it keeps rank 1 and drops 7 of the 16 finalists, 4,900 of 21,670 races (23%). Over 2,000 random scenario orders it lost the best plan in 0.05% of them, by 0.07 s. The run itself was not repeated, so its new duration is not measured; runs of up to 300 scenarios are unchanged.

## Realism (V6)

A scorecard of the simulator against the real race, and work on its four gaps. Each candidate cause was measured on data first; only causes that hold out of sample or follow from the replay setting were adopted ([`docs/realism.md`](docs/realism.md), [`docs/realism_gaps.md`](docs/realism_gaps.md)).

- **Scorecard** (`python -m src.realism`, `tests/test_realism.py`): 40 green races against Monza 2024 and 60 SC/VSC races against the 2023–24 stop shares, each metric with a tolerance; known gaps are strict xfails. `tests/test_race_invariants.py` checks the physics of full races.
- **Adopted: each race's own tyre life** (`src/race_life.py`, `config/race_tyre_life.json`). The pit model's per-race factor is drawn from the race's posterior given its green-flag stops, not from the prior (Monza 2024 0.872, 2023 1.075), because the replay already fits the pace on the race. One-stop share 61% → **46%** (real 47%), first stop lap 21 → **18** (real 15). `build_setup(race_life="prior")` keeps the forecast draw and reproduces every earlier golden hash.
- **Measured, not adopted:** a compound-specific race factor (no variance beyond the race factor over 45 races), a lap-1 pace factor (the start model already reorders 27 real grids like the real races: `src/start_order.py`, `tests/test_start_order.py`), a wider dirty-air reach (1.0 s is best in all three held-out schemes), a per-set pace offset (σ ≈ 0.06 s) and a tow that grows with circuit speed (correlation −0.15).
- **Still open:** first stop 3 laps late (even on the real race states the pit model says lap 17), early passes 12.4 against 5, and the top 6 close behind another car for 81 laps against 36 (real races: mean 38.5, max 73). The last two build up after the stops, among equal-pace pairs that the real teams split onto different stop counts.
- **200-race validation** (`python -m src.race_simulator`, 36.5 s): green races 45 / 52 / 3% stops (real 47 / 47 / 5%), first stop 15 / 18 / 22 (real 13 / 15 / 19), Spearman 0.88, traffic 6.3 s per car (V4 6.6 s). All races: 39 / 55 / 6%, SC stops 10.0% at the real SC mix.
- **Final Monte Carlo** (`--mode final --workers 12`, 924 s for 16,340 races; the first `final` run with the V5 300-scenario stage): rank 1 is **`M-H_p20~w0n0`, M20 → H33** with the SC/VSC rule (V4: M23 → H30); its reactions save 1.32 s (SE 0.40) over the fixed plan on fresh seeds. Best two-stop +17.8 s, three-stop +40.2 s.
- **Backtest** (`python -m src.backtest --workers 12`, 1,108 s): with the pit model, Spearman 0.88 / 0.86 and 2.1 / 2.0 places (2024 / 2023); the 2024 favourite is still PIA (41%, LEC 20%). Recommendations: LEC M20 (real 15, **+5**; V4 +8), VER and SAI M24 (real 20 and 19, +4 and +5; V4 +5 / +6). The real plans lose 3.7–5.1 s (SE 0.7–0.9) on the same seeds.
- **Tests:** 673 (V5: 613).

## Runtime and consistency (V7)

V7 makes the 1000-scenario `final` run cheaper without changing its answer. The race model is unchanged.

- **Faster helpers, identical results** (`46cdf22`): the overtake model's weights are built once per coefficients dict, the fresh-tyre delta table is cached, scalar paths skip numpy plumbing (`overtake_probability`, `follow_loss`, `expected_compounds`, `neighbour`). Serial benchmark, 40 Monza races: 0.189 → 0.178 s per race. The golden hashes are unchanged.
- **Sequential final stage** (`src/optimizer.py`, `SEQUENTIAL_BLOCK = 100`, `SEQUENTIAL_Z = 4.0`, `SEQUENTIAL_KEEP = 5`): after the last pruning stage the finalists get seeds in blocks of 100, and a finalist outside the top 5 leaves once its score is more than 4 paired SE behind the best (a fixed Bonferroni-style bound for the six looks). A stop-count best that is more than 4 paired SE behind at any stage also leaves early. Rows that left stay in the table on the seeds they ran (`scenarios` column; paired gaps on the common seeds; the explanation says so). The top 5 always run every seed. Only runs of at least 500 scenarios look; quick, debug and the golden runs are unchanged. `search(..., sequential=False)` gives the old schedule.
- **Offline replay before adoption** on the V6 1000-scenario rows, over 500 random seed orders: rank 1 never changed and the top 5 changed in 1 of 500 orders (z = 4, K = 5; K = 3 changed the top 5 every time, z = 3.5 in 5 of 500).
- **Measured** (`python -m src.monte_carlo --mode final --workers 12`): 13,490 races in 723 s (V6: 16,340 in 924 s). Rank 1 `M-H_p20~w0n0`, the top 5 and their order are the same as V6, and the reactions gain on fresh seeds is the same (+1.32 s, SE 0.40). The best 2-stop and 3-stop left at 30 seeds (6.2 and 9.7 SE behind), so their table gaps (+12.4 s, SE 1.6; +36.2 s, SE 3.5) are less precise than V6's 1000-seed +17.8 / +40.2 s, and still far outside the top.
- **Rejected: separate random streams per purpose.** The paired comparison was the suspect for noise, but the races of two strategies on one seed already share their random numbers: per-seed race-time correlation 0.996–0.999; only the traffic draws can drift. Pre-drawn per-car traffic slots changed the paired SE by a factor of 0.95–1.02 (LEC, 6 plans, 400 seeds), so the change was not kept. The remaining paired variance is the strategies' real interaction with traffic and SC timing.
- **Rejected: skipping the rejoin projection with a logit bound.** It was exact, but it added about 75 lines for a 2–4% gain, which was within the benchmark noise on a loaded machine.
- **Where the races go now:** stage 1 1,360, stage 2 940, refine 450, policies 1,440, stage 3 2,460, stage 4 2,940, finalists 3,500 (5 × 700), fresh-seed check 400. Stage 4 (22%) is the next candidate for a sequential look; it cannot be replayed offline because the saved rows hold only the finalists.

## Accuracy, runtime and features (V8)

V8 was run by a team of developer agents in parallel worktrees, each change reviewed and merged after the full suite; a reviewer read the whole diff.

**Model accuracy.**
- **Follow model (adopted).** The validated follow fit had a constant column (+0.037 s on every held-up lap) that `follow_loss` dropped, so the simulator ran a model that was never validated. It is replaced by a pooled level for the existing 2.5 s slipstream ramp (`slipstream_base_s` = 0.137 s, one coefficient, chosen by a rule set before the fit: better RMSE in all three held-out schemes, table in Model Metrics). The pit model was refit on the new rejoin inputs. Scorecard: passes 34.6 → 32.1 (real 32), front-runner close laps 81 → 71 (real 36), race time bias +3.0 → +4.5 s (tolerance 5), first stop lap 18 → 19.
- **Rejected with numbers** ([`docs/realism_gaps.md`](docs/realism_gaps.md) V8): a team-level strategy split (forcing every real strategy leaves the close laps at 79.9), a held-up term in the pit model, heavy-tailed lap losses, give-up when stuck, the follower's own noise scale, race-phase pass terms (better out of sample but early passes only 11.7 → 11.0, and the SC call-lap share would reach its tolerance edge), an innovation-based pass draw (consistent with the pass model, but the bias reaches +6.7 s) and a partially pooled circuit follow effect (empirical-Bayes between-circuit sd 0.009 s: circuit effects do not repeat across seasons).
- **Traffic time diagnosis.** Simulated cars lose 7.5 s per car in battles against 2.1 s at Monza 2024 (pooled 45 races 4.6 s): +3.5 s comes from Monza's tow (held-up laps there lose 0.08–0.14 s less than the pooled model, a circuit residual that does not survive cross-season tests) and +1.9 s from more close laps ([`docs/traffic_calibration.md`](docs/traffic_calibration.md) V8 update).

**Search accuracy: the SC-rule sweep.** The robustness report (below) showed that the V7 recommendation `M-H_p20~w0n0` lost to the same plan with a later stop, `M-H_p26~w0n0`, by 1.38 s (SE 0.30) on fresh seeds. Reactive policies were only built on the three best fixed plans after stage 2, and as fixed plans laps 20–26 are within 0.3 s, so the SC/VSC rule was only tried on lap 20. V8 tries the SC rule (`SWEEP_GRID`) on the best base plan at every pit lap in the stint bounds. A later planned stop leaves a longer window for an SC/VSC to make the stop cheap: the final run now recommends M26 → H27 with the rule, +2.79 s (SE 0.60) over the fixed plan on fresh seeds. **Caveat:** lap 26 is the Medium's maximum observed stint, so the recommendation sits on a data bound, and the backtest gap to the teams grew (LEC +11 laps); this is under investigation.

**Runtime.**
- Pool start-up: on Windows the setup sent through `initargs` blocked the parent about 2.3 s per worker, so 12 workers started one after another (first result after 18.7 s). The setup now goes through a temporary file (first result after 4.8 s). Chunks shrink near the end of each batch (idle 8–10% → 1–2%).
- Looks inside the pruning stages drop a candidate more than 4 paired SE behind (runs of ≥ 500 scenarios).
- **Hardware ceiling:** a pure-Python busy loop scales only 4.3× at 8 and 4.8× at 12 processes on the development laptop (i7-13620H), and throughput is flat from about 6 workers. The CLI now defaults to `min(8, CPUs / 2)` workers.
- Final run: 18,570 races in 568 s with 8 workers (V7 723 s). The V8 model has a tighter field (12 finalists within 0.33 s), so the sequential looks drop nothing and the race count grew; the time fell anyway. A near-tie stop (stop sampling once every gap is inside ±δ) was replayed on the 1000-seed rows and rejected: at δ = 0.3–0.5 s it saves 0–15% of the finalist races; at δ = 1 s rank 1 changes in 18% of seed orders.
- Per-race cost: `pit_features` is about half of a race and its cost is per numpy call, not per car; no bit-identical structural saving was found.

**New feature: strategy robustness.** See [Strategy robustness (V8)](#strategy-robustness-v8): eight one-at-a-time changes of the assumptions, on fresh races (seed + 11,000) that neither the search nor its fresh-seed check used. On the V8 recommendation: it stays first with SC ×2, pit loss ±2 s and degradation ×0.8 / ×1.2; with no SC (`M-H_p20` best, +0.66 s, SE 0.58) and the prior tyre life (+0.49 s, SE 0.37) it is within noise of the best. Every 2-stop is 15.6–21.8 s behind.

**Dashboard.** A restrained theme, a stint bar for the recommended plan, paired SE and race counts in the table, a near-tie badge, a robustness section with a run-your-own check, and a runtime hint from the V8 measurements ([Dashboard (Phase 10)](#dashboard-phase-10)).

**Review fixes.** The robustness check first ran on the search's own seeds (a winner's curse in favour of the recommendation); the setup temp file leaked if the pool could not start (Windows caps a pool at 61 workers); the stored robustness check was shown for a different plan. All fixed with tests.

## Strategy robustness (V8)

`src/sensitivity.py` asks the strategist's question: does the recommendation survive if an assumption is off? It does not rerun the search; it re-ranks a short list of plans from the final run (the best 3, the best of each stop count, rank 1 with its first stop moved ±3 / ±6 laps inside the stint bounds) under eight setups (baseline, SC ×0 / ×2, pit loss ±2 s, degradation ×0.8 / ×1.2, the prior race tyre life), each a copy of the setup, with the optimiser's own paired ranking (`robustness(...)`, also behind the dashboard's robustness section). The races are fresh: seeds from seed + 11,000, used neither by the search nor by its fresh-seed policy check (the first version reused the search's seeds, which favours the recommendation). V8 run: LEC, 100 races per setup, 8 workers, 7 plans (the +3 / +6 moves leave the Medium bound), 5,600 races in 144 s ([`docs/sensitivity.md`](docs/sensitivity.md)).

- **The plan type is robust:** a one-stop Medium → Hard with the SC/VSC call rule wins under every setup; every 2-stop is 15.6–21.8 s behind, even with 20% more degradation.
- **The V8 recommendation `M-H_p26~w0n0` ranks first** in the baseline and with SC ×2, pit loss ±2 s and degradation ×0.8 / ×1.2. With no SC the fixed `M-H_p20` is best (the rule has nothing to wait for; gap +0.66 s, SE 0.58) and with the prior tyre life `M-H_p25~w2c0u0sn0` (+0.49 s, SE 0.37): both within noise. The V7 recommendation `M-H_p20~w0n0` is +1.02 s (SE 0.51) behind on these fresh races, the finding that led to the V8 search fix ([Accuracy, runtime and features (V8)](#accuracy-runtime-and-features-v8)).

## Runtime, accuracy and features (V9)

V9 was again run by developer agents in parallel worktrees; each change was merged after the full suite passed.

**Runtime.**
- **Shared race prefixes** (`d76ece7`): the races of different plans on one seed are identical until their first different decision, so `simulate_group` simulates that part once and branches (`start_race`, `lap_before_stops`, `run_stops`, `lap_after_stops`, `race_result`, `copy_run`; switch `SHARE_PREFIXES`). On 20 seeds × 136 plans no row differs from separate races, and the golden hashes are unchanged.
- **Target-only results** (`e7d42e4`, `3347fc9`, `dcdc401`): an optimiser race keeps only the target's timing rows, strategy, pit log and battles (the only ones the ranking reads); generators are copied through their state instead of `deepcopy`, stop streams come from the parent's seed sequence without advancing it, and the pace drop's three-lap means are computed once per window.
- **Measured** (`python -m src.monte_carlo --driver LEC --mode final --workers 8`, alternated on the same machine): 193 / 219 s against 271 / 235 s for the V8 code, 18,570 races, the table and the scenario file identical to the stored V8 run. V8 measured 568 s.

**Accuracy (measured; no model change adopted).** [`docs/realism_gaps.md`](docs/realism_gaps.md) V9 §1–10:
- The +4.5 s race-time bias is traffic only (§1). Its parts are faster followers stuck within 3 s (≈ 2.5 s), Monza's tow (≈ 1.5 s) and closer running under 1 s (≈ 1 s).
- The late first stop is the tyre curve, not the rivals or the objective (§3, §5): with linear rates the best one-stop lap is p* = (53·r_H − o_M) / (r_M + r_H) ≈ 25.4; for the teams' lap 15 the Medium would need about 0.11 s/lap, twice the fit, and the race laps do not show it.
- V9 read the extra stuck laps as more encounters after the stops and a flat pass chance (§6–7, §10). V10 §2–3 showed the encounter excess was a coverage artefact of the battle data; the flat pass chance against the time behind the same car remains (real: 0.26–0.28 on the first laps, 0.09 after six).
- Rejected with numbers: a clean-air pace fit (bias 5.53 s), gap-band dummies, an out-lap warm-up dummy, fuel-dependent wear, a regression-calibrated pace advantage, the battle-duration term alone or with a recalibrated pass draw (16-seed bias 4.89–5.01 s), a lap-1 order floor (+0.73 s per car) and a rejoin pass term (the best held-out gain so far, log-loss 0.14079 → 0.13567, but bias-neutral: 4.31 → 4.29 s over 16 seeds).

**Features.** [Pit window (V9)](#pit-window-v9) shows the expected race time against the first stop lap, and the **strategy brief** (`src/brief.py`, `python -m src.brief --driver LEC`, [`docs/brief.md`](docs/brief.md)) writes a run as a one-page Markdown report, also behind the dashboard's **Download brief** button.

## Pit window (V9)

`src/pit_window.py` shows how flat the pit window is: every one-stop Medium → Hard and Hard → Medium plan, fixed and with the SC/VSC call rule, at every first-stop lap the stint bounds allow (M-H laps 12–26, H-M 27–41: 60 plans), raced on the same fresh seeds (seed + 12,000, past the search, its fresh-seed check and the robustness check). Each lap's gap to the best lap is paired over those races, so the curve is far more precise than the race-time spread suggests. `python -m src.pit_window --driver LEC --scenarios 200 --workers 4` writes `outputs/pit_window_LEC.csv`: 12,000 races in 336 s with 4 workers, sharing each seed's race prefix between plans ([`docs/pit_window.md`](docs/pit_window.md)).

- **LEC:** the best lap is 25 with the SC rule; the recommended lap 26 is +0.12 s (SE 0.14) from it, laps 22–26 are within 1 s and laps 24–26 within noise. Hard → Medium on laps 27–29 is +0.9 s (SE 0.6), also within noise.
- **The real stop is not in the near tie:** Ferrari's lap 15 costs +7.1 s (SE 0.5) with the SC rule (+7.4 s fixed). The curve falls about 1 s per lap up to lap 22, and every M-H lap from 22 on runs the Medium past its oldest set in the race (21 laps): the model's minimum sits where its tyre wear is extrapolated and stops only at the Medium stint bound. Read the gap as "tyre wear past lap 21 is unverified" more than as a 7 s mistake.
- **Dashboard:** a "When to stop" section draws the curve (one accent line with a ±2 SE band for the recommendation's pit rules, the other rules dotted, the recommended and the real lap marked, the extrapolated laps shaded). It shows the stored CSV under a 1x Safety Car run of the same driver, otherwise **Compute the pit window** races it for the run (50 races per lap, 3,000 races).

## Driver traits (V12)

Every simulated driver of the Monza 2024 grid now carries eight traits beyond the car (seven since V12, stint length since V13) (`src/driver_traits.py`, `config/driver_traits.json`, one switch `DRIVER_TRAITS`, loaded once in `build_setup`). The data audit ([`docs/driver_traits_audit.md`](docs/driver_traits_audit.md)) gives each trait a plausible range in model units. The web research with sources ([`docs/driver_research_2024.md`](docs/driver_research_2024.md)) rates each driver strong / average / weak with a confidence. A value is the data estimate, where the audit finds a signal, plus a research step: rating × confidence (H 1, M ½, L ¼) × half the range. The sum is clipped to the range, and each value records its basis (data, research or both).

| Trait | Applied in | Range | Basis | Examples |
|---|---|---|---|---|
| start offset | lap-1 time (`raw_lap_time`); 1 place ≈ 0.61 s under the Monza start model (calibrated on `start_order`) | ±0.4 s | data (audit c, the only supported lap-time trait) + research | TSU −0.40, VER −0.34, PIA −0.31; NOR +0.40, RIC +0.40, PER +0.34 |
| degradation | × the compound slope, centred on the race's mean tyre life (race pace level unchanged) | ×0.92–1.08 | research | HAM, ALB ×0.96; STR ×1.02 |
| attack / defence | own parts on top of the car ratings (`driver_profiles` path; team-mates use only these) | ±0.15 / ±0.2 logit | research; defence also data (half weight) | defence VER +0.20, PIA/RUS +0.19; NOR −0.19, ZHO −0.17 |
| consistency | × `driver_scale` (which already holds the data) | ×0.9–1.1 | research | PER, STR, COL, MAG ×1.05 |
| follow loss | + s on a held-up lap (≤ 1.5 s behind, not passed) | ±0.03 s | research | VER, ALB −0.015; PER, STR +0.0075 |
| mistakes | a lap costing 5–19 s (deciles of the measured big-loss laps) at 0.15 per 100 green racing laps × the driver's factor; the field's mean cost is taken off every eligible lap, since Monza 2024 itself had none | ×0.7–1.5 | research | PER, STR, COL, MAG ×1.25; PIA, HAM, ALO ×0.93 |
| stint length (V13) | × the pit model's target tyre life (`target_laps`) of the driver's own model-driven stops, centred on the grid mean; the optimiser's target keeps its forced or reactive plan | ×0.92–1.08 (±1.4 laps on a Monza Medium) | research (Tyre mgmt); the data bound it ([audit §5](docs/driver_traits_audit.md)) | HAM, ALB ×1.028; LEC, VER, NOR, SAI, ALO, OCO, COL ×1.008; STR ×0.969 |

The mistake draws come from child streams spawned after the cars' own, drawn before lap 1, so they do not depend on how the race goes (prefix sharing and the optimiser's common random numbers are unchanged). With `DRIVER_TRAITS = False` the code reproduces every earlier golden hash.

**Realism (4 seeds, `python -m src.realism`).** All 22 checks stay in tolerance. Before → after: race time bias 4.06 → 3.87 s, race time MAE 7.60 → 7.33 s, winner time −1.25 → −1.00 s, P10 gap +3.73 → +3.22 s, passes per race 32.24 → 32.74, best lap per driver −0.14 → −0.19 s, 1-stop share 47.2 → 48.1%. The lap-time and stop rows move by ≤ 0.03. The three known gaps are unchanged: first stop lap 18.25 → 18.50, early passes 11.51 → 11.66, front-six close laps 72.7 → 75.0. A first version that added mistakes without taking off the field's mean cost failed the race time bias (5.67 s against 5.00).

**Team-mates (300 seeded Monza races, share with the first driver ahead, traits off → on).** VER>PER 76 → 82%, LEC>SAI 76 → 76%, NOR>PIA 51 → 41%, HAM>RUS 43 → 40%, ALO>STR 92 → 90%, HUL>MAG 27 → 31%, BOT>ZHO 57 → 58%. At Monza 2024 VER, LEC, PIA, HAM, ALO and MAG finished ahead; over the 2024 season the race H2H was VER clearly ahead, LEC 14–8, NOR 16–8, RUS 14–9, ALO 17–6, HUL 16–5. The race pace still comes from the Monza replay fit, so Monza's own order dominates and the traits shift the shares by a few points. NOR now loses 1.6 places on lap 1 on average (0.99 before; he lost two at Monza), and VER gains 1.3 (0.7).

**Stint length (V13).** Do tyre savers run longer stints? In the 2023-24 data, not beyond the car and the race: across 294 team-mate pairs (same race, team, stint and compound, green-flag stops), fitted driver effects predict held-out pairs worse than no effect (race-grouped 5-fold +1.4 to +8.6% squared error, both season splits worse too), their season-to-season correlation is −0.30, and a sign-flip test of the 12 couples gives p = 0.94 (`python -m src.stint_length_audit`). The 95% upper bound of the per-driver sd is 0.039 (log), 0.65 laps on a Monza Medium and 0.88 on a Hard; teams split their cars' strategies by far more (sd 5.8 laps). So the trait is a research prior, the Tyre mgmt rating × confidence × half the range ×0.92–1.08 (2 × that bound), centred on the grid mean so the field's stop timing is unchanged. Over 1,000 simulated races on the final V13 model (`docs/driver_character.md`) ALB stops +0.49 laps later, LEC +0.05, HAM +0.03 (set age at a stop +0.16) and STR −0.69 earlier; the pull of rival and team-mate stops in the pit hazard keeps the effects below the trait's share of the stint. Realism (4 seeds) before → after: first stop lap 18.50 → 18.50, 1-stop share 48.1 → 47.9%, mean stops 1.55 → 1.55, race time bias 3.87 → 4.00 s; 22/22 in tolerance. With the factor set to 1 the code reproduces every V13 golden hash.

**Limits.** Only the start trait is supported by the data beyond the car. The others are research priors inside ranges the data cannot rule out. Ratings come from pundit and team sources for 2024, and drivers without a value (2023 or reserve drivers) are neutral.

## Driver character (V13)

`src/driver_character.py` measures what the V12 traits do on track: the same green Monza races are run with the traits on and off, and each driver's signature (lap-1 places gained, clean-air degradation slope, lap-time spread, mistakes per race, pass chance and passes made / conceded per close battle, time lost per held-up lap, and since the stint-length trait the first stop lap and the set's age at a stop) is compared on the same seeds with a bootstrap SE. `python -m src.driver_character --races 1000 --workers 8` writes `outputs/driver_character.csv` (38 s on the final V13 model, 86 s on the final V14 model on an idle machine, 2026-12-30; about 5 min with 4 workers before the V13 speed-ups); the full table is in [`docs/driver_character.md`](docs/driver_character.md).

On 1,000 races (final V14 model): the **start** trait shows for all 19 drivers (median z 14, NOR −0.63 places on lap 1, VER +0.64), **consistency** for all 12 non-neutral drivers (±0.01–0.02 s of lap sd), **tyre wear** for 7 of 13 (at most 0.0020 s/lap of slope), and **traffic** (6 of 13, 5 the expected way) and **mistakes** (6 of 12) for about half. **Stint length** shows for the drivers at the ends of its range (8 of 19 first-stop effects beyond 2 SE, 7 the expected way, and 5 of 19 stop-age effects, all the expected way: ALB +0.40 laps to the first stop, STR −0.47). V13: traffic 7 of 13, mistakes 5 of 12, stint length 6 and 4 of 19 (ALB +0.49, STR −0.69). **Attack and defence** change the pass chance of every battle exactly as set (up to ±1 pp, ZHO +2.4 pp conceded), but the passes actually made or conceded stay within race noise for most drivers: inside the audit range they are too small to see in the result, and they are not widened beyond it. The policy tests (`tests/test_policy.py`) now run with the traits on; their hand-found scenarios were found again on new seeds.

## Pass timing (V13)

The pass model has one more term, `drs_laps`: the laps in a row the attacker has already started within 1 s (DRS range) of the same defender, capped at 5. `overtake_model.add_drs_laps` counts it on the battle rows; the simulator keeps a per-pair counter (`CarState.drs_pair`), reset by a new defender, a skipped lap or a gap of 1 s or more. Real pairs pass most on their first two DRS laps (0.26, 0.24) and much less after (0.07 from the fifth).

- **Real data.** Pooled fit −0.244 (se 0.031). The saved calibration, held-out log loss: 5-fold by race 0.14079 → 0.13842, 2024 → 2023 0.14432 → 0.14282, 2023 → 2024 0.13560 → 0.13344, Monza 2024 0.09522 → 0.09458.
- **Simulator calibration (indirect inference under constraints).** The saved model uses −0.1 and the intercept −0.15 over the pooled fit (`DRS_LAPS_COEFFICIENT`, `DRS_LAPS_INTERCEPT_SHIFT`). That point fits the simulated pass rate by DRS lap best while passes per race stay within 32 ± 3 and early passes within about 1 of main: χ² 48.5 → 30.8 over 16 seeds, passes 32.0 → 33.2, early passes 11.6 → 12.3. A point with a closer curve (χ² 16, race-time bias −0.76 s) needed 39 passes per race and was dropped.
- **Pit model.** It is now fitted to convergence (`newton-cholesky`; lbfgs had stopped early and moved unrelated coefficients), then refitted on the rejoin projection the pass term changes. The held-out race log-likelihood is better in all three splits at each step.
- **Realism (4 seeds):** 22/22 in tolerance (bias 4.37 → 4.45 s, passes 32.7 → 33.8, early passes 11.6 → 12.5). On 16 seeds the race-time bias is 4.79 → 4.69 s (paired −0.10, se 0.14): the converged pit fit gives −0.21 (se 0.07), the pass term +0.10 (se 0.14).
- **Not adopted:** the held-up floor change (V10 §6) retried on top (bias within one se; more passes, worse DRS-lap curve).

## V13 summary

V12 added the driver traits; V13 measured them, extended them and made the model faster and more accurate. As in V8–V9, developer agents worked in parallel worktrees and each change was merged after the full suite.

- **Driver character and the Drivers tab** (`ac77c05`): what each trait does on track, traits on against off on the same seeds ([Driver character (V13)](#driver-character-v13)); the dashboard's **Drivers** tab shows a card per driver and a two-driver comparison.
- **Stint length** (`a7ffdcb`): a per-driver factor on the pit model's target tyre life, a research prior inside the range the 2023-24 team-mate data allow ([Driver traits (V12)](#driver-traits-v12), Stint length).
- **Speed, results unchanged:** round 1 (`a31e466`) makes an optimiser race about 2.1× faster in one process (11.2 → 5.2–5.7 s for 40 candidates × 3 seeds: the stop gain only where the pit model reads it, a lazy rejoin cost, target-only logs); round 2 (`a64ed1d`) takes about 14% more CPU off (6.35 → 5.44 s). The golden hashes and the 1000-scenario table are bit-identical before and after each round.
- **Review fix** (`765d50c`): a held-up driver lost part of its mistake and degradation trait, and the field means were taken over the whole trait file; now the driver keeps its whole trait and the means are over the simulated grid.
- **Accuracy** ([Pass timing (V13)](#pass-timing-v13), [`docs/realism_gaps.md`](docs/realism_gaps.md) V13 §1–2): the pit model is fitted to convergence (`newton-cholesky`; 16-seed race-time bias −0.21 s), a `drs_laps` pass term, and a pace × gap (`pace_gap`) and a calibrated low-pace (`pace_low`) pass term against the pass draw's excess in equal-pace pairs. Over 16 seeds the race-time bias goes from 4.74 to 4.30 s (paired −0.44 s, se 0.14) at 32.6 passes per race.

**Final V13 results** (every stored output in `outputs/` regenerated on `da52e77`, 2026-12-29, with the commands in [Running the Dashboard and the CLIs](#running-the-dashboard-and-the-clis)):

| Output | Result |
|---|---|
| Final Monte Carlo (`--mode final --workers 8`, 1000 scenarios) | rank 1 `M-H_p26~w0n0`: M26 → H27, stop on an SC/VSC call lap, the same plan as V8–V9; average finish P1.89, P(win) 44%, P(podium) 94% (V8 P1.99, 39%, 92%). A near tie with 7 M25 → H28 policies (all within 0.25 s of score, paired SE ≈ 0.1 s). Its reactions save 2.90 s (SE 0.63) over the fixed `M-H_p26` on 200 fresh seeds; the best 2-stop is +17.5 s (SE 1.8) and the best 3-stop +39.2 s (SE 3.3) on the 30 scenarios they ran. 14,360 races in 44 s with 8 workers (V9 206 s) |
| Robustness (`src.sensitivity`, 100 fresh races per setup) | a 1-stop Medium → Hard wins under all 8 setups; the recommendation is first under 6 and within noise under 7. With no SC the lap-25 policy is best (+0.78 s, SE 0.33); with a 2 s shorter pit loss +0.27 s (SE 0.37). 5,600 races in 90 s ([`docs/sensitivity.md`](docs/sensitivity.md)) |
| Pit window (`src.pit_window`, 200 races per lap) | best lap 26 with the SC rule (the recommendation itself; V9 lap 25); laps 22–26 within 1 s, 23–26 within noise; Ferrari's lap 15 +6.6 s (SE 0.5); Hard → Medium on laps 27–30 +1.6 s (SE 0.7). 12,000 races in 52 s ([`docs/pit_window.md`](docs/pit_window.md)) |
| Strategy brief (`src.brief`) | `outputs/brief_LEC.md` from the three outputs above |
| Backtest (`--workers 8`) | see [Backtest](#backtest): LEC +10, VER +6, SAI +6 laps on the real first stop; real plans 4.0–7.3 s slower; 105 s ([`docs/backtest.md`](docs/backtest.md)) |
| Realism scorecard (4 seeds) | 22 / 22 in tolerance; race time bias +4.06 s (V8 table +4.06 s; 16-seed mean 4.30 s), MAE 7.22 s, passes 33.15, 1-stop share 47.5%; known gaps first stop lap 18.5, early passes 12.0, front-6 close laps 73.4 ([`docs/realism.md`](docs/realism.md)) |
| 200-race validation (`src.race_simulator`) | green races Spearman 0.88, 2.11 places, 45 / 52 / 3% stops; all races 39 / 56 / 6%, SC stops 9.9% at the real SC mix, 74.7% on the call lap; traffic 8.5 s per car in green races; 11.2 s |
| Driver character (`--races 1000 --workers 8`) | start visible for 19 / 19, consistency 12 / 12, tyre wear 7 / 13, mistakes 5 / 12, traffic 7 / 13, first stop lap 6 / 19; 38 s ([`docs/driver_character.md`](docs/driver_character.md)) |
| Quick run (`--mode quick --workers 8`) and one-process optimiser (`src.optimizer --scenarios 200`) | quick: rank 1 `M-H_p25~w2c0n0a0t1` (M25 → H28), 6,740 races in 31 s; optimiser (200 scenarios, one process): rank 1 `M-H_p25~w2c0n0a0t1` of 13 finalists, `M-H_p26~w0n0` third (+0.28 s, SE 0.22), reactions +2.56 s (SE 0.60) on fresh seeds, best 2-stop +20.4 s (SE 0.8), 3-stop +45.0 s (SE 1.2); 8,240 races in 502 s (`outputs/strategy_top5_LEC.csv`) |

`outputs/pace_predictions.csv` and `outputs/timing_snapshots.csv` come from the pace fit and the real-lap timing replay, which V12–V13 did not change, so they were not rerun.

## In-race re-optimisation (V14)

`src/live_strategy.py` searches again for the target from a decision lap L after an event on that lap: an SC or VSC call, a rival's stop, or a change of the target's pace or tyre wear. The new candidates keep the stops already made, the current set's age, the two-compound rule and the stint bounds. On each seed every candidate shares the race up to L and up to its first different decision (the prefix sharing of `simulate_group`), so the comparison uses common random numbers. The best plan is then raced against continuing the pre-race plan, with its reactions, on fresh seeds; the result is that gain with its paired SE and a short explanation. `python -m src.live_strategy --driver LEC --at-lap 20 --event sc --workers 4` writes `outputs/live_LEC_sc_L20.csv` (5,070 races in 57 s with 3 workers on a shared machine at 100 + 100 scenarios; 25 s with 8 workers on the final V14 model on an idle machine, the same file to the byte). The dashboard's **Live call** tab runs the same search. Details and the study: [`docs/live_strategy.md`](docs/live_strategy.md), table `outputs/live_study_LEC.csv`. Every case below starts from the pre-race plan `M-H_p26~w0n0` and uses 200 search seeds plus 200 fresh seeds, on the model after the V14 pass and rejoin changes.

- **SC on laps 15–25:** the pre-race SC call-lap rule already stops under the SC in every race, and re-optimising finds nothing better. The rule itself is worth +22.7 s (lap 15) and +29.5 s (lap 20) over the fixed plan. For the fixed plan `M-H_p26`, re-optimising recovers exactly that by stopping on the SC lap.
- **SC on lap 10:** a single stop from lap 10 cannot reach the flag, so the rule stays out. Re-optimising switches to Hard now and Hard again on lap 36: **+4.3 s (SE 0.9)**, +0.6 places.
- **Tyres wearing 0.15 s per tyre lap faster from lap 13** (every set LEC runs from there, the Hard too): two stops (laps 17 and 36), **+14.0 s (SE 0.8)**, +2.1 places. At +0.05 s per tyre lap the one-stop holds (−0.15 s, SE 0.19).
- **Within noise:** a rival stopping (PIA on lap 18 +0.39 s, SE 0.21; NOR on lap 20 +0.22 s, SE 0.20), a VSC on lap 20 (+0.27 s, SE 0.14), and 0.5 s/lap less pace (+0.12 s, SE 0.21). The no-event control case gives +0.35 s (SE 0.23), the same lap-25-instead-of-26 near tie. An SC after the stop (lap 30) calls for no second stop.
- **Limits:** the state at L is averaged over the races that lead to it with nothing neutralised before L; it is not one frozen race. The rival is forced onto one stop, and the other cars still use the pit model rather than re-optimising.

## Reactive rivals (V14)

`src/rival_response.py` is an optional scenario mode and a robustness check. It is not a change to the default model: no core file was edited, and the golden hashes are unchanged. LEC's direct rivals are the cars on his lap within a pit loss of LEC that still owe their compound change, and they answer LEC's plan like strategists. A rival ahead **covers** LEC's stop on the next lap if LEC's undercut threat on it was positive. A rival behind **undercuts** LEC when its margin is positive. A rival behind stays out for an **overcut** when it would stop on the same lap as LEC and the overcut pays. The rules use the stop gain's expected values for the pair and draw nothing, and a rule-made stop uses the rival's own stop stream, so the common random numbers hold (with the rules off, a race is `simulate_race`'s race).

Study on the final V14 model with the final V14 1000-scenario table's plans as candidates (fresh seeds 30 000+, paired SEs, [`docs/rival_response.md`](docs/rival_response.md)):

- **The call does not change.** Rank 1 `M-H_p26~w0n0` is 0.12 s faster (SE 0.06) against `reactive` rivals and 0.15 s faster (SE 0.08) against `aggressive` (risk-averse) rivals than against the data model. It ranks first in both modes, tied with the same rule on lap 25 (within 0.02 s, SE 0.09); the earlier stops fall further behind (lap 22: +0.56 s against the data model, +0.73 / +0.93 s against `reactive` / `aggressive` rivals). The SC/VSC rule is worth 2.5 s (SE 0.26) in every mode, and the best 2-stop loses another 0.19 / 0.51 s to the rivals' covers.
- **Early stops are punished.** Rivals cover them: a lap-14 stop loses 0.45 s (SE 0.16) and 1.43 s (SE 0.23), and the penalty shrinks to zero at about lap 26. Re-optimised against the reactive rivals, the best response within the Medium bound is still lap 26 with the SC rule. Reactive rivals therefore do not explain the teams' earlier stops; they widen the gap.
- The overcut rule fired twice in 58,400 races, both against the 3-stop: at Monza a fresh set beats clear air. The undercut attempts fire 0.17 times per race against the recommended plan, covers 0.015 times.

## V14 summary

V14 worked on realism, speed and strategic depth. As in V13, developer agents worked in parallel worktrees and each change was merged after the full suite.

- **Realism V14 §1** (`b07856f`): the validation counts passes like for like (no in-lap battles, as the real battle rows; 33.2 → 30.7 per race on the V13 model against 32), and the pass draw reads the true pace advantage on the measured scale the pass model is fitted on. 16-seed race-time bias −0.20 s (se 0.13) at the same early passes ([Known limitations](#assumptions-and-v1-limits), Pass timing).
- **Speed round 3, results unchanged** (`98ab4e6`): an optimiser race builds its tables only when read, the generator copies and the traffic step are cheaper; 40 candidates × 3 seeds in one process 3.29 → 2.67 s, about 13–18% less CPU per race. The golden hashes and the 1000-scenario table are byte-identical.
- **Realism V14 §2** (`a44845e`): a fitted saturating pace term in the pass model (`pace_high`), the rejoin projection's pass rule on the same measured scale and a pit-model refit. The simulator passes at the real rate in every pace band up to 1.5 s/lap (pace-band χ² 47.7 → 39.9, DRS-lap χ² 17.0 → 14.4), 16-seed bias +0.05 s (se 0.15).
- **Realism V14 §3** (`b592a53`, measured, model unchanged): the real leaders stop no earlier than the field, and forcing the real strategies takes out only 9 of the 31 excess front-6 close laps. A race-phase pair of pit terms is better out of sample and brings the first stop 0.8 laps earlier, but fails the replay two-stop rule or the race-time bias, so it is not adopted ([`docs/realism_gaps.md`](docs/realism_gaps.md) V14 §1–3).
- **Strategic depth** (`711b14a`): in-race re-optimisation and the dashboard's **Live call** tab ([In-race re-optimisation (V14)](#in-race-re-optimisation-v14)), and reactive rivals as an optional scenario mode ([Reactive rivals (V14)](#reactive-rivals-v14)).

**Final V14 results** (every stored output in `outputs/` regenerated on `b592a53`, the final V14 model, 2026-12-30, with the commands in [Running the Dashboard and the CLIs](#running-the-dashboard-and-the-clis)). The run times were measured again on 2026-12-30 on an idle machine, each run alone, with the same outputs to the byte. That day the machine itself ran about 1.5x slower than on 2026-12-29 (the V13 race simulator CLI took 16.9 s against 11.2 s), so the fair comparison is the V13 code (`eca230a`) run the same way the same day: the final Monte Carlo run took 109 s for 14,360 races with the V13 code and 84 s for 11,600 races with V14 (23% faster per run, 5% per race; the quick run 51 → 46 s, the race simulator CLI 16.9 → 16.5 s):

| Output | Result |
|---|---|
| Final Monte Carlo (`--mode final --workers 8`, 1000 scenarios) | rank 1 `M-H_p26~w0n0`: M26 → H27, stop on an SC/VSC call lap, the same plan as V8–V13; average finish P1.83, P(win) 47%, P(podium) 95% (V13 P1.89, 44%, 94%). A near tie with the same rule on laps 25, 24 and 23 (+0.11 s SE 0.08, +0.17 s SE 0.10, +0.28 s SE 0.11); lap 22 is +0.66 s (SE 0.13). Its reactions save 2.92 s (SE 0.65) over the fixed `M-H_p26` on 200 fresh seeds; the best 2-stop `H-H-M_p18-39` is +16.7 s (SE 1.8) and the best 3-stop +38.2 s (SE 3.4) on the 30 scenarios they ran. 11,600 races in 83 s with 8 workers (V13 code the same day: 14,360 races in 108 s) |
| Robustness (`src.sensitivity`, 100 fresh races per setup) | a 1-stop Medium → Hard with the SC/VSC rule wins under all 8 setups; the recommendation is first under 5 and within noise under all 8 (no SC: lap 23 best, +0.52 s SE 0.34; pit loss −2 s: lap 24, +0.46 s SE 0.44; prior tyre life: lap 24, +0.28 s SE 0.32). 5,600 races in 164 s ([`docs/sensitivity.md`](docs/sensitivity.md)) |
| Pit window (`src.pit_window`, 200 races per lap) | best lap 25 with the SC rule, lap 26 (the recommendation) +0.02 s (SE 0.15); laps 22–26 within 1 s, 25–26 within noise; Ferrari's lap 15 +7.0 s (SE 0.4); Hard → Medium on laps 27–31 +1.3 to +1.8 s (SE 0.6). 12,000 races in 66 s with 4 workers ([`docs/pit_window.md`](docs/pit_window.md)) |
| Strategy brief (`src.brief`) | `outputs/brief_LEC.md` from the three outputs above |
| Backtest (`--workers 8`) | LEC +11, VER +5, SAI +6 laps on the real first stop; real plans 3.5–6.9 s slower; forced real strategies Spearman 0.96 in both races, LEC wins 76%; 167 s ([`docs/backtest.md`](docs/backtest.md)) |
| Realism scorecard (4 seeds) | 22 / 22 in tolerance, the same table as V14 §2 to the last digit: race time bias +4.27 s (16-seed mean 4.15 s), MAE 7.68 s, passes 31.61, 1-stop share 47.1%; known gaps first stop lap 18.5, early passes 11.4, front-6 close laps 69.7 ([`docs/realism.md`](docs/realism.md)) |
| 200-race validation (`src.race_simulator`) | green races Spearman 0.88, 2.08 places, 45 / 53 / 2% stops; all races 38 / 56 / 6%, SC stops 10.1% at the real SC mix, 74.7% on the call lap; traffic 7.8 s per car in green races (V13 8.5 s); 16.5 s |
| Driver character (`--races 1000 --workers 8`) | start visible for 19 / 19, consistency 12 / 12, tyre wear 7 / 13, mistakes 6 / 12, traffic 6 / 13, first stop lap 8 / 19 (7 the expected way); 86 s ([`docs/driver_character.md`](docs/driver_character.md)) |
| Quick run (`--mode quick --workers 8`) and one-process optimiser (`src.optimizer --scenarios 200`) | quick: rank 1 `M-H_p26~w0n0`, the same as the final run (V13 the lap-25 policy), 6,670 races in 46 s; optimiser (200 scenarios, one process): rank 1 `M-H_p26~w0n0` of 12 finalists (V13 the lap-25 policy, with lap 26 third), then the same rule on laps 25 and 24 (+0.08 s SE 0.14, +0.20 s SE 0.22), reactions +2.92 s (SE 0.65) on fresh seeds, best 2-stop `H-H-M_p18-39` +18.3 s (SE 0.9), 3-stop +44.4 s (SE 1.2); 8,070 races in 792 s (0.098 s per race) (`outputs/strategy_top5_LEC.csv`) |
| Live call (`src.live_strategy --at-lap 20 --event sc --workers 8`) | keep the plan: its SC call-lap rule stops on lap 20 in every race, +29.7 s (SE 1.2) over the fixed base plan; `outputs/live_LEC_sc_L20.csv` byte-identical to the stored one; 5,070 races in 25 s. Rank 1 did not change, so the live study (run on `a44845e`, the same model as now) was not rerun; the reactive-rivals study was rerun with the final V14 table's plans: 58,400 races in 2,109 s with 8 workers, the same call ([Reactive rivals (V14)](#reactive-rivals-v14)) |

`outputs/pace_predictions.csv` and `outputs/timing_snapshots.csv` come from the pace fit and the real-lap timing replay, which V12–V14 did not change, so they were not rerun. The dashboard's runtime hint (`dashboard.SECONDS_PER_RACE`, `POOL_START_S`, `estimated_races`) is recalibrated on these V14 runs ([Dashboard](#dashboard-phase-10), Settings).

## Dashboard (Phase 10)

A Streamlit app on top of the Phase 9 run, for readers who do not use the command line. `src/dashboard.py` holds every number, table and chart as plain functions (tested without Streamlit); `app/dashboard_page.py` only wires the widgets to them, and `app/streamlit_app.py` is the entry point.

**Run** (from the repository root, after `pip install -r requirements.txt` in a Python 3.11+ virtual environment):

```
streamlit run app/streamlit_app.py
```

It opens at `http://localhost:8501`. The entry point adds the repository root to `sys.path`, so the `src.` imports work from any working directory. The setup (`build_setup`, ~1.5 s) is cached with `st.cache_resource`; the last run and its replayed races are kept in `st.session_state`, so moving a widget does not recompute anything until **Run simulation** is pressed (a banner says when the shown results no longer match the settings).

**Settings (sidebar):**

- **Circuit**: the circuits in `dashboard.CIRCUITS` (Monza 2024 only: the data and models are fitted to that race).
- **Driver**: the target driver, in grid order (`dashboard.drivers`). Every other car uses the pit decision model.
- **Starting tyre**: Any, or one of the dry compounds the race's pace model knows (`dashboard.start_compounds`: Medium and Hard at Monza). A choice keeps only the candidates whose first stint is on that tyre (`optimise(..., candidate_filter=...)`; the refine stage only moves pit laps, so its neighbours keep the compounds). At Monza that is 74 Medium-first and 62 Hard-first of the 136 candidates.
- **Safety Car likelihood**: a multiplier on the data-driven SC and VSC call hazards of every lap (`dashboard.with_sc_scale(setup, factor)`, capped at 0.9 per lap as in `circuit_sc_params`). 1x is the fitted model and gives byte-identical races (checked on seeds 0, 1 and 7: snapshots, pit and overtake logs); 0x gives green races only. Durations, lap-time factors and pit-loss factors are unchanged. The caption shows the resulting chance of at least one SC (and VSC) in the race, from 2,000 sampled races (`dashboard.sc_probability`): 0x 0%, 0.5x 27%, 1x 47%, 2x 76% at Monza.
- **Number of simulated races**: 10 to 1000 scenarios (seeds `seed` … `seed + N − 1`). The caption gives the number of candidate plans, a rough race count (`estimated_races`, scaled from the stages of the 136-candidate Monza run on the final V14 model: exact at the measured 1,360 / 2,300 / 6,530 races at 10 / 30 / 90 scenarios and within ≈ 1% of the measured 6,670 / 11,600 at 100 / 1000) and a runtime hint, a rough guide from the V14 measurements on the development machine (`estimated_runtime`, `SECONDS_PER_RACE`: 0.088 s per race in one process, ≈ 0.0068 s with a pool, about flat with the scenario count and from about 6 workers up (`SATURATION_WORKERS`), plus ≈ 4 s to start the pool). With 8 workers the hint says ≈ 13 s / 49 s / 84 s against the measured 13 s / 46 s / 83 s at 10 / 100 / 1000 scenarios.
- **Advanced**: parallel processes (default min(8, CPUs), `DEFAULT_WORKERS`; beyond about 6 a run gets hardly faster on the development laptop; 1 runs in-process) and the random seed.

**Sections:**

- **Recommended plan** (`best_strategy_card`): the rank-1 plan in stint notation (M23 → H30 = 23 laps on Medium, then 30 on Hard) and as a stint bar (`stint_bar_html`: compound-coloured segments as long as the stints, each labelled with the compound name and laps and with an `aria-label`, so the colour is never the only cue; a reactive plan says that its stops can move), its stops, average finish, P(win) / P(podium) / P(top 10), the spread of its time vs the field (the risk term of the score) and a plain-language explanation that says when other plans are within 2 paired standard errors (a near tie). A near tie (`near_tie_mask`: a paired time gap to rank 1 within `NEAR_TIE_S` = 0.5 s, or within 2 paired SEs) is shown as a group: the card's "Near tie with N other plans" badge counts every finalist in it, and the explanation says to treat the top of the table as a group. A stint past the race data's tyre life (`stints_beyond_observed`) gets a one-line note under the stint bar, and its laps past the observed length are hatched on the bar (named in the segment's title and the bar's aria-label too).
- **Download brief** (`src/brief.py`, [`docs/brief.md`](docs/brief.md)): a quiet button at the foot of the recommendation card that saves the run as a one-page Markdown brief: the plan in words, the gap to the next plans, the robustness check and the pit window when they are shown, the assumptions and caveats. **Preview brief**, a quiet popover beside it, shows the same Markdown on the page before it is downloaded.
- **Top 5 plans** (`top_table`): rank, near tie ("best" / "≈ best", the rule in the column's help), plan id, stints, pit rules (when a top plan is reactive), stops, time vs the best plan with its paired SE, mean finish, win / podium / top-10 %, spread, and the races each plan ran (fewer for a plan that left the search early). The mean race time is in the table and its CSV but not on screen.
- **When to stop** (`src/pit_window.py`, [Pit window (V9)](#pit-window-v9)): the expected race time against the first stop lap for the one-stop plan types, with the recommended and the real lap marked.
- **How robust is this plan?** (`src/sensitivity.py`, [`docs/sensitivity.md`](docs/sensitivity.md)): races the recommended plan and the plans near the top again on fresh races not used in the search (`sensitivity.fresh_start(seed)` = seed + 11,000, so neither the search nor its fresh-seed policy check sees them), with one assumption changed at a time. The stored check `outputs/sensitivity_<driver>.csv` is shown only when it is of the run's recommended plan at the 1x Safety Car setting (`stored_check`); otherwise **Test this run's plan** runs it for this run (`run_robustness`, 30 races per assumption, the run's seed and processes, a progress bar). Shown: a one-line verdict, the plan's paired gap to the best plan per assumption with ±2 SE whiskers (open dot = best or within noise) and the rows in words. At another SC setting the "Safety Car x2" row is relative to the run's setting.
- **A race with this plan**: choose one of the top 5 plans and a typical race: the scenario whose time vs the field is closest to the plan's median, overall, among the SC races and among the green races (`example_seeds`; a race already offered under an earlier label is not repeated, so at 0x there is no separate green race). The race is replayed with the plan forced on the target (`replay_race`, the same seed as in the search, so it is the race the optimiser scored). It shows:
  - the final classification (`final_timing_table`, styled by `style_timing_table`): position, driver, team, gap to the leader and interval in the timing-screen format (`+8.782`, `+1 LAP`, `DNF`), the compound on the car at the flag (Soft red, Medium yellow, Hard white), its age, stops, strategy (`(+1)` = a set that already had 1 lap on it when fitted) and status;
  - the target's gap to the leader (pit stops marked) and its interval to the car ahead (with the 1 s DRS line; the line breaks on laps it leads, marked "Leading");
  - every car's position lap by lap in team colours (the target bold, team-mates dashed);
  - the tyre stints and pit stops of every car (`stint_timeline_figure`).
  Every chart shades the SC laps (darker) and VSC laps (lighter), from the call lap to the last lap.
- **Drivers** (tab, `drivers_section`; `driver_card`, `comparison_html`): a card per driver with what the research says it is known for and weaker at in plain words, and each trait with its value, basis (data, research or both), research rating and what it does in the simulated races (traits on − off ± SE, and whether that is beyond noise). Below, two drivers (by default the driver and its team-mate) side by side on each signature, as dots on a strip spanning the grid. It reads `outputs/driver_character.csv`; without it a button runs `src.driver_character`.
- **Download**: the ranked plans (`results_csv`, the full finalist table), every simulated race (`results_csv(result, "scenarios")`) and the replayed race's classification (`timing_csv`).

**Look (V8).** `.streamlit/config.toml` sets one restrained accent (timing-screen purple, `dashboard.ACCENT`), so the tyre colours (Soft red, Medium yellow, Hard white) only ever mean tyres; the toolbar is minimal. During a run the stage lines drive a progress bar (`progress_update`). The target's row in the classification is highlighted, and only a retirement is shown in red.

**Process pool and Streamlit.** Streamlit runs the entry script as `__main__`, and on Windows every pool worker imports the main module again (spawn). The entry point therefore does nothing behind its `if __name__ == "__main__"` guard except add the root to `sys.path`; without it each worker re-ran the whole app and the pool hung.

**Run time in the app** (Monza, LEC, all starting tyres, 8 processes, development machine with other jobs running): 10 scenarios (1,360 races) in 66–72 s; 100 scenarios (4,000 races) in 193 s (Phase 9 measured 87 s on a quieter machine). Its top plan, `H-M_p27`, matches the Phase 9 100-scenario run.

**Limitations:**

- Everything in the Strategy Optimiser and Monte Carlo limitations applies: Monza 2024 only, a plan (since V2 with fixed reaction rules) chosen before the start, rivals that do not optimise.
- The SC slider scales how often a period is called, not how long it lasts or how much time it costs.
- The runtime hint is a rough guide from earlier measurements; the real time depends on the machine and its load (pool start-up adds about 10–15 s).
- One run at a time per browser session; a run blocks that session until it finishes (other sessions can still use the app).
- The replayed race is one scenario out of N: it shows how the plan can play out, not a forecast.

## Tech Stack

- Python 3.11
- FastF1 (Monza 2024 data) and the OpenF1 API (2023–2024 data, through `urllib`)
- Pandas and NumPy
- SciPy and scikit-learn
- Matplotlib and Plotly
- Streamlit
- Pytest

## License

This project is licensed under the [MIT License](LICENSE).

## Author

[Umut Kahraman](https://github.com/umutk11)
