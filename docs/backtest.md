# Backtest (Phase 11)

`src/backtest.py` runs the race simulator (Race Simulator in README) and the Monte Carlo optimiser (Phase 8/9) on two past races and compares them with what happened. Everything is seeded, so `python -m src.backtest` reproduces the tables below and writes them to `outputs/backtest_*.csv`.

```
python -m src.backtest [--races monza_2024 monza_2023] [--scenarios 100] [--sim-races 100] [--seed 0] [--workers 8]
```

V2 run (`--workers 12`, both races, 100 Monte Carlo scenarios per target driver, 100 seeded races per whole-field simulation, 16-CPU development machine): **614 s** in total. Monza 2024: whole-field simulations 20 s, LEC optimiser run 5,690 races in 199 s. Monza 2023: whole-field simulations 17 s, VER 5,120 races in 173 s, SAI 5,010 races in 165 s. The V14 results (final model) are in [V14 results](#v14-results-final-model), the V13 results in [V13 results](#v13-results-final-model), the V4 results in [V4 results](#v4-results-calibration), the V3 results in [V3 results](#v3-results-track-position), the V2 results in [V2 results](#v2-results-reactive-policies); the sections after it are the V1 (Phase 11) results.

V1 run (Phase 11): default run (both races, 100 Monte Carlo scenarios per target driver, 100 seeded races per whole-field simulation, 8 workers, 16-CPU development machine with other jobs running): **574 s** in total. Monza 2024: whole-field simulations 30 s, LEC optimiser run 4,000 races in 191 s. Monza 2023: whole-field simulations 27 s, VER 3,070 races in 140 s, SAI 2,860 races in 134 s. Two runs gave the same Monza 2024 numbers to the last digit.

## V14 results (final model)

The V14 model (V14 §1 like-for-like pass counts and the pass draw on the measured pace scale, V14 §2 saturating `pace_high` pass term, the rejoin projection on the measured scale and the pit-model refit; [`realism_gaps.md`](realism_gaps.md) V14 §1–2). No backtest outcome chose a parameter.

V14 run (`python -m src.backtest --workers 8`, same settings as V2, 2026-12-30): **167 s** in total, timed again alone on an idle machine (the first V14 run, 279 s, shared the machine with other runs; the outputs are the same to the byte). Monza 2024: whole-field simulations 9 s, LEC 6,670 races in 47 s. Monza 2023: whole-field simulations 10 s, VER 6,020 races in 40 s, SAI 5,890 races in 38 s.

### Finishing order and race time (100 green races each), V14

| Race | Mode | Spearman | Mean abs. position error | Sim winner (share) | Lead-lap time bias / MAE | Top-6 bias |
|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.88 | 2.05 | PIA 41% (LEC 22%) | +4.1 / 7.0 s | +8.5 s |
| Monza 2024 | forced_real | 0.96 | 1.08 | LEC 76% | +5.9 / 6.8 s | +7.0 s |
| Monza 2023 | free | 0.86 | 2.03 | VER 61% | +9.8 / 11.5 s | +16.0 s |
| Monza 2023 | forced_real | 0.96 | 1.17 | VER 73% | +11.5 / 11.5 s | +12.5 s |

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC), V14

| Target | Real plan | Recommended | Real plan's rank | Time gap (SE) | Green-only gap (SE) | Position gap (SE) |
|---|---|---|---|---|---|---|
| Monza 2024, LEC | M15 → H38 | `M-H_p26~w0n0` (M26 → H27) | 11 of 12 | +6.9 s (0.6) | +4.2 s (0.7) | +0.51 (0.12) |
| Monza 2023, VER | M20 → H31 | `M-H_p25~w2c0n0a0t1` (M25 → H26) | 11 of 12 | +4.0 s (1.0) | +0.9 s (0.8) | +0.59 (0.20) |
| Monza 2023, SAI | M19 → H32 | `M-H_p25~w2c0n0a0t1` (M25 → H26) | 10 of 11 | +3.5 s (0.8) | +0.6 s (1.1) | +0.51 (0.19) |

- **The whole-field numbers move within noise** of V13; the simulated winners match the real ones a little more often (2024 forced LEC 70 → 76%, 2023 free VER 58 → 61%, forced 69 → 73%), and the 2024 free lead-lap bias is +4.1 s (V13 +3.7 s).
- **The first stop is still late:** LEC +11 laps (the 100-scenario run now picks lap 26 with the SC/VSC rule, the same plan as the 1000-scenario `final` run; V13 +10 with the lap-25 policy), VER +5 (V13 +6), SAI +6. The real plans lose 3.5–6.9 s; in the green scenarios alone the 2023 gaps are within noise (+0.9 and +0.6 s) and the 2024 one is +4.2 s.
- The tables are from `outputs/backtest_summary.csv` and `outputs/backtest_strategies.csv`.

## V13 results (final model)

The V13 model (V12 driver traits, V13 stint length, the held-up mistake fix, the `drs_laps`, `pace_gap` and `pace_low` pass terms and the converged pit-model refit; README [Driver traits (V12)](../README.md#driver-traits-v12), [Pass timing (V13)](../README.md#pass-timing-v13)). No backtest outcome chose a parameter.

V13 run (`python -m src.backtest --workers 8`, same settings as V2): **105 s** in total (V8 774 s with 8 workers, V4 1,078 s with 12). Monza 2024: whole-field simulations 7 s, LEC 6,740 races in 27 s. Monza 2023: whole-field simulations 7 s, VER 5,960 races in 24 s, SAI 6,030 races in 24 s.

### Finishing order and race time (100 green races each), V13

| Race | Mode | Spearman | Mean abs. position error | Sim winner (share) | Lead-lap time bias / MAE | Top-6 bias |
|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.88 | 2.09 | PIA 41% (LEC 24%) | +3.7 / 6.7 s | +7.5 s |
| Monza 2024 | forced_real | 0.96 | 1.10 | LEC 70% | +6.2 / 7.2 s | +7.5 s |
| Monza 2023 | free | 0.86 | 2.03 | VER 58% | +9.9 / 11.7 s | +16.2 s |
| Monza 2023 | forced_real | 0.95 | 1.19 | VER 69% | +11.9 / 11.9 s | +13.1 s |

V8 (2026-12-23): 2024 free 0.87 / 2.13, PIA 38% (LEC 22%), +4.5 / 7.3 s; forced 0.96 / 1.12, LEC 66%, +6.4 / 7.5 s; 2023 free 0.86 / 2.04, VER 49%, +10.6 / 12.0 s; forced 0.95 / 1.16, VER 59%, +12.7 s.

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC), V13

| Target | Real plan | Recommended | Real plan's rank | Time gap (SE) | Green-only gap (SE) | Position gap (SE) |
|---|---|---|---|---|---|---|
| Monza 2024, LEC | M15 → H38 | `M-H_p25~w2c0n0a0t1` (M25 → H28) | 12 of 13 | +7.3 s (0.7) | +4.3 s (0.8) | +0.51 (0.12) |
| Monza 2023, VER | M20 → H31 | `M-H_p26~w0n0` (M26 → H25) | 16 of 17 | +4.0 s (1.0) | −0.5 s (0.9) | +0.56 (0.20) |
| Monza 2023, SAI | M19 → H32 | `M-H_p25~w2c0n0a0t1` (M25 → H26) | 13 of 14 | +4.1 s (0.9) | +0.4 s (1.0) | +0.53 (0.21) |

- **The whole-field numbers move within noise**, except that the simulated winners now match the real ones more often (Monza 2024 forced LEC 66 → 70%, Monza 2023 free VER 49 → 58%, forced 59 → 69%) and the 2024 free lead-lap bias falls from +4.5 to +3.7 s.
- **The first stop is still late:** LEC +10 laps (V8 +11; the 100-scenario run picks the lap-25 policy, the 1000-scenario `final` run lap 26 with a 0.1 s tie), VER +6 (V8 +5), SAI +6 (V8 +5). The real plans still lose 4.0–7.3 s, but in the green scenarios alone the 2023 gaps are within noise (−0.5 and +0.4 s): there the loss is the SC/VSC rule waiting for a cheap stop.
- The tables are from `outputs/backtest_summary.csv` and `outputs/backtest_strategies.csv`.

## V4 results (calibration)

What changed for the backtest in V4 (spec `docs/superpowers/specs/2026-12-15-calibration-design.md`): the pit-decision inputs of every model-driven car use `pit_model_pit_lane_s` (24.6 s, the pit-lane time the pit model was fitted on) instead of `pit_loss_s`; the race-time cost and the target's policies keep `pit_loss_s` (25.0 s; Monza 2023 also stays 25.0 s, see below). The faster simulation gives identical results; the SC call-lap gain shapes were not adopted.

V4 run (`--workers 12`, same settings as V2): **1,078 s** in total. Monza 2024: whole-field simulations 21 s, LEC 7,070 races in 386 s. Monza 2023: whole-field simulations 20 s, VER 5,520 races in 288 s, SAI 5,830 races in 310 s.

### Finishing order and race time (100 green races each), V4

| Race | Mode | Spearman | Mean abs. position error | Sim winner (share) | Lead-lap time bias / MAE | Top-6 bias |
|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.88 | 2.01 | PIA 40% (LEC 23%) | −0.6 / 4.2 s | +2.1 s |
| Monza 2024 | forced_real | 0.96 | 1.09 | LEC 70% | +4.9 / 6.1 s | +5.8 s |
| Monza 2023 | free | 0.86 | 2.07 | VER 52% | +9.5 / 10.7 s | +15.3 s |
| Monza 2023 | forced_real | 0.96 | 1.14 | VER 62% | +11.1 / 11.1 s | +12.4 s |

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC), V4

| Target | Real plan | Recommended | Real plan's rank | Time gap (SE) | Green-only gap (SE) | Position gap (SE) |
|---|---|---|---|---|---|---|
| Monza 2024, LEC | M15 → H38 | `M-H_p23~w0n0` | 15 of 16 | +7.9 s (0.8) | +6.0 s (0.7) | +0.87 (0.11) |
| Monza 2023, VER | M20 → H31 | `M-H_p25~w4c0u0sn0` | 14 of 15 | +3.7 s (0.8) | +1.6 s (0.8) | +0.52 (0.16) |
| Monza 2023, SAI | M19 → H32 | `M-H_p25~w0n0` | 11 of 12 | +4.3 s (0.7) | +2.6 s (0.7) | +0.57 (0.19) |

- **Forced mode is unchanged** (the forced cars do not use the pit model); free mode moves only within noise (2024 Spearman 0.89 → 0.88, PIA 43 → 40%).
- **The first stop is still late:** LEC +8 (V3 +10), VER +5 (V3 +4), SAI +6 laps. LEC's base plan moves from M25 → H28 to M23 → H30, as in the 1000-scenario `final` run; the real plans still lose 3.7–7.9 s.
- The tables are from `outputs/backtest_summary.csv` and `outputs/backtest_strategies.csv`.

## V3 results (track position)

What changed for the backtest in V3 (spec `docs/superpowers/specs/2026-12-10-track-position-design.md`): the follow model's rejoin term (`docs/traffic_calibration.md`), three rejoin-projection terms in the pit model (`docs/rejoin_model.md`) and two projection rules in the optimiser's policy grid. The strategist layer ships off.

V3 run (`--workers 12`, same settings as V2): **2,071 s** in total on a loaded machine. Monza 2024: whole-field simulations 42 s, LEC 6,500 races in 719 s. Monza 2023: whole-field simulations 63 s, VER 6,130 races in 608 s, SAI 6,150 races in 523 s.

### Finishing order and race time (100 green races each), V3

| Race | Mode | Spearman | Mean abs. position error | Sim winner (share) | Lead-lap time bias / MAE | Top-6 bias |
|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.89 | 2.00 | PIA 43% (LEC 22%) | −0.6 / 4.2 s | +2.4 s |
| Monza 2024 | forced_real | 0.96 | 1.09 | LEC 70% | +4.9 / 6.1 s | +5.8 s |
| Monza 2023 | free | 0.86 | 2.08 | VER 53% | +9.3 / 10.6 s | +15.0 s |
| Monza 2023 | forced_real | 0.96 | 1.14 | VER 62% | +11.1 / 11.1 s | +12.4 s |

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC), V3

| Target | Real plan | Recommended | Real plan's rank | Time gap (SE) | Green-only gap (SE) | Position gap (SE) |
|---|---|---|---|---|---|---|
| Monza 2024, LEC | M15 → H38 | `M-H_p25~w2c0u0sn0` | 12 of 13 | +7.9 s (0.9) | +5.4 s (1.0) | +0.76 (0.11) |
| Monza 2023, VER | M20 → H31 | `M-H_p24~w2c0u0.5n0` | 15 of 16 | +3.8 s (0.8) | +1.8 s (0.8) | +0.46 (0.17) |
| Monza 2023, SAI | M19 → H32 | `M-H_p25~w0n0` | 9 of 10 | +4.4 s (0.7) | +2.8 s (0.7) | +0.47 (0.17) |

- **Free mode improves slightly** (Spearman +0.01, position error −0.06, 2024 lead-lap MAE 4.8 → 4.2 s); forced mode is unchanged within noise.
- **The first stop is still late:** LEC +10, VER +4 (was +5), SAI +6 laps. No recommendation is a projection-rule policy; the rejoin projection did not move the base plan.
- The tables are from `outputs/backtest_summary.csv` and `outputs/backtest_strategies.csv`.

## V2 results (reactive policies)

What changed for the backtest in V2 (spec `docs/superpowers/specs/2026-12-08-pit-reactions-design.md`): every model-driven car gets the stop gain each lap and the pit model has one new term, `sc_gain` (Pit Decision Model in the README, `docs/stop_gain_model.md`); the optimiser's candidates include reactive policies of the top 3 base plans (cover, undercut, stay out and an SC/VSC call-lap rule). Both Monza races are dry without SC or VSC, so `sc_gain` is 0 in their whole-field simulations; it only acts in the optimiser's sampled SC scenarios.

**The pit model is in-sample for Monza.** Monza 2023 and 2024 are two of the 41 races the pit decision model (and its `sc_gain` term) is fitted on, as decided in spec section 7. No parameter was chosen by a backtest outcome: the stop-gain terms were accepted or rejected only on the held-out scores of all races, the policy grid was fixed before the run, and the policy thresholds are searched by the optimiser on its own simulated scenarios, not on the real result.

### Finishing order and race time (100 green races each), V2

| Race | Mode | Spearman | Mean abs. position error | Winner: sim (share) / real (its share) | Winner time median (p10–p90) vs real | Lead-lap time bias / MAE | Top-6 time bias |
|---|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.88 | 2.07 | PIA 40% / LEC 21% | 4478.6 s (4473.4–4489.8) vs 4480.7 s | +0.5 / 4.8 s | +3.5 s |
| Monza 2024 | forced real | **0.96** | **1.08** | LEC 71% / LEC 71% | 4485.7 s (4477.6–4494.0) vs 4480.7 s | +5.1 / 6.4 s | +6.3 s |
| Monza 2023 | free | 0.85 | 2.14 | VER 44% / VER 44% | 4437.0 s (4428.8–4445.3) vs 4421.4 s | +10.3 / 11.4 s | +17.3 s |
| Monza 2023 | forced real | **0.96** | **1.13** | VER 61% / VER 61% | 4433.1 s (4426.7–4440.3) vs 4421.4 s | +11.4 / 11.4 s | +12.2 s |

The forced-real rows are V1's to the reported digit; the free rows move within the noise of 100 races (V1: 0.88 / 2.06, PIA 38%; 0.85 / 2.12, VER 46%). The stop gain does not change a green race much, because the only adopted term is 0 on green laps.

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC), V2

| Race, driver | Real (finish) | Recommended | Real strategy's rank among the finalists | Score gap | Race-time gap (paired SE) | Green scenarios only | Position gap (SE) | P(win) real / recommended |
|---|---|---|---|---|---|---|---|---|
| Monza 2024, LEC | `M-H_p15` M15 → H38 (P1) | `M-H_p25~w4c0u0.5n0` M25 → H28, cover, undercut 0.5 s, SC/VSC, window 4 | 9 of 10 (below every one-stop) | +8.1 | **+8.8 s (0.8)** | +6.8 s (1.0), 33 races | +0.76 (0.11) | 18 / 42% |
| Monza 2023, VER | `M-H_p20` M20 → H31 (P1) | `M-H_p25~w0n0` M25 → H26, SC/VSC rule | 10 of 11 (below every one-stop) | +4.7 | +3.8 s (0.7) | +1.5 s (0.9), 35 races | +0.46 (0.13) | 64 / 72% |
| Monza 2023, SAI | `M-H_p19` M19 → H32 (P3) | `M-H_p25~w0n0` M25 → H26, SC/VSC rule | 9 of 10 (below every one-stop) | +5.8 | +4.9 s (0.7) | +3.1 s (0.7), 35 races | +0.56 (0.20) | 33 / 36% |

- **Every recommendation is now a reactive policy of a lap-25 one-stop** (V1: `H-M_p27`, `M-H_p25`, `H-M_p26`). The stop count is still right for all three targets; the best 2-stop is 11.7–18.9 s and the best 3-stop 32–41 s slower (`backtest_finalists.csv`).
- **The first stop is still 5–10 laps later than the teams'**: LEC +10 laps (25 against 15), VER +5 (25 against 20), SAI +6 (25 against 19).
- The real plans lose more than in V1 (3.8–8.8 s against 2.0–6.6 s), but this is not a like-for-like comparison: the real plan is run as a fixed plan, the recommendation reacts, and most of the extra gap is the SC/VSC rule in the sampled SC scenarios. On the green scenarios alone the gaps are +6.8, +1.5 and +3.1 s (V1: +8.6, +1.7, +2.5 s).
- **Why the stop is still late (diagnosis, not fixed).** The Monza pace fit has low, linear tyre degradation (Medium 0.045, Hard 0.052 s/lap; the Medium only +0.29 s per lap slower than the Hard), which puts the one-stop M → H optimum at about lap 25. The undercut pressure from the rivals is near zero in the simulator: in the 1000-scenario Monza 2024 run, the cover and undercut rules add about 0.1 s over the SC/VSC rule alone (README, Monte Carlo Run), and the measured fresh-tyre effect was not adopted (`docs/fresh_tyre_analysis.md`). This is a model limitation, not a bug, and the backtest was not used to change it.
- Point 3 of "Three failed predictions" below (V1) therefore still holds in V2, with the undercut and cover logic now present but weak.

## Races and why

| Race | Laps | Target drivers | Data | Simulated cars |
|---|---|---|---|---|
| Monza 2024 (built-in case) | 53 | LEC (winner) | laps from `data/processed/monza_2024_laps.csv` (built from the FastF1 files in `data/raw`); results from `data/reference/monza_2024_race_results.csv` (fallback `data/raw`) | 19 (TSU retired on lap 7, no clean laps) |
| Monza 2023 | 51 | VER (winner), SAI (pole, P3) | OpenF1 cache `data/cache/openf1/9157` (already there for the pit and battle datasets); a tracked copy of its nine files in `data/reference/openf1/9157` is read first | 18 (TSU did not start, OCO retired on lap 39) |

**Why Monza 2023.** Both races are dry, with no SC, VSC or red flag. Every model that depends on the circuit has an entry for Monza: the pit decision model and its stint limits, the minimum stint lengths, the SC/VSC hazards, the pace-variability circuit scale, the overtaking factor and the follow model's circuit covariate (`config/circuit_features.json` has Monza 2023). Only the lap data, the grid and the season change. The season sets the DRS lockout after a restart and the circuit covariate. Another circuit would also need its own `circuits.json` entry, a measured pit loss and a check of the stint bounds. Monza 2023 needs only a new `circuits.json` key. Like Monza 2024, it was a one-stop race at the front, decided on track position, so the two races test the same question.

**What was added for it:**

- `config/circuits.json`: a `monza_2023` entry. It is the `monza` entry with `season` 2023, `total_laps` 51 (the race was cut from 53 laps after an aborted start) and `race_distance_km` 295.44. The `monza` entry is unchanged: it is byte-identical to the committed version, `build_setup("monza")` reads only its own key, and `dashboard.circuit_key` still returns `monza`. No code in `src/race_simulator.py` or `src/monte_carlo.py` was changed. `run_monte_carlo(..., setup=setup)` already accepts a custom setup, and `build_setup(key, laps, results)` already accepts other lap data.
- **No new download for the laps.** FastF1 3.9 needs an F1 account for live timing, so a FastF1 download of 2023 failed (it saved nothing, and the empty cache folder was removed). The project already reads the same timing from the public OpenF1 API for 2023–2024 (`src/pit_data.py`). `openf1_race` turns the cached race into the FastF1 layout and runs `data_processing.prepare_laps` and `validate_laps` on it. One file was downloaded: OpenF1 `starting_grid` for meeting 1218 (20 rows), saved as `data/cache/openf1/9157/starting_grid.json`. The race endpoints have no grid. The cache is git-ignored, so the race's files (with the grid) are also committed in `data/reference/openf1/9157` (0.6 MB) and the backtest runs in a fresh clone.
- **The converter was checked on Monza 2024**, for which both sources exist. The OpenF1 version gives the same real strategies and positions for all 20 drivers. Driver base paces agree within 0.02 s/lap (mean +0.009 s). The compound offset differs by 0.02 s and the degradation rates by ≤ 0.002 s/lap. Only lap 1 differs, by +0.43 s per car (a different start-time convention), and the start model absorbs it.
- **OpenF1 gaps, fixed in the converter:** OpenF1 has no lap 51 for 7 lead-lap finishers of Monza 2023 (BOT, GAS, LAW, PIA, SAR, STR, ZHO). Without it they looked lapped. `fill_final_laps` rebuilds that lap from the official race time, less the driver's time penalties (`time_penalties`, from the race-control messages: RUS, HAM and SAR 5 s each), less the laps before it. With the fix, the replay gives the official order and gaps, except for the 5 s penalties (lap times do not hold penalties, as for MAG and RIC in 2024). Unclassified cars get positions after the classified ones (DNF by laps, then DNS), as in FastF1.
- The 2023 pit loss is **kept at the Monza config value 25.0 s**. `pit_model.measure_pit_losses` on the 2023 laps gives a median of 23.2 s (24 stops). A forecast would use the circuit's value, so changing it to the race's own figure would tune the model to the answer (see Limitations).

## Method

1. **Real strategies** (`real_strategies`): a stop at the end of every pit-in lap. The next lap's compound and its `TyreLife − 1` (a used set) are fitted, and the stints are rebuilt with `strategy.strategy_from_pit_log`. Real reference race times come from `race_simulator.real_reference`: the real lap times run through the same timing code, without penalties.
2. **Whole-field simulations** (`simulate_field`, seeds 0–99, green races because neither race had an SC or VSC):
   - **free**: every car uses the pit decision model. This is the model's own prediction of the race.
   - **forced_real**: every classified car is forced onto its real pit laps and compounds. This isolates pace, start, traffic and pit loss from the strategy model. STR's 2-lap Soft run at the end of Monza 2024 is run on Medium, because the 2024 pace model has no Soft (`modelled_strategy`).
   - Order: Spearman and mean absolute position error against the official classification, per race (`race_summary`), averaged. Time: the median simulated race time of each lead-lap driver against the real one (`time_errors`). The median is taken over the runs in which the driver finished on the lead lap, so for a car that is usually lapped (in the 2024 free run COL is on the lead lap in 25 of 100 runs, GAS in 12, STR in 9) it describes its fastest runs and is biased low. The official top 6 are on the lead lap in 98–100 of 100 runs, so the top-6 figures are hardly affected.
3. **Strategy** (per target): `run_monte_carlo(target, n_scenarios=100, seed=0, setup=...)` gives the recommended plan. The real strategy is scored with `optimizer.evaluate_strategy` on the **same 100 seeds**, with SC/VSC sampled as in the optimiser. `compare_strategy` gives the score gap and the paired race-time and position gaps with their SE (`optimizer.paired`). `strategy_rank` places the real strategy among the finalists by score (1 + the number of finalists with a strictly better score, so a real strategy that is itself a finalist keeps its own rank).

Outputs: `backtest_summary.csv` (one row per race and mode), `backtest_drivers.csv` (per driver: official position, real strategy, mean / median position, P(win), median time and stops in both modes, and the free mode's most common strategy), `backtest_strategies.csv` (per target: real against recommended), `backtest_finalists.csv` (the optimiser's finalist table plus one `real …` row per target).

## Results (V1, Phase 11)

### Finishing order and race time (100 green races each)

| Race | Mode | Spearman | Mean abs. position error | Winner: sim (share) / real (its share) | Winner time median (p10–p90) vs real | Lead-lap time bias / MAE | Top-6 time bias |
|---|---|---|---|---|---|---|---|
| Monza 2024 | free | 0.88 | 2.06 | PIA 38% / LEC 21% | 4478.4 s (4473.4–4489.6) vs 4480.7 s | +0.4 / 4.8 s | +3.2 s |
| Monza 2024 | forced real | **0.96** | **1.08** | LEC 71% / LEC 71% | 4485.7 s (4477.6–4494.0) vs 4480.7 s | +5.1 / 6.4 s | +6.3 s |
| Monza 2023 | free | 0.85 | 2.12 | VER 46% / VER 46% | 4436.9 s (4428.8–4445.5) vs 4421.4 s | +10.0 / 11.3 s | +17.3 s |
| Monza 2023 | forced real | **0.96** | **1.13** | VER 61% / VER 61% | 4433.2 s (4426.7–4440.3) vs 4421.4 s | +11.4 / 11.4 s | +12.2 s |

- With the real strategies forced, the order is close to the official one in both races (Spearman 0.96, about 1.1 places off). So most of the free-run error (2.1 places) comes from the strategies the pit model picks. Pace, the start and traffic give the rest.
- The free run puts the real winner on top in 2023 (VER 46%) but not in 2024 (PIA 38%, LEC 21%). With the real strategies, LEC wins 71% of the 2024 races. This is the first failure below.
- Race time: in 2024 the free run is close to the real race (lead-lap bias +0.4 s, MAE 4.8 s). In 2023 every front-runner is 10–20 s too slow in both modes (winner +15.5 s free, +11.8 s forced).

### Real strategy against the recommended one (100 scenarios, seeds 0–99, sampled SC/VSC)

| Race, driver | Real (finish) | Recommended | Real strategy's rank among the finalists | Score gap | Race-time gap (paired SE) | Green scenarios only | Position gap (SE) | P(win) real / recommended |
|---|---|---|---|---|---|---|---|---|
| Monza 2024, LEC | `M-H_p15` M15 → H38 (P1) | `H-M_p27` H27 → M26 | 10 of 11 (below every one-stop) | +4.2 | **+6.6 s (1.1)** | +8.6 s (1.2), 33 races | +0.28 (0.16) | 18 / 34% |
| Monza 2023, VER | `M-H_p20` M20 → H31 (P1) | `M-H_p25` M25 → H26 | 8 of 12 (a finalist itself) | +1.6 | +2.0 s (0.8) | +1.7 s (0.9), 35 races | −0.05 (0.16) | 64 / 64% |
| Monza 2023, SAI | `M-H_p19` M19 → H32 (P3) | `H-M_p26` H26 → M25 | 8 of 9 (below every one-stop) | +2.3 | +2.5 s (0.8) | +2.5 s (0.9), 35 races | −0.03 (0.13) | 33 / 27% |

- The **stop count** is right every time: all three real strategies are one-stops, like every recommendation, and each real strategy is a valid candidate within the stint bounds. The best 2-stop is 9.6–16.5 s slower and the best 3-stop 31–39 s (`backtest_finalists.csv`).
- The **pit lap** is not. The model always prefers a later stop (lap 25–27) than the real one (lap 15–20), by 2.0–6.6 s of mean race time, 2.5–5.9 paired SE. In finishing position the real plans are as good (2023) or 0.3 places worse (2024, 1.8 SE). Within the one-stops the time gaps are small, and the model's top 5 are themselves within about 1 s (statistical ties, as in Phase 9).

### Per driver (selected; full table in `backtest_drivers.csv`)

| Race, driver | Official | Real strategy | Free: mean position / time error | Forced real: mean position / time error | Free mode's most common strategy |
|---|---|---|---|---|---|
| 2024 LEC | P1 | M15 → H38 | 2.99 / +6.5 s | 1.57 / +6.1 s | M26 → H27 |
| 2024 PIA | P2 | M16 → H22 → H15 | 2.54 / +2.9 s | 2.71 / +10.5 s | M26 → H27 |
| 2024 NOR | P3 | M14 → H18 → H21 | 2.60 / −1.3 s | 3.04 / +9.2 s | M26 → H27 |
| 2024 RUS | P7 | M11 → H22 → H20 | 4.36 / **−17.1 s** | 5.72 / −8.1 s | M26 → H27 |
| 2023 VER | P1 | M20 → H31 | 2.46 / +20.6 s | 1.73 / +12.5 s | M13 → H38 |
| 2023 SAI | P3 | M19 → H32 | 3.23 / +11.6 s | 2.09 / +5.4 s | M20 → H31 |
| 2023 HAM | P6 | H27(+3) → M24 | 9.18 / **+28.1 s** | 7.34 / +16.7 s | H30(+3) → M21 |
| 2023 PIA | P12 | M23 → H18(+5) → M10(+3) | 9.02 / −9.8 s | 11.12 / +5.1 s | M26 → H25 |

## Three failed predictions

**1. Monza 2024 winner: the model picks PIA (38%), but LEC won (the model gives him 21%).** In the free run LEC finishes P3.0 on average. With every car on its real strategy, LEC wins 71% of the same seeds and finishes P1.6. So the pace and start models are not the problem. The strategies are. The pit model gives the McLarens a one-stop (their most common free-run plan is M26 → H27), where in reality they stopped twice. The free run's mean stops are only 1.27–1.43 for the official top 5 against 2 for PIA, NOR, HAM, VER and RUS. Model limitation (README, Race Simulator, Phase 5b / 6d, and Pit Decision Model "Why Monza 2024 is still off"): Monza 2024's race tyre life was −0.8 sd, and the model draws that factor instead of knowing it. The early-stop cascade (HUL lap 5, GAS 10, RUS and RIC 11) is rarely reproduced. So the simulated race is mostly one-stop, the two-stop McLarens are not slowed by their extra stop, and LEC's real advantage, track position from a one-stop while the McLarens two-stopped, disappears.

**2. Monza 2024, RUS: predicted P4.4 and 17 s faster than real; he finished P7.** In the free run RUS keeps his P3 grid slot and one-stops (M26 → H27). In reality he lost places on lap 1 (P7 after lap 1), stopped early on lap 11 and two-stopped. Model limitations: the start model has a single 1.0 s noise and no lap-1 incidents or damage (README, Start model: RUS's lap-1 residual +2.1 s is one of the largest). The pit model's reaction to an early stop is an average over all races, so an early stop like RUS's is a rare draw (Phase 5b (b)). Even with his real strategy forced, the model gives him P5.7 and 8 s too fast. The rest is the lap-1 loss and the traffic behind slower cars that the clean-air pace model does not carry over into the race.

**3. The optimiser recommends a stop 5–12 laps later than the real one, every time** (LEC lap 27 Hard-first against the real lap 15; VER lap 25 against 20; SAI lap 26 Hard-first against 19). The real plans lose 2.0–6.6 s on the paired race time (2.5–5.9 SE) and rank 8th to 10th of 9–12 finalists. Yet in real life LEC won with the earliest stop of the three. Model limitations (Strategy Optimiser and Monte Carlo limitations, Phase 5b):
   - The plan is fixed before the start. There is no undercut or cover logic for the target, and the rivals do not react to it beyond the pit model's average rival terms. The real early stops were made to undercut or cover a rival (LEC and the McLarens in 2024, SAI against VER and the Red Bulls in 2023).
   - The gain of fresh tyres is only the linear degradation (0.05 s/lap in 2024). There is no warm-up or out-lap tyre advantage beyond the pit loss, so a longer first stint costs little and a late stop is cheap.
   - The rivals' simulated first stops come late (median lap 20 against 15 in 2024), so an early real stop meets more traffic in the simulation than in the race.

   The stop count (one) is right in all three cases.

## Other findings and limitations

- **Race-time bias in 2023.** The front-runners are 10–20 s too slow in both modes (top 6 +17.3 s free, +12.2 s forced). The causes found so far: traffic costs more in the simulator than at Monza (Phase 6: 7.7 s against ≈ 3.6 s per car; Monza's slipstream is only partly modelled), and the config pit loss is 25.0 s against 23.2 s measured in 2023 (+1.8 s per stop). HAM (+28 s free) starts on Hards behind Medium starters and spends a long first stint in traffic. In 2024, where the pace model and the pit loss were measured, the lead-lap bias is +0.4 s.
- **Replay, not forecast.** Each race's pace model is fitted on that race's own laps (as in the README's validation). The backtest therefore tests the strategy, start, traffic and pit models given the real pace, not a pre-race pace forecast. A true forecast would also draw each driver's race mean and the error of the estimated pace (README, Race Simulator, Limitations).
- **Two races, one circuit.** Both races are at Monza, one-stop races decided on track position, without SC. The SC/VSC part of the model is only exercised through the optimiser's sampled scenarios, never against a real SC. A second circuit needs a `circuits.json` entry (pit loss, in-lap share, overtake factor) and would test the circuit-transferred parts of the model.
- **100 scenarios.** The optimiser's top plans are within about 1 s of each other (paired SE 0.4–0.9 s), so the recommended pit lap within the one-stop group can change with the seed range (see Phase 9: 100, 200 and 1000 scenarios gave different rank-1 one-stops at Monza 2024). The real-strategy gaps of 2.0–6.6 s are larger than that.
- **Penalties** are not in the lap data (MAG and RIC 2024, RUS, HAM and SAR 2023: 5–15 s). The official order includes them, the real times do not.
- **Data:** OpenF1 has no sector times or pit-lane times, so `PitInTime` / `PitOutTime` mark the lap only, and `IsAccurate` is True for every timed lap. Lap 1 is timed about 0.4 s longer than in FastF1 (absorbed by the start model).
