# Stop-gain terms in the pit decision model (V2 reactions, Task 3)

Can the pit hazard (`src/pit_decision.py`) use the stop gain (`src/stop_gain.py`) of each car each lap? The terms below were compared out of sample against the Phase 7c model. One set passes the acceptance rule of the spec (section 7) and is adopted: `FEATURE_GROUPS["stop gain"]`, saved in `config/pit_decision_model.json`.

Run: `python -m src.pit_decision` (it fits and saves the model and prints every table below; about 17 min, 14 of them for the comparison).

## Features in the dataset (`src/stop_gain_data.py`)

`add_stop_gain(laps)` computes the stop gain for every lap row of the pit dataset. The pit decision for the stop at the end of lap N reads the state at the start of lap N:

- **Neighbours** are the cars directly ahead and behind in the start-of-lap order of lap N (`pit_data.add_gaps`), and only same-lap cars count. A car ahead that started lap N at least one lap time earlier has lapped me. A car behind that far back is a lap down. Both give `*_same_lap = False`, so the stop gain is 0. The lap time used is my own previous lap, or else the field's median on that lap. Nobody ahead (the leader) or nobody behind (the last car) also gives 0, never NaN.
- **Pace** comes from a fit per race on its clean-air laps (`overtake_data.fit_race_pace`), as the spec decided. It stands in for what a team knows from practice. It uses the race's own laps, a documented limitation, but no future gap, position or decision.
  - The fit was built to predict laps. The stop gain uses its parts (driver offset, compound offset, degradation), which are only meaningful when they are identified.
  - A compound that only one driver ran is left out, because its offset is that driver's (Yas Marina 2024 Soft: +44.8 s).
  - A race whose design is still rank-deficient gets no pace and a stop gain of 0. That is Melbourne 2023: after its red flags every car changed tyres on the same laps, so tyre age moves with the lap number and the fit gave −3.96 s/lap degradation against +3.90 s/lap fuel slope.
  - Two wet races are also rank-deficient (Zandvoort 2023, Montreal 2024), but they are not in the model rows.
  - The test is `stop_gain_data.identified_laps`: matrix rank against the number of columns. It is not a tuned threshold.
- **Pit loss.** `green_pit_loss_s` is `circuit_pit_lane_s`, the value the pit model already uses. `stop_pit_loss_s` is that value times the lap's SC / VSC factor: 0.636 / 0.795, the `pit_decision.pit_loss_by_status` ratios stored in `config/safety_car_model.json` and used by the simulator. The model term `pit_loss_s` (`free_stop`) stays the green value.
- **New compounds** come from `pit_decision.expected_next_compound`: the highest-weight option of `choose_compound`, with no draw and the real next compound never read. The compound table counts the real next compounds of its races, so the comparison recomputes the features with the table of the training races of each split (`stop_gain_splits`). With the full-data table, 2–6 cells per split pick another compound.
- **`rejoin_gap_s`**: start-of-lap times from the gap chain. A stop rejoins `stop_pit_loss_s` later, behind the last car that started less than that after me (`rejoin_gaps`). It is NaN when no car is in reach. Lapped cars further back on the road are left out.
- **`threat_behind_lag1_s`**: the car behind's undercut threat on my previous lap, for the cover term. On the lap after its stop, the lap's own threat no longer sees that stop.

Model rows (44,460 laps), quantiles 1 / 50 / 99%: undercut margin −34 / −1.9 / +4.2 s, threat −34 / −1.9 / +4.2 s, overcut −30 / −2.8 / +17.6 s, neutralised gain −22 / +0.6 / +9.2 s. A car is pitting on 4.6% of the laps where the threat from behind is > 0, against 2.4% otherwise. When the undercut margin ahead is > 0 the rate is 1.7% against 3.0%: such a car is itself on the fresher set.

## Terms tried

| Term | Definition |
|---|---|
| `undercut_opportunity` | max(undercut_margin_ahead_s, 0) |
| `undercut_threat` | max(undercut_threat_behind_s, 0) |
| `undercut_opportunity_x_life`, `undercut_threat_x_life` | the same × min(life, 1.5) |
| `undercut_open`, `threat_open` | margin > 0, threat > 0 (indicators) |
| `cover_threat` | car behind pitted last lap × (its threat on that lap > 0) |
| `overcut` | max(overcut_value_s, 0) |
| `sc_gain` | max(neutralised_gain_s, 0) on an SC or VSC call lap (`neutral_lap_count` 1) |

## Comparison (`stop_gain_term_comparison`)

Held-out race log-likelihood per lap (minus, lower is better), with the race tyre life integrated out. The gain is the race log-likelihood against Phase 7c, summed over the held-out races, with the standard error of the race-level paired difference in brackets. CV log-loss is the per-lap held-out score at `u` = 0.

| Terms | n | CV log-loss | 5-fold | 2023 → 2024 | 2024 → 2023 | Gain 5-fold | Gain 23 → 24 | Gain 24 → 23 |
|---|---|---|---|---|---|---|---|---|
| Phase 7c (current) | 20 | 0.10068 | 0.09243 | 0.09228 | 0.09383 | 0 | 0 | 0 |
| + undercut opportunity | 21 | 0.10009 | 0.09233 | 0.09254 | 0.09390 | +4.7 (4.4) | −5.9 (4.4) | −1.6 (5.7) |
| + undercut threat | 21 | 0.10102 | 0.09234 | 0.09235 | 0.09371 | +4.2 (5.9) | −1.4 (7.9) | +2.5 (1.8) |
| + opportunity, threat | 22 | 0.10055 | 0.09221 | 0.09220 | 0.09383 | +10.0 (7.8) | +1.9 (7.8) | −0.1 (7.1) |
| + open, threat open (> 0) | 22 | 0.10034 | 0.09225 | 0.09210 | 0.09387 | +8.3 (7.5) | +4.2 (6.4) | −0.9 (4.9) |
| + opportunity, threat (× life) | 24 | 0.10049 | 0.09217 | 0.09247 | 0.09371 | +11.6 (10.1) | −4.4 (9.3) | +2.6 (6.7) |
| cover threat for car-behind-pitted | 20 | 0.10179 | 0.09324 | 0.09363 | 0.09456 | −35.7 (12.4) | −31.2 (7.6) | −15.6 (11.9) |
| + cover threat | 21 | 0.10071 | 0.09253 | 0.09243 | 0.09370 | −4.3 (4.7) | −3.5 (1.4) | +2.8 (2.3) |
| + overcut | 21 | 0.10055 | 0.09242 | 0.09235 | 0.09385 | +0.5 (1.7) | −1.4 (0.6) | −0.5 (1.2) |
| + SC / VSC call-lap gain | 21 | 0.09963 | 0.09212 | 0.09207 | 0.09312 | +14.1 (11.3) | +5.0 (4.8) | +15.1 (11.0) |
| **+ all (opportunity, threat, cover, overcut, SC gain)** | 25 | **0.09950** | **0.09207** | **0.09186** | **0.09301** | **+16.2 (13.1)** | **+9.9 (8.8)** | **+17.5 (10.7)** |

### Replay check (`simulate_driver`, 37 held-out races, 5-fold models, 100 draws, one seed for every set)

The replay computes the stop gain from the replayed tyres and stops (own compound, tyre life, compounds used, the expected new compound of the fold's model) against the real neighbours and gaps. `cover_threat` uses the replayed threat of the previous lap.

| Terms | 1 / 2 / 3+ stops % | First stop p25 / median / p75 | SC / VSC stops % | SC stops on SC lap 1 / 2 / 3+ % | Within noise |
|---|---|---|---|---|---|
| Phase 7c (current) | 43.5 / 45.5 / 11.0 | 0.212 / 0.300 / 0.403 | 9.60 / 4.40 | 58.1 / 17.1 / 24.8 | (reference) |
| + undercut opportunity | 43.5 / 45.3 / 11.2 | 0.212 / 0.300 / 0.404 | 9.38 / 4.44 | 58.3 / 16.9 / 24.8 | yes |
| + undercut threat | 43.9 / 45.0 / 11.2 | 0.211 / 0.300 / 0.403 | 9.36 / 4.48 | 59.0 / 17.1 / 23.9 | yes |
| + opportunity, threat | 43.2 / 45.8 / 11.0 | 0.212 / 0.300 / 0.403 | 9.27 / 4.47 | 59.7 / 16.7 / 23.6 | yes |
| + open, threat open (> 0) | 43.5 / 45.2 / 11.2 | 0.211 / 0.300 / 0.403 | 9.38 / 4.47 | 59.2 / 16.4 / 24.4 | yes |
| + opportunity, threat (× life) | 43.7 / 45.0 / 11.3 | 0.212 / 0.302 / 0.408 | 9.37 / 4.38 | 58.6 / 17.1 / 24.3 | yes |
| cover threat for car-behind-pitted | 42.7 / 45.8 / 11.5 | 0.211 / 0.295 / 0.397 | 9.23 / 4.29 | 59.5 / 14.1 / 26.3 | yes |
| + cover threat | 43.4 / 45.4 / 11.2 | 0.211 / 0.298 / 0.403 | 9.13 / 4.47 | 60.3 / 16.2 / 23.6 | yes |
| + overcut | 43.0 / 45.5 / 11.6 | 0.211 / 0.296 / 0.397 | 9.31 / 4.41 | 58.3 / 16.9 / 24.8 | yes |
| + SC / VSC call-lap gain | 42.7 / 45.9 / 11.4 | 0.212 / 0.296 / 0.397 | 9.49 / 4.32 | 59.6 / 16.3 / 24.1 | yes |
| **+ all** | 43.8 / 45.0 / 11.2 | 0.212 / 0.302 / 0.408 | 9.54 / 4.24 | **61.0** / 15.6 / 23.4 | yes |
| Real | 40.6 / 48.8 / 8.8 (+1.8% no stop) | 0.19 / 0.28 / 0.39 | 10.4 / 3.9 | 72 / 9 / 20 | |

Noise allowed against Phase 7c: stop shares ±3 points, first-stop quantiles ±0.02, SC / VSC shares ±1.5 points. The SC call-lap share must also be at least 58%. No set moves any row by more than half its allowance.

## Decision

The acceptance rule requires a gain in all three held-out splits and a replay within noise.

- **Passing:** `+ SC / VSC call-lap gain` and `+ all`. All the other sets lose in at least one split. The undercut terms gain in 5-fold but not with 2024 held out, or not with 2023 held out. The overcut term has a coefficient of about 0.
- **Not passing: cover threat in place of "car behind pitted".** It loses 35.7 race log-likelihood. "Car behind pitted last lap" covers more than undercut threats: shared timing and pit windows count too.
- **Adopted: `+ all`.** It has the best held-out race log-likelihood of the passing sets, as the rule says. It also beats `sc_gain` alone in each of the three splits (0.09207 / 0.09186 / 0.09301 against 0.09212 / 0.09207 / 0.09312).
- **Most of the gain is the SC term.** The race-level SEs are large (the gains are 1.2–1.6 SE), because SC laps fall in few races.

Fitted on all 41 races (`config/pit_decision_model.json`):

| Term | Coefficient | Odds ratio |
|---|---|---|
| `undercut_opportunity` (per s) | −0.211 | 0.81 |
| `undercut_threat` (per s) | +0.103 | 1.11 |
| `cover_threat` | −0.049 | 0.95 |
| `overcut` (per s) | +0.004 | 1.00 |
| `sc_gain` (per s) | +0.264 | 1.30 |

- **`sc_gain`** gives a typical SC call-lap stop gain of 8–9 s (most of it the pit-loss saving at 0.64×) and odds of about ×10. Together with the SC call-lap terms (`sc_lap_1` ×3.2, ×3.8 per unit of life; before: ×31, ×2.7), the call-lap effect now scales with the circuit's pit loss and the car's tyre gain. The share of SC stops on the call lap rises from 58% to 61% in the replay (real: 72%).
- **A threat from behind** raises the odds ×1.11 per second the car behind would gain by an undercut. "Car behind pitted last lap" stays at ×3.2. With it in the model, the cover term adds nothing.
- **An undercut opportunity on the car ahead lowers the odds** (×0.81 per s). A car with an opportunity runs the fresher set, which `life` only partly captures, so this is not a measured "undercut reflex". The target's undercut rule (Task 5) does not depend on this sign.

Other held-out scores with the adopted model: per-lap CV log-loss 0.1007 → 0.0996. In the group ablation, stop gain is worth +1.08 ×1000. Held-out race log-likelihood per lap (in-sample compound table): 5-fold 0.09204, 2023 → 2024 0.09184, 2024 → 2023 0.09303.

**Replay check of the saved model** (`python -m src.pit_decision`, 37 held-out races, 100 draws): 43.5 / 45.4 / 11.2% stops, first stop 0.21 / 0.30 / 0.41, SC / VSC stops 9.6 / 4.3%, SC lap 1 / 2 / 3+ 61 / 15 / 24%.
- Monza 2023: 66 / 32%, 1.37 mean stops (real 67 / 33%, 1.33).
- Monza 2024: 65 / 31%, 1.38 (real 47 / 47%, 1.58; Phase 7c 47 / 47%, 1.58). Single races move a lot between runs: 19 drivers share a few race tyre-life draws. Monza is evaluation only, and no term was chosen by it.

## Compatibility

- **Old model files.** A model file without stop-gain terms (Phase 7c, 7b) loads and predicts on a state without the new keys (`test_old_model_file_still_predicts`, `test_phase_7c_model_still_predicts`).
- **States without the stop-gain inputs.** A state missing them reads as no opportunity, threat or SC gain (0; `pit_decision.stop_gain_input`). The race simulator does not compute them yet (Task 4), so until then its cars use the refitted model with those terms at 0.
