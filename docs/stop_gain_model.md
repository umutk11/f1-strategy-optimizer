# Stop-gain terms in the pit decision model (V2 reactions, Task 3)

Can the pit hazard (`src/pit_decision.py`) use the stop gain (`src/stop_gain.py`) of each car each lap? The terms below were compared out of sample against the Phase 7c model. Read per feature, as spec section 7 states it, one term passes the acceptance rule and is adopted: the SC / VSC call-lap gain `sc_gain` (`FEATURE_GROUPS["stop gain"]`, saved in `config/pit_decision_model.json`).

Run: `python -m src.pit_decision` (it fits and saves the model, prints every table below and lists the terms that pass on their own; about 17 min, 14 of them for the comparison).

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
| **+ SC / VSC call-lap gain (adopted)** | 21 | **0.09963** | **0.09212** | **0.09207** | **0.09312** | **+14.1 (11.3)** | **+5.0 (4.8)** | **+15.1 (11.0)** |
| + all (opportunity, threat, cover, overcut, SC gain) | 25 | 0.09950 | 0.09207 | 0.09186 | 0.09301 | +16.2 (13.1) | +9.9 (8.8) | +17.5 (10.7) |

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
| **+ SC / VSC call-lap gain** | 42.7 / 45.9 / 11.4 | 0.212 / 0.296 / 0.397 | 9.49 / 4.32 | **59.6** / 16.3 / 24.1 | yes |
| + all | 43.8 / 45.0 / 11.2 | 0.212 / 0.302 / 0.408 | 9.54 / 4.24 | 61.0 / 15.6 / 23.4 | yes |
| Real | 40.6 / 48.8 / 8.8 (+1.8% no stop) | 0.19 / 0.28 / 0.39 | 10.4 / 3.9 | 72 / 9 / 20 | |

Noise allowed against Phase 7c: stop shares ±3 points, first-stop quantiles ±0.02, SC / VSC shares ±1.5 points. The SC call-lap share must also be at least 58%. No set moves any row by more than half its allowance.

## Decision

The acceptance rule of spec section 7 is read **per feature**: "a stop-gain feature is kept only if" it improves the held-out race log-likelihood in 5-fold and in both cross-season splits, and the replay stays within noise. A term is therefore judged by the set that adds it alone to the Phase 7c model (`adopted_stop_gain_terms`).

**Adopted: `sc_gain` only** (`FEATURE_GROUPS["stop gain"] = ["sc_gain"]`). It is the only term that passes on its own: +14.1 (11.3), +5.0 (4.8) and +15.1 (11.0). The pass is **marginal**:

- the gains are 1.0–1.4 SE;
- the three splits come from the same 41 races, so they are not independent;
- the per-feature reading of the rule was settled after the results were seen.

The other terms were dropped:

- **`undercut_opportunity`, `undercut_threat`, `overcut`** each lose in at least one split when added alone. The undercut terms gain in 5-fold but not with 2024 held out (`opportunity`) or with 2023 held out (`threat`). `overcut` has a coefficient of about 0.
- **`cover_threat`** loses in 5-fold added alone (−4.3) and badly in place of "car behind pitted" (−35.7). "Car behind pitted last lap" covers more than undercut threats: shared timing and pit windows count too.
- **The "+ all" set** passes as a whole and scores a little better than `sc_gain` alone (+16.2 / +9.9 / +17.5). Fitted on all races, its extra terms come out as noise (`cover_threat` OR 0.95, `overcut` 1.00) or confounded. `undercut_opportunity` was 0.81 per s: a car with an undercut opportunity on the car ahead is itself on the fresher set, which `life` only partly captures, so its lower stop rate is tyre age, not a reaction. Keeping them would add terms the data does not support.
- These terms stay in `TERMS`, so the comparison can be repeated and model files that use them still load. The target's reactive policy (Task 5) uses the stop gain directly, not these coefficients.

Fitted on all 41 races (`config/pit_decision_model.json`):

| Term | Coefficient | Odds ratio | Phase 7c |
|---|---|---|---|
| `sc_gain` (per s) | +0.263 | 1.30 | — |
| `sc_lap_1` | +1.201 | 3.32 | 3.432 (×31) |
| `sc_lap_1_x_life` | +1.237 | 3.44 | 0.981 (×2.7) |
| `sc_lap_2+` | +1.487 | 4.42 | 1.453 (×4.3) |

`sc_gain` is largely collinear with `sc_lap_1`: on a call lap the stop gain is mostly the pit-loss saving, 7.7 s on average on SC call laps and 4.4 s on VSC call laps (model rows, gain clipped at 0). The total SC call-lap log-odds is therefore about the same as in Phase 7c. At `life` 1 it is 1.20 + 1.24 + 0.263 × 7.7 ≈ 4.5, against 3.43 + 0.98 ≈ 4.4. The ×31 → ×3.3 drop of `sc_lap_1` alone is not a weaker SC effect; the effect moved into `sc_gain`. What `sc_gain` adds is that the call-lap effect now scales with the circuit's pit loss and the car's tyre gain instead of being one constant. A caller that does not feed `neutralised_gain_s` would lose most of the call-lap effect, so a missing input raises an error (see Compatibility). Held-out race log-likelihood per lap with the saved terms (in-sample compound table in the features): 5-fold 0.09218, 2023 → 2024 0.09209, 2024 → 2023 0.09311 (Phase 7c: 0.09243 / 0.09228 / 0.09383). Per-lap CV log-loss: 0.1007 → 0.0999. In the group ablation, stop gain is worth +0.76 ×1000.

**Replay check of the saved model** (`python -m src.pit_decision`, 37 held-out races, 100 draws):

| | 1 / 2 / 3+ stops % | First stop p25 / median / p75 | SC / VSC stops % | SC stops on SC lap 1 / 2 / 3+ % |
|---|---|---|---|---|
| Phase 7c | 43.5 / 45.5 / 11.0 | 0.21 / 0.30 / 0.40 | 9.6 / 4.4 | 58.1 / 17.1 / 24.8 |
| **`sc_gain` (saved)** | 42.9 / 45.6 / 11.4 | 0.21 / 0.30 / 0.40 | 9.6 / 4.2 | **59.8** / 15.9 / 24.4 |
| Real | 40.6 / 48.8 / 8.8 (+1.8% no stop) | 0.19 / 0.28 / 0.39 | 10.4 / 3.9 | 72 / 9 / 20 |

**Monza.**
- Monza 2023: 65.5 / 30.8%, 1.38 mean stops (real 67 / 33%, 1.33).
- Monza 2024: 63.8 / 32.7%, 1.40 (real 47 / 47%, 1.58).

The Monza numbers are as before this task:

- The README's Monza rows give the Real value in their last cell (Monza 2024: 47 / 47%, 1.58; Monza 2023: 67 / 33%, 1.33). They have no Phase 7c cell.
- The code at 517dc1c (Phase 7c) gives 62.3 / 34.3%, 1.41 for Monza 2024 in this check, close to the README's Phase 5b value (64 / 33%, 1.40).
- Monza 2024 has no SC or VSC lap, so `sc_gain` is 0 there. Over 6 seeds with the same fold model, Phase 7c and `sc_gain` both give 60–67% one-stop (means 1.39 and 1.39).
- The gap to the real 47 / 47% is the known Monza 2024 tyre-life case (README "Why Monza 2024 is still off"), not this change.

Monza is evaluation only, and no term was chosen by it.

## In the full race simulator (V2 Tasks 4–6)

The race simulator feeds the stop gain to every model-driven car each lap (`race_simulator.pit_features`), so the saved model runs with `sc_gain` there too. `python -m src.race_simulator` (Monza 2024, 200 seeded races, the README validation table):

| 200 races, Monza 2024 | V1 (Phase 7c model, per-car streams) | **V2 (`sc_gain`)** | Real |
|---|---|---|---|
| SC stops at the end of the call lap | 69.2% | **73.6%** | 73.7% (2023–24 dry) |
| Stops under SC / VSC, all stops | 13.6 / 2.3% | **15.0 / 2.2%** | 10.4 / 3.9% (37 races, pit model check) |

The V1 column is the code before V2 (489325c), the run quoted in the README's Strategy Optimiser section, "Common random numbers".

- The call-lap share now matches the data.
- **Known gap: too many stops under SC overall** (15.0% against 13.6% before and 10.4% real). The extra stops all come on the call lap.
- **Calibration note.** The term is linear in the gain, and it is too steep at a high gain. At Monza the call-lap gain is about 9.5 s, above the 7.7 s average of the SC call laps in the model rows. On the call-lap rows in the top quartile of `sc_gain`, the observed stop share is 41% against 57% predicted. A capped or a log form of the gain was not tried: it would be a new candidate term, and it would have to pass the acceptance rule again (5-fold, both cross-season splits and the replay check). Monza outcomes must not choose it. V4 tried them; none passes (see "V4: SC call-lap gain shape" below).

**Definition differences between the dataset and the simulator.** They are small, and they are left as they are:

- **VSC pit loss on the last VSC lap.** The simulator charges a stop at the end of a VSC's last lap the full green loss (factor 1.0, `race_simulator.stop_loss_factor`), because its out-lap is green. The dataset (`stop_gain_data.add_pit_loss`) applies the VSC factor 0.795 to every VSC lap, including the last one. The neutralised gain is therefore higher in the dataset on those rows.
- **Same-lap rule.** The dataset counts a neighbour as on the same lap if its gap is below my own previous lap time, else the field's median lap (`stop_gain_data.lap_reference`). The simulator compares the gap with the front car's last lap (`race_simulator.neighbour`). The two differ only for a gap near one lap time.
- **Melbourne 2023** has no identified pace (see Features in the dataset), so all its rows have a stop gain of 0, including `sc_gain` on its call laps. The model sees them as call laps with no gain.

## Compatibility

- **Old model files.** A model file without stop-gain terms loads and predicts on a state without the new keys. `test_old_model_file_still_predicts` loads the committed Phase 7c model (`tests/fixtures/pit_decision_model_phase7c.json`, the file at 517dc1c); `test_phase_7c_model_still_predicts` refits the Phase 7c terms.
- **A model with a stop-gain term needs its input.** `pit_probability` (via `design_matrix`) raises `KeyError("model uses sc_gain; pass neutralised_gain_s")` when the state lacks it (`STOP_GAIN_INPUTS`). A missing input must not read as 0: the call-lap effect would vanish without notice. The race simulator therefore has to feed `neutralised_gain_s` in `pit_features` (V2 Task 4) before it can run the saved model.

## V4: SC call-lap gain shape

Is the linear `sc_gain` too steep at a high gain? In the full race simulator 14.2% of the stops fall under SC against 10.4% real, and at Monza the call-lap gain is about 9.5 s. Four less steep shapes were compared against the saved V3 model (V2 + the three adopted rejoin terms, 24 terms) with the V3 protocol (V4 spec section 3.2). The caps were fixed before the run, around the mean VSC (4.4 s) and SC (7.7 s) call-lap gains (model rows, gain clipped at 0; the medians are 5.1 and 8.5 s, and the spec's "median" refers to these means); they were not searched.

| Term | Definition (0 off an SC / VSC call lap) | Used |
|---|---|---|
| `sc_gain_log` | log1p(max(neutralised_gain_s, 0)) | in place of `sc_gain` |
| `sc_gain_cap4`, `sc_gain_cap6` | min(max(neutralised_gain_s, 0), 4 or 6 s) | in place of `sc_gain` |
| `sc_gain_sq` | max(neutralised_gain_s, 0)² / 10 | added to `sc_gain` |

Run: `python -m src.pit_decision --sc-gain` (only this comparison, `sc_gain_term_comparison`; it writes no model file; about 4 min). The default `python -m src.pit_decision` is unchanged.

### Comparison

Same columns as above; the gain is against V3, summed over the held-out races, SE in brackets.

| Terms | n | CV log-loss | 5-fold | 2023 → 2024 | 2024 → 2023 | Gain 5-fold | Gain 23 → 24 | Gain 24 → 23 |
|---|---|---|---|---|---|---|---|---|
| V3 (current) | 24 | 0.09980 | 0.09155 | 0.09101 | 0.09244 | 0 | 0 | 0 |
| log1p gain | 24 | 0.09941 | 0.09133 | 0.09099 | 0.09247 | +9.9 (6.5) | +0.5 (3.5) | −0.7 (2.0) |
| gain capped at 4 s | 24 | 0.09947 | 0.09146 | 0.09073 | 0.09276 | +4.0 (9.3) | +6.4 (5.4) | −6.9 (5.1) |
| gain capped at 6 s | 24 | 0.09950 | 0.09150 | 0.09073 | 0.09256 | +2.5 (9.2) | +6.5 (5.0) | −2.5 (5.2) |
| + gain squared / 10 | 25 | 0.09993 | 0.09202 | 0.09085 | 0.09295 | −20.8 (26.4) | +3.8 (2.4) | −10.9 (15.6) |

### Replay check (`simulate_driver`, 37 held-out races, 5-fold models, 100 draws, one seed for every set)

| Terms | 1 / 2 / 3+ stops % | First stop p25 / median / p75 | SC / VSC stops % | SC stops on SC lap 1 / 2 / 3+ % | Within noise (vs real) |
|---|---|---|---|---|---|
| V3 (current) | 42.5 / 47.0 / 10.5 | 0.211 / 0.295 / 0.397 | 9.22 / 4.25 | 63.4 / 15.9 / 20.7 | (reference) |
| log1p gain | 42.5 / 46.8 / 10.6 | 0.211 / 0.294 / 0.397 | 9.51 / 4.24 | 61.4 / 16.1 / 22.4 | yes |
| gain capped at 4 s | 42.8 / 46.4 / 10.8 | 0.211 / 0.295 / 0.397 | 9.59 / 4.27 | 61.2 / 16.5 / 22.3 | yes |
| gain capped at 6 s | 43.2 / 46.5 / 10.3 | 0.211 / 0.295 / 0.400 | 9.56 / 4.08 | 60.7 / 17.0 / 22.3 | yes |
| + gain squared / 10 | 42.6 / 46.8 / 10.6 | 0.211 / 0.294 / 0.397 | 9.50 / 3.88 | **55.0** / 20.3 / 24.7 | **no** (call-lap share < 58%) |
| Real | 40.6 / 48.8 / 8.8 (+1.8% no stop) | 0.194 / 0.275 / 0.394 | 10.36 / 3.94 | 71.7 / 8.9 / 19.5 | |

### Call-lap calibration (diagnostic, not part of the rule)

Per-lap CV predictions (held-out race at `u` = 0, in-sample compound table) on the 598 SC and VSC call-lap rows, by quartile of the linear gain (edges 4.7 / 6.3 / 8.6 s). Stop share in %:

| Terms | All obs / pred | Q1 | Q2 | Q3 | Q4 (gain > 8.6 s) |
|---|---|---|---|---|---|
| V3 (current) | 20.9 / 22.1 | 3.8 / 7.3 | 14.3 / 11.4 | 32.0 / 24.9 | 34.2 / 45.0 |
| log1p gain | 20.9 / 22.7 | 3.8 / 7.7 | 14.3 / 13.3 | 32.0 / 26.4 | 34.2 / 43.6 |
| gain capped at 4 s | 20.9 / 22.9 | 3.8 / 8.7 | 14.3 / 14.4 | 32.0 / 26.8 | 34.2 / 42.1 |
| gain capped at 6 s | 20.9 / 22.7 | 3.8 / 7.8 | 14.3 / 13.4 | 32.0 / 27.5 | 34.2 / 42.3 |
| + gain squared / 10 | 20.9 / 20.8 | 3.8 / 8.0 | 14.3 / 14.1 | 32.0 / 26.8 | 34.2 / 34.7 |

The top-quartile overprediction is there out of sample too (45 against 34%). The log and cap shapes cut it only a little (42–44%), because the call-lap indicators `sc_lap_1` / `sc_lap_1_x_life` and the VSC terms carry most of the call-lap effect. The squared term fits the top quartile with a negative coefficient that bends the curve down (all 41 races: `sc_gain` +0.556, `sc_gain_sq` −0.302 per s²/10, so the call-lap log-odds from the gain peak near 9 s), but it loses the race log-likelihood and the replay (below). Fitted on all races, the other shapes: `sc_gain_log` +1.201, `sc_gain_cap4` +0.591, `sc_gain_cap6` +0.400 (V3 `sc_gain` +0.274). The 41 / 57% of the calibration note above was measured on a different row set and with another fit; this table is the held-out one and is the one to compare across shapes.

### Decision (`chosen_sc_gain_candidate`)

Rule (V4 spec section 3.2 = V3 spec section 7): the held-out race log-likelihood improves in 5-fold **and** both cross-season splits against V3, **and** the replay stays within real-data noise; among the accepted sets the largest 5-fold gain, ties within one SE to the simpler term (log1p, then cap, then square).

**None is accepted; `sc_gain` stays** (`FEATURE_GROUPS` and `config/pit_decision_model.json` unchanged).

- **log1p** has the best 5-fold gain (+9.9, 1.5 SE) and the best CV log-loss, but loses with 2023 held out (−0.7 (2.0)) and is flat with 2024 held out (+0.5 (3.5)). It is the closest to passing; its failure is a sign change well inside one SE, so the honest reading is "no detectable difference from linear", not "worse".
- **Caps at 4 s and 6 s** gain in 2023 → 2024 (+6.4, +6.5) and lose in 2024 → 2023 (−6.9, −2.5): the two seasons disagree about the shape; the 5-fold gains are below 0.5 SE.
- **+ square** loses in 5-fold and 2024 → 2023 and fails the replay: the SC call-lap share falls to 55.0%, below the 58% floor, with more stops moved to SC laps 2 and 3+.

Caveats:

- All gains are small against their SE (at most about 1.6 SE). The three splits use the same 41 races, so they are not independent evidence; a pass or a fail by one split is weak either way.
- The replay check (real race, real track status) does **not** show the simulator's excess: V3 gives 9.2% of stops under SC against 10.4% real, and the less steep shapes move it a little *up* (9.5–9.6%). The 14.2% in the full race simulator is therefore not a misfit of the call-lap gain to the data. It more likely comes from what the simulator feeds the model (its gain distribution, e.g. ≈ 9.5 s at Monza, its SC frequency and timing, the call-lap pit loss), which this comparison cannot change. That is left to the simulator calibration (V4 Tasks 3–4).
- Monza was not used to choose anything; the caps were fixed before the run.
- The comparison ran while another agent edited simulator hot paths under a "results must not change" rule; it reads `src/stop_gain.py` and `src/rejoin.py`, so it relies on that rule. The V3 row reproduces the saved V3 numbers in `docs/rejoin_model.md` (5-fold 0.09155, replay 42.5 / 47.0 / 10.5, 63.4% call-lap share).

The four terms stay in `TERMS` and `STOP_GAIN_TERMS` (a model using one needs `neutralised_gain_s`, like `sc_gain`), so the comparison can be repeated.
