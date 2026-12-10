# Rejoin-projection terms in the pit decision model (V3 track position, Task 3)

Can the pit hazard (`src/pit_decision.py`) use the rejoin projection (`src/rejoin.py`) of each car on each lap? Five candidate terms were compared out of sample against the V2 model (Phase 7c + `sc_gain`) with the V2 protocol (`docs/stop_gain_model.md`). The replay check was judged against the real data (V3 spec §7). Read per feature, three terms pass and are adopted: `rejoin_positions_lost`, `rejoin_traffic_cost_s` and `rejoin_clear_air` (`FEATURE_GROUPS["rejoin"]`, saved in `config/pit_decision_model.json`).

Run: `python -m src.pit_decision`. It fits and saves the model, then prints every table below, including the V2 tables. It takes about 30 min, 10 of them for the rejoin comparison.

## Before the features: the rejoin fix (wave-1 review)

- **Stopping car.** In `project_rejoin`, a stopping car that is held up now calls `follow_loss(..., rejoining=lap <= REJOIN_FOLLOW_LAPS)`. Every horizon lap (3) falls within the 5 laps after the out-lap, so the rejoin term (`rejoin_pace_share` −0.239, `docs/traffic_calibration.md`) always applies.
- **Field cars.** `project_rejoin(..., rejoining=None)` takes an optional per-car array for the field's own follow losses. None means no car is rejoining.
- **Circuit factor.** Every caller passes the real circuit's overtake factor:
  - the dataset uses `overtake_model.circuit_overtake_factor(model, circuit)`;
  - the simulator uses `setup.circuit["overtake_factor"]`.
- **Effect on the model rows** (44,460 laps, the projected traffic cost of a stop now):

| | Mean (s) | Mean where > 0 | p90 | p99 | Share > 0 |
|---|---|---|---|---|---|
| Wave 1 (no rejoin term) | 0.777 | 1.797 | 2.605 | 5.664 | 43.4% |
| With the fix (stopping car and field) | **0.709** | **1.646** | **2.221** | 6.526 | 43.3% |

- **What moved.** Behind a slower car, a car on a fresh set now loses less, and 39% of the rows change. The p99 rises because the order floor can bind on a later lap. A car that is held up less on lap 1 of the horizon can meet the next car closer.
- **Tests.** `tests/test_rejoin.py::test_rejoin_pace_share_applies_to_the_stopping_car_and_rejoining_field_cars` uses params with `rejoin_pace_share`.

## Features in the dataset (`src/rejoin_data.py`)

`add_rejoin_state(laps, contexts)` projects every car of every race lap, as if it stopped at the end of that lap. Only the start-of-lap state of lap N is used, as for the stop gain:

- **Field.** Each car's start-of-lap time comes from the gap chain (`stop_gain_data.start_times`).
  - A car is on the lead lap when it started lap N less than the field's median previous lap after the leader.
  - A car on its out-lap (`pit_out_lap`) is in the pit lane.
  - A car is rejoining when its laps since its own out-lap (`stint_lap − 1` in a later stint) fall in 1–5 on the horizon's middle lap.
  - Lap 1 starts from the grid: there is no projection, and the features are 0 / False. A lap-1 stop is blocked anyway.
- **Pace.** The pace comes from the per-race clean-air fit (`race_contexts`).
  - A car's expected lap is driver + compound offset + degradation × (tyre life + 3), where +3 is the horizon's middle lap, N+3.
  - The stopping car's lap on the new set is driver + offset + degradation × 3 + the mean fresh-tyre delta of set laps 2–4.
  - A race with no identified fit (Melbourne 2023) has equal pace for every car.
  - An unknown driver gets the median driver. A car with no known set runs at the field's median pace.
- **Pit loss.** `stop_pit_loss_s`, with the lap's SC / VSC factor.
- **Neutral laps in the horizon.** On an SC or VSC lap, this is the expected number of horizon laps still neutral. It comes from the fitted duration distribution (`config/safety_car_model.json`), given that the period has already lasted `neutral_lap_count` laps, rounded to whole laps. On an SC call lap it is 2, on SC lap 3 it is 0, and a VSC gives 0.
- **New compound.** It is the pit model's expected next compound, which depends on the compound table of the training races (`stop_gain_splits`). The traffic cost is therefore stored per dry compound (`rejoin_traffic_cost_<C>_s`), and `refresh_stop_gain` picks it for each split (`add_rejoin_features`).

| Term | Definition |
|---|---|
| `rejoin_positions_lost` | projected position after the stop − start-of-lap position (rivals only: lead-lap order, no cars in the pit lane) |
| `rejoin_traffic_cost_s` | `traffic_cost_s`: the follow loss minus the tow over the 3 laps after the out-lap (< 0 = net gain) |
| `rejoin_drs_train` | the holder directly ahead at the rejoin is within 2.5 s and is itself within 1 s of its own holder |
| `rejoin_clear_air` | nobody on the road within 2.5 s ahead at the rejoin |
| `undercut_projected_ahead` | `undercut_margin_ahead_s` + its one-car `rejoin_cost_s` − `rejoin_traffic_cost_s` > 0, where stop_gain has a car ahead (same lap, known compounds) |

Model rows, mean / quantiles 1 / 50 / 99%:

- positions lost: 4.9 / 0 / 4 / 17;
- traffic cost: 0.71 / −0.05 / 0 / 6.5 s;
- DRS train: 3.5% of rows;
- clear air: 72.5%;
- undercut projected ahead: 13.1%.

The raw stop rate is 3.2% on DRS-train rows and 2.8% on other rows, and 2.7% / 3.1% with / without clear air. Raw rates are confounded with tyre age and race phase. The comparison below is the test.

## Comparison (`rejoin_term_comparison`)

The protocol is that of V2's `stop_gain_term_comparison`, with V2 as the reference:

- held-out race log-likelihood per lap (minus, lower is better), with the race tyre life integrated out;
- the gain over V2, summed over the held-out races, with the SE of the race-level paired difference in brackets;
- CV log-loss: the per-lap held-out score at `u` = 0.

| Terms | n | CV log-loss | 5-fold | 2023 → 2024 | 2024 → 2023 | Gain 5-fold | Gain 23 → 24 | Gain 24 → 23 |
|---|---|---|---|---|---|---|---|---|
| V2 (current) | 21 | 0.09963 | 0.09212 | 0.09207 | 0.09312 | 0 | 0 | 0 |
| **+ positions lost** | 22 | 0.09968 | 0.09184 | 0.09145 | 0.09300 | **+12.4 (16.6)** | **+14.4 (4.7)** | **+2.6 (16.4)** |
| **+ traffic cost** | 22 | 0.09967 | 0.09166 | 0.09142 | 0.09256 | **+20.1 (9.1)** | **+15.1 (5.4)** | **+12.0 (6.8)** |
| + DRS train | 22 | 0.09992 | 0.09200 | 0.09180 | 0.09344 | +5.0 (3.0) | +6.3 (2.8) | −6.9 (2.0) |
| **+ clear air** | 22 | 0.10006 | 0.09202 | 0.09174 | 0.09273 | **+4.5 (7.5)** | **+7.6 (5.0)** | **+8.4 (2.4)** |
| + undercut projected ahead | 22 | 0.09981 | 0.09220 | 0.09202 | 0.09318 | −3.5 (2.4) | +1.2 (2.6) | −1.2 (1.5) |
| + all five | 26 | 0.09950 | 0.09149 | 0.09100 | 0.09240 | +27.9 (16.5) | +24.7 (7.4) | +15.3 (14.4) |
| **+ adopted three (saved)** | 24 | 0.09980 | 0.09155 | 0.09101 | 0.09244 | **+25.0 (16.1)** | **+24.5 (7.4)** | **+14.5 (12.8)** |

### Replay check (`simulate_driver`, 37 held-out races, 5-fold models, 100 draws, one seed for every set)

The replay computes the terms from the replayed state (`rejoin_data.replay_rejoin`):

- the field, the gaps and the pit loss are those of the real start of the lap;
- the expected new compound comes from the replayed compound, the compounds used and the fold's compound table, and it picks the traffic cost;
- `undercut_projected_ahead` uses the replayed stop gain.

| Terms | 1 / 2 / 3+ stops % | First stop p25 / median / p75 | SC / VSC stops % | SC stops on SC lap 1 / 2 / 3+ % | Within noise (vs real) |
|---|---|---|---|---|---|
| V2 (current) | 42.7 / 45.9 / 11.4 | 0.212 / 0.296 / 0.397 | 9.49 / 4.32 | 59.6 / 16.3 / 24.1 | (reference) |
| + positions lost | 42.9 / 46.6 / 10.6 | 0.211 / 0.295 / 0.397 | 9.32 / 4.42 | 60.8 / 16.9 / 22.2 | yes |
| + traffic cost | 42.2 / 46.7 / 11.1 | 0.211 / 0.295 / 0.397 | 9.32 / 4.29 | 61.6 / 15.7 / 22.8 | yes |
| + DRS train | 42.5 / 46.1 / 11.4 | 0.211 / 0.298 / 0.397 | 9.63 / 4.42 | 60.6 / 16.0 / 23.4 | yes |
| + clear air | 42.3 / 46.3 / 11.4 | 0.208 / 0.294 / 0.397 | 9.43 / 4.23 | 63.4 / 15.1 / 21.5 | yes |
| + undercut projected ahead | 43.5 / 45.3 / 11.3 | 0.214 / 0.302 / 0.407 | 9.47 / 4.20 | 60.8 / 15.6 / 23.6 | yes |
| + all five | 42.5 / 46.9 / 10.6 | 0.211 / 0.295 / 0.397 | 9.14 / 4.35 | 63.9 / 15.6 / 20.4 | yes |
| **+ adopted three** | 42.5 / 47.0 / 10.5 | 0.211 / 0.295 / 0.397 | 9.22 / 4.25 | **63.4** / 15.9 / 20.7 | yes |
| Real | 40.6 / 48.8 / 8.8 (+1.8% no stop) | 0.194 / 0.275 / 0.394 | 10.36 / 3.94 | 71.7 / 8.9 / 19.5 | |

**Rule (V3 spec §7, `replay_within_real_noise`).** The real data is the reference. A row may move toward the real value freely. It fails only if it ends further from the real value than V2 is, by more than 3 points (stop shares), 0.02 (first-stop quantiles) or 1.5 points (SC / VSC shares). The SC call-lap share must also stay at 58% or more.

**Anti-goal rows of the adopted set** (distance from real: V2 → adopted; negative change = closer to real):

| Row | V2 | Adopted | Real | Change in distance | Allowed |
|---|---|---|---|---|---|
| 0 stops % | 0.0 | 0.0 | 1.8 | 0.00 | +3 |
| 1 stop % | 42.72 | 42.51 | 40.61 | −0.21 | +3 |
| 2 stops % | 45.86 | 46.96 | 48.79 | −1.10 | +3 |
| 3+ stops % | 11.42 | 10.53 | 8.79 | −0.89 | +3 |
| First stop p25 | 0.212 | 0.211 | 0.194 | −0.001 | +0.02 |
| First stop median | 0.296 | 0.295 | 0.275 | −0.001 | +0.02 |
| First stop p75 | 0.397 | 0.397 | 0.394 | 0.000 | +0.02 |
| Stops under SC % | 9.49 | 9.22 | 10.36 | **+0.27** | +1.5 |
| Stops under VSC % | 4.32 | 4.25 | 3.94 | −0.07 | +1.5 |
| SC call-lap share % | 59.6 | 63.4 | 71.7 | — | ≥ 58 |

Every row passes. Only the SC share moves away from real, by 0.27 points of the 1.5 allowed.

## Decision

The rule is read **per feature**, as in V2 (`adopted_rejoin_terms`). A term is kept only if the set that adds it alone to V2:

- improves the held-out race log-likelihood in 5-fold and in both cross-season splits;
- and passes the replay check against the real data.

**Adopted: `rejoin_positions_lost`, `rejoin_traffic_cost_s`, `rejoin_clear_air`.**

- **Traffic cost** is the clearest pass: +20.1 / +15.1 / +12.0, or 2.2 / 2.8 / 1.8 SE.
- **Positions lost** passes on the cross-season 2023 → 2024 split at 3.1 SE. Its 5-fold and 2024 → 2023 gains are below 1 SE (+12.4 (16.6), +2.6 (16.4)). It is a pass, but a weak one.
- **Clear air** passes at 0.6 / 1.5 / 3.5 SE.
- **The three together** (the saved set) pass as a set: +25.0 / +24.5 / +14.5, and the replay is within noise.

Caveats, as in V2:

- The three splits use the same 41 races, so they are not independent.
- On the per-lap CV log-loss at `u` = 0, every rejoin set is slightly worse than V2 (V2 0.09963, adopted 0.09980). The rule is stated on the race log-likelihood with the race tyre life integrated out, as V2's was, and that is where the gains are. The per-lap score at `u` = 0 is the plain held-out race at its circuit target. Part of what the rejoin terms explain overlaps with the race tyre life.
- The rule was fixed before the run (the V2 rule with the §7 reference), and no term was chosen by Monza.

Dropped:

- **`rejoin_drs_train`** loses with 2023 held out (−6.9, 3.4 SE).
- **`undercut_projected_ahead`** loses in 5-fold (−3.5) and with 2023 held out. As with V2's `undercut_opportunity`, a car with a projected undercut is usually on the fresher set itself, so its lower stop rate is tyre age, not a reaction. Deliberate undercut attempts are left to the strategist layer (Task 4).

Both terms stay in `TERMS`, so the comparison can be repeated and model files that use them still load.

**Step at `PASS_ODDS` (reviewer note).** `traffic_cost_s` steps where the pass odds cross 0.5. A probability-weighted expectation (p × dirty-air loss + (1 − p) × held-up loss) was kept in reserve in case the feature turned out noisy. It did not: the traffic cost is the strongest term in every split, so the step version is kept. It is also what `project_rejoin` returns to the strategist.

**Stopping cars are projected one at a time** (wave-1 design). The other cars stay out, and the stopping car still holds up the cars behind its old place in the field's own losses. In the dataset this is the counterfactual "I stop now, nobody else does", which is the information a strategist has at the start of the lap.

### Saved model (all 41 races)

| Term | Coefficient | Odds ratio |
|---|---|---|
| `rejoin_positions_lost` (per position) | −0.045 | 0.956 |
| `rejoin_traffic_cost_s` (per s) | −0.152 | 0.859 |
| `rejoin_clear_air` | +0.140 | 1.151 |
| `sc_gain` (per s) | +0.274 | 1.315 (V2: 0.263) |

- **Signs.** All three signs are the expected ones. A stop that costs more positions or more traffic is less likely, and a stop into clear air is more likely. Five positions lost lower the odds by ×0.80, and 2 s of traffic by ×0.74.
- **Other terms.** They move little. `sc_lap_1` goes from 1.20 to 0.93, because the call lap's smaller position loss (lower pit loss) now carries part of its effect. `free_stop` goes from 2.29 to 2.03.
- **Ablation.** In the group ablation the rejoin group is worth +0.20 ×1000 in per-lap CV log-loss.
- **Replay check of the saved terms** (5-fold models, 100 draws):
  - stops 42.1 / 47.1 / 10.8%;
  - first stop 0.21 / 0.29 / 0.40;
  - SC / VSC 9.49 / 4.27%;
  - SC call lap 61.9% (V2: 42.9 / 45.6 / 11.4, 0.21 / 0.30 / 0.40, 9.6 / 4.2, 59.8%; real: 40.6 / 48.8 / 8.8, 0.19 / 0.28 / 0.39, 10.4 / 3.9, 71.7%).
- **Monza, evaluation only.**
  - Monza 2023: 66.7 / 30.1%, 1.37 mean stops (real 67 / 33%, 1.33).
  - Monza 2024: 60.1 / 36.7%, 1.43 (V2 63.8 / 32.7%, 1.40; real 47 / 47%, 1.58). Its first-stop median is 0.38, against 0.28 real.

## In the full race simulator

`race_simulator.pit_features` feeds the rejoin terms to every model-driven car on each lap (`rejoin_inputs`). It builds them from the simulated start-of-lap field, with the dataset's definitions:

- start times, expected laps at the horizon's middle lap, and laps down for the lead lap;
- cars that stopped last lap count as in the pit lane;
- field rejoin laps from each car's completed stops;
- the expected neutral laps of the circuit's SC model, the stop's loss, and the expected new compound (or the target plan's).

It is one vectorised `project_rejoin` call per lap and draws no random numbers. `test_rejoin_terms_are_fed_and_draw_nothing` checks that a model with the rejoin terms at weight 0 races exactly like the model without them.

**200 seeded races, Monza 2024 (seeds 0–199, same seeds, paired).** V2 is `tests/fixtures/pit_decision_model_v2.json`, prepared as `build_setup` prepares a model. "Δ 95%" is a paired race bootstrap of V3 − V2 (500 draws).

| Metric | V2 | **V3 (rejoin terms)** | Δ 95% | Real Monza 2024 |
|---|---|---|---|---|
| Spearman | 0.843 | **0.859** | +0.009 … +0.024 | 1.00 |
| Mean abs. position error | 2.283 | **2.197** | −0.134 … −0.035 | 0.2 |
| Passes per race | 39.4 | 36.6 | −3.6 … −2.0 | 32 |
| Passes, laps 1–19 | 13.17 | 11.89 | −1.60 … −0.95 | 5 |
| Traffic per car | 8.61 s | 8.17 s | −0.73 … −0.21 | ≈ 3.6 s |
| Green races (69): Spearman / position MAE | 0.876 / 2.102 | 0.884 / 2.023 | | |
| Stops 1 / 2 / 3+ % | 51.0 / 43.4 / 5.6 | 50.9 / 44.4 / 4.6 | | 47 / 47 / 5 |
| First stop lap p25 / median / p75 | 14 / 19 / 25 | 15 / 19 / 24 | | |
| Stops under SC / VSC % | 15.0 / 2.1 | 14.2 / 1.8 | | 10.4 / 3.9 (37 races) |
| SC stops on the call lap | 73.9% | 75.2% | | 73.7% |

- **Position metrics.** Spearman and position MAE improve beyond the 200-race noise, which meets the anti-goal (no worse than V2). Passes, early passes and traffic per car all move toward the real race.
- **Mechanism.** Cars avoid stops that rejoin them into traffic or that cost many places. They spend fewer laps held up and make fewer passes back.
- **Stop counts and first-stop timing** at Monza barely move.
- **Not fitted to Monza.** Nothing here was fitted to Monza or chosen by these numbers. The terms were adopted on the 41-race rule above before this run.

**Runtime.** Profiled, the projection (`rejoin_inputs`) is about 20% of a simulated race: one `project_rejoin` call per lap at ≈ 0.5 ms. Measured as the Monte Carlo pipeline runs:

- `run_monte_carlo`, LEC, 100 scenarios, 12 workers, two runs of each model alternated: V2 554 / 521 s, V3 625 / 640 s;
- a ratio of **1.18×**, inside the spec's 1.25× per-race budget. The absolute times are higher than the README's because other processes were running on the machine; the ratio is paired.

Optimisations kept, with exactly the same output (`add_rejoin_state` reproduces the features to 0.0, and the 200-race table above is identical before and after):

- the pass odds are computed only for rows within attack range;
- one `follow_loss` call per lap instead of two;
- the horizon stops when nobody is left to meet;
- the fuel term, the same for every car on a lap, is left out of the expected laps;
- `undercut_projected_ahead` is computed only for a model that uses it.

Task 4 should reuse this projection, not run a second one.

## Compatibility

- **Old model files.** The Phase 7c fixture (`tests/fixtures/pit_decision_model_phase7c.json`) and the V2 model (`tests/fixtures/pit_decision_model_v2.json`, the `config/pit_decision_model.json` of cce7aae) load and predict without any rejoin column (`tests/test_rejoin_data.py::test_old_model_files_still_predict`).
- **A model with a rejoin term needs its input.** As for the stop-gain terms, `design_matrix` raises `KeyError("model uses rejoin_positions_lost; pass rejoin_positions_lost")` when the column is missing, so a caller cannot lose the term without notice. The replay (`simulate_driver`) and the simulator feed them.
- **Pit-model callers.** `pit_decision.main` builds the rejoin state with `add_rejoin_state` after `add_stop_gain_state`.
- **Seeded tests.** The rivals' stops change with the new model, so the seeded policy tests moved from seed 28 to seed 61 (`tests/test_policy.py`). That seed has the same scenario: LEC plans lap 26, and the car behind stops at the end of lap 23 with a positive threat, so the cover fires on lap 24. `tests/test_optimizer.py::pit_state` feeds the new inputs.

## Found on the way (not changed)

With the follow model refitted in Task 1, `rejoin_cost_s` inside the stop gain changes. The V2 stop-gain table, re-run in `python -m src.pit_decision`, now shows `undercut_threat` passing on its own: +7.3 (6.7), +0.9 (7.7), +5.3 (3.1). Before Task 1 it was +4.2 / −1.4 / +2.5 (`docs/stop_gain_model.md`). The 2023 → 2024 gain is 0.1 SE. The term is not adopted here, because it is outside this task's candidate set. It is flagged for the project manager.
