# Safety Car and VSC Model

Purpose: give the race simulator a data-driven model of Safety Car (SC) and Virtual Safety Car (VSC) periods: when they are called, how long they last, how they change lap times, gaps, pit loss, DRS and passing. Code: `src/safety_car.py` (`python -m src.safety_car` prints every table below in about 30 s and writes `config/safety_car_model.json`). Phase 7b adds it to the lap loop.

## 1. Data

- **Source.** The cached OpenF1 race-control messages and lap timing of every 2023–2024 race (`data/cache/openf1`, 46 races), joined to `data/processed/pit_laps_2023_2024.csv.gz` for the race metadata and the wet flag. No new data was downloaded.
- **Events come from race control, not from the per-lap `track_status`.** Messages `VIRTUAL SAFETY CAR DEPLOYED / ENDING`, `SAFETY CAR DEPLOYED`, `SAFETY CAR IN THIS LAP`, track-wide `RED` and `CHEQUERED` are turned into periods (`neutralisation_events`). Each message time is mapped to the **leader's lap**: the lap the first car is on at that time (`leader_lap_at`, from the earliest lap start of each lap).
- **Excluded: the 5 wet races** (intermediates or wets used): Monaco 2023, Zandvoort 2023, Montreal 2024, Silverstone 2024, Interlagos 2024. Rain incidents are a separate regime, and the simulator is dry. **41 dry races are used**: 20 from 2023 and 21 from 2024, with 2,371 at-risk laps.
- **Check on missing messages.** The Monza 2023 race-control feed stops on lap 3 (no chequered flag). Field-median lap times were checked instead. In the dry races, no lap is more than 15% slower than the race median without a flagged SC/VSC/red. The only such laps are red-flag standing-restart laps. So Monza 2023 really had no neutralisation, and **Monza 2024 had none** either (confirmed in its feed). Nothing was tuned to Monza.

### Lap convention (what the simulator uses)

A period called during leader lap `start_lap`, whose SC comes in (`SAFETY CAR IN THIS LAP`) or whose VSC ends (`VIRTUAL SAFETY CAR ENDING`) during leader lap `end_lap`, **covers `laps = end_lap − start_lap + 1` leader laps**:

- `start_lap` (role `first`) is only partly neutralised. The call comes mid-lap.
- The laps after it up to `end_lap` are fully neutralised (`middle`; `last` = the SC in-lap or the VSC-ending lap).
- `end_lap + 1` is the green **restart lap** (`restart`). A new period can be called from the restart lap on.
- A one-lap period has the role `single`.
- So the number of *fully* neutralised laps of an SC is `laps − 1`.

Example: Montreal 2023. The SC is called on leader lap 12 and `SAFETY CAR IN THIS LAP` comes on lap 16, so laps = 5 and the race restarts on lap 17.

The "track clear" message comes when the SC leaves the track, about 40 s *before* the leader crosses the line. That is why the in-lap message, and not the green flag, defines `end_lap`.

### Red flags and VSC → SC

- **Red flags** (7 in dry races: Melbourne 2023 ×3, Mexico 2023, Interlagos 2023, Suzuka 2024, Monaco 2024) are **folded into the SC**. A red flag is an SC-class incident. When the red flag follows an SC, that SC is the event. When it comes directly (Suzuka 2024, Monaco 2024 lap 1), it counts as an SC call on that lap. Red-flagged periods count for the hazard but not for the durations. The free tyre change and standing restart are **not modelled**. `red_flag` in the config gives the share (lap 1: 3 of 9 SCs; later: 4 of 18) if Phase 7b wants to add them.
- **VSC upgraded to SC:** 3 of 17 VSC calls (17.6%: Silverstone 2023, Shanghai 2024, Lusail 2024). Each counts as one SC called on the VSC lap. The VSC part was short (20 s–4 min), so no separate VSC phase is sampled.
- **Censored:** 2 VSCs were called on the last lap and ended under the flag (Melbourne 2024, Baku 2024). They count as calls but not as durations.

## 2. Call hazard per lap

At each at-risk leader lap, the outcome is no call, an SC call or a VSC call. Laps inside a period (after its call lap, up to its end) are not at risk. Rates are Jeffreys posterior means, (events + 0.5) / (laps + 1), per bin.

Candidates were scored by held-out multinomial log-likelihood. *Race CV* leaves one race out (41 folds). *Season CV* fits on one season and scores the other. "SE" is the standard error of the race-level paired difference to `lap1`.

| Candidate | in-sample | race CV | season CV | race CV vs lap1 | SE | season CV vs lap1 |
|---|---|---|---|---|---|---|
| constant | −233.34 | −235.48 | −235.88 | −19.18 | 8.55 | −20.54 |
| **lap1** (lap 1 + one later rate) | −211.92 | −216.30 | −215.35 | 0 | – | 0 |
| lap1 + race-phase thirds | −207.55 | −216.65 | −215.15 | −0.35 | 3.26 | +0.19 |
| lap1 + restart laps (2 laps after an SC) | −208.47 | −213.16 | −215.47 | +3.14 | 3.04 | −0.12 |
| lap1 + restart + phase | −202.01 | −210.67 | −212.77 | +5.63 | 3.80 | +2.57 |
| lap1 + circuit EB | −203.37 | −216.71 | −214.89 | −0.41 | 1.00 | +0.45 |
| lap1 + street circuit | −209.41 | −215.11 | −214.76 | +1.19 | 2.71 | +0.59 |
| lap1 + street + circuit EB | −203.17 | −216.98 | −216.98 | −0.68 | 3.25 | −1.64 |

**Rule:** a term is kept only when its race-CV gain is above about 2 SE and the season CV agrees. Only the lap-1 term passes (+19.2 ± 8.6, season +20.5).

- **Race phase** (thirds of the race): no gain.
- **Restart laps.** 3 SCs in 52 laps right after an SC (Shanghai 2024, Lusail 2024, Melbourne 2023): +3.1 ± 3.0 on race CV, −0.1 on season CV. This is plausible (a restart is like a small start) but not shown, so it is rejected for now.
- **Restart + phase:** +5.6 ± 3.8 (1.5 SE) with 4 extra parameters. It relies on 1 SC in 823 laps of the last third, so it is also rejected.

**Chosen hazard (`config/safety_car_model.json → hazard`):**

| | laps | SC calls | SC / lap | VSC calls | VSC / lap |
|---|---|---|---|---|---|
| Lap 1 | 41 | 9 | **0.2262** | 1 | **0.0357** |
| Laps 2+ | 2,330 | 18 | **0.00794** | 13 | **0.00579** |

So one third of all SCs (9 of 27) start on lap 1. A lap-1 SC is 28× more likely than an SC on any later lap.

### Circuit effect

Partial pooling: each circuit has a multiplier `m_c` on the whole hazard with a gamma(s, s) prior, so `m_c = (observed + s) / (expected + s)`. The prior strength s is chosen by the negative-binomial marginal likelihood across circuits (−41.21 at s = ∞, −40.51 at the best s = 4). The multipliers run from 0.62 (Hungaroring, 0 events) to 1.83 (Melbourne, 7 events). Monza is 0.674. The heterogeneity is not significant (log-likelihood gain 0.7 over no circuit effect), and out of sample it is a tie (race CV −0.41 ± 1.00, season CV +0.45). A hand-labelled street-circuit flag (Baku, Jeddah, Las Vegas, Melbourne, Miami, Monaco, Montreal, Singapore) gives street ×1.46 and permanent ×0.71. It also does not beat the single global rate clearly (+1.19 ± 2.71, season +0.59).

**Decision:** one global hazard (`circuit_effect.applied = false`). The EB multipliers and the street ratio stay in the config as diagnostics. `circuit_sc_params` applies them only if `applied` is set to true.

### Implied per race and calibration

With 2,000 simulated races (`sample_neutralisations`):

| | P(≥1 SC) | P(≥1 VSC) | P(any) | mean SC | mean VSC |
|---|---|---|---|---|---|
| Typical race, 58 laps | 0.507 | 0.287 | 0.660 | 0.654 | 0.343 |
| Observed, 41 dry races | 0.488 | 0.317 | – | 0.659 | 0.341 |
| **Monza, 53 laps (global, used)** | **0.489** | **0.281** | 0.644 | 0.637 | 0.326 |
| Monza with EB ×0.674 (not used) | 0.353 | 0.196 | 0.483 | 0.422 | 0.215 |

At Monza, P(0 SC) = 0.51 per race, so two SC-free Monza races (2023, 2024) have a probability of about 0.26 under the global model. Nothing about Monza contradicts it.

**Season-held-out calibration** (fit on one season, simulate every race of the other):

| Held out | races | predicted races with SC | observed | predicted SCs | observed | predicted races with VSC | observed | Brier (≥1 SC) |
|---|---|---|---|---|---|---|---|---|
| 2023 | 20 | 8.9 | 12 | 11.2 | 16 | 5.7 | 8 | 0.257 |
| 2024 | 21 | 12.5 | 8 | 17.7 | 11 | 7.6 | 5 | 0.281 |

The two seasons differ: 2023 had 16 SCs in 20 races and 2024 had 11 in 21. That difference alone is within Poisson noise (two-sided p = 0.34), but each one-season fit predicts the other season ~2σ off in opposite directions. Pooled, the model predicts 21.4 races with SC against 20 observed. The Brier scores are about those of a constant base rate (≈ 0.25), as expected for a model without per-race information.

### More than one SC per race

Observed SC counts per race: 0: 21 races, 1: 16, 2: 2, 3: 1, 4: 1 (Melbourne 2023). Simulated with the independent lap hazard: 0: 0.493, 1: 0.379, 2: 0.111, 3+: 0.018. Races with 2 or more SCs: 4 observed against 5.5 expected. The variance across races is 0.78, against a simulated median of 0.58 (p = 0.12 for a variance this high). So multiple SCs happen at about the rate an independent hazard implies. Melbourne 2023 is the one chaotic outlier. No race-level frailty is added.

## 3. Duration

Counted in leader laps covered, call lap included (§1). Closed periods only: no red flag, not ended by the flag.

| | n | observed laps | mean | LOO log-lik: empirical | shifted Poisson | chosen |
|---|---|---|---|---|---|---|
| SC | 20 | 3 ×9, 4 ×4, 5 ×5, 6 ×2 | 4.0 | **−28.76** | −33.35 | empirical: P(3, 4, 5, 6, 7) = 0.422, 0.200, 0.244, 0.111, 0.022 (mean 4.11) |
| VSC | 12 | 1 ×5, 2 ×6, 3 ×1 | 1.67 | −13.68 | **−12.61** | 1 + Poisson(0.67): P(1, 2, 3, 4) = 0.513, 0.342, 0.114, 0.025 |

"Empirical" means the counts + 0.5 from the shortest observed length to one lap past the longest. No SC lasted fewer than 3 laps: it takes the call lap, at least one full lap to collect the field, and the in-lap. Lap-1 SCs last the same as later ones (mean 4.0 vs 4.0), so one distribution is used. A VSC is usually over within the call lap or the next.

## 4. Lap time under neutralisation

Every lead-lap car's lap time divided by the median of its own clean green laps within 10 laps of the period. Cars on in/out laps and lapped cars are left out. Red-flag and censored periods are left out.

| Kind | Role | n | median | IQR | leader's median |
|---|---|---|---|---|---|
| SC | first (call lap) | 232 | **1.313** | 1.208–1.385 | 1.349 |
| SC | middle | 531 | **1.563** | 1.416–1.620 | 1.598 |
| SC | last (in-lap) | 335 | **1.524** | 1.444–1.620 | 1.699 |
| SC | restart | 358 | **1.020** | 1.005–1.031 | 1.000 |
| VSC | first | 96 | **1.260** | 1.205–1.308 | 1.207 |
| VSC | middle | 7 | 1.304 | 1.286–1.308 | 1.336 |
| VSC | last | 108 | **1.091** | 1.014–1.166 | 1.159 |
| VSC | single | 82 | **1.181** | 1.095–1.210 | 1.233 |
| VSC | restart | 203 | **0.997** | 0.992–1.001 | 0.999 |

- Under SC, cars behind run a little faster than the leader while they close up (field 1.56 vs leader 1.60).
- The SC restart lap costs about 2% for the field (standing-start-like acceleration from SC pace). For the leader it costs nothing.
- After a VSC, the next lap is fully green (0.997).
- `lap_time_factor(params, kind, role)` returns the field median. An SC that the flag cuts to one lap uses `first`.

## 5. Gaps: bunching under SC, preservation under VSC

**Restart gaps** (gap to the car ahead at the line, at the start of the restart lap, lead-lap cars, 20 SC restarts):

| Position | n | p10 | p25 | median | p75 | p90 | share > 3 s |
|---|---|---|---|---|---|---|---|
| P2 | 20 | 0.26 | 0.46 | **0.68** | 0.81 | 1.06 | 0 |
| P3–P5 | 60 | 0.24 | 0.32 | **0.45** | 0.54 | 0.69 | 0 |
| P6–P10 | 100 | 0.15 | 0.28 | **0.44** | 0.57 | 0.74 | 0 |
| P11+ | 167 | 0.17 | 0.30 | **0.48** | 0.64 | 0.81 | 1.2% |

- The leader is about 0.2 s further clear than the rest of the queue, because the leader picks the moment to go.
- `sample_restart_gaps(n_cars, rng, params)` bootstraps from these pools. The 2 gaps over 3 s (damaged or stray cars) are left out of the pools.
- The restart gaps do not depend on how long the SC lasted (median 0.42, 0.49, 0.50, 0.53 s for 3, 4, 5, 6-lap SCs). So **the field is fully bunched by the restart of every SC**, and the simulator can reset the gaps at the restart.

**Bunching** (top 10, at the start of each lap after the call; k = 0 is the call lap, before the SC):

| k | events | median gap to car ahead (s) | leader → P10 (s) | spread / spread at call |
|---|---|---|---|---|
| 0 | 14 | 1.76 | 24.2 | 1.00 |
| 1 | 16 | 1.83 | 17.3 | 1.64 |
| 2 | 17 | 1.53 | 13.9 | 0.59 |
| 3 | 19 | 1.04 | 9.8 | 0.42 |
| 5 | 7 | 0.63 | 5.4 | 0.13 |
| restart | 20 | 0.46 | 4.0 | 0.15 |

- Time gaps first *grow* when the SC is called: everyone slows at the same distance gaps (k = 1: 1.64× the spread at the call, for the same events).
- They then shrink over 2–4 laps as the queue forms behind the SC.
- Before the restart they are at their minimum.
- The rows mix SC lengths, so the middle laps are noisy (k = 4 is 0.55).

**Lap-by-lap gap steps (Phase 7c, `sc_gap_pairs`, `fit_gap_step`).** The spread table mixes SC lengths and pit stops, so the per-lap process is fitted on single gaps instead: for every lead-lap car (no pit-out lap at either lap start), its gap to the car ahead at the line at the start of SC lap k against the same car's gap one lap earlier. The restart (k = laps) is the reset above, so it is not a step. Gaps of 60 s or more (3 pairs: stragglers) are left out. Least squares, gap after = a + b × gap before:

| Step | pairs | a (s) | b | queue gap a / (1 − b) | MAE, season held out: fitted / gaps unchanged (s) |
|---|---|---|---|---|---|
| End of the call lap (k = 1) | 126 | 1.403 | 1.090 | – | 2023 → 2024: 1.82 / 2.06; 2024 → 2023: 2.64 / 2.60 |
| **End of each full SC lap before the in-lap** (k = 2 … laps − 1) | 495 | **1.343** | **0.220** | **1.72 s** | 2023 → 2024: **0.95** / 1.59; 2024 → 2023: **1.05** / 1.84 |

By gap before a full SC lap (median gap after): 0.6 s → 1.05 s, 1.0 → 1.2, 1.5 → 1.5, 2.4 → 2.0, 3.7 → 2.0, 7.4 → 2.1, 16 → 2.4 s.

- **Each full SC lap closes 78% of the distance to a queue gap of about 1.7 s** (median gap on those laps 1.6 s). A gap that is already smaller opens up to it: the cars keep a safe distance in the queue. Only the in-lap brings the field to the 0.46 s restart line-up. With a season held out, this step halves the error of keeping the gaps (Phase 7b).
- **The call-lap step is not used.** Time gaps do grow on the call lap (median ratio 1.57, a + b × gap with b = 1.09), but with a season held out the fit is not better than unchanged gaps (one season better, one worse). So the call lap keeps its gaps.
- `queue_gaps(gaps, params)` applies the step; `config/safety_car_model.json → sc_gap_step` holds a, b, n, the call-lap fit (not applied) and the season check.

**VSC preserves gaps.** For 145 car-periods (lead-lap cars that did not pit), the gap to the leader after / before the VSC is a median **0.966**, with a median change of −0.45 s and a median absolute change of 1.9 s. Gaps shrink slightly, because the delta time is not exact and the green part of the call and end laps differs per car. So a VSC can keep gaps (× ~0.97).

**Lapped cars.** In 20 SC periods, lapped cars at the call appear only twice: Lusail 2024 lap 35, with 2 cars and the message "LAPPED CARS MAY NOW OVERTAKE THE SAFETY CAR: 44, 77" (that SC lasted 5 laps against a median of 4), and Melbourne 2023 lap 1. **No car was ever lapped at a restart.** The regulations since 2022 say all lapped cars unlap, and the SC comes in at the end of the following lap. The data agree. The simulator should move every lapped car to the back of the lead lap at the restart (it gains one lap). It can optionally add one SC lap when lapped cars exist (n = 1, not fitted).

## 6. Pit loss

This reuses `pit_decision.pit_loss_by_status` (no copy of the code): the in-lap + out-lap time minus the field's median on the same two laps, as a ratio to the same race's median green-flag loss.

| Status | stops | median loss (s) | ratio to green | IQR |
|---|---|---|---|---|
| green | 1,003 | 22.6 | 1.000 | 0.94–1.07 |
| SC | 119 | 16.9 | **0.636** | 0.45–0.92 |
| VSC | 35 | 18.5 | **0.795** | 0.70–0.97 |

This confirms the README numbers (0.64× / 0.79×). `pit_loss_factor(params, kind)` multiplies `pit_loss_s`.

## 7. Restart: DRS and passing

**DRS** (`DRS ENABLED` message, in leader laps after the restart lap rounded to whole laps; same for the start):

| | 2023 | 2024 |
|---|---|---|
| Laps without DRS after an SC restart (restart lap counts as one) | **2** (11 of 11) | **1** (7 of 7) |
| Laps without DRS after the start | 2 (14 of 14) | 1 (16 of 16) |

This is the rule change for 2024 (one lap instead of two), the same as `overtake_data.DRS_LOCKOUT_LAPS`. After a VSC, DRS comes back a median 16 s after `VSC ENDING`, on the same lap. `drs_delay_laps(params, season)` returns 2 for 2023 and 1 otherwise.

**Passing** (pairwise order changes between the end of the previous lap and this lap, cars with no pit in/out on either lap):

| Lap type | laps | swaps per car | vs green |
|---|---|---|---|
| Green (lap 5+, not near a period) | 2,095 | 0.036 | 1.0 |
| Laps 2–4 | 90 | 0.058 | 1.6 |
| **SC restart lap** | 17 | 0.175 | **4.9** |
| SC restart + 1 | 18 | 0.082 | 2.3 |
| SC restart + 2 | 18 | 0.046 | 1.3 |
| VSC restart lap | 11 | 0.033 | 0.9 |

- The restart lap has about 5× the passes of a green lap. Most of that comes from the 0.4–0.5 s gaps, which the overtaking model already turns into high pass probabilities. 7b should check how much is left after that.
- `overtake_battles_2023_2024.csv.gz` drops the restart lap by design (`racing_lap_index > 1`), so the overtaking model has not been fitted on it. That is a gap.

## 8. Simulator API (`src/safety_car.py`)

- `load_safety_car_model(path=MODEL_PATH)` → dict.
- `circuit_sc_params(model, circuit=None)` → the model with the circuit's hazards. Takes `"monza"` (a `circuits.json` key) or `"Monza"` (the pit-model circuit name). An unknown circuit gets the global hazard.
- `sample_neutralisations(params, total_laps, rng) -> list[Neutralisation]`. `Neutralisation(kind, start_lap, laps)` has `.end_lap` and `.restart_lap`. Periods do not overlap, are sampled lap by lap, and are cut at the flag (so `end_lap ≤ total_laps`).
- `lap_role(periods, lap) -> (period, role)`. role is `first`, `middle`, `last`, `single` or `restart`; `(None, None)` on green laps.
- `lap_time_factor(params, kind, role)`, `pit_loss_factor(params, kind)`, `queue_gaps(gaps, params)` (one full SC lap of bunching, Phase 7c), `sample_restart_gaps(n_cars, rng, params)` (gaps for P2..Pn) and `drs_delay_laps(params, season=None)`.

## 9. Notes for the integration (Phase 7b)

Implemented in Phase 7b; the choices made (pit loss at a period's edge, gap reset, restart pass multiplier) and the validation are in the README, Race Simulator, "Safety Car and VSC in the race".

- **Leader laps.** A period is defined on the leader's laps. A car behind may still be finishing lap N−1 when the call comes on leader lap N. Applying the factors by lap number to every car is the simple approximation the factors were measured with: each car's own lap N.
- **Calls at the end of the race.** Periods can be called on the last laps (2 VSCs were called on the final lap). A race can finish under SC: the period is cut, and there is no restart.
- **Gaps under SC.** Use the factors for lap times on the call lap and while the field bunches. Reset the gaps with `sample_restart_gaps` at the restart lap in the race order at that time, with lapped cars moved to the back of the lead lap. Since Phase 7c the field also closes up on each full SC lap before the in-lap (`queue_gaps`, §5), so the restart reset is the last step of the same process.
- **Gaps under VSC.** Apply the VSC factor to every car (gaps × ~0.97).
- **DRS** is off from the call lap to `restart_lap + drs_delay_laps − 1`, and back on the lap after a VSC.
- **Pit stops.** Use `pit_loss_factor` for stops whose in-lap is neutralised. The pit-decision model already has SC/VSC hazard terms (`sc_lap_1`, `sc_lap_2+` etc. since Phase 7c, counted with `neutral_lap_count`), so set `track_status` / `neutral_lap_count` from the sampled periods.
- **Red flags** are sampled as SCs, so their free tyre change is not modelled.
- **VSC upgrades.** A VSC that is upgraded to an SC is just an SC.

## 10. Limitations

- Only 41 races, 27 SC and 14 VSC calls. The lap-1 rate (9/41) has a 95% interval of 0.11–0.36.
- Circuit, street and restart effects may be real but cannot be shown with 2 races per circuit. Refit with more seasons (`python -m src.safety_car` after adding races to the OpenF1 cache).
- The 2023 and 2024 seasons differ (0.80 vs 0.52 SCs per race).
- Durations are in leader laps. The time an SC lap takes comes from the factors, not from a separate time model.
