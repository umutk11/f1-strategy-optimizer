# Strategist layer for every car (V3 track position, Task 4)

`src/strategist.py` adds a logit shift to the stop probability of every deciding car (every rival, and every car of the 37-race replay), on top of the baseline pit hazard (`src/pit_decision.py`), which already holds the adopted rejoin terms (`docs/rejoin_model.md`). The target car keeps its own policy. The weights are fitted on the 37-race held-out replay (spec §7).

**Outcome: the layer ships switched off (`strength` 0 in `config/strategist.json`).** The fitted layer passes the anti-goal, both on the 37-race replay and in the Monza full simulator. It does not generalise: in 4 of the 5 race-grouped folds, the held-out races' statistics end further from the data with the fold's fitted layer than with the layer off (summed Q 245.5 against 216.7; no strength between 0 and 1 helps). At Monza it makes the cover too strong at 0–1 s and its gap slope more inverted. The fitted weights are kept in the config: setting `strength` to 1 turns the layer on, and every measurement below has the layer on beside it.

Run: `python -m src.strategist` (replay, fit, fold report, direct replay; it writes `config/strategist.json`).

## Calibration method

**Environment.** The 37-race held-out replay of the pit model (`pit_decision.simulate_driver`, real gaps and real neighbour states, the 5-fold baseline models with the adopted rejoin terms, 100 draws, seed 0; spec §7). With the layer at weight 0, the replay reproduces `pit_decision.simulation_check` exactly (stops 42.1 / 47.1 / 10.8%, first stop 0.211 / 0.294 / 0.397, SC / VSC 9.49 / 4.27%, SC call lap 61.9%). The replay applies the layer to every replayed decision (`simulate_driver(..., strategist=params)`).

**Targets** (the data of the same 37 races and drivers; definitions of `src/reaction_stats.py`, applied by `race_reactions` / `path_stats` with the replayed car's own stops and its real neighbours; `test_path_stats_follow_the_reaction_stats_definitions` checks the counts against `reaction_stats`):

- cover rate and its base rate by gap bin (0–1, 1–2, 2–3 s);
- undercut and overcut attempts per 100 driver-races by gap bin (0–1, 1–2, 2–3, 3–5 s): the attempt half of `undercut_success` / `overcut_success`, with the replayed car as the attacker;
- first-stop quantiles (p25, median, p75 of the race fraction) and stop-count shares (1, 2, 3+).

Success rates (interaction outcomes) are not fitted: the replay cannot measure them. Monza is not a target.

**Estimator: simulated method of moments with importance weights.** The replay is run once with the layer at weight 0 (the proposal). Every decision the layer can move is recorded: 507,943 decision rows of 66,000 paths (37 races × drivers × 100 draws), with the base logit and the four inputs. The layer changes only the per-lap stop probability, so the paths at other weights are the proposal's paths with the likelihood ratio Π σ(b + s)^y (1 − σ(b + s))^(1−y) / (the same at s = 0) as weight. That is exact in expectation and makes one evaluation of the moments take milliseconds. The objective is Q = Σ ((moment − data) / sd)², where sd is a race bootstrap (200 resamples) of the data moment. It is minimised with Powell over weights in [0, 3], from two starts. `test_fit_recovers_planted_params` recovers planted weights within 0.2 on a synthetic replay. The fitted weights are then checked with a direct replay.

**Folds.** The pit model's race-grouped 5 folds (pooled 2023–2024). Fold f: fit on the other folds' races and evaluate on fold f's races, then a final fit on all 37 races.

## Fit

**Inputs measured on the model rows in the window** (90% quantile of the positive values): caps undercut 3.31 s, cover 2.59 s, stay out 3.20 s, traffic 4.83 s; blocked-rejoin cost 1.93 s. Shares of the movable rows with a non-zero input: undercut 43%, cover 1.2%, stay out 16%, traffic 59%.

**Weights** (logit per second of input) and Q by fold:

| Fold | undercut | cover | stay out | traffic | Q fit races, off | Q fit races, fitted | Q held out, off | **Q held out, fitted** | Effective sample share, held out |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.03 | 1.33 | 1.30 | 2.23 | 66.8 | 53.6 | 67.0 | **89.8** | 0.24 |
| 1 | 0.19 | 1.38 | 1.00 | 0.97 | 69.9 | 63.2 | 59.0 | **61.2** | 0.73 |
| 2 | 0.89 | 1.67 | 1.96 | 1.85 | 58.4 | 50.0 | 19.6 | **20.3** | 0.36 |
| 3 | 0.91 | 2.95 | 0.98 | 1.44 | 70.5 | 58.7 | 22.6 | **32.3** | 0.41 |
| 4 | 0.87 | 0.65 | 2.86 | 0.36 | 46.7 | 44.5 | 48.5 | **42.0** | 0.72 |
| Sum | | | | | | | 216.7 | **245.5** | |
| **All 37 races** | **1.12** | **1.23** | **2.53** | **1.15** | 76.5 | 68.3 | | | 0.39 |

- **Fit folds against held-out folds.** On its fit races, every fold's layer lowers Q by 2–13. On the held-out races, only fold 4 improves; folds 0 and 3 get clearly worse. The fold weights also move a lot (cover 0.65–2.95, traffic 0.36–2.23).
- **Strength.** Held-out Q summed over the folds, with the fold weights scaled by the strength: 216.7 (0), 214.9 (0.25), 221.2 (0.5), 231.5 (0.75), 245.5 (1). Nothing beyond noise.

**Moments** (data of the 37 races; layer off; pooled held-out folds, each race with its fold's layer; all races with the final weights, importance-weighted; the direct replay with the final weights):

| Moment | Data (sd) | Layer off | Held-out folds | All races (IS) | **Direct replay** |
|---|---|---|---|---|---|
| Cover 0–1 / 1–2 / 2–3 s | 0.176 / 0.285 / 0.299 (0.036 / 0.044 / 0.050) | 0.156 / 0.154 / 0.167 | 0.203 / 0.171 / 0.165 | 0.218 / 0.176 / 0.177 | 0.224 / 0.172 / 0.177 |
| Cover base 0–1 / 1–2 / 2–3 s | 0.063 / 0.060 / 0.053 | 0.053 / 0.062 / 0.065 | 0.054 / 0.062 / 0.063 | 0.055 / 0.063 / 0.066 | 0.056 / 0.063 / 0.066 |
| Undercut attempts /100 driver-races, 0–1 / 1–2 / 2–3 / 3–5 s | 4.2 / 5.5 / 5.3 / 8.9 (≈1.0 each) | 2.9 / 3.3 / 2.1 / 2.7 | 3.7 / 3.9 / 2.4 / 2.8 | 4.1 / 4.1 / 2.1 / 2.7 | 4.4 / 3.8 / 2.2 / 2.8 |
| Overcut attempts /100 driver-races, same bins | 5.5 / 4.7 / 3.0 / 3.8 | 5.3 / 4.1 / 2.5 / 2.9 | 5.2 / 4.7 / 3.1 / 3.1 | 5.0 / 4.0 / 2.8 / 2.7 | 5.2 / 3.8 / 2.7 / 2.7 |
| First stop p25 / median / p75 | 0.194 / 0.275 / 0.394 | 0.211 / 0.294 / 0.397 | 0.208 / 0.293 / 0.397 | 0.207 / 0.293 / 0.397 | 0.208 / 0.294 / 0.400 |
| Stops 1 / 2 / 3+ | 0.406 / 0.488 / 0.088 | 0.421 / 0.471 / 0.108 | 0.423 / 0.465 / 0.112 | 0.401 / 0.479 / 0.120 | 0.404 / 0.475 / 0.120 |

- The direct replay agrees with the importance-weighted estimate (for example undercut 0–1 s 4.4 against 4.1, 3+ stops 12.0 against 12.0%).
- **What the layer can and cannot do.** It moves the undercut attempts at 0–1 s to the data, the cover at 0–1 s past it, and the stop shares toward the data, except 3+ stops. It cannot raise the cover at 1–3 s or the attempts at 2–5 s. Its inputs are physical (margin, threat, overcut, traffic) and they are small at those gaps. In the data, the cover gets *stronger* with the gap (0.18 → 0.30), the opposite of the threat, and most "attempts" at 3–5 s are cars stopping 1–3 laps apart on the same plan, not deliberate undercuts. The fit spends its weight where it can move a moment, and that does not carry over to other races.

## Anti-goal (direct replay, 37 races, 100 draws, against the real data)

Reference: the current baseline (layer off). A row fails only if it ends further from the real value than the reference by more than its tolerance (spec §7).

| Row | V2 (`docs/rejoin_model.md`) | Layer off | **Layer on** | Real | Change in distance (off → on) | Allowed |
|---|---|---|---|---|---|---|
| 0 stops % | 0.0 | 0.0 | 0.0 | 1.8 | 0.00 | +3 |
| 1 stop % | 42.72 | 42.10 | 40.41 | 40.61 | −1.30 | +3 |
| 2 stops % | 45.86 | 47.06 | 47.54 | 48.79 | −0.48 | +3 |
| 3+ stops % | 11.42 | 10.84 | 12.05 | 8.79 | **+1.21** | +3 |
| First stop p25 | 0.212 | 0.211 | 0.208 | 0.194 | −0.002 | +0.02 |
| First stop median | 0.296 | 0.294 | 0.294 | 0.275 | 0.000 | +0.02 |
| First stop p75 | 0.397 | 0.397 | 0.400 | 0.394 | +0.003 | +0.02 |
| Stops under SC % | 9.49 | 9.49 | 9.13 | 10.36 | +0.36 | +1.5 |
| Stops under VSC % | 4.32 | 4.27 | 4.08 | 3.94 | −0.19 | +1.5 |
| SC call-lap share % | 59.6 | 61.9 | 61.8 | 71.7 | — | ≥ 58 |

The weights are as saved, to 3 decimals. A full run of `python -m src.strategist` before the rounding gave the same weights. Its direct replay at full precision gives 40.3 / 47.7 / 12.0% stops, first stop 0.208 / 0.294 / 0.397, SC / VSC 9.12 / 4.09% and SC call lap 61.8%, with the same verdict.

Every row passes, so the §7 fallback (the constrained refit) was not needed. It is implemented (`anti_goal_penalty`) and `main` runs it when the direct replay fails.

## Monza full simulator (200 seeded races, seeds 0–199, paired)

Monza 2024, current baseline (layer off) against the layer on. "Δ 95%" is a paired race bootstrap of on − off (500 draws). Nothing was fitted to Monza.

| Metric | Layer off (= main) | Layer on | Δ 95% | Real Monza 2024 |
|---|---|---|---|---|
| Spearman | 0.859 | 0.858 | −0.007 … +0.006 | 1.00 |
| Mean abs. position error | 2.197 | 2.198 | −0.045 … +0.047 | 0.2 |
| Passes per race | 36.6 | 34.8 | −2.5 … −1.1 | 32 |
| Passes, laps 1–19 | 11.89 | 11.53 | −0.54 … −0.19 | 5 |
| Traffic per car | 8.17 s | 8.08 s | −0.26 … +0.10 | ≈ 3.6 s |
| Green races (69): Spearman / position MAE | 0.884 / 2.023 | 0.878 / 2.052 | | |
| Green races: race-time bias, official top 6 / lead-lap drivers (MAE) | +3.3 / −0.2 s (4.9) | +2.2 / −0.6 s (5.1) | | |
| Stops 1 / 2 / 3+ % | 50.9 / 44.5 / 4.6 | 46.9 / 47.5 / 5.7 | | 47 / 47 / 5 |
| First stop lap p25 / median / p75 | 15 / 19 / 24 | 14 / 19 / 24 | | 13 / 15 / 19 |
| Stops under SC / VSC % | 14.3 / 1.9 | 13.5 / 1.7 | | 10.4 / 3.9 (37 races) |
| SC stops on the call lap | 75.2% | 74.2% | | 73.7% |

- **Position metrics:** no change beyond the 200-race noise, so this anti-goal row passes too.
- **Stops:** the stop shares move to the real race (46.9 / 47.5 / 5.7 against 47 / 47 / 5). Passes fall toward the real 32.
- **First stop:** p25 moves one lap earlier, and the median stays at lap 19 against 15 real (Monza 2023 real: 14 / 20 / 21.5). The layer does not close the first-stop gap.

## Reactions: data against Monza simulations (100 races each, seeds 0–99)

`reaction_stats.reaction_table`: data = the 2023–24 pit dataset (46 races); rate (attempts).

| Statistic | Data | Monza 2024 off | Monza 2024 on | Monza 2023 off | Monza 2023 on |
|---|---|---|---|---|---|
| Cover, 0–3 s | 0.245 (379) | 0.233 (1,074) | 0.317 (1,092) | 0.227 (1,101) | 0.362 (1,272) |
| Cover 0–1 / 1–2 / 2–3 s | 0.177 / 0.260 / 0.303 | 0.275 / 0.216 / 0.193 | 0.418 / 0.246 / 0.242 | 0.240 / 0.214 / 0.225 | 0.455 / 0.296 / 0.238 |
| **Cover slope** (2–3 s minus 0–1 s) | **+0.126** | −0.082 | **−0.176** | −0.015 | **−0.217** |
| Base rate 0–1 / 1–2 / 2–3 s | 0.061 / 0.057 / 0.049 | 0.061 / 0.059 / 0.058 | 0.062 / 0.054 / 0.063 | 0.063 / 0.067 / 0.069 | 0.070 / 0.070 / 0.066 |
| Undercut success, all gaps | 0.320 (178) | 0.484 (349) | 0.525 (457) | 0.540 (372) | 0.620 (592) |
| … 0–1 / 1–2 / 2–3 / 3–5 s | 0.839 / 0.395 / 0.263 / 0.061 | 0.695 / 0.429 / 0.333 / 0.255 | 0.705 / 0.550 / 0.300 / 0.143 | 0.746 / 0.583 / 0.351 / 0.214 | 0.771 / 0.575 / 0.446 / 0.280 |
| Overcut success, all gaps | 0.188 (133) | 0.178 (292) | 0.182 (308) | 0.131 (314) | 0.155 (349) |
| … 0–1 / 1–2 / 2–3 / 3–5 s | 0.357 / 0.211 / 0.087 / 0.000 | 0.235 / 0.191 / 0.107 / 0.122 | 0.250 / 0.182 / 0.121 / 0.138 | 0.210 / 0.129 / 0.039 / 0.070 | 0.202 / 0.228 / 0.067 / 0.051 |

- **Cover.** With the layer on, the cover gets stronger overall, but all of it at 0–1 s (0.42–0.46 against 0.18 in the data). The slope against the gap, inverted in V2, is *more* inverted. The cover input is the threat of the car behind, which is largest at small gaps; the data's cover grows with the gap.
- **Undercut.** More attempts, mostly at 0–1 s. Success at 3–5 s moves toward the data at Monza 2024 (0.255 → 0.143, data 0.061) and away at Monza 2023 (0.214 → 0.280). Success at 0–1 s stays below the data (0.70–0.77 against 0.84).
- **Overcut** barely moves.
- On the replay (37 races, layer on, direct replay) the cover slope is −0.047, against +0.123 in the data and +0.011 with the layer off.

## Runtime

**`run_monte_carlo`, LEC, 1000 scenarios, 12 workers** (wall time). The runs went one after another with nothing else on the machine, but the machine was very unsteady: identical work varied by more than 2×.

| Run | Code | Races | Wall time | Top plan |
|---|---|---|---|---|
| before (with other jobs running) | main (1914486) | 17,070 | 1,945 s | `M-H_p25~w2c0u0sn0` |
| main_1 | main (worktree of 1914486) | 17,070 | 1,261 s | same |
| on_1 | this change, layer on | 20,710 | 1,054 s | same |
| off_1 | this change as shipped (layer off) | 17,070 | 784 s | same |
| main_2 | main | 17,070 | 969 s | same |
| on_2 | this change, layer on | 20,710 | 2,309 s | same |

- **Not under 10 minutes, even before this change.** main itself took 13–21 minutes on this machine today (the README's 8 minutes came from a quieter machine). The absolute times measure the machine more than the code.
- **The shipped state (layer off)** runs the same races as main, with the same results (17,070 races, same top three). It also has the same per-race cost: in a paired serial benchmark (80 races, alternated twice), 0.2542 / 0.2542 s per race against 0.2523 / 0.2516 s for main (1.01×). Restricting the projection to cars inside their pit window saves almost nothing, because few deciding cars are forced or blocked on a lap.
- **With the layer on**, the per-race cost is **1.15× in CPU time** (1.18× wall). That is a paired serial benchmark of 4 × 40 races, alternated off/on: 0.263 against 0.303 s CPU per race. On top of that, the optimiser stages 21% more races (20,710 against 17,070), because the scores of its candidates move closer together. The layer on would cost about 1.4× main's Monte Carlo time. Together with the rejoin terms' 1.18× (`docs/rejoin_model.md`), that is outside the plan's 1.25× budget against V2.

## Decision

- **Anti-goal:** passes (replay rows, SC call-lap share, Monza Spearman and position MAE). The §7 fallback was therefore not triggered.
- **Held-out agreement:** fails. The layer's purpose is to move the decision statistics toward the data, and out of sample it moves them away in 4 of 5 folds, at any strength. At Monza it makes the cover slope worse, the one reaction V2 had wrong.
- **Shipped: off** (`strength` 0, the fitted weights kept). With the layer off the simulator is byte-identical to the baseline (`test_zero_strength_is_byte_identical`), and `build_setup` sets `setup.strategist = None`. This is stricter than §7 alone, which would ship a layer that passes the anti-goal. The project manager can turn it on with `strength` 1. The measurements above are what that would give.
- **What would help** (not done here, to avoid choosing feature forms by their fit): a cover input that grows with the gap (for example whether covering now keeps the position, rather than the threat), and a "pit window opened" term for the stops 1–3 laps apart at 2–5 s, which look like plan synchronisation more than undercuts.

## Compatibility

- **Old model files** load and predict unchanged; the layer has its own config. No config file, or strength 0, means off.
- **No new dependency** (`scipy`, already used by `pace_variability`, runs the Powell search).
- **Seeded tests:** no seed moved. With the layer off, every race is byte-identical to the baseline.
- **Projection only for cars inside their window:** `pit_features(..., open_only=True)` from `choose_stops`; the reactive target's own call projects as before (Task 5 builds on it).

## Design of the shift

For a car in its pit window:

`shift = strength × (w_undercut · x_undercut + w_cover · x_cover − w_stay_out · x_stay_out − w_traffic · x_traffic)`

and `p = σ(logit(p_baseline) + shift)`. Outside the window the shift is exactly 0 and `p` is the baseline value bit for bit.

| Term | Sign | Input `x` (seconds, capped) | Play |
|---|---|---|---|
| `undercut_attempt` | + | where `undercut_projected_ahead`: the undercut margin with its one-car rejoin cost replaced by the projected traffic cost | stop now: it puts me ahead of the car directly ahead after that car's stop next lap |
| `cover` | + | where the car behind stopped last lap: its undercut threat on me on that lap (`threat_behind_lag1_s`) | answer the car behind's stop; a bigger threat (usually a smaller gap) raises it more |
| `stay_out` | − | where a stop 1–3 laps later rejoins in clear air: the overcut value (`overcut_value_s`) | the overcut pays and a later stop is clean: stay out |
| `traffic` | − / + | stop now in traffic, a later stop (1–3 laps) in clear air: the traffic cost now (lowers it). Stop now in clear air, every later stop in traffic (the gap closes): traffic cost now − the mean cost of a blocked rejoin (< 0, raises it). Otherwise 0 | stop now vs stay out k laps |

**No double counting.** The baseline hazard already prices the level of the stop-now projection: positions lost, traffic cost and clear air. The strategist sees only the comparisons the baseline cannot: now against later (k ≤ 3 laps), now against the car ahead's stop, and the threat behind a car that has just stopped. The weights are then fitted on top of the baseline, to the gap that remains between the baseline replay and the data statistics.

**Pit window.** The shift is 0 unless:

- the lap is green (no SC, VSC or red flag; the SC/VSC stops are the baseline's `sc_gain` and SC terms);
- the stop is neither blocked nor forced (`pit_decision.forced_and_blocked`);
- the set has run at least the circuit's minimum stint (`strategy_generator.fit_min_stint_laps`, the 5% quantile of planned stints, stored in the config: global Soft 5 / Medium 8 / Hard 13 laps);
- more than 3 laps are left (with fewer, "stay out k laps, then stop" is not an option and the stop gain's stop-next-lap scenarios have no full horizon).

**Projection only for cars inside their window (reviewer note 1).** In the simulator, `pit_features(..., open_only=True)` projects only the deciding cars whose stop is neither forced nor blocked; the others get 0 / False, which cannot change their decision. The strategist reuses that one projection: it does not run a second one.

**Stay out k laps, derived cheaply.** `later_clear_air` moves the stop-now projection's inputs k = 1, 2, 3 expected laps on: every car crosses the line at `start + k × expected lap`, the stopping car rejoins its pit loss after its own line. Clear: nobody within 2.5 s ahead at that point (`project_rejoin`'s `clear_air` at k = 0). Approximations: each car keeps its expected lap at the horizon's middle, nobody else stops, nobody passes and no SC comes. It is one (cars × field) array operation per k and lap. In the dataset, `add_stay_out_state` builds `clear_air_later` from the start-of-lap state of the lap only, as `rejoin_data.lap_projection` builds the projection.

**Lead lap (reviewer note 3).** The dataset puts a car on the lead lap when it started the lap less than the field's median previous lap after the leader (`rejoin_data`); the simulator uses `laps_down == 0`. The two differ only for a car about one lap down.

**`undercut_threat` (reviewer note 4).** It stays out of the baseline (it passes alone only weakly, +0.9 on 2023 → 2024 at 0.1 SE). The strategist's cover term carries that behaviour, from the threat of the car behind once it has stopped.

**No random draws.** The strategist reads deterministic inputs only. The cars' pit uniforms are pre-drawn per car and lap (`CarStreams`), so common random numbers hold (`test_rivals_draws_unchanged`).

**Config** (`config/strategist.json`): `strength` (0 = off), `weights`, `caps` (90% quantile of each input's positive values on the window rows of the model data), `blocked_cost_s` (mean traffic cost of a stop-now rejoin that is not in clear air), `min_stint_laps`, and the fit's record. No file or strength 0 = off: `build_setup` then sets `setup.strategist = None`.
