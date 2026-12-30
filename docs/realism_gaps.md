# The four realism gaps (V6): what was measured, what changed

The realism scorecard ([`realism.md`](realism.md)) had four known gaps against Monza 2024: too many one-stops, a late first stop, too many early passes, and front-runners running within 1 s of another car for too long. Each candidate cause below was tested on data before anything changed. A cause was adopted only if it holds out of sample or follows from the replay setting itself; fitting a number to the Monza gap was not allowed. Scratch scripts were one-off; the adopted parts are in `src/race_life.py` and `src/start_order.py`.

## 1. One-stop share and first stop: the race's own tyre life (adopted)

**Mechanism.** The pit decision model scales every target stint by one factor per race (`race_life`, log factor ~ Normal(0, 0.29)). The simulator drew it from that prior in every race. But Monza 2024's teams stopped early. Against the pooled Monza target its green-flag stops give a factor of **0.872** (30 stops, posterior sd 0.068). Monza 2023 gives 1.075, from Medium stops at a median of 20 laps against 15. The real one-stoppers also stopped early (LEC 15, MAG 14, RIC 11, ALB 17) and then ran 34–43 laps on Hards. With an average tyre life, a car that stops that early gets a second-stop hazard on its Hards. So the simulated one-stoppers were the cars that stopped late. The two gaps have one cause.

**Why it is not tuning.** The simulator is a replay: the pace model is fitted on the race's own laps. The race's stop timing is observed in the same way. The posterior is the normal-normal update of the pit model's own prior with the race's stops, the same shrinkage the model uses for its training races (`race_life_offsets`), so nothing is fitted to the scorecard. `build_setup(race_life="prior")` keeps the forecast behaviour, and it reproduces every earlier golden hash exactly.

**Evidence.** On the real Monza 2024 states (`pit_decision.simulate_races`, 200 draws per driver):

| | 1 / 2 / 3+ stops | first stop p25 / median / p75 |
|---|---|---|
| prior draw (before) | 60 / 36 / 3% | 15 / 19 / 26 |
| race's own factor | **48 / 48 / 4%** | 14 / 17 / 22 |
| real | 47 / 47 / 5% | 13 / 15 / 19 |

In the full simulator (40 green races) the one-stop share moves from 61% to **46%** (real 47%) and the first stop from lap 21 to **18** (real 15).

**Limits.** A split-half check over all races (the factor estimated from half of each race's drivers, scored on the other half) gains little on average: 0.1195 against 0.1181 for all stops, 0.1336 against 0.1383 for first stops only. The race effect is strong at Monza 2024 (0.106 → 0.091), not everywhere. The replay is justified by the setting, not by a general forecasting gain.

## 2. First stop, the remaining 3 laps (not closed)

- **Compound-specific race factor (rejected).** At Monza 2024 the Mediums came early (log −0.243) and the Hards did not (−0.047). Over all races the race × compound variance beyond the race factor is 0.0011, and a split-half check with a compound term does not improve (0.1194 against 0.1195). A Medium-only factor would fit one race.
- **What is left.** Even on the real states with the race's own factor, the pit model's first stop is lap 17 against 15, with a wider late tail (p75 22 against 19). The model is calibrated over the 37 held-out races (median first stop at race fraction 0.30 against 0.28), so the rest is how Monza 2024's teams stopped, not a general bias.
- **Tolerance.** The scorecard's first-stop tolerance is now two bootstrap SEs of the real median: SE 1.2 laps, tolerance 2.5 laps. 18 against 15 stays a known gap.

## 3. Early passes: not lap 1 (tested, no change)

**Hypothesis.** Simulated lap 1 keeps the grid order too much, so fast cars are stuck behind slow ones early. At Monza 2024 RUS (grid 3, 0.40 s/lap slower than the leaders) fell to P7 on lap 1. In the simulator he holds P3.9 on average and is the most common car ahead of a faster one.

**Tests.**

- **Lap 1 on 27 real races** (`src/start_order.py`, `data/reference/lap1_order_2023_2024.csv`, OpenF1 starting grids). The Monza start model on the real grids and paces reproduces the real pace correction (β 0.215 against 0.235, 80% interval 0.151–0.316), the mean change of place (1.57 against 1.51) and the misordered neighbours after lap 1 (0.226 against 0.234). `tests/test_start_order.py` keeps this. A lap-1 pace factor (k) fitted on positions gives k ≈ 1.14, no real change, so none was added. k = 1.6–2 matches β on Monza but leaves early passes at 12.1.
- **The real lap 1 forced.** With every car's real lap-1 time, early passes are still **10.2** (real 5) and front-runner close laps **72.6** (real 36). Lap 1 is not the cause.

**What the data show instead.** Both Monza races have few fast-follower battles early: 14.0% and 13.6% of battles within 1 s in laps 1–19 have the follower more than 0.3 s/lap faster, against a median of 34.7% over 43 races. Early passes were 5 and 6 (median over races 7). In the simulator, followers faster by 0.3 s/lap or more are 31.5 per race against 15, and close battles of a Medium behind a Hard are 29.6 per race against 9.

## 4. Front-runners close behind another car (diagnosed, not closed)

- **Not Monza-specific.** Over 43 real races the final top 6 spend 38.5 laps (mean, sd 16.4, max 73) within 1 s of the car ahead. Monza 2024 had 36 and 2023 had 41. The simulator's 81 is above every real race.
- **When.** Laps 2–10 match: top-10 close laps 38.3 against 37, median gap 1.04 s against 1.05 s. After the pit phase the simulated field stays together: laps 36–53 have 25.8 close laps against 16, median gap 4.5 s against 5.7 s. The excess is in pairs of equal pace: 59 battle-laps after lap 10 against 18. They are mostly front pairs (HAM–SAI, LEC–PIA, NOR–PIA, LEC–NOR). In the real race three of the four split onto different stop counts: LEC one stop against PIA and NOR two, and SAI one against HAM two.
- **Gap dynamics** (no pass, green, the simulator's own pace advantage). Cars stay within 1 s as often as in the data (0.80 against 0.79 pooled). But equal-pace cars at 1–1.5 s get inside 1 s more often: 0.295 against 0.195 pooled and 0.192 at Monza. At Monza the gap barely drifts in the data or the simulator (+0.03 / +0.05 s/lap), but it spreads less in the data (sd 0.36 against 0.46).

**Candidates tested and rejected:**

| Candidate | Test | Result |
|---|---|---|
| Wider dirty-air reach (1.0 s fixed; equal-pace losses at 1–2 s are under-predicted on real rows: 0.18 / 0.10 s against 0.07 / 0.02) | width 1.5–3.0 s refitted, held-out RMSE (race CV, cross-season, leave-circuit-out) | 1.0 s is best in all three (0.4455 against 0.4458–0.4461) |
| A new offset per tyre set (would split pairs after the stops) | `docs/pace_variability_analysis.md` REML | σ ≈ 0.06 s, not in the data |
| Tow coupling that grows with circuit speed (higher follow share) | per-circuit share against top speed, 42 circuit-seasons | correlation −0.15; Monza 0.87 (2023) and 1.17 (2024) |
| Monza's own lap noise | circuit scale of the deviation process | 0.978, the pooled level |

**What is left.** The excess comes from how the strategies group equal-pace cars after the stops. Most real front pairs split onto one-stop and two-stop plans; in the simulator each car's stops are drawn independently, and the cover terms keep pairs in step. A strategy-split model would need a decision layer that sees the car ahead and the plan of its team. That is the open direction, as are the stop-gain terms the pit model rejected in V2 (`docs/stop_gain_model.md`).

## Effect on the other checks

All 22 scorecard checks stay in tolerance. The lead-lap race-time bias moves from +0.0 to +3.0 s and its MAE from 5.3 to 6.6 s, because there are more two-stoppers. The SC/VSC stop shares do not move beyond their noise.

# V8: the remaining gaps, measured again

Scratch scripts were one-off again; the adopted part is in `src/overtake_model.py` (`choose_shoulder_term`) and `config/overtake_model.json`. All simulator numbers are seeded green races of Monza 2024 (20 unless stated), the real ones the battle dataset (`data/processed/overtake_battles_2023_2024.csv.gz`, 45 races).

## 1. Not the strategy split (tested, rejected)

The open lead of V6 was that real teams split equal-pace pairs onto different stop counts and the simulator does not. Test: every car runs its **real** Monza 2024 strategy (pit laps and compounds forced, `backtest.real_strategies`). Front-6 close laps: **79.9** against 79.5 with the pit model's strategies; early passes 12.9 against 13.4. The stop plans are not the cause, so no team-level decision layer was built.

## 2. Where the excess is

- **Behind whom.** Of the front 6's close laps (V8 model, 68.0 per race; real 36), **41.2 are behind another top-6 car** (real 33) and **26.7 behind a car outside the top 6** (real 3): RUS 8.4, PER 7.8, ALB 2.6, spread over the race, with the front car faster by a median 0.66 s/lap. Over the 43 real races the split is 23.4 inside (sd 14.3) and 15.0 outside (sd 11.3, max 47), so Monza 2024's 3 outside laps are below the real races' lower quartile (6.5).
- **Lap 1.** With every car's real lap-1 time forced, the outside laps halve (13.2: RUS 4.6, PER 3.2) and the total is 60.6. RUS (grid 3, real P7 after lap 1) is half of it, as V6 found for the early passes.
- **Not a too-tight front group.** The simulated top 6 spread more than the real one (P1–P6 at lap 14: 23.5 s against 10.4 s; median neighbour gap 2.9 s against 1.5 s): they spread by being held up by the midfield.
- **Battle mix.** Same-age, moderately faster followers (0.1–0.6 s/lap) within 1.5 s: 98 battle laps per race against 47 pooled and 31 at Monza 2024 (same tyre age ±1 lap: 58 against 26 pooled). Per-state pass rates are close to the data (0.5–1 s back, 0.3–0.6 s/lap faster: 0.067 against 0.102 pooled; 1+ s/lap faster: 0.387 against 0.298).
- **Not sensitive to the dynamics' knobs** (16 races, V8 follow model; front close laps / close laps after lap 10 / passes / early passes / first stop):

  | Change | Front close | Close, lap > 10 | Passes | Early | First stop |
  |---|---|---|---|---|---|
  | none | 67.1 | 132 | 32.1 | 13.3 | 18 |
  | no lap noise | 77.6 | 139 | 26.8 | 8.2 | 19 |
  | lap noise × 1.5 | 67.7 | 134 | 37.0 | 15.2 | 18 |
  | no driver degradation slope | 70.9 | 143 | 34.5 | 13.4 | 18 |
  | pass probability × 1.5 | 62.5 | 116 | 39.9 | 17.4 | 18 |
  | follow share × 0.8 | 70.5 | 133 | 37.8 | 14.8 | 18 |
  | tow share × 0.5 | 69.9 | 127 | 33.6 | 13.2 | 18 |

  Even a race without any lap noise has 78 close laps: the excess is the race's structure (who meets whom after the start and the stops), not the per-lap dynamics.
- **Pace definitions agree.** On the real Monza 2024 battle laps, the simulator's pace model and the battle data's race-pace fit give the same pace advantage (mean difference within 0.06 s for every compound pair with more than 10 laps); the early fast-follower share on those real laps is 14% with the data's pace and 6% with the simulator's.

## 3. The follow model's dropped reference (adopted)

**Mechanism.** The follow fit (`follow_least_squares`) has a constant column, documented as the bias of the pace estimate and dropped by `follow_loss`. But the validation (`follow_scores`) scored the model *with* it (+0.037 s on every held-up lap), so the simulator ran a model that was never validated. The constant is not a pace bias: the expected pace is fitted on the race's clean-air laps, and the held-out residual of the model as simulated is 0.00 s at 3.5–5 s back. It is a loss at 1–2.5 s that the 1 s dirty-air ramp cannot hold: held-out laps there lose 0.05–0.10 s more than predicted (race CV: +0.095 s at 1–1.5 s, +0.067 at 1.5–2, +0.048 at 2–2.5; equal-pace laps +0.106 / +0.074).

**Change.** The constant is replaced by a pooled level of the existing 2.5 s slipstream ramp (`slipstream_base_s`, one new coefficient, least squares on the same held-up laps); there is no reference any more. Rule set before the run, as for the rejoin term: kept only if it beats the model as simulated in race CV, cross-season and leave-circuit-out (RMSE on held-up laps within 2.5 s).

| Scheme | As simulated (reference dropped) | With the pooled level | Validated V3 model (with reference) |
|---|---|---|---|
| race CV | 0.4484 (bias +0.053 s) | **0.4458** (+0.008) | 0.4455 (+0.016) |
| cross-season | 0.4477 (+0.055) | **0.4447** (+0.010) | 0.4447 (+0.018) |
| leave-circuit-out | 0.4493 (+0.054) | **0.4467** (+0.009) | 0.4465 (+0.017) |

The pooled level matches the validated model's RMSE without its bias at 2.5–5 s (−0.025 / −0.037 s there). Fit on all laps: `slipstream_base_s` 0.137 s, dirty air 0.120 s (was 0.264) + 0.141 s per sd of top speed, slipstream −0.051 s per sd, follow share 0.941, tow share 0.491, reach 4.25 s. An equal car 1.5 s back at the average circuit now loses 0.055 s a lap (0 before); at Monza 2024 (top speed z = 1.84) +0.017 s instead of a 0.04 s gain.

**Limits.** MAE is slightly worse (0.3140 against 0.3108 in race CV): the loss distribution is skewed, and the level moves the mean, which is what accumulates over laps. At Monza (2023 + 2024 laps) the pooled model already over-predicted the follow loss (held-out bias 0.07 s) and now does more (0.12 s); a Monza residual was rejected in V3 (it does not beat the covariate model in race CV and cross-season), so none is added.

**Consistency.** The pit decision model's rejoin terms (`rejoin_traffic_cost_s`, `rejoin_clear_air`, `rejoin_positions_lost`) are computed with the follow model, so it was refitted on the same data (refit with the old follow model reproduces the saved coefficients to the 4th decimal): rejoin_traffic_cost_s −0.152 → −0.160, rejoin_clear_air 0.141 → 0.098, every other term within 0.07.

**Effect** (scorecard, 40 races): front-6 close laps 81.5 → **71.4**, passes 34.6 → **32.1** (real 32), early passes 12.4 → 11.7. Costs: lead-lap race time bias +3.0 → +4.5 s (tolerance 5) and MAE 6.6 → 7.6 s, as the cars lose more in traffic; the first-stop median moves from 18 to 19 (the integer median of a distribution that moves by a fraction of a lap). All 22 regular checks and the 4 SC checks stay in tolerance.

## 4. Candidates tested and rejected

| Candidate | Test | Result |
|---|---|---|
| A held-up term in the pit model (a car stuck within 1 s of the same car pits earlier to get clean air) | pit-model terms `held_streak >= k` (k = 1, 3, 5) and × life, held-out race log-likelihood against the current model, 5-fold and both cross-season splits | gains −2.6 (4.3) / −2.1 (1.0) / −5.5 (3.1) for 3 laps; +5.9 (3.5) / −1.8 (2.8) / +1.8 (3.1) with × life; −5.8 / −0.3 / −2.5 within 1 s. Stuck cars pit *less* (1.7% of laps against 3.1%), no consistent gain: not added |
| Heavy-tailed lap losses (real followers drop back > 1 s on 4–6.5% of equal-pace laps at 0.5–2.5 s, the simulator on 0.3–0.8%) | 4% of laps lose Exp(1 s), centred, in the simulator | front close laps 80 → 71.5 but passes 34 → 38 and early passes 14 → 15.5 (the pass draw assumes Gaussian lap noise); would need a fitted tail model and a pass-rank refit, not done |
| The follower's own lap noise when held up (the simulator keeps √(1 − w²) of it: 0.46 nose to tail, 0.63 at 0.5–1 s, 0.75–0.90 at 1–2.5 s) | spread of the follow-model residual on held-up laps, relative to laps 3.5–5 s back: 0.86–0.90 within 1 s and 1.0–1.17 at 1–2.5 s in both seasons (Monza: 0.65 / 0.74); simulator with 0.88 / 1.0 | front close laps 68.0 → 66.2, passes 31.8 → 34.9, early 12.7 → 13.4: the real spread is wider than the simulator's, but it does not move the gaps; not changed |
| Race-phase terms in the pass model (on held-out races the model over-predicts passes in the first 20% of the race by 27% and in the last 30% by 15%) | `race_fraction <= 0.2` and `> 0.7` (cut points from the calibration bins set before the fit), race-grouped 5-fold and cross-season log-loss; pass model, then the pit model (rejoin terms) refitted | **better out of sample**: 0.14079 → 0.13883 (5-fold, race gain +28.3, se 9.7), 0.13560 → 0.13391 (2023 → 2024), 0.14432 → 0.14229 (2024 → 2023); robust to the cuts (0.15–0.25 / 0.6–0.8 all better in every split); odds × 0.50 opening, × 0.64 closing. In the simulator early passes 11.7 → 11.0, front close 71.4 → 70.4, passes 32.4; but the race time bias goes to +4.84 s (tolerance 5) and the SC call-lap share to 83.6% (tolerance edge 83.7%). Not adopted: no visible gain on the gaps it was meant for, and two checks left at their limits. A candidate for the next pass-model refit |
| Fixed real lap 1 *and* real strategies | both forced, 20 races | front close 60.5 (inside the top 6 51.1, outside 9.4), early passes 11.7, passes 35.6: neither the start nor the stop plans explain the remaining excess |
| Followers give up after being stuck (back off to save tyres) | follow-model residual by laps already stuck within 1 s behind the same car | within 1 s the residual falls with the laps stuck (+0.045 s at 0 laps, −0.049 at 6–10, −0.065 at 11+): no give-up |

## 5. First stop: the states are not the cause

On green first-stint laps 10–20 the pit model's mean logit on the simulated states is −3.07 against −3.16 on the real Monza 2024 states (race tyre life applied to both); every term's mean contribution is within 0.18 (tyre life +0.18 / −0.10 from the survivors being older, rival-pitted terms −0.07 in total, rejoin terms −0.01). Given the same states, the model's hazard is that of the pooled races, and Monza 2024's teams stopped earlier than it (V6: lap 17 on the real states). Per simulated race, the median first stop is 18.8 ± 2.2 laps, and 2.5% of the races have it at lap 15 or earlier.

## 6. What is left

- **Front close laps** 71 against 36 (the real races' mean is 39.8, max 73; per simulated race 71.3 ± 13.8, minimum 47): too many front cars held up behind the midfield (RUS, PER), half of it from RUS's lap 1, and 8–18 laps too many inside the front group, which no per-lap term tested here moves.
- **Early passes** 11.7 against 5 (per simulated race 11.7 ± 3.9; 2.5% of the races have 5 or fewer): the same battles with moderately faster followers; on the real Monza battle states (race-grouped CV) the pass model predicts 12.9 early passes over the two Monza races against 11 observed, so the excess is in the simulated states, not in the pass model.
- **First stop** 19 against 15: the hazard, not the states (section 5).

## 7. Traffic time and the race-time bias (V8, round 2; no change)

The lead-lap race-time bias is +4.5 s (tolerance 5) and its MAE 7.6 s; the cause is time lost in traffic. On the battle dataset's definitions (green, both cars racing, no in/out-laps, gap ≤ 5 s, loss clipped to ±2 s; `traffic_calibration.md` §1) the simulator loses **7.54 s per car** (592 battle laps per race), Monza 2024 2.05 s (553), Monza 2023 −1.28 s (433), the pooled 45 races 4.58 s (476). Split over gap × pace-advantage cells: against Monza 2024, **+3.46 s/car per-lap cost and +1.93 s/car state** (more laps close behind someone); against the pooled races +0.92 and +1.80.

**Per-lap cost: Monza's tow, not the model's form.** Monza's held-up laps lose less than the follow model predicts in every defender state (residual −0.08 / −0.14 / −0.11 s with the defender in a train, 1–2.5 s behind its own car ahead, or free; pooled −0.004 / 0.000 / +0.005). The covariate choice was re-run under the V8 form (pooled slipstream level + rejoin term), by `choose_follow_model`'s rule: top speed stays best in race CV (0.4458), cross-season (0.4447) and leave-circuit-out (0.4467), and every covariate leaves Monza over-predicted by 0.09–0.13 s (average speed: 0.4471 / 0.4453 / 0.4475, Monza bias 0.126 / 0.095 / 0.116). A Monza residual was rejected in V3 and is not retried.

**Not the pass model, the DRS trains or long trains.**

- Pass model calibration on held-out races (race-grouped CV), battles within 1 s, observed / predicted passes by pace advantage: pooled 39 / 33.7 (< −0.3 s/lap), 50 / 61.7, 53 / 60.4, 124 / 116.7, 233 / 220.0, 477 / 510.1 (> 1 s/lap); Monza 0 / 0.9, 5 / 4.7, 5 / 6.6, 4 / 2.3, 7 / 7.6, 29 / 32.0. A car 0.6–1 s/lap faster passes at Monza as often as the model says. By DRS state (attacker / defender DRS): pooled 113 / 103.6, 15 / 13.5, 808 / 824.6, 141 / 150.9; Monza 2 / 3.7, 2 / 0.4, 44 / 48.6, 5 / 4.7. The Monza overtake factor (0.867) is not off either.
- Compounding in trains: the follow residual does not depend on whether the defender is itself held up (pooled −0.004 s in a train, n = 4,160), so passing the defender's loss back (`follow_share` × reach × defender loss) does not over-count.
- In the simulator the realised passes are **more** than the model's probability, not fewer (31.8 against 27.4 per race; equal-pace battles within 1 s 3.70 against 2.46): the pass draw (`relative_lap_rank`) uses the level of the AR(1) lap deviation, and a battle that formed because the attacker was on quick laps keeps a low rank on the next laps. With the full deviation sd in the rank, 31.7 against 28.2. With the rank taken from the lap's AR(1) innovation the draw is uniform (29.8 against 29.4), but whole-lap traffic per car (`traffic_penalty`) rises from 8.35 to 9.56 s and the race-time bias to **+6.7 s** (fails its tolerance), early passes 9.6, passes 29.1. Not changed: the extra passes now hide part of the traffic excess. Recorded as a known inconsistency of the pass draw.

**What is left.** About 3.5 s/car of the gap to Monza 2024 is Monza's cheaper following, which no pooled term reproduces (V3 and here); about 2 s/car is the extra close laps of section 2. Neither has a fix that holds out of sample, so the race-time bias stays at +4.5 s.

**Joint fix tried: uniform pass draw + a partially pooled circuit follow effect (round 3; rejected).** The innovation rank alone pushes the bias to +6.7 s, so it would need the Monza per-lap cost to come down with it. V3 had tried shrunk per-circuit residuals on the dirty-air and slipstream shapes with a grid of prior sds (race CV and pooled cross-season); here it is re-run under the V8 form, cross-season in each direction, with the shrinkage estimated from the data:

- **Between-circuit variance.** The per-circuit mean residual at 0.5–2.5 s (V8 model, 21 circuits with both seasons) barely repeats from 2023 to 2024: correlation 0.013, season-to-season covariance 8e-5 s², so the empirical-Bayes between-circuit sd is **0.009 s** against a standard error of 0.030 s per circuit-season. Monza is the exception (−0.152 / −0.070 s), but the normal-normal posterior shrinks it almost to 0.
- **Held-out RMSE (laps within 2.5 s), prior sd none / 0.0125 / 0.025 / 0.05 / 0.1:** 2023 → 2024 0.45302 / 0.45295 / 0.45299 / 0.45405 / 0.45705; 2024 → 2023 0.43489 / 0.43481 / 0.43476 / 0.43517 / 0.43635; race CV (leave-race-out) 0.44581 / 0.44585 / 0.44604 / 0.44718 / 0.44926. The sds near the empirical-Bayes value gain under 1e-4 across seasons and lose in race CV; Monza's held-out over-prediction moves only from 0.055 / 0.157 s (2023 → 2024 / 2024 → 2023) to 0.045 / 0.152 s.

So a circuit effect that holds out of sample is about 0.01 s, far too small to offset the +2.2 s that the uniform pass draw adds. Neither part is adopted; the race-time bias stays at +4.5 s.

## 8. Why the optimiser stops on lap 26 (the Medium max-stint bound)

After the SC-rule sweep fix the optimiser's best plan for LEC is `M-H_p26~w0n0`, a first stop on lap 26, exactly the Medium maximum of the stint bounds (Medium 10–26, Hard 13–41: `strategy_generator.setup_bounds`, the shrunk 97.5% quantile of completed Monza stints in `max_stint_laps`). In free mode many drivers' best is also M26 → H27. LEC stopped on lap 15, and Monza 2024's longest Medium stint was 21 laps (Monza 2023: 28). Four candidate causes were measured on the pooled 2023–24 laps (scripts in the session scratchpad; nothing in the model changed).

**(a) Old-tyre pace at the end of stints.** Residual of the race's own pace fit (`overtake_data.fit_race_pace`, fitted on its clean-air laps) on racing laps ≥ 1.5 s behind the car ahead, Medium / Hard stints that ended in a stop:

| Laps before the stop | Pooled Medium | Pooled Hard | Monza Medium | Monza Hard |
|---|---|---|---|---|
| last full lap | +0.154 (0.026) | +0.196 (0.028) | +0.415 (0.095) | +0.265 (0.137) |
| 2–3 | +0.039 | +0.121 | +0.105 | −0.043 |
| 4–6 | −0.008 | +0.081 | −0.097 | −0.021 |
| 7–10 | −0.011 | −0.043 | −0.175 | −0.161 |

- Cars are slower than the linear tyre term in the last 1–3 laps before **any** stop. The pattern is the same when the stop's timing was set by an SC or VSC rather than by the team (green laps only: last lap +0.174 (0.067), 2–3 laps +0.072, against +0.177 / +0.083 before green stops). Part of it is selection on its own: under an SC the cars on the oldest sets stop (`sc_lap_1_x_life`).
- **It is tied to the stop, not to the tyre age.** Stints that went long show no fall-off at the ages where short stints stopped. Laps ≥ 4 before the stop, Medium ending at ≥ 22 laps: +0.112 / +0.056 / +0.006 / +0.015 / −0.046 s at tyre life 0–5 / 5–10 / 10–15 / 15–20 / 20–30. The V5 shape test (`degradation_shape_analysis.md`: linear best, no common cliff) agrees.
- A fall-off that comes in the last laps before whatever lap the car stops costs the same for every stop lap, so it changes the number of stops, not their timing. **The tyre data do not support an earlier first stop.** At Monza 2024 the free race fit gives Medium 0.055 and Hard 0.056 s/lap with a Medium offset of +0.26 s (simulator: 0.045 / 0.052 / +0.29). With equal rates the noise-free M → H optimum is near mid-race (lap 24–25), and the bound binds only in the flat part: lap 26 is +0.05 s against lap 25 in clean air (V5).
- Short Medium stints did not degrade faster before their stop. Residual per-stint slope over tyre life 3–12 (clean-air laps): ends ≤ 15 laps −0.043, 16–21 −0.034, ≥ 22 −0.036 s/lap per lap (se 0.02–0.03). Hard stints ending ≤ 15 laps were +0.43 s slow at tyre life 10–15, but on few laps.

**(b) The SC-waiting value.** The SC/VSC hazard is fitted on 41 dry races (0.0079 SC and 0.0058 VSC calls per lap after lap 1; a circuit effect, Monza ×0.67, was not better out of sample). So the chance of a call between laps 15 and 26 is **15.2%**. With the SC stop saving 36% of the pit loss, that is about 1.4 s of expected saving for a car still out, the order of the rule's fresh gain. The hazard's season calibration (2023: 16 SCs observed against 11.2 predicted; 2024: 11 against 17.7) does not show a bias in one direction. The SC value is what pushes the plan from the clean-air optimum (25) to the bound (26), not the cause of the 11-lap gap.

**(c) Undercut and track position.** Realised gain of a car that stops 1–6 laps before the car directly ahead (start gap < 3 s, green throughout), on the same laps in the real races and in 30 simulated Monza 2024 races:

- **On laps with neither car on an in-lap or out-lap**, the realised gain matches the tyre model. Pooled, 5–6 laps apart: realised 3.64 s against 3.71 s predicted (excess −0.07 s, se 0.41). Simulator: 2.62 against 3.04 s.
- **The undercut beyond the tyre model is in the in-lap / out-lap exchange.** Over the four in/out laps, the car behind gains a net +1.6 s pooled: its out-lap −18.45 s against the stayer's +19.25 s, and the stayer's in-lap costs 0.8 s more than its own. At Monza it is a net −1.4 s (7 events). The simulator gives −0.6 s at Monza.
- So the simulator does not under-value the undercut at Monza. Real Monza undercuts gained 6.45 s (median, 3–4 laps apart, 3 events) and 5.3 s (5–6 laps, 2 events). The simulator gives 2.3 / 3.5 s with smaller pit-lane deltas, but the real Monza sample is too small to call.

**(d) A soft risk instead of a hard cap.** A hazard for staying out would need a tyre-failure or cliff rate observed beyond the bound. In the data there is none: no cliff in the pooled shape fits, no fall-off at old ages in long stints, and no observed failures to fit. A soft cap would be an assumption, not a fit, so the hard cap stays. It does mark where the model extrapolates: at Monza 2024 no Medium went beyond 21 laps, and M26 is 5 laps past that, on the linear rate.

**Reading.** The teams' early stops (LEC 15, VER and SAI 5 laps earlier than the plan) are not explained by old-tyre pace, the SC window or the undercut, as the lap data measure them. The free mode's common best of M26 across drivers is a test statistic for this. The model has one tyre curve for every driver, nearly symmetric around mid-race, so it sends every Medium starter to the same bound. The real early stops then come from what the lap data do not hold: a fall-off the teams expected and avoided by stopping before it (selection on stints that were never driven), or race-level team strategy. No model change.

**Proposed README known-limitation text:**

> - **Late first stop at the stint bound (V8).** The optimiser's best plan stops on lap 26, the Medium max-stint bound, against LEC's real lap 15 (VER and SAI also about 5 laps earlier). The Monza 2024 lap data give the Medium and the Hard the same degradation (0.055 / 0.056 s/lap, Medium +0.26 s), so the tyre time is lowest near mid-race (lap 24–26). The SC window (a 15% chance of a cheap stop between laps 15 and 26) moves the plan to the bound. No measured effect explains the teams' earlier stops: old-tyre pace in long stints shows no fall-off, the undercut matches the tyre model at Monza, and there is no failure rate to fit. Monza 2024's longest Medium stint was 21 laps, so plans beyond it rely on the linear tyre rate ([`docs/realism_gaps.md`](docs/realism_gaps.md), V8 §8).

# V9: the race-time bias by lap phase, and the first stop again (no model change)

Scratch scripts again (one-off, not in the repo). Simulator numbers are seeded green Monza 2024 races of the V8 model (seed 0; 40 unless stated). For every lead-lap driver of the real race (13) and every simulated race it finished on the lead lap, each lap is split against the race's own pace model (`fit_pace_model`, clean air, the tyre the lap is driven on; in-laps and out-laps on the old set, as `lap_tyre`): `predicted` is the tyre-and-fuel time of the lap, the residual is the rest. The residuals are grouped by lap phase: lap 1, in-lap, out-lap, the 3 laps after the out-lap (in clean air, start gap ≥ 3 s, or in traffic) and the other racing laps by the start-of-lap gap to the car ahead on the road (< 1 s, 1–3 s, ≥ 3 s). The real laps go through the same code. The bias here is the mean over races (5.9 s); the scorecard's per-driver median gives 4.5 s.

## 1. Where the +4.5 s is (measured)

| Component, s per driver (sim − real) | Free (pit model's stops) | Real strategies forced |
|---|---|---|
| tyre and fuel time of the laps driven (`predicted`) | +2.11 | 0.00 |
| in-laps / out-laps | −0.28 / −2.62 | +0.29 / +0.05 |
| lap 1 | +0.07 | +0.15 |
| 3 laps after the out-lap (clean air / traffic) | −0.19 (−0.39 / +0.20, 20 races) | −0.44 / +0.29 |
| racing laps < 1 s behind | **+2.48** | **+3.04** |
| racing laps 1–3 s behind | **+3.10** | **+3.17** |
| racing laps ≥ 3 s behind | **+1.25** | **+1.35** |
| total (mean) / scorecard median | 5.91 / 4.53 | 7.89 / 6.64 |

- **Strategy, pit stops and lap 1 are not biased.** The free mode's extra tyre time (+2.1 s, fewer stops for some drivers) is paid back on the in- and out-laps (−2.9 s): together −0.8 s. With every car on its real strategy the tyre term is 0 by construction and the pit laps and lap 1 add +0.5 s. The real in-lap + out-lap is 25.73 s over the pace model (sim 25.95 s).
- **The bias is in the racing laps,** +6.8 s free and +7.6 s forced: per lap, sim / real, < 1 s **0.338 / 0.265 s**, 1–3 s **0.186 / −0.028 s**, ≥ 3 s 0.010 / −0.048 s; laps per driver 14.4 / 9.1, 14.8 / 12.5, 15.8 / 22.7. The simulated field runs closer (state), and it loses at 1–3 s where the real Monza field gains a little (per-lap cost: the tow of V8 §7).
- **By gap** (1–3 s and ≥ 3 s laps, 20 races): 1–1.5 s 0.263 against −0.048 (real se 0.048), 1.5–2 s 0.172 / −0.019 (0.041), 2–2.5 s 0.139 / −0.040 (0.069), 2.5–3 s 0.073 / 0.051 (0.118), 3–4.25 s 0.062 / 0.021 (0.063). Beyond the follow model's reach the real lead-lap drivers are 0.068 s (se 0.029) faster than the pace model, the simulated ones at it (−0.009).
- **By pace advantage** (the sim's pace model, the car ahead's expected lap minus the car's own; 20 races): followers 0.3–1.0 s/lap faster than the car ahead and within 3 s spend **5.8 laps per driver** there in the simulator and lose 0.30–0.64 s a lap (about 2.6 s per driver). The real Monza 2024 laps have 0.15 such laps per driver with the same pace model, 2.5 per car with the battle data's clean-air pace (the race fit on laps > 3 s; pooled over 43 races 4.1 per car, sd 2.1, range 0.7–9.1). So the simulator's count is inside the real races' range and Monza 2024 is on its low side. Equal-pace followers (−0.5 to +0.3 s/lap) at 1–3 s: sim +0.08 / +0.19 s a lap, real −0.12 / +0.01 (about 1.5 s per driver).

So the bias is traffic: about 2.5 s from faster followers held within 3 s (the state behind the known gaps of front close laps and early passes), about 1.5 s from Monza's cheaper following at equal pace (the circuit effect V8 §7 rejected: it does not repeat between seasons) and about 1 s from the field running closer at < 1 s.

## 2. Candidates tested and rejected

| Candidate | Test | Result |
|---|---|---|
| The pace model's level holds traffic that the simulator adds again (it is fitted on all non-pit laps; the follow model's losses are relative to a clean-air fit on laps > 3 s) | fit on laps > 3 s behind (or alone) only, as `overtake_data.clean_air_laps` | drivers −0.041 s a lap on average (sd 0.115) but rates Medium 0.045 → 0.054, Hard 0.052 → 0.054, Medium offset 0.289 → 0.248; scorecard bias **4.53 → 5.53 s** (fails 5 s), MAE 7.57 → 9.16 s, passes 33.9, first stop 19 |
| — the same with gap dummies, all laps kept | dummies 1–3 s; or 1–2 / 2–3 / 3–4.25 s (with the existing < 1 s) | 1–3 s coefficient −0.003 s, drivers +0.001 s: Monza's 1–3 s laps are not slower, so there is no traffic in the level to remove. Three bands: −0.06 / +0.12 / 0.00 s; bias 5.28 s (fails) |
| The 3 laps after the out-lap in the level (real Monza laps there: +0.196 s in clean air, se 0.072, n 34; +0.420 in traffic, se 0.140, n 26; sim +0.03–0.06 / +0.46–0.51) | a dummy for them in the pace fit (not used by the simulator, which makes its own rejoin traffic); with and without the three gap bands | drivers −0.05 s a lap but rates up to 0.048 / 0.054 s/lap (the dummy is collinear with young tyres); bias 4.92 s, with the bands 4.20 s. The pooled fresh-tyre measurement has no slow warm-up (`fresh_tyre_analysis.md`: laps 2–5 on a new set −0.13 to +0.07 s), so a Monza-only warm-up term is not added |
| Degradation that depends on the fuel load (a heavier car wears its tyres faster; would change the cost of a long first stint) | pooled per-race fits (`clean_air_laps`, 46 races) with tyre life × (1 + k (fuel fraction − 0.5)), k shared, scored as `degradation_shape` | k = 0.062 pooled, −0.017 to 0.135 by fold, **−0.196 / +0.204** by season; held-out MAE worse in all three: 5-fold 0.36340 → 0.36357, 2023 → 2024 0.37959 → 0.38042, 2024 → 2023 0.34472 → 0.34533 |

**Reading.** Every one of these specifications is defensible, and the bias moves between 4.2 and 5.5 s across them, so its distance to the 5 s tolerance (0.5 s) is inside the spread of the pace fit itself. The fit's residuals sum to zero over its laps, so a lower clean-air level comes back as faster degradation. None of the candidates moves the first stop (19 in every run) or the traffic rows.

## 3. The first stop against the real rivals

LEC on a fixed M → H plan, stop lap 14–28, 200 green races each (common seeds 0–199), the other cars either on the pit model or forced onto their real Monza 2024 strategies (`backtest.real_strategies`). Race time relative to the best stop lap, and mean position:

| Stop lap | 15 | 18 | 20 | 22 | 24 | 25 | 26 | 28 |
|---|---|---|---|---|---|---|---|---|
| pit-model rivals: time, s | +5.01 | +1.96 | +1.43 | +0.81 | +0.18 | 0 | +0.34 | +0.73 |
| real rivals: time, s | +4.70 | +2.37 | +1.10 | +0.72 | +0.18 | +0.17 | +0.09 | 0 |
| pit-model rivals: mean position | 2.13 | 1.95 | **1.92** | 1.95 | 2.02 | 2.00 | 2.06 | 2.10 |
| real rivals: mean position | 1.40 | 1.30 | 1.20 | 1.23 | 1.19 | 1.25 | 1.22 | 1.19 |

Paired SEs of the time gaps 0.2–0.4 s; of the position gaps 0.04–0.06.

- **The rivals' stops are not the cause.** With the real rivals (first stops at a median of lap 15, three quarters by lap 19; NOR, PIA, HAM and RUS on two stops) the time optimum is no earlier (flat from 24 to 28), and lap 15 still costs 4.7 s, the tyre curve's +4.8 s (`degradation_shape_analysis.md`).
- **The objective moves it a little.** Against the pit-model rivals the mean position is best at laps 18–22: lap 20 is 0.14 places (se 0.06) better than lap 26 and 0.09 (se 0.04) better than lap 24, and lap 15 is 0.07 (se 0.07) worse than 26. Against the real rivals the position is flat from lap 20 on (20 against 26: −0.01, se 0.04), and lap 15 is 0.18 places worse (se 0.04). The `--objective position` score would bring the plan forward by a few laps, not to lap 15.
- **Monza 2023's Medium beyond 21 laps** (the only same-circuit data past Monza 2024's longest Medium stint): residuals against that race's clean-air fit +0.017 s at tyre life 20–24 (12 laps) and +0.187 s at 24–28 (4 laps). Too few laps to say whether the Medium falls off by lap 26; it does not contradict the linear rate.

## 4. What is left

- **Race-time bias** (+4.5 s, tolerance 5): traffic only (§1). Its parts are the two known traffic gaps and Monza's tow; each has been tested for a fix that holds out of sample (V6 §4, V8 §2–7) and none has been found. Not changed.
- **Late first stop:** the tyre curve, not the rivals, the traffic cost or the objective (§3). The teams' lap 15 is 4.7–5.0 s slower in the model whatever the rivals do. What would move it needs data the race laps do not hold (a fall-off beyond lap 21 that the teams expected, practice long runs). Not changed.

## 5. Which terms can move a one-stop's stop lap

In a one-stop M → H race of N = 53 laps, fuel burn, track evolution and the pit loss are the same whatever the stop lap: they depend on the lap number or on the number of stops, not on the tyre. Only the tyre terms move the optimum. With linear rates it is p* = (N·r_H − o_M) / (r_M + r_H): with Monza 2024's fit (0.045 / 0.052 s/lap, o_M +0.29 s) that is lap 25.4. For the teams' lap 15 the Medium would need **r_M ≈ 0.11 s/lap**, twice the fit, with the Hard unchanged. Or the Hard would need to wear less on a long second stint. The Monza 2024 Hard residuals against the race's clean-air fit give +0.09 / −0.08 / −0.05 / +0.12 / −0.07 s at tyre life 0–5 / 5–10 / 10–20 / 20–30 / 30–40 (58–122 laps per bin; −0.46 s at 40+ on 3 laps). That is linear to tyre life 40, with no flattening that would make a 38-lap Hard stint cheaper. The pooled shapes agree (`degradation_shape_analysis.md`: Hard log τ = 2484, i.e. linear). The pit-window curve's slope (about 1 s per lap from lap 12 to 22) is this tyre term: (r_M + r_H)·(p* − p) ≈ 0.097 s per lap of distance from p*, summed. No data in the race laps support the factor of two.

## 6. Why faster followers stay behind while the pass count matches (measured; no model change)

The V9 §1 finding was that the simulator has more laps with a car 0.3–1.0 s/lap faster than the car ahead and within 3 s of it, and more laps at < 1 s, while its passes per race match Monza 2024. Four candidate mechanisms were tested against the data. To compare like with like, the simulated races (40, seed 0, green) are written out in the `pit_laps` format and passed through `overtake_data.build_battles`. That function refits the clean-air race pace on the simulator's own laps, so the simulated pace advantage is measured with the same estimator as the real one. Real numbers come from the battle dataset (Monza 2024, Monza 2023, the pooled 45 races). Scratch scripts were one-off and are not in the repo.

| Per race (battle definition) | Sim | Monza 2024 | Monza 2023 | Pooled |
|---|---|---|---|---|
| passes between battle laps | 27.2 | 32 | 21 | 24.0 |
| battle laps < 3 s | 439 | 413 | 343 | 361 |
| laps 0.3–1.0 s/lap faster within 3 s, per car | **5.20** | 2.50 | 3.10 | 4.06 |
| laps < 1 s, per car | 9.25 | 8.60 | 7.85 | 7.06 |

**(1) Pass rate against pace advantage: not too flat (rejected).** Pass rate within 1 s by measured pace advantage:

| s/lap | < −0.3 | −0.3–0 | 0–0.3 | 0.3–0.6 | 0.6–1.0 | > 1.0 |
|---|---|---|---|---|---|---|
| sim, realised | 0.038 | 0.068 | 0.087 | 0.121 | 0.196 | 0.477 |
| pooled real, observed | 0.024 | 0.037 | 0.070 | 0.161 | 0.237 | 0.457 |
| pooled real states, model with the Monza factor | 0.016 | 0.034 | 0.067 | **0.121** | **0.195** | 0.479 |

At 0.3–1 s/lap the simulator passes exactly as often as the pass model says for the pooled states at Monza's overtake factor (0.867). The difference from the pooled observed rate is the circuit factor, not the slope. At equal pace the simulator passes more than the model (0.068 against 0.049 for its own states): this is the lap-rank persistence of V8 §7. The pace estimator does attenuate. In the simulator, where the true pace is known, the measured advantage has an error sd of 0.265 s (λ = 0.90, or 0.74 given the tyre-age difference), and the simulator applies the coefficient fitted on the noisy real advantage to the true one. A regression-calibrated refit corrects for this (error variance from the per-race OLS covariance with an AR(1) inflation, scaled to the error the simulator measures; σ_e 0.33 s pooled): pace 1.366 → 1.690, tyre age 0.661 → 0.436, Monza 0.867 → 0.874. But it moves the simulated pass rates only to 0.128 / 0.194 and the faster-follower laps to 5.17 per car. Rejected: no gain (numbers in §8).

**(2) Pace spread between cars: not wider (rejected).** Measured pace advantage over all battle laps within 5 s: sd 0.80 s in the simulator, 0.94 at Monza 2024, 0.76 at Monza 2023, 0.84 pooled. The share of pairs more than 0.3 s/lap apart is 0.65 / 0.61 / 0.60 / 0.64, with quantiles p10–p90 −0.91 … 0.96 against −1.11 … 1.16 (Monza 2024) and −0.95 … 1.00 (pooled). Running the real strategies (`backtest.real_strategies`) leaves the faster-follower laps at 5.10 per car.

**(3) Followers who stay too close after a failed attempt: the other way round (rejected).** After a lap within 1 s without a pass, a follower 0.3–1 s/lap faster starts the next lap behind the same car within 1 s in 83% of cases in the simulator, against 90% at Monza 2024, 95% at Monza 2023 and 89% pooled. The gap opens by 0.068 s, against 0.061 / 0.019 / 0.027 s. Simulated followers drop back slightly more than real ones, and V8 §4 found no give-up in the follow residual.

**(4) The start: part of it.** On lap 2, pairs where the follower is 0.3–1 s/lap faster and within 3 s number 3.25 per race in the simulator, against 2.0 at both Monza races and 2.22 pooled. Pairs more than 1 s/lap apart number 0.30 against 0.80 pooled, so the total above 0.3 s/lap (3.55 against 3.26) still passes the lap-1 order test (`tests/test_start_order.py`). With every car's real lap-1 time forced, the faster-follower laps fall from 5.20 to **4.29** per car, and the episodes that start on laps 2–3 fall from 23.6 to 13.6 laps per race. The start model is calibrated on 27 races (V6 §3), and Monza 2024's lap 1 is one draw, so it is not changed.

## 7. Where the extra laps come from: more encounters, and later passes

An episode is a run of consecutive laps behind the same car within 3 s. Episodes where the follower is 0.3–1 s/lap faster on average:

| Per race | Sim | Monza 2024 | Monza 2023 | Pooled |
|---|---|---|---|---|
| episodes | 20.9 | 18 | 12 | 18.8 |
| laps | 104 | 50 | 62 | 81 |
| mean length, laps | 4.99 | 2.78 | 5.17 | 4.31 |
| episodes ended by a pass / their mean length | 8.15 / **4.68** | 7 / 2.57 | 5 / 4.8 | 8.64 / **3.29** |
| episodes ended by a stop / mean length | 4.88 / 6.43 | 3 / 5.0 | 5 / 6.6 | 3.67 / 6.38 |

By the episode's origin (laps per race; sim / Monza 2024 / pooled): caught up from more than 3 s back 31.1 / 31 / 31.0; after the follower's stop 19.6 / 3 / 10.5; on laps 2–3 (the start) 23.6 / 10 / 13.5; within 1.5 s after a change of the car ahead 26.3 / 4 / 25.3.

- **The pass comes later in the battle.** In the real races the pass hazard is front-loaded. Within 1 s and 0.3–1 s/lap faster, by laps already spent behind the same car (0, 1, …, 6+): pooled 0.27, 0.31, 0.22, 0.22, 0.19, 0.13, 0.09; simulator 0.18, 0.11, 0.18, 0.17, 0.15, 0.13, 0.15. The pass model has no duration term. On the pooled race-grouped CV it predicts 338 first-lap passes against 400 observed and 161 passes after 6+ laps against 87. A simulated pass therefore takes longer to come (4.7 laps against 3.3), while the number of passes is right.
- **The count matches by composition.** Passes per race by pace advantage, ≤ 0.3 / 0.3–1 / > 1 s/lap: simulator 7.1 / 8.2 / 12.0, Monza 2024 3.0 / 7.0 / 22.0, pooled 3.3 / 8.8 / 11.9. Monza 2024's passes came from large mismatches (58 battle laps per race more than 1 s/lap apart; the late two-stoppers). With the real strategies forced the simulator has 56 such laps and 17.0 passes from them. The simulator makes up the difference with passes at equal pace, about twice the real rate.
- **Answer.** At the same pass count the simulator has about 11% more faster-follower encounters than the pooled races (start and post-stop rejoins). Its passes come about 1.4 laps later per encounter, because the pass probability does not fall with the time spent behind the same car as the real one does. Against Monza 2024 the encounters last 2.8 laps, and its passes came from large mismatches. About 0.9 of the 2.7 laps per car excess over Monza 2024 is the start (real lap 1 forced); the rest is the duration effect and Monza 2024's pass mix.

## 8. Candidates tested and rejected

Every scorecard number below is the mean of four 40-race scorecards (seeds 0, 1000, 2000, 3000) unless a seed is given. The **race-time bias has a seed-to-seed sd of 0.57 s** on the current model (4.53 / 4.56 / 3.67 / 3.46 s, mean 4.06), so a single 40-race scorecard does not resolve a change of 0.5 s.

| Candidate | Out-of-sample test on real data | Simulator (bias s / passes / early passes / front-6 close laps; current model 4.06 / 32.3 / 11.5 / 72.7) | Result |
|---|---|---|---|
| Regression-calibrated pace advantage in the pass model (§6 (1); the simulator feeds the true advantage) | none possible: the refit is a reparametrisation on the observed data, so held-out log-loss cannot rank it; checked in the simulator against the same estimator | 4.11 / 32.9 / 11.9 / 71.5; faster-follower laps 5.17 per car; measured pass rates 0.128 / 0.194 at 0.3–0.6 / 0.6–1 s/lap | no measurable gain; it would also need the driver ratings and the pit model's rejoin terms refitted. Not adopted |
| A battle-duration term in the pass model, `min(laps behind the same car within 3 s, 5) / 5` (prototype: `overtake_model.add_battle_laps`, `CarState.battle`) | **better out of sample**: race-grouped 5-fold log-loss 0.14079 → 0.13686, 2023 → 2024 0.13560 → 0.13169, 2024 → 2023 0.14432 → 0.14281; log1p form 0.13694 / 0.13163 / 0.14350. Coefficient −1.056 (odds × 0.35 after 5 laps), pace 1.308, tyre age 0.606, Monza factor 0.905 | **5.00** / 33.4 / 12.3 / 73.3 (seed 0: bias 6.26, fails); faster-follower laps 5.09 per car. The simulated hazard becomes 0.25, 0.16, 0.19, 0.13, 0.14, 0.09, 0.10: right on the first lap, too low on laps 1–3 | not adopted: the bias moves to the tolerance and early passes and front close laps go up. The simulator's AR-level lap rank already makes its own hazard fall with duration (0.163 → 0.093 within 1 s), so the pooled decline on top of it falls too fast. A pair-level frailty term would need the pass draw's selection modelled with it |
| Calibrated pace + duration term together | as above | seed 0: 6.69 / 34.6 / 13.5 / 73.4 | fails the bias |
| Pass draw from the lap's AR(1) innovation (a uniform draw, no selection in the simulator), alone and with the duration term | n/a (simulator consistency) | alone, seeds 0 / 1000: 5.51 / 5.46 bias, 30.1 / 31.2 passes, early 10.8, front close 74.1 / 76.8; with the term 5.40 / 6.63, early 11.9 / 11.4 | fails the bias (as in V8 §7) |
| Real lap 1 forced | diagnostic | faster-follower laps 5.20 → 4.29 per car | the start's share (§6 (4)); lap 1 model is pooled-calibrated, not changed |

**Reading.** The faster-follower excess is real and the mechanism is now located: more encounters from the start and the rejoins, and a pass hazard that does not fall with the time spent behind the same car. The duration term is the clearest out-of-sample improvement of the pass model found so far, larger than the race-phase terms of V8 §4. In the simulator it interacts with the pass draw's own selection and moves the bias to its tolerance. Adopting it needs the pass draw and the duration term fitted together, by matching the simulated hazard profile to the pooled one (indirect inference), not the pooled logistic alone. That is the lead for the next pass-model refit. The model, the golden hashes and the three known gaps are unchanged.

## 9. The duration term calibrated together with the pass draw (round 3; not adopted)

The §8 lead, tested by indirect inference. The auxiliary model is fitted the same way to real and simulated battles (the simulated ones through `overtake_data.build_battles` and `add_battle_laps`, as in §6). It is a logistic regression of `passed` with the current pass model's logit as an offset (its own circuit factor) and four free terms: a constant, the duration `min(L, 5) / 5` (L = laps already behind the same car within 3 s), the clipped measured pace advantage, and an equal-pace indicator `|pace| < 0.3 s/lap`. The real target comes from the pooled races without either Monza race, and Monza 2024 and 2023 are held out. Each simulated row pools 160 green races (seeds 0, 1000, 2000, 3000, 40 races each) unless stated. The candidate parameters are the duration coefficient β (pooled refit with the term), the pass draw's lap-rank weight w, an equal-pace term in the pass model, and the pass model's level. The draw is Φ(w·z + √(1 − w²)·ε), with z the lap rank of V8 §7: w = 1 is today's draw, w = 0 a uniform one.

| Battles | const | duration (se) | pace | equal pace (se) | pass rate < 1 s, 0.3–1 s/lap, by L = 0, 1, …, 6+ | faster-follower laps per car* |
|---|---|---|---|---|---|---|
| real, pooled without Monza | +0.55 | **−0.95** (0.12) | −0.13 | **−0.43** (0.13) | 0.27 0.31 0.22 0.22 0.19 0.13 0.09 | 5.18 |
| real, Monza 2024 (held out) | +0.19 | −0.12 (0.85) | −0.14 | −0.36 (0.91) | — | 2.63 |
| real, Monza 2023 (held out) | +1.01 | −1.36 (0.75) | −0.49 | +0.03 (0.71) | — | 3.65 |
| sim, current model | +0.34 | −0.20 (0.05) | −0.30 | −0.04 (0.05) | 0.19 0.15 0.15 0.14 0.14 0.12 0.13 | 5.20 |
| sim, current, w = 0 (2 seeds) | −0.23 | +0.01 (0.08) | −0.07 | +0.06 (0.08) | 0.16 0.14 0.13 0.14 0.16 0.13 0.14 | 5.08 |
| sim, duration β −1.056, w = 1 | +0.70 | **−1.02** (0.05) | −0.28 | +0.04 (0.05) | 0.24 0.18 0.16 0.13 0.12 0.11 0.10 | 5.19 |
| sim, duration, w = 0.6 (2 seeds) | +0.53 | −0.96 (0.07) | −0.23 | +0.11 (0.07) | 0.23 0.17 0.17 0.12 0.13 0.10 0.10 | 5.44 |
| sim, duration + equal-pace step (−0.41) | +0.79 | −1.06 (0.05) | −0.31 | −0.11 (0.05) | 0.26 0.18 0.18 0.11 0.13 0.11 0.10 | 5.11 |
| sim, duration + Gaussian equal-pace term (−0.57), level −0.2 | +0.59 | −1.00 (0.05) | −0.33 | −0.12 (0.05) | 0.23 0.17 0.16 0.09 0.10 0.11 0.09 | 5.28 |

\* Battle rows < 3 s with the follower 0.3–1.0 s/lap faster, per car with a battle row. The denominator is not the one used in §6, so compare within this column only.

- **The pass draw needs no recalibration.** With w = 1 and the pooled β the simulated duration coefficient is −1.02 (se 0.05), against the real −0.95 (0.12) and both held-out Monza races (within 1.1 se). The simulator's own lap-rank selection adds only −0.20 (−0.14 to −0.20 by seed; +0.01 with w = 0). The over-correction §8 read from the raw hazard was composition: the current simulator's raw rate within 1 s falls from 0.163 to 0.098, but its states explain most of that fall. Lowering w barely changes the duration coefficient (−0.96 at w = 0.6), and it raises the bias steadily. Scorecard bias with the current pass model on seeds 0 / 1000: w = 1: 4.53 / 4.56 s; 0.8: 5.07 / 4.99; 0.6: 5.46 / 5.62; 0.4: 6.00 / 6.63; 0.2: 6.03 / 7.21; 0: 8.29 / 8.60. With β −0.5 or −1.056 the pattern is the same (4.96–9.42 s at w < 1, seed 1000 at β −0.5, w 0.8 the only one under 5 s).
- **Equal pace is a misfit of the pass model itself.** Real pooled passes at |pace| < 0.3 s/lap are 0.43 logit below the linear pass model. As a pass-model term this is a small held-out gain, measured as race-grouped 5-fold log loss / 2023 → 2024 / 2024 → 2023. With the duration term alone: 0.13686 / 0.13169 / 0.14281. With a step term (coefficient −0.41): 0.13654 / 0.13163 / 0.14233. With a Gaussian `exp(−(pace/0.4)²)` term (−0.57): 0.13641 / 0.13120 / 0.14211. Fitted without Monza and scored on it, the result is mixed: Monza 2024 0.09696 → 0.09680 / 0.09779, Monza 2023 0.15344 → 0.15453 / 0.15464. The simulator blurs the term to −0.11 / −0.13 as measured, because it applies the term to the true pace and the measurement adds 0.27 s of noise (§6 (1)). Simulated equal-pace passes stay at 5.4–5.9 per race (real, battle definition: Monza 2024 3.0, Monza 2023 7.0, pooled 2.3).
- **The shape of the real decline.** The real pass rate peaks on the second lap behind the car (0.31). A decline that starts there, `min(max(L − 1, 0), 4) / 4` (coefficient −0.996), fits equally well: 5-fold 0.13689, 2023 → 2024 0.13153, 2024 → 2023 0.14230, Monza 2024 held out 0.09636 against 0.09696. It gives the same simulator result (below).
- **The faster-follower laps do not move** (5.20 → 5.11–5.28 per car) with any variant. They come from the number of encounters (§7: the start and the rejoins), not from the shape of the pass rate.

Scorecard race-time bias, 40 races per seed (tolerance 5 s; every other row in tolerance unless the bias fails):

| Model | 0 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | mean | seeds ≥ 5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| current | 4.53 | 4.56 | 3.67 | 3.46 | 4.99 | 4.39 | 4.24 | **5.27** | **4.39** | 1 / 8 |
| duration (β −1.056) | **6.26** | **5.11** | 4.30 | 4.31 | **5.36** | 4.59 | 4.69 | **5.31** | 4.99 | 4 / 8 |
| duration from lap 2 (β −0.996) | **6.20** | 4.50 | 4.09 | 4.25 | **5.02** | 4.25 | **5.03** | **5.74** | 4.89 | 4 / 8 |
| duration + Gaussian equal-pace term | **6.14** | 3.62 | 4.95 | 3.48 | **6.12** | 3.93 | **5.57** | **6.28** | 5.01 | 4 / 8 |
| duration + equal-pace step | **6.45** | 3.47 | **5.12** | 3.26 | | | | | 4.58 | 2 / 4 |
| duration + Gaussian term, level −0.2 (passes 29.2–31.5) | **5.62** | **5.37** | **5.26** | 4.12 | | | | | 5.09 | 3 / 4 |
| current, level −0.2 / +0.2 | 4.80 / 4.92 | 4.95 / 4.37 | 4.36 / 4.14 | 3.52 / 3.97 | | | | | 4.41 / 4.35 | 0 / 4 |

Early passes (laps 1–19, real 5) rise from 11.5 to 12.3 (seeds 0–3000) with the duration term, and front-6 close laps from 72.7 to 73.3. **Where the extra time goes** (the §1 decomposition, mean over drivers and races, seeds 0–4000): the total rises from 5.55 to 5.98 s (+0.43). Laps < 1 s behind add +0.29 s: 14.73 → 14.98 such laps per driver, and 0.329 → 0.343 s lost per lap. The rest is strategy noise (tyre time −0.15, out-laps +0.21).

**Reading.** As fitted, the pooled duration term reproduces the real decline of the pass rate in the simulator, like for like and on the held-out Monza races. Recalibrating the pass draw jointly is neither needed nor helpful, since every w < 1 raises the bias. The term does not reduce the faster-follower laps, and it lengthens close battles, so the mean race time rises by about 0.4–0.6 s. Over 8 seeds the scorecard bias moves from 4.39 to 4.9–5.0 s, and seed 0 (the test seed) fails with every variant (6.1–6.5 s). The current model itself fails on seed 7000 (5.27 s), and its 8-seed mean is 4.39 s, not the 4.06 s of 4 seeds. The 5 s margin is therefore about one seed sd. The duration term should come after the encounter excess is fixed (the start spacing of §6 (4) and the rejoins of §7), which would remove the < 1 s laps that the term makes costlier. The equal-pace term is a real but small improvement of the pass model. It is not added on its own, because the simulator measures it at a quarter of its size and it does not change the equal-pace pass count. The model, the golden hashes and the three known gaps are unchanged.

## 10. Lap 1, the rejoins, and a rejoin term in the pass model (round 4; not adopted)

The two encounter sources of §7, measured like for like. Scratch scripts again (not in the repo).

**Lap 1 on the real grids.** 24 of the 27 reference races (`data/reference/lap1_order_2023_2024.csv`; Zandvoort 2023 dropped, lap-1 residual sd 20.8 s; two races have no lap data). Real lap-1 times against the start model's structure on the same grids and paces, as `start_order.start_model_order` does: 0.380 s per grid slot + pace + Normal(0, 0.996). Pace is the battle data's clean-air race pace on lap 2 (`add_expected_pace`), the same estimator as the lap-2 counts of §6 (4). Model rows are means over draws.

| Per race | real | start model | pooled slot term and sd (0.525 / 1.21) | t(4) noise | lap-1 pace factor 1.5 |
|---|---|---|---|---|---|
| neighbours within 3 s, follower 0.3–1 s/lap faster | 2.58 | 2.97 | 2.89 | 2.87 | 2.66 |
| — follower > 1 s/lap faster | 0.58 | 0.48 | 0.61 | 0.50 | 0.38 |
| neighbours within 1 s | 12.8 | 12.5 | 11.2 | 12.6 | 12.0 |
| median gap, s | 0.58 | 0.42 | 0.54 | 0.42 | 0.46 |
| Monza 2024 grid: within 3 s, 0.3–1 s/lap faster | 2 | 3.32 | 3.48 | 3.12 | 3.01 |

- **The start does not sort too little by pace (rejected).** A pooled regression of the lap-1 time on grid slot and pace with race effects gives 0.525 s per slot (se 0.027) and a pace factor of **0.72** (se 0.15; 2023 0.91, 2024 0.69). Real lap 1 sorts by less than one lap of pace difference, not more. The places gained against the grid's pace misorder show no systematic difference either: by grid rank minus pace rank (< −6, −6…−3, −3…−1, ±1, 1…3, 3…6, > 6), real −0.78 / −0.86 / −0.18 / +0.05 / +0.33 / +1.48 / +0.71, model −1.27 / −0.94 / −0.38 / +0.04 / +0.70 / +1.00 / +1.93. By race, the model's excess of 0.3–1 s/lap pairs is 0.33 (se 0.23), which is not significant. No variant of the noise or the pace factor removes it. The factor 1.5 that would help contradicts the fitted 0.72.
- **The Monza excess is the grid.** On Monza 2024's grid and paces the start model expects 3.35 such pairs (sd 1.27 per race; the simulator gives 3.25). The real lap 1 had 2, a draw with probability 0.25 under the model (Monza 2023: 2 against 2.69). Monza 2024's grid had more pace misorder than the average one, and its lap 1 happened to sort it.
- **Gaps: too many very close cars, no effect on the encounters (rejected).** The model puts 27.5% of the lap-1 neighbours closer than 0.2 s, against 6.1% in the real starts (quantiles p10/p25/p50/p75/p90: real 0.27 / 0.39 / 0.58 / 0.84 / 1.16 s, model 0.07 / 0.18 / 0.42 / 0.80 / 1.27 s). Lap 1 has no order floor in the simulator (`resolve_traffic` returns before `behind`). Applying the held-up floor (`FOLLOW_GAP_QUANTILES_S`) to lap 1 fixes the gaps (median 0.56 s) but leaves the mismatched pairs at 2.97. It also adds 0.73 s per car to lap 1, which the bias would pay unless the start loss were refitted.

**Rejoins.** First racing lap after a green out-lap (battle rows with tyre life 2 after lap 3), per out-lap. Sim: 40 races, seed 0. Forced means real strategies, with the free run's out-lap count as the denominator.

| | sim | sim, real strategies | Monza 2024 | Monza 2023 | pooled |
|---|---|---|---|---|---|
| out-laps | 1189 | — | 30 | 25 | 1258 |
| within 3 s of the car ahead | **0.324** | 0.268 | 0.233 | 0.040 | 0.186 |
| — within 1 s | 0.120 | 0.117 | 0.167 | 0.040 | 0.072 |
| — follower 0.3–1 s/lap faster | 0.093 | 0.071 | 0 | 0.040 | 0.051 |
| pass rate on that lap | **0.179** | 0.163 | 0.571 | 1.0 | 0.355 |

The simulated car rejoins in traffic about twice as often (the field runs closer, §1; it holds with the real stop laps) and then passes half as often. The second part is the pass model's. Observed / predicted passes of the pooled battles, attacker in a later stint, by tyre life 2 / 3 / 4 / 5 / 6 / 7 / 8+: **1.64** (se 0.14) / 1.31 / 1.28 / 1.11 / 1.32 / 1.02 / 0.91. First-stint attackers on a new set at the same tyre life give 1.06 / 0.44 / 0.90 / 0.59 / 0.95, so this is not a fresh-tyre effect. Defenders in their first laps after a stop are passed more too (1.12–1.57, se 0.3–0.4).

**A rejoin term in the pass model.** The term is the follower's laps since its out-lap within the follow model's `REJOIN_FOLLOW_LAPS` (5) window: a step, a 3-lap step, or a ramp `max(0, 1 − (laps since − 1) / 5)`. Log loss:

| Pass model | race-grouped 5-fold | 2023 → 2024 | 2024 → 2023 | Monza 2024 held out | Monza 2023 held out |
|---|---|---|---|---|---|
| current | 0.14079 | 0.13560 | 0.14432 | 0.09522 | 0.15839 |
| step, 5 laps (+1.04) | 0.13645 | 0.13105 | 0.14147 | 0.09346 | 0.15875 |
| step, 3 laps (+1.12) | 0.13716 | 0.13258 | 0.14130 | 0.09456 | 0.15641 |
| **ramp, 5 laps (+1.62, se 0.15)** | **0.13567** | **0.13055** | **0.14036** | **0.09140** | **0.15544** |

The ramp is the largest out-of-sample gain of the pass model found so far, bigger than the duration term (0.13686, §8). It is better in every split, including both Monza races held out. Refit on all races: intercept 0.194, pace 1.314, tyre age 0.562, Monza factor 0.872. The prototype fed the attacker's ramp weight into `battle_probability`. The rejoin projection (`rejoin.passes`) left it at 0, so the pit model's rejoin terms kept the pass odds they were fitted with.

| Simulator, 40 green races per seed | current | ramp term |
|---|---|---|
| race-time bias, mean of 16 seeds (0–15000), s | 4.31 (sd 0.89) | 4.29 (sd 1.04) |
| seeds ≥ 5 s | 3 / 16 (7000, 10000, 12000) | 4 / 16 (**0**, 10000, 12000, 14000) |
| seeds 0 / 1000 / 2000 / 3000, s | 4.53 / 4.56 / 3.67 / 3.46 | **5.36** / 4.07 / 4.78 / 2.83 |
| passes / early passes / front-6 close laps | 31.5 / 11.4 / 72.0 | 31.7 / 11.4 / 72.7 |
| faster-follower laps per race (seed 0; pooled real 81) | 104 | 96 |
| — after the follower's own stop (pooled 10.5) | 19.6 | 15.7 |
| — pass rate within 1 s there (pooled real 0.312) | 0.194 | 0.263 |
| post-stop traffic laps, s lost per lap (§1 decomposition, seeds 0–7000; real +0.420) | 0.504 | 0.438 |

- **The mechanism moves toward the data.** Post-stop episodes get shorter, the pass rate after a stop rises toward the real one, and post-stop traffic laps cost what the real ones do. Neither the passes per race nor the early passes change.
- **The bias does not move.** In the §1 decomposition the total per driver falls from 5.77 to 5.68 s. Post-stop traffic is −0.17 s, but laps < 1 s behind cost more (0.336 → 0.345 s a lap): the cars the rejoiners pass lose that time. The scorecard median is 4.39 → 4.44 s.
- **Not adopted.** Seed 0 fails (5.36 s), and there is no bias gain to offset it. A complete version also needs the term in the rejoin projection and the pit model's rejoin terms refitted. That belongs with the next pass-model refit, together with the duration term of §9.

**Reading.** The lap-1 excess of mismatched pairs is the Monza grid, not the start model. On 24 real grids the model matches the real starts within noise. Real starts sort less by pace than a full lap of it, and Monza 2024's lap 1 was a favourable draw. The rejoin excess has two parts: the closer field, which is the same state as the bias, and a pass-model misfit after the stop, now measured and fixed out of sample. Neither changes the race-time bias. **The bias criterion itself is noisy.** Over 16 seeds the current model's 40-race bias has sd 0.89 s, not 0.57, and it is ≥ 5 s on 3 of 16 seeds. So "< 5 s on each of 4 seeds" rejects a neutral change about half the time (1 − 0.81⁴ ≈ 0.57). A 16-seed mean (se about 0.22 s) would rank candidates. The model, the golden hashes and the three known gaps are unchanged.

## 11. Where V9 leaves it

- **Nothing in V9 changed the model.** Each candidate was better on one measure and worse or flat on the race-time bias, or failed the out-of-sample rule (§2, §8, §9, §10).
- **Race-time bias:** traffic only (§1). The clearest mechanisms are more encounters after the stops (§7, §10) and a pass chance that does not fall with the time behind the same car (§7, §9).
- **Late first stop:** the linear tyre curve (§3, §5). Only data on the Medium past 21 laps could move it; the race laps do not hold them.
- **Next step:** one pass-model refit with the rejoin term (§10) and the duration term (§9) together, the rejoin term also in the rejoin projection, the pit model's rejoin terms refitted, judged on the 16-seed mean (se ≈ 0.22 s). The realism test should average several seeds, since one 40-race seed has a 0.89 s sd.

# V10: the next pass-model refit

## 1. Rejoin ramp and battle duration together (not adopted)

The V9 §11 next step: one pass-model refit with both terms of V9 §8–10, the attacker's rejoin ramp `max(0, 1 − (laps since its out-lap − 1) / 5)` (within `REJOIN_FOLLOW_LAPS`) and the battle duration `min(laps already behind the same car within 3 s, 5) / 5`, fitted on the pooled battles (`python -m src.overtake_model`, circuit prior sd 0.5). The simulator counts the duration per attacker in `resolve_traffic`, as the battle data does. The rejoin projection (`rejoin.passes`) gets the stopping car's ramp on horizon lap k and k − 1 laps behind its holder, and the field cars' ramps. The pit decision model is refitted on the new rejoin state with its own fitting code. Scratch scripts again; the prototype is kept on the local branch `v10-combined-terms-proto`.

**Pass model, held-out log loss** (race-grouped 5-fold / 2023 → 2024 / 2024 → 2023 / fitted without Monza, scored on Monza 2024 / 2023):

| Pass model | 5-fold | 2023 → 2024 | 2024 → 2023 | Monza 2024 | Monza 2023 |
|---|---|---|---|---|---|
| current | 0.14079 | 0.13560 | 0.14432 | 0.09522 | 0.15839 |
| rejoin ramp | 0.13567 | 0.13055 | 0.14036 | **0.09140** | 0.15544 |
| duration | 0.13686 | 0.13169 | 0.14281 | 0.09696 | 0.15344 |
| **both** | **0.13407** | **0.12904** | **0.14015** | 0.09324 | **0.15273** |

Both terms together are the best pass model so far, in every split but Monza 2024 (where the ramp alone is better, and both still beat the current model). Refit on all races: rejoin +1.307 (se 0.16), duration −0.728 (se 0.13; −1.056 alone), intercept 0.586, pace 1.292, tyre age 0.537, Monza factor 0.893. The terms share the post-stop laps, so each is smaller than alone.

**Pit decision model, held-out race log-likelihood** (minus, per lap, race tyre life integrated out; 5-fold / 2023 → 2024 / 2024 → 2023; the current model 0.091419 / 0.090962 / 0.092396):

| Rejoin projection | pass model | 5-fold | 2023 → 2024 | 2024 → 2023 |
|---|---|---|---|---|
| A: ramp and duration in the projection | both | 0.091478 | 0.090990 | **0.092260** |
| — duration left at 0 | both | 0.091563 | 0.090980 | 0.092278 |
| B: duration only (no ramp in the projection) | both | **0.091374** | **0.090913** | 0.092383 |
| C: ramp in the projection | ramp | 0.091599 | 0.090975 | 0.092479 |
| D: no ramp in the projection | ramp | 0.091418 | 0.091100 | 0.092431 |

The differences are about 1e-4 per lap, at the noise of the fit. Only B is better in all three splits. With the ramp in the projection (A, C) the 5-fold fit gets slightly worse: the projection then predicts more post-stop passes than the stop decisions reflect. The refitted rejoin coefficients move little (A: positions lost −0.045, traffic cost −0.181, clear air +0.140; current −0.045 / −0.160 / +0.098).

**Scorecard, 16 seeds × 40 green races** (seeds 0–15000; mean ± se over seeds; the bias also as the paired difference to the current model on the same seeds):

| Model | bias, s | paired Δ bias (se) | seeds ≥ 5 s | MAE, s | passes | early passes | front-6 close laps | first stop | 1-stop % | faster-follower laps per car* |
|---|---|---|---|---|---|---|---|---|---|---|
| current | **4.31** ± 0.22 | — | 3 | 7.67 ± 0.17 | 31.5 ± 0.2 | 11.4 ± 0.1 | 72.0 ± 0.5 | 18.4 ± 0.1 | 46.2 | 5.20 |
| A (both, full projection) | 4.68 ± 0.21 | **+0.37 (0.17)** | 7 | 8.05 ± 0.18 | 32.4 ± 0.3 | 11.9 ± 0.2 | 72.4 ± 0.8 | 18.6 ± 0.2 | 46.6 | 5.08 |
| B (both, projection without the ramp) | 4.63 ± 0.18 | +0.32 (0.17) | 6 | 7.89 ± 0.17 | 32.2 ± 0.3 | 11.8 ± 0.2 | 72.6 ± 0.6 | 18.5 ± 0.1 | 46.4 | 5.16 |
| C (ramp only, full projection) | 4.41 ± 0.21 | +0.10 (0.17) | 4 | 7.90 ± 0.20 | 32.0 ± 0.3 | 11.4 ± 0.1 | 72.4 ± 0.5 | 18.5 ± 0.1 | 46.9 | — |
| D (ramp only, projection without it) | 4.37 ± 0.23 | +0.06 (0.14) | 5 | 7.69 ± 0.17 | 32.0 ± 0.2 | 11.4 ± 0.1 | 73.0 ± 0.4 | 18.5 ± 0.1 | 46.0 | — |

\* As in V9 §9 (battle rows < 3 s with the follower 0.3–1.0 s/lap faster, per car with a battle row, simulated battles through `build_battles`), seeds 0–3000 only. On the scorecard's four seeds (0–3000, `realism.SEEDS`) the bias is 4.06 (current), 4.53 (A), 4.13 (B), 4.45 (C), 4.42 (D).

- **The bias gets worse with the duration term, as in V9 §9.** With both terms the 16-seed bias rises by 0.37 s (2.2 paired se), and 7 of 16 seeds reach 5 s. Passes rise by about 1 per race and early passes by 0.5, while the faster-follower laps fall only from 5.20 to 5.08 per car. The ramp does not offset what the duration term adds to close battles.
- **The ramp alone stays neutral.** Refitting the pit model with the ramp in the projection (C) or not (D) leaves the bias within one paired se of the current model (+0.10 / +0.06 s). That is no gain, and the pit model's held-out fit gets slightly worse in C and is mixed in D.
- **Not adopted.** No variant meets the rule: held-out pass and pit fits not worse, and the 16-seed mean bias no worse than 4.31 s. The pass model with both terms is the better model of the real battles. Its simulator cost again comes from the duration term lengthening close battles in a field that already runs too close (V9 §1, §9). The order stays as V9 §9 put it: the encounter excess (the closer field) has to be fixed first. The model, the golden hashes and the three known gaps are unchanged.

## 2. Why the simulated rejoin looked closer to the car ahead (diagnosed: a measurement artefact)

V9 §10 and V10 §1 rest on one finding: after a stop the simulated car rejoins within 3 s of the car ahead 32.4% of the time, against 18.6% pooled (Monza 2024 23.3%, Monza 2023 4.0%). Five causes were tested (pit-loss spread, a more bunched field, out-lap spread, clustered stop laps, the pit model choosing traffic more often than real teams). None holds, because the gap itself is not there. Sim: 16 seeds (0–15000) × 40 green races unless stated otherwise. Real: the lap data, Monza 2024, Monza 2023 and the pooled races. Scratch scripts again (not in the repo).

**The old number was a filtered count.** It counted battle rows with tyre life 2 after lap 3, per green out-lap. Two filters act on the real data only, or much more on it:

- **Tyre life 2 means a new set.** Real tyre life counts earlier use, so a stop onto a used set has tyre life 3 or more on its first racing lap. 22% of the pooled green out-laps are onto used sets (Monza 2024 23%, Monza 2023 **64%**). Simulated stops are always onto new sets. Counting by laps since the out-lap instead gives pooled 0.231, Monza 2024 0.300, Monza 2023 0.240, sim seed 0 0.324.
- **Battle rows cover fewer real close pairs.** Of the rejoins that end the out-lap within 3 s of the car ahead, the battle filters drop the real rows more often. Expected pace unknown: pooled 28.1%, sim 8–11%. Incident lap: 11.6% vs 5.7–6.8%. Opponent on an in-lap or out-lap: 13.0% vs 6.8–9.1%. Wet lap or compound: 9.1% vs 0. Over all green racing pairs < 3 s, battle rows cover **78%** of the pooled pairs (Monza 2024 98%, Monza 2023 66%) and **91%** of the simulated ones (seed 0). The gap is mostly expected pace unknown (pooled 23.8%, sim 9.0%).

**The rejoin geometry, same definition on both.** Race time rebuilt from the lap times (a missing lap filled from the next lap's gap to the car ahead). The gap is the stopping car's time at the end of its out-lap minus the time of the car directly ahead on the same lap count. Stops with green or yellow on laps L−3…L+3 and at least 5 laps left. Real: 41 dry races, 996 stops. Sim: 640 races, 18,075 stops. The sim column is the mean over the 16 seeds (se over seeds in brackets).

| | sim (se) | Monza 2024 | Monza 2023 | pooled |
|---|---|---|---|---|
| rejoin within 3 s of the car ahead | **0.386** (0.002) | 0.345 | 0.400 | **0.382** (race-clustered se 0.022) |
| — within 1 s | 0.157 | 0.207 | 0.120 | 0.161 |
| median rejoin gap, s | 4.38 | 5.45 | 5.41 | 4.42 |
| all green out-laps, end of out-lap within 3 s (no window filter; sim seeds 0–3000) | 0.368–0.396 | 0.300 | 0.400 | 0.384 |

The simulated rejoin is not closer than the real one. The five candidates, measured anyway:

| Candidate | measure | sim | Monza 2024 | Monza 2023 | pooled |
|---|---|---|---|---|---|
| (1) pit loss too narrow | in-lap + out-lap − 2 × own clean lap, robust sd (IQR / 1.349) around the race median, s | 1.11 | 1.12 | 0.87 | 1.34 |
| (2) field more bunched | share of neighbour gaps < 1 s / < 3 s, end of laps 15–35 | 0.196 / 0.530 | 0.172 / 0.495 | 0.222 / 0.619 | 0.205 / 0.584 |
| | cars per second 21–27 s behind each car (where a stop rejoins) | 0.197 | 0.203 | 0.218 | 0.183 |
| (3) out-lap too uniform | out-lap − own clean lap, robust sd, s | 0.70 | 0.84 | 0.68 | 0.99 |
| (4) stops clustered | other cars stopping within ±1 lap of a stop | 2.84 | 2.76 | 2.64 | 3.19 |
| | share of < 3 s rejoins behind a car on a set ≤ 3 laps old | 0.254 | 0.200 | 0.200 | 0.305 |
| (5) real teams avoid traffic more | actual minus the share with the rejoin time moved by −5…+5 s on the same lap | −0.003 (0.003) | — | — | −0.029 (0.015) |
| | actual minus the share stopping 1–3 laps earlier or later, field as it ran | −0.007 (0.003) | −0.040 | +0.007 | +0.017 (0.019) |

- **(1) and (3) rejected.** The pit-loss and out-lap spreads match Monza 2024 (the pooled spreads are 0.2–0.3 s wider, measured on other pit lanes). The raw pit-loss sd is larger in the real data (6.26 s pooled, 4.02 s Monza 2024, sim 3.33 s), but that is outliers (slow stops, damage). The robust spreads match, and the landing share does not depend on them unless stops are chosen for a gap (5).
- **(2) rejected.** The simulated field is not more bunched mid-race. Close neighbours are as common or rarer than in the pooled races, and the car density where a stop rejoins (0.197 cars/s) lies between Monza 2024 and Monza 2023.
- **(4) rejected.** Simulated stops cluster slightly less than real ones, and a smaller share of the close rejoins are behind another car that has just stopped.
- **(5) not supported.** The two selection measures for the real stops point opposite ways (−0.029 ± 0.015 by moving the rejoin time, +0.017 ± 0.019 by moving the stop lap), and both are within two se of zero. Real stops do not avoid traffic measurably more than the simulated ones. The pit model's rejoin projection weight is not shown to be too weak.

**The other post-stop counts.** Measured by laps since the out-lap (1–5) instead of tyre life, battle rows < 3 s with the follower 0.3–1.0 s/lap faster are 0.48 per green out-lap in the sim (seeds 0–3000: 0.513 / 0.475 / 0.470 / 0.479) and 0.44 pooled (Monza 2024 0.17, Monza 2023 0.40). That excess is about 10%, inside the 91% / 78% coverage difference, not the 19.6 vs 10.5 of V9 §10. The pass rate within 1 s on those laps is 0.35 in the sim (0.346–0.360) and 0.37 pooled (Monza 2024 0.385, Monza 2023 0.375).

**Reading.**

- **There is no encounter excess after the stops.** The 32.4% against 18.6% came from counting real rejoins through tyre life 2, which misses the stops onto used sets, and through battle rows, which cover 78% of the real close pairs and 91% of the simulated ones. With one definition on both sides the sim rejoins in traffic as often as the real field (0.386 vs 0.382).
- **The same coverage gap affects every per-race battle-row count against the pooled races.** These include the faster-follower laps per car (V9 §6: 5.20 vs 4.06) and the laps < 1 s per car. Monza 2024, the target race, is covered at 98% and is not affected.
- **What this changes.** V9 §9–10 and V10 §1 explained the bias cost of the duration term as "close battles lengthened in a field that already runs too close". The too-close field at the rejoin was an artefact, so that explanation no longer holds. The rejoin ramp's out-of-sample gain is still real: it is fitted on real battle rows only, so no comparison with the sim enters it. It is not a reason to change the rejoin model.
- **Recommended next step.** Fix the measurement before any model change. Count post-stop states by laps since the out-lap, never by tyre life. Compare sim and real counts only on matched coverage: rebuild the real counts from laps (as here), or apply each real race's expected-pace coverage to the simulated battle rows. With that done, rerun the V10 §1 diagnosis of the duration term: where the extra simulated time comes from in close battles, on Monza 2024 and on coverage-matched pooled counts. No model change in this round; the golden hashes and the three known gaps are unchanged.

## 3. The V9 §6–7 comparisons on matched coverage (measured; no model change)

V10 §2 found that battle rows cover 78% of the pooled green pairs within 3 s and 91% of the simulated ones. This section reruns the headline numbers of V9 §6–7 on one geometric definition for both sides. **Geometric pairs:** every lap a car starts within 3 s of the car directly ahead on the same lap, lap index > 1, both cars green, no in-lap or out-lap for either car, both laps dry and timed. Unlike battle rows, there is no expected-pace filter and no incident filter. **Pace advantage:** the same per-race clean-air fit (`add_expected_pace`). Where it has no pace for a driver or compound, the same fit is used on every racing lap with no minimum lap counts. **Duration:** consecutive geometric laps behind the same car. Sim: 16 seeds (0–15000) × 40 green races, `v10rj/laps_<seed>`; mean (se over seeds). Real: pooled (44 races with geometric pairs), Monza 2024, Monza 2023. Per car = per race / 20, as in V9 §6. Scratch scripts again (not in the repo).

| Per car per race | sim, battle rows | sim, geometric | Monza 2024 battle / geometric | Monza 2023 battle / geometric | pooled battle / geometric |
|---|---|---|---|---|---|
| coverage (battle rows < 3 s / geometric pairs) | 0.908 | — | 0.979 | 0.675 | 0.782 |
| (a) laps 0.3–1.0 s/lap faster within 3 s | 4.88 (0.06) | **5.27** (0.06) | 2.50 / **2.65** | 3.10 / 4.05 | 4.15 / **5.05** |
| — the battle-row share × the geometric pair count | — | 5.38 | 2.55 | 4.59 | 5.31 |
| (b) laps < 1 s | 9.30 (0.04) | **10.32** (0.04) | 8.60 / **9.00** | 7.85 / 13.90 | 7.22 / **9.85** |
| faster-follower episodes per race / mean length | — | 20.9 / 5.03 | 20 / 2.65 | 15 / 5.33 | 24.6 / 4.14 |
| — those ended by a pass, mean length | — | **4.51** | 2.38 | 5.43 | **3.12** |

V9 §6 used seed 0 only (5.20 laps per car on battle rows). The 16-seed mean is 4.88, so seed 0 sits high. With the pace fit on traffic laps for every row (no clean-air fit at all), (a) becomes sim 3.66, pooled 4.26 and Monza 2024 2.30. The level of (a) depends on the estimator, but the sim-versus-pooled order does not favour an excess under either estimator.

**(c) Pass rate within 1 s, follower 0.3–1.0 s/lap faster, by laps already behind the same car** (geometric duration; 0, 1, …, 6+):

| | 0 | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|---|
| sim (16 seeds; n 6115 … 9092) | 0.191 | 0.146 | 0.148 | 0.138 | 0.134 | 0.122 | 0.128 |
| pooled (n 488 … 490) | **0.258** | **0.280** | 0.203 | 0.200 | 0.136 | 0.116 | 0.094 |
| pooled, race-clustered bootstrap se | 0.021 | 0.027 | 0.025 | 0.034 | 0.022 | 0.028 | 0.017 |
| V9 §7, battle rows (pooled / sim seed 0) | 0.27 / 0.18 | 0.31 / 0.11 | 0.22 / 0.18 | 0.22 / 0.17 | 0.19 / 0.15 | 0.13 / 0.13 | 0.09 / 0.15 |

Monza 2024 alone has 2–13 laps per cell and cannot rank the curve. On the first two laps the pass rate is 0.17 in the sim and 0.27 pooled. After 4+ laps it is 0.128 against 0.107. The duration of real battles is hardly touched by the coverage: on the real battle rows < 3 s, the V9 battle-row run differs from the geometric run on 5.5% of rows, and `min(run, 5)` (the duration term) on 3.1%.

**Which V9 gaps survive.**

- **(a) Faster-follower laps against pooled: gone.** The excess was 5.20 vs 4.06 (+28%) in V9. On matched coverage it is 5.27 vs 5.05 (+4%), within one seed sd. The same holds for the coverage-scaled count (5.38 vs 5.31). The pooled races lose 18% of these laps through the battle-row filters, and the sim loses 7%.
- **(b) Laps < 1 s against pooled: mostly gone.** It was 9.25 vs 7.06 (+31%) in V9 and is now 10.32 vs 9.85 (+5%).
- **Against Monza 2024: both survive, nearly unchanged.** Monza 2024 is covered at 98%. On geometric pairs the sim has 5.27 vs 2.65 faster-follower laps per car (2.0×) and 10.32 vs 9.00 laps < 1 s (+15%). Monza 2023, covered at 67%, now sits above the sim on laps < 1 s (13.9) and closer on (a) (4.05). The two Monza races bracket the sim, and Monza 2024 is the short-battle race of the pair (episodes 2.65 laps, against 5.33 at Monza 2023).
- **(c) The duration curve: survives in full.** The real pass hazard is front-loaded (0.26–0.28 on the first two laps, 0.09 after 6+) on the geometric definition too. The simulated hazard is flatter (0.19 → 0.13). A pass ends a faster-follower episode after 4.51 laps in the sim, against 3.12 pooled (V9: 4.68 vs 3.29). This gap never depended on coverage.

**The duration term's bias cost (V10 §1).** V9 §9 and V10 §1 explained it as the term lengthening close battles in a field that already runs too close. After V10 §2 (rejoin) and this section (whole race), the sim field is not too close against the pooled races: +4% faster-follower laps and +5% laps < 1 s. That explanation is gone. Only the Monza 2024 comparison still shows a closer field, and it is one race whose battles were unusually short. One explanation still stands, and it does not depend on coverage: V9 §8's selection effect. The sim's AR-level lap rank already makes its own hazard fall with duration (0.19 → 0.13 here). A duration coefficient fitted on the real rows on top of that makes the simulated hazard fall too fast after the first lap, which V9 §8 measured (0.25, 0.16, 0.19, 0.13, …). Pairs stay together longer, so close-battle time loss and passes per race both go up. The real battle-row duration is not a coverage artefact (3.1% of rows change), so the term's out-of-sample gain is real.

**Next step.** Fit the duration term against the simulated hazard instead of on top of it: choose the coefficient so that the simulated curve (geometric definition, 16 seeds) matches the pooled curve above, which is indirect inference, as V9 §8 proposed. The target is the first-two-laps level (0.27) and the 6+ level (0.09). Then rerun the 16-seed bias with the paired difference. Use the geometric definition, not battle rows, for all future sim-versus-real per-race counts. Report Monza 2024 next to pooled, because the two can now disagree on field closeness. No model change in this round. The golden hashes and the three known gaps are unchanged.

## 4. The duration coefficient by indirect inference (measured on the V10 §1 prototype; not adopted)

V10 §3 proposed choosing the duration coefficient so that the *simulated* geometric duration curve matches the pooled curve, instead of fitting it on the real rows on top of the sim's own selection effect. This round runs that on a grid over the prototype of §1 (rejoin ramp and duration term, pass and pit models refitted, `PROJECTION_REJOIN_TERM` on). The grid is the `battle_laps` coefficient (0, −0.25, −0.5, −0.728 = the pooled fit, −1.0, −1.5) times a shift of the pass-model intercept (−0.1, 0, +0.1, +0.2), with no refit of the other coefficients or of the pit model. Each point runs 40 green races for each of the realism seeds 0, 1000, 2000 and 3000. The same races give the scorecard's race-time bias and the geometric curve of §3(c) (pass rate within 1 s, follower 0.3–1.0 s/lap faster, by laps behind the same car). The bias is a paired difference against the main model on the same seeds. The best points and the two references were rerun on 16 seeds (0 … 15000). The 16-seed runs reproduce §1: main 4.31 s and the pooled-fit prototype 4.68 s.

Distance: χ² of sim minus pooled over the 7 bins, with the pooled race-clustered bootstrap se of §3 (the sim's own se is ≤ 0.006 at 16 seeds).

**16 seeds** (paired bias se in brackets; real passes per race 32):

| point | 0 | 1 | 2 | 3 | 4 | 5 | 6+ | χ² | χ² without lap 1 | passes/race | race time bias, s | vs main |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 0.191 | 0.146 | 0.148 | 0.138 | 0.134 | 0.122 | 0.128 | 47.0 | 22.4 | 31.5 | 4.31 | — |
| −0.728, +0 (§1) | 0.258 | 0.156 | 0.148 | 0.122 | 0.107 | 0.104 | 0.104 | 33.5 | 12.4 | 32.4 | 4.68 | +0.37 (0.17) |
| −0.728, +0.2 | 0.262 | 0.168 | 0.167 | 0.143 | 0.122 | 0.108 | 0.115 | 24.1 | 6.9 | 35.0 | 4.57 | +0.26 (0.20) |
| **−0.5, +0.2** | 0.257 | 0.172 | 0.175 | 0.152 | 0.139 | 0.120 | 0.131 | **24.0** | 8.0 | 36.2 | **4.13** | **−0.18 (0.16)** |
| −0.25, +0 | 0.246 | 0.175 | 0.164 | 0.149 | 0.125 | 0.120 | 0.132 | 25.4 | 10.3 | 35.0 | 4.44 | +0.12 (0.17) |
| 0, +0 | 0.242 | 0.174 | 0.170 | 0.158 | 0.154 | 0.150 | 0.150 | 32.3 | 16.8 | 36.2 | 4.15 | −0.16 (0.16) |
| pooled | 0.258 | 0.280 | 0.203 | 0.200 | 0.136 | 0.116 | 0.094 | | | | | |

On the 4-seed grid (24 points) the χ² ranks the same way. The best binomial-χ² points are −0.728/+0.2 (22.2), −0.25/+0 (23.0), −0.5/+0 and −0.728/+0.1 (25.0). The weakest are main (47.9) and −1.5 (52–72). The 4-seed paired bias of −0.5/+0.2 is +0.07 (0.30) and that of 0/+0 is −0.04 (0.19). No point lowers the 4-seed bias below main by more than its se.

**Findings.**

- **The prototype's lap-0 level is right in every variant.** All variants put the lap-0 rate at 0.24–0.26, against pooled 0.258 and main 0.191. The rejoin and refit already fix the level of a battle's first lap.
- **The lap-1 bin cannot be fitted by any point.** The sim gives 0.15–0.18 against pooled 0.280 (z ≈ −4 everywhere). It is the largest χ² term at every point. In the sim the rate drops from lap 0 to lap 1, while the real rate rises. A monotone duration term cannot make that bump. The next candidate is something that differs on a battle's second lap. One option is DRS: a follower that closed within 1 s on lap 0 starts lap 1 inside the detection window.
- **The coefficient is weakly identified once lap 1 is set aside.** Between −0.25 and −0.728 (with the intercept shifted to hold the level) the χ² changes by less than its noise (√14 ≈ 3.7). Coefficients −1.0 and −1.5 overshoot at 4+ laps. At 0 the tail is too flat (6+ at 0.150 vs 0.094).
- **The pooled fit over-corrects, as V9 §8 predicted, but only slightly.** At −0.728 the 3–6+ bins sit at or below pooled. The bias cost comes mostly from the lower intercept: at the same −0.728, shifting the intercept +0.2 lowers the bias by 0.11 s.
- **Best point: coefficient −0.5, intercept +0.2.** It has the best χ² (24.0 vs main 47.0) and a race-time bias of 4.13 s (paired −0.18, se 0.16, 16 seeds). It costs passes: 36.2 per race against real 32 and main 31.5 (tolerance 10).

**Not adopted in this time-box.** The point is a hand shift of the intercept, not a refit, and the pit model was refitted with the pooled coefficients. The bias gain is about one se.

**Next steps.**
1. Refit the pass model with `battle_laps` fixed at −0.5 (offset). Let the intercept, pace and tyre terms absorb it, then refit the pit model. Check that the intercept lands near +0.2 by itself.
2. Look for the lap-1 bump in the real battle rows (DRS detection on the second lap, lap-0 gap closing). If it has a mechanism, add it as its own term before any further duration tuning.
3. Rerun 16 seeds, then the full realism scorecard and tests, then regenerate the golden hashes. Adopt only if the paired bias is ≤ 0 and passes per race stays within tolerance.

## 5. The lap-1 bump in the real pass hazard (measured on real data; no model change)

V10 §3 (c) found that the pooled real pass rate rises from battle lap 0 to lap 1 (0.258 → 0.280) while every simulated variant falls. This section asks which state explains it. Sample: the V10 §3 geometric rows, real pooled, start-of-lap gap < 1 s, follower 0.3–1.0 s/lap faster (2199 rows, 44 races). Sim: the same rows from the 16 seeds (34 004 rows). The previous-line gap comes from the processed laps (same car ahead at the previous line). Closing = previous-line gap − this line's gap (> 0 = the follower gained over the last lap). Scratch scripts `v10lap1/bump.py` and `v10lap1/sim.py` (not in the repo).

**The bump is small and not significant on its own.** Lap 1 − lap 0 = +0.023 (race-clustered bootstrap se 0.027). It has the same sign and size in both seasons (2023: 0.278 → 0.302; 2024: 0.233 → 0.256). Monza 2024 (6–8 rows per cell) and Monza 2023 (6–7) cannot show or reject it. What is significant is the sim-versus-real gap at lap 1 (0.146 vs 0.280). The question is why real lap 1 stays high.

**(1) Lap 1 mixes two cohorts.** Split by the gap at the start of the battle's lap 0:

| pass rate (n) by laps behind the same car | 0 | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|---|
| real, lap 0 started < 1 s | 0.258 (488) | 0.219 (279) | 0.122 | 0.109 | 0.056 | 0.075 | 0.058 |
| real, lap 0 started 1–3 s (first lap under 1 s at lap 1 or later) | — | **0.455** (99) | 0.336 | 0.317 | 0.221 | 0.167 | 0.148 |
| sim, lap 0 started < 1 s | 0.191 | 0.109 | 0.093 | 0.100 | 0.094 | 0.101 | 0.111 |
| sim, lap 0 started 1–3 s | — | 0.258 | 0.228 | 0.181 | 0.173 | 0.143 | 0.145 |

Each cohort's own curve falls. The pooled curve bumps because lap 1 adds the cars that have just closed under 1 s, the first DRS lap after a lap of closing, and they pass at 0.46. The same cohort share is in the sim (26% of the lap-1 rows real, 24% sim), so the composition is not what the sim misses. On lap 1 the previous line is the same car 1–3 s back in 25% of the rows, passing at 0.473, against 0.218 for those already < 1 s. On lap 0, 80% of the rows had another car ahead (or none) at the previous line (pass rate 0.290). Those are new pairs after a pass or a pit stop, already inside 1 s.

**Laps already within 1 s of the same car** (`d1run`: consecutive geometric laps under 1 s, 0 = first lap under 1 s) has no bump:

| | 0 | 1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|---|
| real | 0.257 (849) | 0.242 (463) | 0.139 | 0.123 | 0.096 | 0.072 |
| sim (16 seeds) | 0.186 | 0.149 | 0.116 | 0.108 | 0.106 | 0.104 |

It falls in both seasons (2023: 0.290, 0.258, 0.123 for 0, 1, 2+; 2024: 0.217, 0.226, 0.092). The sim is short by 0.07–0.09 on the first two DRS laps and by 0.02–0.03 after.

**(2) Gap and closing.** By the start-of-lap gap: 0.525 (≤ 0.3 s), 0.264 (0.3–0.5), 0.148 (0.5–0.7), 0.085 (0.7–1.0). The real mean gap hardly moves with duration (0.56 at lap 0, 0.59 at lap 1, 0.62 at 6+), so the gap alone does not carry the curve. Closing over the previous lap does:

| closing over the previous lap | opening (< −0.1 s) | steady | 0.1–0.5 s | 0.5–1 s | > 1 s |
|---|---|---|---|---|---|
| real, all laps | 0.055 | 0.099 | 0.225 | 0.402 | 0.418 |
| sim, all laps | 0.031 | 0.090 | 0.187 | 0.306 | 0.411 |
| real, lap 1 (n 87 / 91 / 120 / 47 / 33) | 0.103 | 0.198 | 0.275 | 0.489 | 0.697 |
| sim, lap 1 (share opening 39%) | 0.044 | 0.120 | 0.184 | 0.294 | 0.399 |

The pass rate at a given closing is close to real on all laps. On lap 1 two things differ. (i) **Real pairs are still closing on lap 1:** mean closing 0.24 s (23% opening), against 0.12 s in the sim (39% opening). The real closing falls slowly with duration (0.24, 0.21, 0.16, 0.14, 0.10, 0.09 for laps 1–6+). The sim's falls at once (0.12, 0.16, 0.13, 0.10, …). After a lap-0 encounter the simulated follower falls back more often. (ii) Real lap-1 pass rates are higher within each closing bin too (0.49 vs 0.29 at 0.5–1 s). This is the same first-DRS-laps deficit as in `d1run`.

**Real-data logit on these rows** (gap + pace advantage + the term; 10-fold race-grouped CV log-likelihood, higher is better):

| term(s) added | in-sample ll | CV ll | coefficient |
|---|---|---|---|
| none | −945.2 | −955.3 | — |
| laps within 3 s (`min(blaps, 5)`, the V9/V10 `battle_laps`) | −923.2 | −934.0 | −0.202 |
| laps within 1 s (`min(d1run, 5)`) | −899.6 | **−909.5** | −0.348 |
| `battle_laps` + first lap under 1 s | −917.7 | −929.2 | −0.123, +0.498 |
| closing (clipped −1…2 s) only | −906.5 | −916.4 | +1.272 |
| `d1run` + closing | −889.5 | **−900.4** | −0.272, +0.778 |

No fitted model reproduces lap 1 > lap 0 by `blaps` (the `d1run` fit gives 0.301, 0.237, 0.194, …). This fits a bump that is within its se.

**Conclusion.** The state behind the bump is **the first DRS laps of a pair**: the laps since the follower first got under 1 s of this car, not the laps since it got within 3 s. A battle that starts 1–3 s back spends lap 0 closing, and its first lap under 1 s is battle lap 1, where it passes at 0.46. Counted from the first lap under 1 s, the real hazard falls in both seasons with no bump. As a duration term this count beats `battle_laps` by 24.5 CV log-likelihood units. Closing over the last lap is a second, partly separate signal (+9 more). The current pass model has neither. `drs_available` is a per-lap state with no memory, and the V10 §1 prototype's `battle_laps` counts laps within 3 s, which mixes the two cohorts. The sim's lap-1 deficit has a second cause outside the pass model: simulated gaps open again after lap 0 (39% vs 23%), so the lap-time and dirty-air model loses the follower's momentum.

**Recommended model term.** Replace `battle_laps` with `drs_laps = min(laps already under 1 s of the same defender, 5)` (−0.35 on these rows), and calibrate it by indirect inference against the real `d1run` curve above (0.257, 0.242, 0.139, 0.123, 0.096, 0.072), not the `blaps` curve. The simulator needs a per-pair counter that resets when the defender changes or the gap goes ≥ 1 s. Optional: `closing_s` (previous-line gap − gap, clipped −1…2 s; +0.78 with `drs_laps`). The sim already produces the previous-line gap. Fit it only after the lap-time model's lap-1 reopening (39% vs 23%) is diagnosed, because the term would otherwise absorb that gap. No model change in this round. The golden hashes and the three known gaps are unchanged.

## 6. Why the simulated follower drops back after its first lap under 1 s (measured; no model change)

V10 §5 found that on battle lap 1 real followers are still closing (mean closing over lap 0: 0.24 s, gap opens by > 0.1 s on 23% of rows) while simulated ones fall back (0.13 s, 39%). The pass rate at a given closing is close to real, so the cause is in the lap-time side. This section splits the simulated follower's lap on lap 0 into its parts. Sample: the V10 §3 geometric rows (real pooled, 44 races; sim the first 4 of the 16 seeds), follower 0.3–1.0 s/lap faster, green laps with no pit lap for either car, same car ahead at the next line. A row's `lap_time_s` is the lap that starts at its gap (corr. of the gap change with the two lap times 0.97 real, 1.00 sim). Scratch scripts `v10drop/a.py`–`e.py` (not in the repo).

**Where the difference sits.** The lap-1 rows of §5 split by the gap at the start of lap 0:

| lap-0 start gap | real share | sim share | real closing (opens) | sim closing (opens) |
|---|---|---|---|---|
| ≤ 0.5 s | 0.270 | 0.386 | −0.131 (0.56) | −0.266 (0.80) |
| 0.5–1 s | 0.484 | 0.369 | 0.125 (0.16) | 0.103 (0.21) |
| 1–1.5 s | 0.146 | 0.145 | 0.539 | 0.495 |
| 1.5–2 s | 0.071 | 0.066 | 1.154 | 0.998 |
| 2–3 s | 0.029 | 0.034 | 1.847 | 1.610 |

With the real mix and the sim's closing per row the mean is 0.168 (sim 0.128, real 0.240): about two thirds of the shortfall is within the bins, one third is that the sim has more pairs born under 0.5 s (39% vs 27%; on all battle laps 0–1 under 1 s, 10.7% of the sim rows start ≤ 0.25 s against 4.6% real). The within-bin part is almost all in the ≤ 0.5 s bin, where the simulated follower gives back twice as much.

**(1) The follow / dirty-air loss is not the cause.** At Monza `circuit_follow_params` gives dirty air 0.379 s nose to tail (fading to 0 at 1 s), slipstream 0.043 s (to 2.5 s) and follow share 0.941. For a car 0.6 s faster with a clean defender that is a gap change of +0.23 s/lap at 0.3 s, +0.12 at 0.5, −0.01 at 0.75 and −0.14 at 1.0: the model has a balance point near 0.7 s. Applied to the real rows' own inputs (gap, pace advantage, defender's actual loss), the same `follow_loss` predicts the real gap change well (battle laps 0–1, not passed):

| start gap | real n | real gap change | `follow_loss` on real inputs | sim gap change | `follow_loss` on sim inputs (noise-free) |
|---|---|---|---|---|---|
| ≤ 0.25 | 25 | +0.324 | +0.241 | +0.364 | +0.271 |
| 0.25–0.5 | 142 | +0.124 | +0.108 | +0.203 | +0.147 |
| 0.5–0.75 | 208 | +0.030 | +0.054 | +0.077 | +0.039 |
| 0.75–1.0 | 172 | −0.059 | −0.090 | −0.053 | −0.096 |

The real residual has no sign pattern from 0.25 s up (+0.02, −0.04, +0.03). Lowering dirty air would not help: it fits the real rows. The sim's inputs differ a little (pace advantage 0.56 vs 0.62, defender loss at ≤ 0.5 s 0.30–0.54 vs 0.44–0.68: real defenders lose more when the attacker is close), worth +0.04 s at 0.25–0.5 and −0.01 at 0.5–0.75.

**(2) The lap-noise persistence is not the cause.** The lag-1 correlation of the follower's lap residual (lap minus expected, battle rows < 3 s, same car) is 0.69 real and 0.61 sim, so the sim is somewhat less persistent, but there is no regression to the mean after a closing lap. On rows under 1 s whose previous lap closed by > 0.3 s the next gap change is +0.040 real and −0.037 sim (opens 52% vs 46%); after a steady or opening lap +0.007 real and +0.077 sim (47% vs 62%). The sim keeps closing after a fast lap at least as well as real; it falls back after the slow ones.

**(3) The held-up floor is the main sim-side cause.** `behind()` puts a car that would cross the line less than 0.2 s (the lowest held-up quantile) behind the car ahead at a gap drawn from the whole held-up distribution (`FOLLOW_GAP_QUANTILES_S`, mean 0.597 s). A Monte Carlo of one lap on the sim rows (noise-free `follow_loss` plus Normal noise with sd 0.346 s at 1–1.5 s, scaled by `sqrt(1 − w²)` as the simulator does) reproduces the simulated gap change: +0.348, +0.204, +0.075, −0.065 for the four bins (observed +0.364, +0.203, +0.077, −0.053). The floor binds on 15.5%, 10.8%, 6.6% and 5.2% of these laps and adds +0.078, +0.058, +0.035 and +0.030 s/lap to the mean gap change; it raises the share that opens from 0.71 to 0.80 at 0.25–0.5 s. No real row can be clamped this way. Real next-line gaps under 0.2 s occur on 6.7% of the lap-0 rows that start ≤ 0.5 s; the sim has none. A car that the floor catches was by construction about to be within 0.2 s, closing fast, and is sent back to 0.6 s on average, which is the "drop back" seen on lap 1. The floor also explains part of the composition: it fills 0.2–0.6 s with cars that would have been closer, which is where the next lap's drop back is biggest.

Variant (Monte Carlo only): place a clamped car uniformly in the two lowest held-up quantiles (0.20–0.34 s) instead of drawing from all of them. The gap change becomes +0.298, +0.168, +0.053, −0.082 (real +0.324, +0.124, +0.030, −0.059), about half of the sim-minus-real gap at 0.25–0.75 s, and the opening share at 0.25–0.5 s falls from 0.80 to 0.73.

**Conclusion.** The simulated follower drops back after its first lap under 1 s mainly because of the held-up floor in `behind()`: a follower that would close inside 0.2 s is re-drawn at the median held-up gap, +0.03–0.08 s/lap on the mean gap change under 1 s and the extra pairs at 0.2–0.6 s. The follow / dirty-air loss fits the real gap change at every gap when fed real inputs, and the lap-noise process does not make the follower regress after a fast lap. The rest of the shortfall is input mix (slightly lower pace advantage and defender loss in close pairs, +0.04 s at 0.25–0.5 s) and more pairs that form under 0.5 s.

**Recommendation.** Next round, change only the floor: when a non-passing car would cross within `FOLLOW_GAP_QUANTILES_S[0]` of the car ahead, place it at a gap drawn from the lower part of the held-up distribution (for example between the 5% and 15% levels, 0.20–0.34 s), or at `max(pre-floor gap, a draw conditional on being below the floor's quantile)`, so that a car that was already closing stays close. The full held-up distribution was measured on all held-up laps, most of which never needed the floor. Validate with the V10 §5 lap-1 closing (target 0.24 s, 23% opening), the `d1run` pass curve, the held-up gap quantiles at the line, and the golden hashes (they will change; rebaseline). Fit the `drs_laps` and `closing_s` terms of §5 only after this. No model change in this round; the golden hashes and the three known gaps are unchanged.

# V11: the held-up floor and the pass rate at small gaps

## 1. The lower floor (not adopted) and the pass rate by gap under 0.5 s (measured; no model change)

**The floor change (rejected).** Following the V10 §6 recommendation, `behind()` was changed to place a floored follower uniformly at 0.20–0.34 s (the two lowest held-up quantiles) instead of redrawing it from the whole held-up distribution (branch `v11-floor`, commit 9a677ff, not merged). On the realism scorecard it made every traffic number worse: passes 32.2 → 35.5 per race, early passes 11.5 → 12.9, front-6 laps under 1 s 72.7 → 74.6, race-time bias 4.06 → 4.13 s. Closer followers pass more, so the old floor was partly hiding a pass draw that is too generous for cars that stay close.

**Pass rate per row by start gap (real vs sim).** Same rows as V10 §6 (`v10drop/real.pkl`, 44 real races; `sim4.pkl`, first 4 seeds of the current model), green laps, follower 0.3–1.0 s/lap faster, gap at the start of the lap. Scratch script `v11pass2.py` (not in the repo).

| battle laps | start gap | real n | real pass rate | sim n | sim pass rate |
|---|---|---|---|---|---|
| 0–1 | 0–0.2 s | 56 | 0.554 | 268 | 0.336 |
| 0–1 | 0.2–0.35 s | 111 | 0.441 | 430 | 0.277 |
| 0–1 | 0.35–0.5 s | 176 | 0.369 | 525 | 0.221 |
| 0–1 | 0.5–1.0 s | 520 | 0.162 | 1598 | 0.100 |
| 2+ | 0–0.2 s | 36 | 0.694 | 3 | — |
| 2+ | 0.2–0.35 s | 115 | 0.322 | 446 | 0.430 |
| 2+ | 0.35–0.5 s | 272 | 0.191 | 908 | 0.265 |
| 2+ | 0.5–1.0 s | 910 | 0.086 | 4348 | 0.076 |

Pooled over battle laps the sim pass rate is 0.33 / 0.36 / 0.25 at 0–0.2 / 0.2–0.35 / 0.35–0.5 s against 0.61 / 0.38 / 0.26 real.

**Reading.** `src/overtake_model.py` does not over-predict passes at the smallest gaps in general. On the first two battle laps it under-predicts at every gap under 1 s (0.22–0.34 vs 0.37–0.55). The over-prediction is in sustained battles (battle lap 2 and later) at 0.2–0.5 s: 0.43 vs 0.32 at 0.2–0.35 s and 0.27 vs 0.19 at 0.35–0.5 s. Under the current floor almost no sim battle reaches lap 2+ under 0.2 s (3 rows), so the floored cars land in exactly the 0.2–0.5 s bins where the pass draw is too high. Moving the floor down filled those bins further, which is why passes went up. The real decline in pass rate from battle laps 0–1 to 2+ (0.44 → 0.32 at 0.2–0.35 s) is missing in the sim, which goes the other way (0.28 → 0.43). Caveat: the real n at 0–0.2 s is small (56 and 36 rows).

**Next.** Fix the pass draw before the floor: let the pass probability fall with battle duration at small gaps (a gap × battle-lap interaction, or the V10 §4 duration term refitted on gaps under 0.5 s), and raise the lap 0–1 rate. Then retry the floor change. Validate with this table, the scorecard pass counts and the golden hashes. No model change in this round; the golden hashes and the three known gaps are unchanged.

# V13: the pit model's convergence and the pass model's DRS-lap term

## 1. `drs_laps` in the pass model, calibrated by indirect inference under pass-count constraints (adopted); the held-up floor retried (not adopted)

V10 §5 found that real pass timing is carried by the laps a pair has already spent within 1 s of each other, not by the laps within 3 s. V11 §1 found that the simulator under-predicts the first battle laps at small gaps and over-predicts the later ones. This round adds that state to the pass model and calibrates it in the simulator. Sim: 40 green races per seed, seeds 0–15000 (16 seeds) unless stated. The bias is a paired difference against main on the same seeds. The grid ran on a31e466. The final rows (main, pit fit only, adopted) were rerun on 765d50c, where a held-up driver keeps its mistake and degradation trait. Geometric rows and the `d1run` curve as V10 §3/§5 (start gap < 1 s, follower 0.3–1.0 s/lap faster). Scratch scripts `v13/` (not in the repo).

**The term.** `drs_laps` = laps in a row the attacker has already started within 1 s of the same defender, entered as `min(drs_laps, 5)`. It is 0 on its first such lap and on any lap started at 1 s or more; a new defender or a missing lap restarts it. `overtake_model.add_drs_laps` counts it on the battle rows before the attack-range filter. The simulator keeps a per-pair counter on the car (`CarState.drs_pair`, `race_simulator.drs_laps`), reset when the defender changes, a lap is skipped (SC/VSC, pit lane) or the gap is ≥ 1 s. It goes into the inline single-battle path (`battle_overtake_probability`, bit-equal to `overtake_probability` on 200,000 random battles). The rejoin projection keeps the default 0.

**First: the pit model's fit (own commit).** `fit_pit_model` used `LogisticRegression` (lbfgs, `max_iter=2000`, default tolerance), which stops before convergence on this unscaled design. A first version of this round changed only the projection's traffic cost, on 7.8% of the pit rows, and the refit still moved unrelated coefficients: free stop 2.05 → 0.98, life 3.95 → 3.51, SC lap 1 0.95 → 0.33. Fitted to convergence, the old and new inputs give the same non-rejoin terms (life 4.444 / 4.439, free stop 1.875 / 1.872). The fit now uses `solver="newton-cholesky", tol=1e-10`: the same optimum as lbfgs at tol 1e-10, 0.5 s per fit. Refit on main's inputs, held-out race log-likelihood with race tyre life integrated out (minus, per lap; 5-fold / 2023 → 2024 / 2024 → 2023): 0.091419 / 0.090962 / 0.092396 → **0.091367 / 0.090882** / 0.092418. On 765d50c: realism (4 seeds) 22/22, bias 4.37 → 4.42 s, MAE 7.57 → 7.73 s. 16 seeds: bias 4.79 → 4.59 s (paired −0.21, se 0.07), passes 32.0 → 32.0, early passes 11.6 → 11.6.

**Pooled fit, held-out log loss** (prior sd 0.5; fitted without Monza for the Monza columns):

| Pass model | 5-fold by race | 2024 → 2023 | 2023 → 2024 | Monza 2024 | Monza 2023 |
|---|---|---|---|---|---|
| current | 0.14079 | 0.14432 | 0.13560 | 0.09522 | 0.15839 |
| + `drs_laps`, pooled fit | **0.13692** | **0.14195** | **0.13238** | 0.09665 | **0.15706** |
| + `drs_laps`, adopted calibration | 0.13842 | 0.14282 | 0.13344 | **0.09458** | 0.15758 |

Pooled fit: `drs_laps` −0.244 (se 0.031), intercept 0.763 (from 0.254); the DRS lockout term moves to −1.43 and the Monza factor to 0.914. By `drs_laps` the real battle rows pass at 0.270, 0.267, 0.148, 0.122, 0.135, 0.072. The adopted calibration also beats the current model in every split, Monza 2024 included.

**Indirect inference.** Grid: the `drs_laps` coefficient times an intercept shift over the pooled fit, 4 seeds per point, the best points rerun on 16 seeds. χ² of the `d1run` curve against the real one (6 bins, binomial variance on both sides).

- *Unconstrained (first pass):* the best curve was at −0.2 / +0.4 (χ² 15.8, 16-seed bias −0.76 s, se 0.22). It cost +6.7 passes per race (38.7 against real 32) and +4.0 early passes (15.6 against real 5). Those rows had matched since V8, so that point was dropped.
- *Constrained:* 16-seed passes per race within 32 ± 3 and early passes at most ~1 above main. Grid rows on a31e466 (main there: bias 4.42 s); the paired Δ is against that main.

| point (16 seeds) | d1run 0 | 1 | 2 | 3 | 4 | 5+ | χ² | passes | early passes | front-6 laps < 1 s | bias, s | paired Δ (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real (pooled) | 0.257 | 0.242 | 0.139 | 0.123 | 0.096 | 0.072 | | 32 | 5 | 36 | | |
| main | 0.193 | 0.147 | 0.115 | 0.111 | 0.103 | 0.107 | 46.0 | 32.0 | 11.6 | 74.5 | 4.42 | — |
| pit fit only | 0.192 | 0.148 | 0.117 | 0.111 | 0.103 | 0.101 | 43.9 | 32.1 | 11.5 | 74.5 | 4.39 | −0.02 (0.09) |
| −0.1, +0 | 0.220 | 0.160 | 0.122 | 0.102 | 0.101 | 0.105 | 28.0 | 35.0 | 13.5 ✗ | 72.3 | 4.17 | −0.24 (0.18) |
| −0.2, +0 | 0.222 | 0.154 | 0.106 | 0.091 | 0.085 | 0.076 | 28.3 | 33.7 | 12.7 (edge) | 73.4 | 4.46 | +0.04 (0.22) |
| −0.2, −0.15 | 0.213 | 0.147 | 0.100 | 0.085 | 0.083 | 0.077 | 36.0 | 31.9 | 11.7 | 74.6 | 4.46 | +0.04 (0.16) |
| −0.3, +0 | 0.222 | 0.146 | 0.095 | 0.069 | 0.071 | 0.058 | 37.7 | 32.4 | 11.9 | 74.7 | 4.66 | +0.25 (0.21) |
| −0.1, −0.3 | 0.200 | 0.149 | 0.106 | 0.093 | 0.093 | 0.082 | 38.9 | 31.4 | 11.5 | 75.0 | 4.40 | −0.02 (0.18) |
| **−0.1, −0.15, pit model refitted (adopted)** | 0.212 | 0.156 | 0.111 | 0.110 | 0.099 | 0.098 | **31.5** | **33.2** | **12.5** | 74.1 | 4.47 | +0.05 (0.19) |

**On 765d50c (16 seeds; paired Δ against 765d50c main):**

| model | χ² | passes | early passes | front-6 | bias, s | paired Δ (se) |
|---|---|---|---|---|---|---|
| main (765d50c) | 48.5 | 32.0 | 11.6 | 74.5 | 4.79 | — |
| pit fit only | 47.4 | 32.0 | 11.6 | 74.6 | 4.59 | −0.21 (0.07) |
| **adopted (pit fit + `drs_laps`)** | **30.8** | 33.2 | 12.3 | 74.4 | 4.69 | −0.10 (0.14); +0.10 (0.14) against the pit fit only |
| −0.1, +0 (passes at the edge, early passes +1.7) | 22.4 | 35.0 | 13.3 | 72.5 | 4.52 | −0.27 (0.19) |
| −0.2, −0.15 | 36.2 | 31.7 | 11.5 | 76.1 | 4.81 | +0.02 (0.20) |

The grid points used the pit model refitted at the pooled point. The adopted row has its own refit; the same point before that refit had χ² 30.7, 33.1 passes, 12.4 early passes and −0.10 (0.21). Adopted: `drs_laps` −0.1 and the intercept −0.15 over the pooled fit (saved 0.6127; `DRS_LAPS_COEFFICIENT`, `DRS_LAPS_INTERCEPT_SHIFT` in `src/overtake_model.py`, applied by its `main()` after the fit).

**The pit decision model** is refitted on the projection the new pass model changes, with the converged fitter. Held-out race log-likelihood: 0.091367 / 0.090882 / 0.092418 → **0.091358 / 0.090860 / 0.092401**, better in all three. Rejoin coefficients: positions lost −0.043 → −0.042, traffic cost −0.160 → −0.171, clear air +0.113 → +0.115.

**The held-up floor (not adopted).** The V11 floor (a floored follower placed at the 5–15% held-up levels, 0.20–0.34 s) was retried on the unconstrained point. With and without re-levelling the intercept it moved the 16-seed bias by 0.1–0.2 s (inside one se), and it made the `d1run` χ² (20.9–25.0 against 15.8), the passes (39.4–42.4) and the front-6 close laps (70.1–72.0 against 68.7) worse. Under the pass-count constraint it only adds passes, so it was not tried again. `behind()` is unchanged.

**Scorecard (`python -m src.realism`, 4 seeds, on 765d50c): 22/22 in tolerance.** Main → V13: race time bias 4.37 → 4.45 s (seed sd 0.99), MAE 7.57 → 7.59 s, passes per race 32.68 → 33.76, 1-stop share 48.2%, SC call-lap share 78.0%. Known gaps: first stop lap 18.25 → 18.50 (real 15), early passes 11.6 → 12.47 (real 5), front-6 close laps 74.27 → 74.38 (real 36). Geometric laps within 1 s per car 9.99 (real 9.00). On 16 seeds 6 seeds reach the 5 s bias tolerance, as on main (6), with between-seed sd 0.80 (0.78).

**Reading.**

- Under the pass-count constraints the `drs_laps` term improves the pass model out of sample in every split and the simulated `d1run` curve by a third (χ² 48.5 → 30.8 on 765d50c). The race-time bias stays neutral: −0.10 ± 0.14 s against main on 765d50c, of which the converged pit fit gives −0.21 ± 0.07.
- The bias gain of the unconstrained point (−0.76 s) came with its extra passes, not with the curve shape. Every point with passes ≤ 35 is within one se of main's bias. The extra passes shorten the stuck laps behind slower cars, and that is what lowered the bias; the real race does not support that pass count.
- The first two DRS laps are still short (0.21 / 0.16 against 0.26 / 0.24). Raising them within the pass budget needs fewer passes elsewhere: the rows outside the curve (follower > 1 s/lap faster, gaps 1–2.5 s) or the early laps.
- The golden hashes are recaptured. With the previous configs the code reproduces every earlier hash.

**Next.** (1) Find where the extra passes sit outside the `d1run` rows, and take them out with a term, not the level, so that the first DRS laps can rise within the 32-pass budget. (2) `closing_s` as a pass term, calibrated the same way. (3) The early-pass excess (12.5 against 5) is a start and lap-1 issue (V9), not a pass-model level issue.

## 2. Where the extra passes are, and a low-pace term against the pass draw's selection (adopted)

V13 §1 left the first two DRS laps short (0.21 / 0.16 against 0.26 / 0.24) because raising them added passes elsewhere. This round locates those passes. Sim: 16 seeds (0–15000) × 40 green races of main (13eaaee; a64ed1d gives the same races). Real: Monza 2024 and the pooled races (44), all on the geometric rows of V10 §3 (`traffic_geometry` definition, measured pace advantage). Paired bias against main on the same seeds. Scratch scripts `v13b/` (not in the repo).

**First, the pass count is not like for like.** The scorecard's "passes per race" counts every success in the simulator's overtake log, against the passes on the real battle rows. Battle rows (and geometric rows) drop any lap where either car is on an in-lap or out-lap. The simulator logs in-lap battles ("in-laps fight"): 2.16 passes per race of a car on its in-lap and 0.39 by one, so 2.55 of main's 33.28. In the real timing a car on its in-lap is behind at the line in 13 of 14 such Monza 2024 rows, which is the pit lane, not a pass, and it is filtered out. On the same rows both sides:

| per race | sim main | Monza 2024 | pooled |
|---|---|---|---|
| log passes / battle-row passes | 33.28 | 32 | — |
| log passes without an in-lap car | 30.78 | 32 | — |
| geometric passes | **30.30** (seed sd 0.89) | **34** | 29.8 |
| — laps 2–19 | 11.65 | 7 | 10.0 |
| — laps 20+ | 18.65 | 27 | 19.8 |

So the simulator is not above the real pass count: like for like it runs 1–4 passes per race *below* Monza 2024, and the 32 ± 3 budget of V13 §1 was tighter than it looked by about 2.5 passes. The scorecard row is unchanged (it is the check the earlier rounds were judged on); the comparison above should be used for any future budget.

**Where the sim passes differ (geometric rows, start gap < 1 s, rate per row):**

| | sim rows / race | sim rate | Monza 2024 rows / rate | pooled rows / rate |
|---|---|---|---|---|
| attacker slower (< −0.3 s/lap) | 49.7 | **0.042** | 42 / 0.000 | 52.0 / **0.025** |
| equal pace (±0.3) | 82.5 | **0.079** | 79 / 0.051 | 66.4 / **0.055** |
| 0.3–1 s/lap faster | 53.8 | **0.156** | 23 / 0.348 | 50.4 / **0.192** |
| > 1 s/lap faster | 25.0 | 0.463 | 36 / 0.611 | 29.1 / 0.427 |
| gap 1–2.5 s, any pace (passes / race) | 1.76 | 0.008 | 0 | 2.61 / 0.012 |

- **Not the > 1 s/lap followers, the 1–2.5 s gaps or the race phase.** Against pooled, the > 1 s/lap rate is 8% high (0.95 passes per race), the 1–2.5 s band is below real, and by phase the rates match (laps 2–19: 0.050 vs 0.050; 20+: 0.076 vs 0.072). An early-lap term on the real rows is worse out of sample (2024 → 2023 0.14195 → 0.14321). The early-pass excess against Monza 2024 (11.7 vs 7 geometric) is that race's own low early rate (0.032 per row against 0.050 pooled), as V9 found.
- **The equal-pace and slower-attacker passes are the excess:** 0.079 vs 0.055 and 0.042 vs 0.025, about 2.9 passes per race at the pooled rates. Two causes multiply. (i) The pass model itself over-predicts equal-pace passes on the real rows: observed / predicted 0.78 pooled (0.63 at 0.5–1 s, 0.46 at 1–2.5 s; laps 2–19 0.67). (ii) The lap-rank draw (V8 §7) passes more often than the model's own probability, and mostly where the pace advantage is small, since such a pair is close only because the attacker is on quick laps: realised / model probability 1.51 (slower), 1.43 (equal), 1.20 (0.3–1), 1.00 (> 1 s/lap); 33.3 realised against 28.8 predicted per race. 1.43 / 0.78 ≈ 1.8 is V9's "equal-pace passes about twice too frequent".
- **The 0.3–1 s/lap rows are short for a third reason: the model is fed the true pace advantage.** In those rows (by measured advantage) the true advantage averages 0.46 s against the measured 0.58 (corr 0.93, error sd 0.28 s), so the model gives them 0.126 against 0.190 on the real rows of the same band. That is the errors-in-variables effect of V9 §6. A steeper pace coefficient (1.185 → 1.6) raises this band only to 0.17 and sends the > 1 s/lap band to 0.54, so it was not used.

**Candidate terms on the real battle rows** (held-out log loss; the base is the pooled fit with `drs_laps`; 5-fold by race / 2024 → 2023 / 2023 → 2024 / fitted without Monza, scored on Monza 2024 / 2023):

| term added | 5-fold | 2024 → 2023 | 2023 → 2024 | Monza 2024 | Monza 2023 | coefficient |
|---|---|---|---|---|---|---|
| none | 0.13692 | 0.14195 | 0.13238 | 0.09665 | 0.15706 | — |
| `pace × max(gap − 0.5, 0)` (`pace_gap`) | **0.13600** | **0.14142** | **0.13159** | **0.09557** | **0.15560** | +0.685 (se 0.18) |
| `pace × gap` | 0.13631 | 0.14152 | 0.13206 | 0.09546 | 0.15526 | +0.543 |
| equal pace `|pace| < 0.3` | 0.13662 | 0.14148 | 0.13211 | 0.09649 | 0.15847 | −0.404 |
| laps 2–19 | 0.13707 | 0.14321 | 0.13288 | 0.09627 | 0.15701 | −0.141 |
| on top of `pace_gap`: `max(0.3 − pace, 0)` (`pace_low`) | 0.13594 | 0.14131 | 0.13132 | 0.09482 | 0.15641 | −0.385 |
| on top of `pace_gap`: equal pace | 0.13567 | 0.14090 | 0.13122 | 0.09537 | 0.15645 | −0.418 |

`pace_gap` is better in every split: the pace advantage counts for more the further back the attacker starts, so an equal-pace car passes less from 0.5–1 s. It does not touch equal-pace pairs in the simulator, though (its value is 0 at equal pace): at the pooled point the sim's equal-pace rate is 0.084 and the bias −0.21 (0.13). The simulator's excess there is the draw's selection, which no real-data fit can see. `pace_low` acts on exactly those pairs (0 from 0.3 s/lap up) and is better than `pace_gap` alone in four splits (Monza 2023 is worse).

**Indirect inference.** `pace_gap` stays at its pooled fit. `pace_low` is not fitted: its coefficient and the intercept are chosen in the simulator (16 seeds per point) against the pooled geometric rates by pace band and the `d1run` curve, with the passes and early passes held at main's. `drs_laps` stays −0.1 (−0.25 put the 3+ bins at 0.065–0.073, below real). Selected rows (intercept shift over the pooled `pace_gap` fit; V13 §1's shift was −0.15):

| point | d1run 0 | 1 | 2 | 3 | 4 | 5+ | χ² | pace-band rates < 1 s (slower / equal / 0.3–1 / > 1) | χ² | passes | early | bias, s | paired Δ (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real (pooled) | 0.257 | 0.242 | 0.139 | 0.123 | 0.096 | 0.072 | | 0.025 / 0.055 / 0.193 / 0.426 | | 32 | 5 | | |
| main | 0.210 | 0.163 | 0.110 | 0.107 | 0.096 | 0.097 | 29.1 | 0.042 / 0.079 / 0.156 / 0.464 | 76.9 | 33.28 | 12.49 | 4.74 | — |
| `pace_gap` pooled, −0.15 | 0.209 | 0.155 | 0.112 | 0.114 | 0.096 | 0.093 | 31.3 | 0.046 / 0.084 / 0.154 / 0.442 | 96.0 | 33.44 | 12.74 | 4.54 | −0.21 (0.13) |
| `pace_low` −0.5, −0.10 | 0.214 | 0.161 | 0.114 | 0.104 | 0.097 | 0.101 | 29.0 | 0.040 / 0.078 / 0.158 / 0.453 | 63.3 | 32.97 | 12.37 | 4.44 | −0.31 (0.11) |
| **`pace_low` −0.7, −0.10 (adopted)** | 0.216 | 0.157 | 0.113 | 0.100 | 0.094 | 0.099 | 30.2 | 0.037 / 0.076 / 0.156 / 0.460 | **57.0** | 32.63 | **12.09** | **4.27** | **−0.47 (0.14)** |
| `pace_low` −0.7, −0.05 | 0.224 | 0.163 | 0.115 | 0.108 | 0.091 | 0.101 | 25.1 | 0.037 / 0.079 / 0.162 / 0.461 | 57.9 | 33.24 | 12.37 | 4.30 | −0.45 (0.14) |
| `pace_low` −1.0, −0.05 | 0.222 | 0.162 | 0.115 | 0.104 | 0.090 | 0.097 | 24.8 | 0.034 / 0.074 / 0.160 / 0.459 | 44.4 | 32.59 | 11.92 | 4.37 | −0.38 (0.18) |
| `pace_low` −1.5, +0 | 0.229 | 0.162 | 0.121 | 0.104 | 0.096 | 0.095 | 22.2 | 0.029 / 0.073 / 0.164 / 0.471 | 37.5 | 32.37 | 11.64 | 4.28 | −0.47 (0.12) |
| `pace_low` −2.0, +0.15 | 0.238 | 0.176 | 0.123 | 0.110 | 0.101 | 0.098 | 15.6 | 0.026 / 0.075 / 0.173 / 0.511 | 59.1 | 33.35 | 11.97 | 4.08 | −0.67 (0.16) |
| **adopted, pit model refitted (final)** | 0.215 | 0.158 | 0.112 | 0.099 | 0.097 | 0.096 | 29.6 | 0.036 / 0.077 / 0.156 / 0.461 | 57.9 | **32.61** | **12.07** | **4.30** | **−0.44 (0.14)** |

Every `pace_low` point lowers the bias by 0.3–0.7 s with no more passes than main: fewer equal-pace passes, at the same total, leave more of the pass budget to the faster followers. Stronger `pace_low` and a higher level fit the `d1run` curve better (χ² down to 15.6) but are worse on the real rows. The adopted point is the strongest one whose calibrated model still beats V13 §1's on the real data in four of the five splits (fold fit, then the calibration):

| calibrated pass model | 5-fold | 2024 → 2023 | 2023 → 2024 | Monza 2024 | Monza 2023 |
|---|---|---|---|---|---|
| V13 §1 (main) | 0.13842 | 0.14282 | 0.13344 | 0.09458 | **0.15758** |
| `pace_gap` pooled, shift −0.15 | **0.13750** | 0.14226 | **0.13265** | 0.09358 | 0.15647 |
| **adopted: + `pace_low` −0.7, shift −0.10** | 0.13782 | **0.14171** | 0.13327 | **0.09228** | 0.15927 |
| `pace_low` −0.7, shift −0.05 | 0.13788 | 0.14158 | 0.13394 | 0.09265 | 0.15955 |
| `pace_low` −1.0, shift −0.05 | 0.13825 | 0.14173 | 0.13419 | 0.09219 | 0.16076 |
| `pace_low` −1.5, shift 0 | 0.13922 | 0.14222 | 0.13559 | 0.09208 | 0.16320 |

Monza 2023 is worse with any `pace_low`, fitted or calibrated (0.15560 → 0.15641 already in the pooled fit). It is the race where V10 §3 found the longest battles; Monza 2024, the target race, improves the most.

**Adopted.** `src/overtake_model.py`: `pace_gap` (`PACE_GAP_KNEE_S` 0.5, pooled fit +0.685) and `pace_low` (`PACE_LOW_KNEE_S` 0.3, `PACE_LOW_COEFFICIENT` −0.7, in `CALIBRATED_TERMS`, so the pooled fit estimates `FITTED_FEATURES` only), intercept shift `INTERCEPT_SHIFT` −0.10 (was `DRS_LAPS_INTERCEPT_SHIFT` −0.15), `drs_laps` −0.1. Saved intercept 0.8844; gap −5.206, gap over 1 s +1.352, pace 1.185, tyre age 0.555, Monza factor 0.897. Both terms are in the inline single-battle path and so in the rejoin projection. The pit decision model is refitted on that projection: held-out race log-likelihood 0.091358 / 0.090860 / 0.092401 → 0.091337 / 0.090828 / 0.092453 (5-fold / 2023 → 2024 / 2024 → 2023; two better, one 5e-5 worse, at the fit's noise); rejoin coefficients −0.042 / −0.171 / +0.115 → −0.042 / −0.179 / +0.106.

**Scorecard (`python -m src.realism`, 4 seeds): 22/22 in tolerance.** V13 §1 → V13 §2: race time bias 4.45 → 4.06 s, MAE 7.59 → 7.22 s, passes per race 33.76 → 33.15, 1-stop share 47.5%. Known gaps: first stop lap 18.50 → 18.50 (real 15), early passes 12.47 → 12.04 (real 5), front-6 close laps 74.38 → 73.44 (real 36). Geometric laps within 1 s per car 9.92 (real 9.00).

**Reading.**

- The excess passes outside the first DRS laps are equal-pace and slower-attacker passes, not fast followers, long gaps or the early laps. The pass model over-predicts them on real rows by about a fifth, and the lap-rank draw adds about two fifths in the simulator.
- `pace_low` takes that excess out by about a third (equal 0.079 → 0.077, slower 0.042 → 0.036 at the adopted point; pace-band χ² 76.9 → 57.9) and lowers the 16-seed bias by 0.44 s (3 se) at fewer passes. The first DRS laps are not raised (d1run χ² 29.1 → 29.6): within the real-data rule the freed budget goes to the faster followers in general, and the 0.3–1 s/lap band stays at 0.156 against 0.193.
- What keeps that band low is the true-vs-measured pace advantage (errors in variables), not the budget. With the like-for-like count the budget also has 2–4 more passes than the scorecard row says.

**Next.** (1) Count the scorecard's passes without in-lap cars (both sides like for like) or report the geometric count next to it. (2) The pass model on the true pace advantage: a regression-calibrated pace term (V9 §6) together with `pace_low`, judged by the pace-band rates above, since the steeper slope alone overshoots the > 1 s/lap band. (3) The draw's selection: a `pace_low` fitted jointly with the lap-rank weight w of V9 §9, which reached the same bias cost at w < 1 before `drs_laps` and `pace_low` existed.

# V14: the pass count like for like, and the true pace advantage on the measured scale

## 1. In-lap passes out of the scorecard count (adopted); the pass draw on the measured pace advantage (adopted)

V13 §2 found two things this round fixes: the scorecard's pass rows count passes the real count drops, and the simulator feeds the pass model the true pace advantage although the model is fitted on the measured one. Sim: 40 green races per seed, seeds 0–15000 (16 seeds), paired against main (eca230a) on the same seeds, every count already like for like. Real: the pooled geometric rows of V10 §3 (44 races) for the rates by pace band and by DRS lap (`d1run`). Scratch scripts `v14/` (not in the repo).

**The count, like for like.** The real pass rows (`real_passes`) are the battle dataset's (`overtake_data.extract_battles`), which drops every lap on which either car is on an in-lap or an out-lap. A simulated car on its out-lap never fights (it is in the pit lane), but in-laps do, and the overtake log counts their passes. `race_simulator.racing_battles` now drops the log rows in which the attacker or the defender is on its in-lap (the pit log's stop laps) before the validation summary counts the passes, the early passes and the front-6 laps within 1 s; the overtake log itself is unchanged. On seed 0 that removes 2.55 passes per race (32.93 → 30.38), 0.50 early passes (12.48 → 11.98) and 4.6 front-6 close laps (75.7 → 71.1), the in-lap passes V13 §2 counted. On the V13 model (4 seeds): passes per race 33.15 → **30.67** (real 32), early passes 12.04 → **11.49** (real 5), front-6 close laps 73.44 → **69.40** (real 36). No race changes, so the golden hashes do not either. The tolerances stay: the pass row is within its 10 either way, and the two known gaps stay well outside (early passes 6.5 against 3, front-6 33 against 20), so their strict xfails stay honest.

**The measurement error.** On the simulated battle rows (gap ≤ 2.5 s, both cars with a clean-air pace; 254,896 rows) the measured advantage (`add_expected_pace` on the simulated laps) against the true one the simulator draws with: corr 0.941, error sd 0.263 s, true = 0.008 + 0.891 × measured. Binned, the mean true advantage is the measured one shrunk toward 0 by up to 0.15 s, most at 0.5–1 s and less in the tails, so the shrinkage is not proportional:

| measured, abs, s | 0–0.15 | 0.15–0.3 | 0.3–0.5 | 0.5–0.7 | 0.7–1 | 1–1.5 | 1.5–2 | > 2 |
|---|---|---|---|---|---|---|---|---|
| mean measured | 0.075 | 0.224 | 0.395 | 0.591 | 0.834 | 1.216 | 1.721 | 2.332 |
| mean true | 0.054 | 0.170 | 0.295 | 0.438 | 0.678 | 1.099 | 1.670 | 2.196 |

In the 0.3–1 s/lap band (measured) the true advantage averages 0.46 s, so the model, fitted on the measured 0.58, gave those rows 0.156 against the real 0.193.

**The fix: regression calibration in the draw.** Fitted on measured values, the model is P(pass | measured) ≈ g(E[true | measured]), so a true advantage x belongs where the mean true advantage is x: the simulator's draw reads x on the measured scale through the inverse of the table above (`overtake_model.measured_pace_advantage`, linear between the points, `"true_pace"` in `config/overtake_model.json`). That moves every pace term together (`pace`, `pace_gap`, `pace_low`). Its logit shift (`true_pace_logit_shift`) is added to the attacker's rating in the draw. Neither touches the fitted model: the real-data predictions, the held-out log loss and the rejoin projection (and so the pit decision model's inputs) are unchanged, so nothing is refitted.

**How large the real error is.** The table is the simulator's own error, and the real one is likely larger. A split-half check fits the clean-air pace on the odd and on the even laps of each race and compares the two advantages on the same rows (clipped to ±3 s): the sampling sd of the full-race advantage is 0.182 s on the pooled real races (0.166 at Monza 2024) against 0.123 s in the simulator, 2.2 times the variance. The sampling part is 0.123 of the simulator's 0.263 total; with the rest equal, the real error variance is 1.26 times the simulator's, and with the rest scaled alike 2.2 times. So the shrinkage (measured − true) was scaled by α from 1 to 2 and the logit shift set to hold the early passes at main's.

| point (16 seeds) | d1run 0 | 1 | 2 | 3 | 4 | 5+ | χ² | pace-band rates < 1 s (slower / equal / 0.3–1 / > 1) | χ² | passes | early | front-6 | bias, s | paired Δ bias (se) | Δ early (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real (pooled) | 0.257 | 0.242 | 0.139 | 0.123 | 0.096 | 0.072 | | 0.025 / 0.055 / 0.193 / 0.426 | | 32 | 5 | 36 | | | |
| main | 0.215 | 0.158 | 0.112 | 0.099 | 0.097 | 0.096 | 29.6 | 0.036 / 0.077 / 0.156 / 0.461 | 57.9 | 30.15 | 11.42 | 69.7 | 4.30 | — | — |
| linear, slope 1 / 0.891 | 0.225 | 0.164 | 0.120 | 0.110 | 0.092 | 0.098 | 22.9 | 0.033 / 0.076 / 0.163 / 0.481 | 54.3 | 30.81 | 11.52 | 69.3 | 3.98 | −0.32 (0.09) | +0.11 (0.05) |
| table, α 1, shift 0 | 0.229 | 0.167 | 0.122 | 0.112 | 0.100 | 0.095 | 19.9 | 0.032 / 0.079 / 0.167 / 0.485 | 58.1 | 30.88 | 11.56 | 69.3 | 4.16 | −0.14 (0.10) | +0.15 (0.06) |
| α 1, −0.04 | 0.226 | 0.167 | 0.116 | 0.110 | 0.100 | 0.095 | 21.2 | 0.032 / 0.076 / 0.164 / 0.473 | 47.8 | 30.44 | 11.35 | 69.6 | 4.31 | +0.01 (0.09) | −0.06 (0.06) |
| α 1.25, −0.04 | 0.230 | 0.171 | 0.121 | 0.113 | 0.102 | 0.093 | 18.0 | 0.031 / 0.077 / 0.168 / 0.480 | 49.0 | 30.60 | 11.42 | 69.2 | 4.15 | −0.15 (0.11) | +0.00 (0.07) |
| α 1.5, 0 | 0.241 | 0.176 | 0.131 | 0.106 | 0.097 | 0.095 | 14.3 | 0.029 / 0.080 / 0.174 / 0.489 | 56.6 | 31.23 | 11.75 | 69.0 | 4.00 | −0.30 (0.11) | +0.33 (0.08) |
| **α 1.5, −0.05 (adopted)** | 0.234 | 0.173 | 0.124 | 0.114 | 0.096 | 0.097 | **17.0** | 0.028 / 0.077 / 0.171 / 0.485 | **47.7** | **30.77** | **11.42** | 69.3 | **4.10** | **−0.20 (0.13)** | **+0.00 (0.07)** |
| α 1.75, −0.065 | 0.239 | 0.175 | 0.123 | 0.111 | 0.099 | 0.094 | 14.8 | 0.027 / 0.077 / 0.173 / 0.487 | 47.1 | 30.75 | 11.36 | 68.9 | 4.11 | −0.19 (0.14) | −0.06 (0.09) |
| α 2, −0.08 | 0.245 | 0.175 | 0.124 | 0.111 | 0.101 | 0.095 | 14.6 | 0.027 / 0.077 / 0.175 / 0.491 | 48.5 | 30.80 | 11.37 | 68.5 | 4.04 | −0.26 (0.15) | −0.05 (0.08) |
| α 2, −0.11 | 0.238 | 0.174 | 0.124 | 0.113 | 0.101 | 0.097 | 15.7 | 0.026 / 0.076 / 0.173 / 0.481 | 41.4 | 30.53 | 11.19 | 68.5 | 4.11 | −0.19 (0.15) | −0.23 (0.09) |

Every calibrated point raises the first DRS laps and the 0.3–1 s/lap band and lowers the slower-attacker rate toward real, at the same early passes and 0.3–0.7 more passes per race (real 32). Without a shift the early passes rise (+0.15 to +0.33). The curve χ² stops improving past α 1.5–1.75, the middle of the range the split-half check allows. Adopted: α 1.5, logit shift −0.05 (`TRUE_PACE_CALIBRATION` in `src/overtake_model.py`, written by its `main()`). Against main: passes +0.62 (se 0.18), early passes +0.00 (0.07), front-6 −0.39 (0.55), first stop +0.06 (0.06), 1-stop share +0.10 (0.28) points, MAE +0.03 (0.13) s. The config run reproduces the grid point exactly.

**Scorecard (`python -m src.realism`, 4 seeds): 22/22 in tolerance.** V13 (old count) → V13 counted like for like → V14: passes per race 33.15 → 30.67 → **31.71** (real 32), race time bias 4.06 → 4.06 → **3.94** s (seed sd 0.73), MAE 7.22 → 7.22 → 7.54 s, winner time −0.53 → −1.26 s, P10 gap +5.00 → +3.71 s, Spearman 0.87 → 0.88, 1-stop share 47.5 → 47.7%, SC stops 10.2 → 10.4%, SC call-lap share 78.5 → 77.9%. Known gaps: first stop lap 18.50 → 18.50 → 18.50 (real 15), early passes 12.04 → 11.49 → 11.43 (real 5), front-6 close laps 73.44 → 69.40 → 69.22 (real 36). Geometric laps within 1 s per car 9.92 → 9.77 (real 9.00), faster-follower laps within 3 s 4.98 → 4.84 (real 2.50).

**Reading.**

- Like for like the simulator has 1–1.5 fewer passes per race than Monza 2024, not 1 more; the early-pass and front-6 gaps are 0.5 and 4 smaller than the old count said, and still well outside.
- Feeding the true advantage on the measured scale closes about 40% of the `d1run` χ² (29.6 → 17.0) and a sixth of the pace-band χ² (57.9 → 47.7), lowers the 16-seed bias by 0.20 s (1.5 se) and leaves the early passes where they were. The first DRS laps rise from 0.215 / 0.158 to 0.234 / 0.173 (real 0.257 / 0.242).
- What it does not fix: the 0.3–1 s/lap band is still short (0.171 against 0.193), and the > 1 s/lap band was already high and rises (0.461 → 0.485 against 0.426). So the remaining shortfall is not the measurement error; per V13 §2 the draw's selection (realised / model 1.20 in the 0.3–1 band, 1.00 above 1 s/lap) and the longer simulated DRS runs are the candidates.
- The golden hashes are recaptured. With the V13 `config/overtake_model.json` the code reproduces every earlier hash.

**Next.** (1) The rejoin projection still reads the true advantage with the measured-scale rule; the same calibration there would change the pit model's inputs (refit). (2) The > 1 s/lap excess: a saturating pace term or the lap-rank weight of V9 §9, now with the measured-scale input. (3) The early passes (11.4 against 5) stay a start and lap 2–19 issue (V9, V13 §2).

## 2. A saturating pace term (adopted), the rejoin projection on the measured scale (adopted), and the draw's selection behind the known gaps (measured; not the cause)

V14 §1 left the > 1 s/lap band high (0.485 against 0.426) and the 0.3–1 s/lap band low (0.171 against 0.193). Sim: 40 green races per seed, seeds 0–15000 (16 seeds), paired against main (b07856f; 98ab4e6 gives the same races, and so does the adopted model rebased onto it) on the same seeds, counts like for like. Real: the pooled battle rows for the fits, the pooled geometric rows (44 races) for the rates. Scratch scripts `v14b/` (not in the repo).

**Candidate terms on the real battle rows** (held-out log loss; base = V13 §2's pooled fit; *fit* = the fold fit, *cal* = the fold fit with V13 §2's calibration: `drs_laps` −0.1, `pace_low` −0.7, intercept −0.10; 5-fold by race / 2024 → 2023 / 2023 → 2024 / fitted without Monza, scored on Monza 2024 / 2023):

| term added | fit: 5-fold | 2024 → 2023 | 2023 → 2024 | Monza 2024 | Monza 2023 | cal: 5-fold | 2024 → 2023 | 2023 → 2024 | Monza 2024 | Monza 2023 | coefficient (pace) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.13600 | 0.14142 | 0.13159 | 0.09557 | **0.15560** | 0.13782 | 0.14171 | 0.13327 | 0.09228 | **0.15927** | — (1.185) |
| `max(pace − 0.5, 0)` | 0.13565 | 0.14103 | 0.13113 | **0.09444** | 0.15708 | 0.13792 | 0.14158 | 0.13349 | **0.09138** | 0.16125 | −0.531 (1.513) |
| `max(pace − 0.75, 0)` | 0.13547 | 0.14067 | 0.13106 | 0.09475 | 0.15743 | 0.13779 | 0.14139 | 0.13343 | 0.09172 | 0.16141 | −0.587 (1.467) |
| **`max(pace − 1, 0)` (`pace_high`, adopted)** | **0.13515** | **0.14045** | 0.13085 | 0.09528 | 0.15772 | **0.13739** | **0.14117** | 0.13318 | 0.09233 | 0.16181 | −0.679, se 0.29 (1.423) |
| `max(pace − 1.25, 0)` | 0.13534 | 0.14073 | 0.13115 | 0.09589 | 0.15682 | 0.13745 | 0.14125 | 0.13333 | 0.09295 | 0.16069 | −0.652 (1.348) |
| `max(pace − 1.5, 0)` | 0.13544 | 0.14094 | 0.13147 | 0.09625 | 0.15639 | 0.13744 | 0.14138 | 0.13355 | 0.09327 | 0.16017 | −0.655 (1.307) |
| `max(pace − 2, 0)` | 0.13571 | 0.14124 | 0.13133 | 0.09635 | 0.15562 | 0.13762 | 0.14156 | 0.13316 | 0.09314 | 0.15936 | −0.623 (1.222) |
| `sign · log(1 + |pace|) − pace` | 0.13527 | 0.14075 | **0.13083** | 0.09493 | 0.15734 | 0.13748 | 0.14137 | **0.13298** | 0.09194 | 0.16156 | +1.446 (1.773) |
| `max(pace, 0)²` | 0.13552 | 0.14082 | 0.13105 | 0.09542 | 0.15701 | 0.13775 | 0.14139 | 0.13339 | 0.09244 | 0.16107 | −0.180 (1.480) |

Every saturating form is better than none in the 5-fold and both season splits, fitted and calibrated: the real pass rate rises with the pace advantage more steeply below about 1 s/lap and more slowly above it than one slope allows. Monza 2023 is worse with every form except the hinge at 2 s (flat), as it was with `pace_low` (V13 §2); it is one race, the one with the longest battles (V10 §3). The hinge at 1 s is the best in the three large splits (fitted 0.13600 → 0.13515, 0.14142 → 0.14045, 0.13159 → 0.13085) and better on Monza 2024 fitted (0.09557 → 0.09528; calibrated flat, 0.09228 → 0.09233), so it is adopted on four of five splits, the rule V13 §2 used. Observed against predicted on the real battle rows under 1 s by pace advantage: 1–1.5 s 0.387 (0.376 → 0.392), 1.5–2 s 0.491 (0.551 → 0.536), > 2 s 0.624 (0.629 → 0.585).

**Adopted:** `pace_high` = `max(pace − PACE_HIGH_KNEE_S, 0)`, knee 1.0 s, a fitted term (`FITTED_FEATURES`; in the inline single-battle path and so in the rejoin projection). Pooled refit: pace 1.185 → 1.423, `pace_high` −0.679, `pace_gap` 0.685 → 0.838, gap −5.206 → −5.279, Monza factor 0.897 → 0.904, saved intercept 0.8844 → 0.8735 (the V13 §2 shift −0.10 kept). `overtake_model.main` now saves the coefficients in `FEATURES` order, which the inline path needs.

**The rejoin projection on the measured scale (adopted).** The simulator's projection reads the pace model's expected laps, the true pace; the real-data projection (the pit model's inputs) reads the per-race clean-air fit, the measured one. The projection's pass rule (even odds) now reads a true advantage on the measured scale through `measured_pace_advantage`, as the pass draw does, without the draw's logit shift (that is the lap-rank draw's own correction): `rejoin.scalar_rules(true_pace=True)`, passed by `race_simulator`'s projection inputs and switched by `"rejoin_projection": true` in the model's `"true_pace"`. The real-data projection is unchanged, so this alone needs no refit. With the V14 §1 configs the code reproduces every V14 §1 hash.

**The pit decision model** is refitted on the projection the new pass model changes (newton-cholesky). Held-out race log-likelihood with race tyre life (minus, per lap; 5-fold / 2023 → 2024 / 2024 → 2023): 0.091337 / 0.090828 / 0.092453 → **0.091331 / 0.090828 / 0.092417**, two better, one equal. Rejoin coefficients: positions lost −0.042 → −0.042, traffic cost −0.179 → −0.167, clear air +0.106 → +0.108.

**In the simulator (16 seeds; rates on the geometric rows under 1 s; paired Δ against main):**

| point | d1run 0 | 1 | 2 | 3 | 4 | 5+ | χ² | pace-band rates (slower / equal / 0.3–1 / > 1) | χ² | passes | early | front-6 | bias, s | paired Δ bias (se) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real (pooled) | 0.257 | 0.242 | 0.139 | 0.123 | 0.096 | 0.072 | | 0.025 / 0.055 / 0.193 / 0.426 | | 32 | 5 | 36 | | |
| main (V14 §1) | 0.234 | 0.173 | 0.124 | 0.114 | 0.096 | 0.097 | 17.0 | 0.028 / 0.077 / 0.171 / 0.485 | 47.7 | 30.77 | 11.42 | 69.3 | 4.10 | — |
| `pace_high` only | 0.254 | 0.174 | 0.128 | 0.115 | 0.108 | 0.097 | 14.2 | 0.028 / 0.078 / 0.181 / 0.476 | 39.9 | 30.65 | 11.33 | 68.8 | 3.92 | −0.18 (0.15) |
| + rejoin projection on the measured scale | 0.252 | 0.175 | 0.129 | 0.116 | 0.107 | 0.097 | 13.9 | 0.027 / 0.077 / 0.181 / 0.479 | 40.1 | 30.75 | 11.40 | 68.9 | 4.03 | −0.07 (0.13) |
| **+ pit model refitted (adopted)** | 0.252 | 0.174 | 0.131 | 0.117 | 0.110 | 0.097 | **14.4** | 0.027 / 0.077 / 0.181 / 0.478 | **39.9** | **30.82** | **11.45** | 68.8 | **4.15** | **+0.05 (0.15)** |
| adopted, logit shift 0 | 0.259 | 0.175 | 0.135 | 0.113 | 0.113 | 0.098 | 14.1 | 0.028 / 0.081 / 0.186 / 0.490 | 53.7 | 31.42 | 11.69 | 68.2 | 4.00 | −0.10 (0.17) |
| adopted, logit shift −0.10 | 0.246 | 0.172 | 0.129 | 0.115 | 0.111 | 0.097 | 15.5 | 0.027 / 0.074 / 0.178 / 0.467 | 30.4 | 30.40 | 11.15 | 69.0 | 4.19 | +0.09 (0.16) |

Adopted against main: passes +0.05 (se 0.13), early passes +0.03 (0.06), front-6 −0.51 (0.36), first stop +0.06 (0.06), MAE +0.04 (0.10) s, 1-stop share −0.52 (0.19) points. The rejoin mapping alone, against `pace_high` only: bias +0.11 (0.05), passes +0.10 (0.04), early +0.07 (0.02). V14 §1's logit shift −0.05 still holds the early passes at main's (0 adds +0.27, −0.10 takes −0.27 and 0.4 passes), so it stays.

**Where the > 1 s/lap excess is.** In finer bands (geometric rows under 1 s; sim `pace_high` only, real pooled):

| measured advantage, s | 0.3–0.6 | 0.6–1 | 1–1.5 | 1.5–2 | > 2 |
|---|---|---|---|---|---|
| sim rows / race, rate | 28.7, 0.150 | 20.6, 0.224 | 12.8, 0.373 | 7.1, 0.555 | 4.0, 0.668 |
| real rows / race, rate | 23.9, 0.150 | 26.1, 0.232 | 15.6, 0.372 | 7.8, 0.484 | 5.6, 0.496 |

Up to 1.5 s/lap the sim now passes at the real rate in every band. The 0.3–1 s/lap aggregate is still low (0.181 against 0.193) because the sim has more rows at 0.3–0.6 and fewer at 0.6–1 than the real races: composition, not the pass draw. What is left of the > 1 s/lap excess sits above 1.5 s/lap, about 0.7 passes per race on 4–7 rows per race; the real battle rows there pass at 0.62 above 2 s (the geometric rows 0.50), so a stronger saturation has no real-data support.

**The draw's selection behind the known gaps (measured; not the cause).** The lap-rank draw was blended with a plain one, Φ(w·z + √(1 − w²)·ε) as in V9 §9, on the adopted model (16 seeds, paired against the adopted point):

| w | passes | early | front-6 | bias, s | Δ bias (se) | Δ early (se) | Δ front-6 (se) |
|---|---|---|---|---|---|---|---|
| 1 (adopted) | 30.82 | 11.45 | 68.8 | 4.15 | — | — | — |
| 0.8 | 31.25 | 11.68 | 66.0 | 4.18 | +0.03 (0.24) | +0.23 (0.13) | −2.87 (0.52) |
| 0.5 | 30.50 | 11.25 | 64.9 | 4.86 | +0.71 (0.23) | −0.20 (0.13) | −3.94 (0.59) |
| 0 | 28.98 | 10.40 | 66.4 | 6.57 | +2.42 (0.28) | −1.05 (0.12) | −2.40 (0.63) |

Even a plain draw takes at most 1 early pass (in proportion to the 1.8 fewer passes in all) and 4 front-6 close laps out of excesses of 6.4 and 33, and costs 0.7–2.4 s of bias. So the draw's selection is not what keeps them high. On the battle rows (the scorecard's definition) Monza 2024 and 2023 have 5 and 6 early passes, the 45 pooled races 7.5 per race (sd 5.4), and the front-6 close laps are 36 and 41 against a pooled 38.5 (V6 §4): Monza 2024 is not an outlier on either. The front-6 excess is not at the start: per race the sim has 26.6 such laps on laps 1–10 against 23 real, and 43.8 on laps 11+ against 13. 42% of the sim's laps after lap 10 are behind a car outside the front 6 (real 8%), 23% within 5 laps of the attacker's out-lap and 38% behind a defender that has not stopped yet, with the attacker 0.3–1 s/lap faster on 17.6 of them per race (real 0). The front runners meet slower cars on offset strategies mid-race and stay within 1 s; in the real race they do not get there. That points at the stop timing and the pace spread between the stints (V6 §4), not the pass model.

**Scorecard (`python -m src.realism`, 4 seeds): 22/22 in tolerance.** V14 §1 → V14 §2: race time bias 3.94 → 4.27 s (seed sd 1.03; these four seeds move +0.33 against +0.05 on 16), MAE 7.54 → 7.68 s, passes per race 31.71 → 31.61 (real 32), 1-stop share 47.7 → 47.1%, SC call-lap share 77.9 → 78.1%. Known gaps: first stop lap 18.50 → 18.50 (real 15), early passes 11.43 → 11.43 (real 5), front-6 close laps 69.22 → 69.71 (real 36). Geometric laps within 1 s per car 9.77 → 9.74 (real 9.00), faster-follower laps within 3 s 4.84 → 4.64 (real 2.50).

**Reading.**

- The real pass rate saturates with the pace advantage. A hinge at 1 s/lap is better out of sample in four of five splits, and with it the simulator passes at the real rate in every band up to 1.5 s/lap. The 0.3–1 s/lap band was short because one slope made it too flat there: 0.171 → 0.181 against 0.193, the rest is the band's composition. The pace-band χ² falls 47.7 → 39.9 and the `d1run` χ² 17.0 → 14.4, at the same passes and early passes and a neutral bias (+0.05 ± 0.15 s).
- The rejoin projection now reads its pass rule on the scale its pass model is fitted on, so the simulated pit decisions see the inputs the real ones were fitted on. It is neutral within one se (+0.11 ± 0.05 s on its own).
- The draw's selection is not the cause of the early-pass and front-6 gaps. The front-6 excess builds up after lap 10, behind cars on other strategies.
- The golden hashes are recaptured. With the V14 §1 `config/overtake_model.json`, `config/circuits.json` and `config/pit_decision_model.json` the code reproduces every earlier hash. The `test_policy` scenario seeds all still hold.

**Next.** (1) The front-6 close laps after lap 10: the strategy split of V6 §4 (real front pairs split onto one and two stops, the simulated ones stop in step), now also with faster front runners stuck behind cars on other strategies; compare the front runners' stop-lap offsets and stint pace order against the real ones, not the pass model. (2) The first two DRS laps stay short (0.252 / 0.174 against 0.257 / 0.242); lap 1 of a DRS run is now close. (3) Monza 2023 gets worse with every saturating form and with `pace_low`. A per-race random slope on the pace term could tell whether that race is noise or a different regime.

## 3. The front-6 excess and the late first stop in the pit-decision layer (measured; race-phase terms not adopted)

Sim: 40 green races per seed of the V14 §2 model, seeds 0–15000 (16 seeds) unless stated, paired against main (a44845e) on the same seeds. Real: Monza 2024 (laps, battle rows) and the pit dataset (44,460 model laps, 41 races). Scratch scripts `v14c/` (not in the repo); the candidate code and configs are kept there as a diff.

**How much of the front-6 excess the stop plans carry.** Seed 0, 40 races, front-6 laps within 1 s of the car ahead (battle rows, no in-lap battles):

| | all | laps 1–10 | laps 11+ | 11+: defender outside the top 6 | 11+: defender not stopped yet | first stop median, top 6 / rest | mean rank of the top 6's first stops (1–20) |
|---|---|---|---|---|---|---|---|
| real Monza 2024 | 36 | 23 | 13 | 3 | 4 | 15.5 / 15.5 | — |
| sim, pit model | 71.3 | 27.1 | 44.3 | 18.6 | 16.7 | 19.0 / 18.0 | 10.5 |
| sim, every car on its real strategy | 63.7 | 28.2 | 35.5 | 10.3 | 9.8 | 15.5 / 15.0 | 11.0 |

- With every real stop forced, the laps after lap 10 fall by 9 of the 31 in excess, and the laps behind cars outside the top 6 halve. The other 22 laps are there with the real stop laps and compounds, so most of the excess is not the pit-decision layer (V8 §1 found the same on the V8 model).
- The real leaders do not stop earlier than the rest: the top 6 and the others both have a median first stop of 15.5 at Monza 2024. The sim is late for both groups by 2.5–3.5 laps, and the order of the stops (the top 6's mean rank among the first stops) is the same with the pit model and with the real plans.
- In the real race the 3 laps behind cars outside the top 6 are HAM behind STR and OCO and VER behind OCO, Hard starters not yet stopped; the attacker was 1.8–2.8 s/lap faster and passed at once. The sim's front runners meet such cars at 0.3–1 s/lap (V14 §2) and stay behind.

**Pit-model terms by position and by the field's stops** (held-out race log-likelihood, race tyre life integrated out; gain against the V14 §2 terms, 5-fold / 2023 → 2024 / 2024 → 2023):

| term added | gain | coefficient |
|---|---|---|
| position ≤ 6 | −1.3 / −0.6 / +0.1 | +0.03 |
| position ≤ 3 | −2.3 / −0.0 / −0.2 | +0.04 |
| position / 20 | −0.6 / −0.9 / −0.1 | +0.03 |
| position ≤ 6 on the first stint | +0.2 / +0.2 / −0.1 | −0.06 |
| position / 20 after the first stop | +2.3 / −0.1 / +5.0 | −0.58 |
| share of the field already stopped (the cascade) | −2.8 / −6.4 / −0.3 | +0.11 |
| the same, first stint only | −8.0 / −5.3 / +0.7 | +0.32 |
| max(share − 0.5, 0), first stint | −7.6 / −3.0 / +0.9 | +0.88 |
| share of the cars ahead already stopped, first stint | −3.0 / −1.3 / −0.2 | +0.06 |

No position term and no cascade term holds out of sample. On the first stint the CV residuals do rise with the field's stopped share (observed / expected 0.75–0.86 below half the field, 1.10–1.13 above), but that is the race tyre life again (races where everyone stops early): with the race factor integrated out the term is worse in every split.

**A race-phase pair (better out of sample, not adopted).** On green first-stint laps the CV model under-predicts stops early in the race and over-predicts them late (observed / expected 1.6–2.1 at race fraction 0.05–0.2, 0.66–0.73 at 0.3–0.5); after the first stop it over-predicts late stops (0.64 at 0.7–0.8, 0.36 at 0.8–0.9). Two hinge terms: `first_stint_early` = max(k₁ − race fraction, 0) on the first stint, `later_stint_late` = max(race fraction − k₂, 0) after the first stop.

| terms | gain 5-fold (se) | 2023 → 2024 | 2024 → 2023 | coefficients |
|---|---|---|---|---|
| first stint, k₁ 0.25 / 0.3 / 0.4 / 0.45 | +2.2 / +8.5 / +18.6 / +20.7 | +1.5 / +5.4 / +11.5 / +12.3 | +0.6 / +2.5 / +7.1 / +8.5 | 2.3–3.3 |
| **first stint, k₁ 0.5** | **+21.7 (7.0)** | **+12.6 (4.1)** | +9.1 (4.1) | +2.84 |
| first stint, k₁ 0.55 / 0.6 / 0.7 / 1.0 | +20.9 / +19.3 / +16.6 / +10.7 | +11.9 / +10.6 / +8.9 / +5.6 | +9.2 / +9.1 / +8.8 / +7.7 | 2.6–1.2 |
| every stint, k₁ 0.35 | +14.8 | +9.2 | +4.3 | +3.48 |
| race fraction, linear, first stint | −0.1 | +1.3 | 0.0 | −0.62 |
| k₁ 0.5 + later stints, k₂ 0.5 | +28.4 | +15.0 | +11.9 | +3.15, −2.22 |
| **k₁ 0.5 + later stints, k₂ 0.6 (ph2)** | **+37.2 (8.1)**, 31 of 41 races better | **+18.9 (4.4)**, 16/21 | **+15.2 (5.4)**, 14/20 | +3.20, −3.60 |
| k₁ 0.5 + later stints, k₂ 0.7 (ph70) | +35.8 (7.8) | +18.2 (4.3) | +14.0 (4.6) | +3.04, −3.96 |
| k₁ 0.5 + stint 2 only, k₂ 0.6 | +24.2 (8.5) | +13.4 (4.6) | +11.8 (5.9) | |
| ph2 + `stops_so_far ≥ 2` | +35.2 (8.3) | +18.8 (4.4) | +15.6 (6.0) | the new term +0.01 |

Held-out race log-likelihood per lap (5-fold / 2023 → 2024 / 2024 → 2023): 0.091331 / 0.090828 / 0.092417 → 0.090496 / 0.090012 / 0.091705 for ph2. Every knot from 0.3 to 1.0 is better in all three splits, so the gain does not depend on one cut. Without the race tyre life the per-lap CV log-loss is worse in two of three splits (5-fold 0.097510 → 0.097908), so the terms describe stop timing *given* the race's tyre life. Refit of ph2 (newton-cholesky): `stops_so_far` −0.52 → −0.01 (the first-stint term takes over its role), `can_finish` −0.10 → +0.24, `final_laps` −2.37 → −1.85, intercept −6.53 → −7.71; the other terms move by less than 0.25.

**The pit model's replay check** (`simulation_check`, held-out 5-fold models, 100 draws per driver, seed 0):

| | 1 / 2 / 3+ stops % | mean stops | first stop p25 / median / p75 (race fraction) | SC call-lap share % |
|---|---|---|---|---|
| real | 40.6 / 48.8 / 8.8 | 1.65 | 0.194 / 0.275 / 0.394 | 71.7 |
| V14 §2 terms | 42.7 / 46.7 / 10.6 | 1.69 | 0.211 / 0.295 / 0.397 | 61.1 |
| k₁ 0.5 only | 41.7 / 45.9 / 12.5 | 1.72 | 0.196 / 0.281 / 0.393 | 58.6 |
| ph2 | 43.5 / 43.2 / 13.3 | 1.72 | 0.196 / 0.282 / 0.397 | 59.1 |
| ph70 | 42.6 / 44.8 / 12.6 | 1.72 | 0.196 / 0.283 / 0.397 | 59.1 |

The first stop moves onto the real one in every quantile. But earlier first stops bring more third stops. ph2's two-stop share ends 3.5 points further from the real one than the reference (rule: 3.0, `replay_within_real_noise`). With replay seed 1 the reference has 47.2% two-stops and ph2 43.0%, so the miss is not the replay's noise. The SC call-lap share falls to 58.6–59.1%, just above the 58% floor. On the real Monza 2024 states the median first stop does not move (0.377 against a real 0.283), and the one-stop share rises (60.8 → 66.2%, real 47.4%).

**In the simulator** (16 seeds, paired against main):

| | bias, s | MAE, s | passes | early passes | front-6 | front-6 after lap 10 | first stop | 1-stop % | stops / car |
|---|---|---|---|---|---|---|---|---|---|
| main (V14 §2) | 4.15 | 7.49 | 30.82 | 11.45 | 68.8 | 42.7 | 18.50 | 45.9 | 1.57 |
| k₁ 0.5 only | +0.36 (0.14) | +0.04 (0.11) | +0.23 (0.16) | +0.21 (0.06) | −0.39 (0.39) | −0.30 (0.40) | **−0.78 (0.12)** | −1.37 (0.31) | +0.02 |
| ph2 | −0.19 (0.17) | −0.34 (0.13) | +0.13 (0.17) | +0.15 (0.06) | −0.65 (0.32) | −0.56 (0.33) | **−0.81 (0.14)** | +1.06 (0.25) | −0.01 |
| ph70 | +0.32 (0.14) | −0.01 (0.12) | +0.23 (0.18) | +0.20 (0.06) | −0.38 (0.40) | −0.28 (0.41) | **−0.78 (0.12)** | −0.88 (0.21) | +0.01 |

ph2 on the scorecard (4 seeds) has 22/22 in tolerance: race time bias 4.27 → 3.98 s, MAE 7.68 → 7.43 s, passes 31.61 → 31.67, 1-stop share 47.1 → 47.4%, SC call-lap share 78.1 → 77.0%. Of the known gaps, first stop 18.50 → 17.75 (still outside, tolerance edge 17.5), early passes 11.43 → 11.56, front-6 close laps 69.7 → 68.6. With the V14 §2 `config/pit_decision_model.json` the candidate code reproduced every golden hash. On the candidate model every `test_policy` seed still held.

**Not adopted.** The first stop moves 0.8 laps earlier (6 se) in every variant, and the held-out gain is large. But no variant passes every rule. ph2 passes the simulator rules and fails the pit model's own replay rule on the two-stop share (3.5 against 3.0). ph70 passes the replay rule but costs +0.32 s of bias (2.3 se) and moves the one-stop share away from the real one. k₁ alone costs +0.36 s. The front-6 close laps barely move (−0.4 to −0.65, at most 2 se), and the early passes rise by 0.15–0.21. Adopting either variant would close part of one known gap and open a new one in the stop-count split.

**Reading.**

- The front-6 excess after lap 10 is mostly not the pit-decision layer: the real stop plans take out 9 of the 31 laps. The rest comes from front runners meeting slower not-yet-stopped cars and staying behind them at 0.3–1 s/lap. That is the pace spread between stints and the pass rate there, not when the cars stop.
- The real front runners do not stop earlier than the field. Position and cascade terms add nothing out of sample once the race's tyre life is in the model.
- The late first stop is partly the hazard's race-phase shape: real first stints end earlier in the race than tyre life alone says, and later stints rarely end late. The held-out data support that clearly (+37 ± 8 log-likelihood). The open question is the stop count that comes with it.

**Next.** (1) A race-phase refit that keeps the stop-count split. The third-stop excess (12.5–13.3% against 8.8%) comes with the earlier first stops, and a plain `stops_so_far ≥ 2` term does not take it (coefficient +0.01). The next candidate needs a form that sees the stops still needed (laps left against the next set's target), judged on both the replay rule and the simulator rules. (2) For the front-6 gap: the pass rate of fast front runners behind slower cars on offset strategies (0.3–1 s/lap, V14 §2), with the real-strategy run above as the baseline (35.5 laps after lap 10).
