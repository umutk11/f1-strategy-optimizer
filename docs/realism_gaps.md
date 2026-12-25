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
