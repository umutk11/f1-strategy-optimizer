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
