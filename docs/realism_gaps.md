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
