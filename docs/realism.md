# Realism scorecard

`python -m src.realism` (≈ 30–40 s, one process per seed) runs the simulator and compares it with real data, metric by metric, each with a tolerance. `tests/test_realism.py` asserts the same rows, so a change that makes the simulator less like the real race fails the suite. `tests/test_race_invariants.py` adds the physical checks (valid classification on every lap, time only moves forward, lap times within the real race's bounds, tyres age one lap per lap, pit losses, two compounds).

**Two references.**

- **Monza 2024** (`data/processed/monza_2024_laps.csv`): 40 seeded races per seed, all green (no sampled SC/VSC), because the real race was green. The real values go through the same code as the simulated ones (`real_reference` replays the real lap times through the timing model). A single real race is one draw, so the tolerances also allow for its own noise.
- **The 2023–24 dry races** of the pit model's simulation check: 60 seeded races per seed with sampled SC/VSC periods, for the stops under SC and VSC. The SC share is reweighted to the real mix of races with 0 / 1 / 2+ SCs (`matched_sc_share`, [`sc_stop_share_diagnosis.md`](sc_stop_share_diagnosis.md)).

**Known gaps** are the limitations in the README's Known limitations that are outside their tolerance today. V6 closed one of the original four (the one-stop share). Their tests are strict xfails: if a change brings one inside its tolerance, the test reports XPASS and fails, so the row can become a regular check.

## Seeds (V10)

Every row is the mean over four seeds of 40 green races and 60 SC/VSC races each (seeds 0, 1000, 2000, 3000: 160 + 240 races; `--seeds` and `--workers` on the CLI, `SEEDS` in `src/realism.py`); `seed sd` is the spread between the four. The tolerances are the single-seed ones, so the mean makes each check stricter, not looser. Reason: one 40-race seed's race-time bias has an sd of 0.89 s and is ≥ 5 s (the tolerance) on 3 of 16 seeds ([`realism_gaps.md`](realism_gaps.md) V9 §10); the 4-seed mean has an sd of about 0.45 s. On the four disjoint blocks of seeds 0–15000 the 4-seed bias is 4.06 / 4.73 / 4.34 / 4.12 s and every block passes 22 of 22 with the three known gaps still outside (first stop 18.0–18.75 against 15, early passes 11.0–11.5 against 5, front-6 close laps 70.7–72.7 against 36). Seed 0 alone gives the V8 table exactly (`--seeds 0`).

## Result (2026-12-29, mean of seeds 0, 1000, 2000, 3000; final V13 model)

`python -m src.realism` on the final V13 model (V12 driver traits, V13 stint length, the held-up mistake fix, the `drs_laps`, `pace_gap` and `pace_low` pass terms, the converged pit-model refit): 10.8 s with one process per seed.

```
                                            real     sim  seed sd  difference  tolerance     ok  known_gap
metric                                                                                                    
green lap median, s                        84.85   84.89     0.01        0.04       0.30   True      False
green lap p10, s                           83.27   83.31     0.02        0.04       0.50   True      False
green lap p90, s                           86.36   86.59     0.02        0.23       0.50   True      False
HARD lap median, s                         84.71   84.62     0.03       -0.09       0.30   True      False
MEDIUM lap median, s                       85.21   85.27     0.02        0.05       0.30   True      False
best lap per driver, median, s             83.23   83.04     0.03       -0.19       0.50   True      False
lap 1 median, s                            92.41   92.65     0.06        0.24       1.50   True      False
in-lap median, s                           90.06   90.29     0.04        0.23       1.00   True      False
out-lap median, s                         105.53  105.43     0.02       -0.10       1.50   True      False
race time bias, lead-lap drivers, s         0.00    4.06     1.16        4.06       5.00   True      False
race time MAE, lead-lap drivers, s          0.00    7.22     0.94        7.22      10.00   True      False
winner time, s                           4480.73 4480.20     0.57       -0.53      15.00   True      False
P10 gap, s                                 67.46   72.46     1.33        5.00      15.00   True      False
Spearman vs official order                  1.00    0.87     0.01       -0.12       0.15   True      False
mean stops                                  1.58    1.55     0.03       -0.02       0.35   True      False
passes per race                            32.00   33.15     0.99        1.15      10.00   True      False
invalid strategies %                        0.00    0.00     0.00        0.00       0.00   True      False
1-stop share %                             47.37   47.47     2.73        0.10      10.00   True      False
first stop lap median                      15.00   18.50     0.58        3.50       2.50  False       True
passes, laps 1-19                           5.00   12.04     0.54        7.04       3.00  False       True
front 6 laps within 1 s of the car ahead   36.00   73.44     1.77       37.44      20.00  False       True

Informational (no tolerance):
                                                      real  sim  seed sd  difference
metric                                                                              
laps within 1 s of the car ahead per car (geometric)  9.00 9.92     0.13        0.92
faster-follower laps within 3 s per car (geometric)   2.50 4.98     0.28        2.48

                               real   sim  seed sd  difference  tolerance    ok  known_gap
metric                                                                                    
stops under SC %, real SC mix 10.40 10.18     1.11       -0.22       3.00  True      False
stops under VSC %              3.90  2.83     0.45       -1.07       3.00  True      False
SC stops on the call lap %    73.70 78.50     1.33        4.80      10.00  True      False
stops per SC                   6.53  6.92     0.83        0.39       2.50  True      False

22/22 checks in tolerance; known gaps in tolerance: 0/3
```

Against the V8-model table below: race time bias 4.06 → 4.06 s (seed sd 0.57 → 1.16 s), MAE 7.60 → 7.22 s, winner time −1.25 → −0.53 s, P10 gap +3.73 → +5.00 s, passes 32.24 → 33.15, 1-stop share 47.2 → 47.5%, SC call-lap share 80.8 → 78.5%; the lap rows move by ≤ 0.05 s. The three known gaps stay outside: first stop lap 18.25 → 18.50, early passes 11.51 → 12.04, front-6 close laps 72.7 → 73.4. The 4-seed bias is one draw of a noisy mean: on 16 seeds the V13 pass terms and pit refit lower it from 4.74 to 4.30 s ([`realism_gaps.md`](realism_gaps.md) V13 §2).

## Result before V12 (2026-12-25, mean of seeds 0, 1000, 2000, 3000; model as V8)

```
                                            real     sim  seed sd  difference  tolerance     ok  known_gap
metric                                                                                                    
green lap median, s                        84.85   84.90     0.02        0.05       0.30   True      False
green lap p10, s                           83.27   83.33     0.01        0.07       0.50   True      False
green lap p90, s                           86.36   86.59     0.01        0.23       0.50   True      False
HARD lap median, s                         84.71   84.64     0.04       -0.07       0.30   True      False
MEDIUM lap median, s                       85.21   85.28     0.02        0.06       0.30   True      False
best lap per driver, median, s             83.23   83.08     0.03       -0.14       0.50   True      False
lap 1 median, s                            92.41   92.65     0.04        0.24       1.50   True      False
in-lap median, s                           90.06   90.30     0.04        0.24       1.00   True      False
out-lap median, s                         105.53  105.45     0.05       -0.07       1.50   True      False
race time bias, lead-lap drivers, s         0.00    4.06     0.57        4.06       5.00   True      False
race time MAE, lead-lap drivers, s          0.00    7.60     0.64        7.60      10.00   True      False
winner time, s                           4480.73 4479.48     0.84       -1.25      15.00   True      False
P10 gap, s                                 67.46   71.18     2.59        3.73      15.00   True      False
Spearman vs official order                  1.00    0.87     0.01       -0.13       0.15   True      False
mean stops                                  1.58    1.55     0.02       -0.03       0.35   True      False
passes per race                            32.00   32.24     0.30        0.24      10.00   True      False
invalid strategies %                        0.00    0.00     0.00        0.00       0.00   True      False
1-stop share %                             47.37   47.20     1.33       -0.16      10.00   True      False
first stop lap median                      15.00   18.25     0.50        3.25       2.50  False       True
passes, laps 1-19                           5.00   11.51     0.45        6.51       3.00  False       True
front 6 laps within 1 s of the car ahead   36.00   72.70     1.75       36.70      20.00  False       True

                               real   sim  seed sd  difference  tolerance    ok  known_gap
metric                                                                                    
stops under SC %, real SC mix 10.40 10.11     1.03       -0.29       3.00  True      False
stops under VSC %              3.90  2.59     0.51       -1.31       3.00  True      False
SC stops on the call lap %    73.70 80.78     2.36        7.08      10.00  True      False
stops per SC                   6.53  6.83     0.72        0.30       2.50  True      False

22/22 checks in tolerance; known gaps in tolerance: 0/3
```

Seed 0 alone (V8, 2026-12-23) had: race time bias 4.53 s, MAE 7.57 s, P10 gap +6.92 s, 1-stop share 46.05%, first stop lap 19, early passes 11.70, front-6 close laps 71.35, stops under SC 9.41%, under VSC 1.85%, SC call-lap 79.35%, stops per SC 6.33; the lap rows differ by at most 0.03 s.

## Reading it

- **Lap level:** green, compound, best-lap, lap-1, in-lap and out-lap medians are all within 0.3 s of the real race.
- **Race level:** the finishing order (Spearman 0.87) and the gaps (winner time −1.7 s, P10 gap +6.9 s) match the real race closely, as do the passes per race (32.1 against 32; 34.6 before V8). The lead-lap race time is +4.5 s (MAE 7.6 s per driver): +3.0 s (6.6 s) in V6 with more two-stoppers, and V8's follow model loses more time in traffic 1–2.5 s back. V9 split it by lap phase ([`realism_gaps.md`](realism_gaps.md), V9): all of it is on the racing laps behind other cars; strategy, pit laps and lap 1 add −0.7 s. Those figures are seed 0 (V8); the 4-seed mean is +4.1 s (MAE 7.6 s, seed sd 0.57 s). Over 16 seeds of 40 races the bias has a mean of 4.31 s and a between-seed sd of 0.89 s, and 3 of the 16 seeds are at or above the 5 s tolerance (V9 §10), which is why the scorecard now averages four seeds.
- **Stops (V6):** with the race's own tyre life (`src/race_life.py`) the one-stop share is 46% against 47% and the mean stops 1.56 against 1.58. Before V6 it was 61%, and that was a known gap.
- **V8** ([`realism_gaps.md`](realism_gaps.md), V8): the follow model the simulator ran had dropped a constant that its validation kept; a pooled slipstream level in its place is better out of sample. Front-runner close laps 81 → 71, passes 34.6 → 32.1.
- **Known gaps** ([`realism_gaps.md`](realism_gaps.md) has the measurements and the rejected candidates):
  - **First stop 4 laps late** (lap 19 against 15; 18 in V6, 21 before V6). The tolerance is two bootstrap SEs of the real median (1.2 laps). Even on the real race states the pit model stops at lap 17.
  - **Early passes** (11.7 against 5 in laps 1–19; 12.4 in V6). Lap 1 is not the cause: the start model reorders the 27 real grids like the real races (`tests/test_start_order.py`), and with the real lap 1 forced the count is still 10.2. Both Monza races have few fast followers in early battles (14% against 35% elsewhere).
  - **Front-runners close behind another car** (71 against 36 laps; 81 in V6). The real races' mean is 38.5 and their maximum 73, so the excess is not Monza's. V8 ruled out the strategy split (with every real strategy forced it is 80): it is front cars held up behind the midfield (27 laps behind RUS, PER and others against 3 in the real race; half of it from RUS's lap 1) and about 10 laps too many inside the front group.
- **Not compared here:** the number of SCs per race. The model's hazard is fitted on 41 dry races (0.66 SCs per race); the 37 races of the pit-model check had fewer (0.46), so the stop shares are compared at the real SC mix instead.
