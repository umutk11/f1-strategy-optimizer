# Realism scorecard

`python -m src.realism` (≈ 18 s) runs the simulator and compares it with real data, metric by metric, each with a tolerance. `tests/test_realism.py` asserts the same rows, so a change that makes the simulator less like the real race fails the suite. `tests/test_race_invariants.py` adds the physical checks (valid classification on every lap, time only moves forward, lap times within the real race's bounds, tyres age one lap per lap, pit losses, two compounds).

**Two references.**

- **Monza 2024** (`data/processed/monza_2024_laps.csv`): 40 seeded races, all green (no sampled SC/VSC), because the real race was green. The real values go through the same code as the simulated ones (`real_reference` replays the real lap times through the timing model). A single real race is one draw, so the tolerances also allow for its own noise.
- **The 2023–24 dry races** of the pit model's simulation check: 60 seeded races with sampled SC/VSC periods, for the stops under SC and VSC. The SC share is reweighted to the real mix of races with 0 / 1 / 2+ SCs (`matched_sc_share`, [`sc_stop_share_diagnosis.md`](sc_stop_share_diagnosis.md)).

**Known gaps** are the limitations in the README's Known limitations that are outside their tolerance today. V6 closed one of the original four (the one-stop share). Their tests are strict xfails: if a change brings one inside its tolerance, the test reports XPASS and fails, so the row can become a regular check.

## Result (2026-12-23, seed 0, V8: the follow model's pooled slipstream level)

```
real     sim  difference  tolerance     ok  known_gap
metric                                                                                           
green lap median, s                        84.85   84.91        0.06       0.30   True      False
green lap p10, s                           83.27   83.32        0.05       0.50   True      False
green lap p90, s                           86.36   86.58        0.23       0.50   True      False
HARD lap median, s                         84.71   84.66       -0.04       0.30   True      False
MEDIUM lap median, s                       85.21   85.27        0.05       0.30   True      False
best lap per driver, median, s             83.23   83.08       -0.15       0.50   True      False
lap 1 median, s                            92.41   92.65        0.24       1.50   True      False
in-lap median, s                           90.06   90.27        0.21       1.00   True      False
out-lap median, s                         105.53  105.43       -0.10       1.50   True      False
race time bias, lead-lap drivers, s         0.00    4.53        4.53       5.00   True      False
race time MAE, lead-lap drivers, s          0.00    7.57        7.57      10.00   True      False
winner time, s                           4480.73 4479.07       -1.66      15.00   True      False
P10 gap, s                                 67.46   74.37        6.92      15.00   True      False
Spearman vs official order                  1.00    0.87       -0.13       0.15   True      False
mean stops                                  1.58    1.56       -0.01       0.35   True      False
passes per race                            32.00   32.08        0.08      10.00   True      False
invalid strategies %                        0.00    0.00        0.00       0.00   True      False
1-stop share %                             47.37   46.05       -1.32      10.00   True      False
first stop lap median                      15.00   19.00        4.00       2.50  False       True
passes, laps 1-19                           5.00   11.70        6.70       3.00  False       True
front 6 laps within 1 s of the car ahead   36.00   71.35       35.35      20.00  False       True

                               real   sim  difference  tolerance    ok  known_gap
metric                                                                           
stops under SC %, real SC mix 10.40  9.41       -0.99       3.00  True      False
stops under VSC %              3.90  1.85       -2.05       3.00  True      False
SC stops on the call lap %    73.70 79.35        5.65      10.00  True      False
stops per SC                   6.53  6.33       -0.20       2.50  True      False

22/22 checks in tolerance; known gaps in tolerance: 0/3
```

## Reading it

- **Lap level:** green, compound, best-lap, lap-1, in-lap and out-lap medians are all within 0.3 s of the real race.
- **Race level:** the finishing order (Spearman 0.87) and the gaps (winner time −1.7 s, P10 gap +6.9 s) match the real race closely, as do the passes per race (32.1 against 32; 34.6 before V8). The lead-lap race time is +4.5 s (MAE 7.6 s per driver): +3.0 s (6.6 s) in V6 with more two-stoppers, and V8's follow model loses more time in traffic 1–2.5 s back. V9 split it by lap phase ([`realism_gaps.md`](realism_gaps.md), V9): all of it is on the racing laps behind other cars; strategy, pit laps and lap 1 add −0.7 s. The figure is for seed 0: over 16 seeds of 40 races the bias has a mean of 4.31 s and a between-seed sd of 0.89 s, and 3 of the 16 seeds are at or above the 5 s tolerance (V9 §10), so this one check is noisy near its edge.
- **Stops (V6):** with the race's own tyre life (`src/race_life.py`) the one-stop share is 46% against 47% and the mean stops 1.56 against 1.58. Before V6 it was 61%, and that was a known gap.
- **V8** ([`realism_gaps.md`](realism_gaps.md), V8): the follow model the simulator ran had dropped a constant that its validation kept; a pooled slipstream level in its place is better out of sample. Front-runner close laps 81 → 71, passes 34.6 → 32.1.
- **Known gaps** ([`realism_gaps.md`](realism_gaps.md) has the measurements and the rejected candidates):
  - **First stop 4 laps late** (lap 19 against 15; 18 in V6, 21 before V6). The tolerance is two bootstrap SEs of the real median (1.2 laps). Even on the real race states the pit model stops at lap 17.
  - **Early passes** (11.7 against 5 in laps 1–19; 12.4 in V6). Lap 1 is not the cause: the start model reorders the 27 real grids like the real races (`tests/test_start_order.py`), and with the real lap 1 forced the count is still 10.2. Both Monza races have few fast followers in early battles (14% against 35% elsewhere).
  - **Front-runners close behind another car** (71 against 36 laps; 81 in V6). The real races' mean is 38.5 and their maximum 73, so the excess is not Monza's. V8 ruled out the strategy split (with every real strategy forced it is 80): it is front cars held up behind the midfield (27 laps behind RUS, PER and others against 3 in the real race; half of it from RUS's lap 1) and about 10 laps too many inside the front group.
- **Not compared here:** the number of SCs per race. The model's hazard is fitted on 41 dry races (0.66 SCs per race); the 37 races of the pit-model check had fewer (0.46), so the stop shares are compared at the real SC mix instead.
