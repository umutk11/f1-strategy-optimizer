# Realism scorecard

`python -m src.realism` (≈ 18 s) runs the simulator and compares it with real data, metric by metric, each with a tolerance. `tests/test_realism.py` asserts the same rows, so a change that makes the simulator less like the real race fails the suite. `tests/test_race_invariants.py` adds the physical checks (valid classification on every lap, time only moves forward, lap times within the real race's bounds, tyres age one lap per lap, pit losses, two compounds).

**Two references.**

- **Monza 2024** (`data/processed/monza_2024_laps.csv`): 40 seeded races, all green (no sampled SC/VSC), because the real race was green. The real values go through the same code as the simulated ones (`real_reference` replays the real lap times through the timing model). A single real race is one draw, so the tolerances also allow for its own noise.
- **The 2023–24 dry races** of the pit model's simulation check: 60 seeded races with sampled SC/VSC periods, for the stops under SC and VSC. The SC share is reweighted to the real mix of races with 0 / 1 / 2+ SCs (`matched_sc_share`, [`sc_stop_share_diagnosis.md`](sc_stop_share_diagnosis.md)).

**Known gaps** are the limitations in the README's Known limitations that are outside their tolerance today. Their tests are strict xfails: if a change brings one inside its tolerance, the test reports XPASS and fails, so the row can become a regular check.

## Result (2026-12-21, seed 0)

```
                                            real     sim  difference  tolerance     ok  known_gap
metric                                                                                           
green lap median, s                        84.85   84.91        0.06       0.30   True      False
green lap p10, s                           83.27   83.32        0.05       0.50   True      False
green lap p90, s                           86.36   86.55        0.20       0.50   True      False
HARD lap median, s                         84.71   84.62       -0.08       0.30   True      False
MEDIUM lap median, s                       85.21   85.27        0.06       0.30   True      False
best lap per driver, median, s             83.23   83.10       -0.13       0.50   True      False
lap 1 median, s                            92.41   92.65        0.24       1.50   True      False
in-lap median, s                           90.06   90.30        0.24       1.00   True      False
out-lap median, s                         105.53  105.44       -0.09       1.50   True      False
race time bias, lead-lap drivers, s         0.00    0.01        0.01       5.00   True      False
race time MAE, lead-lap drivers, s          0.00    5.30        5.30      10.00   True      False
winner time, s                           4480.73 4477.68       -3.05      15.00   True      False
P10 gap, s                                 67.46   71.07        3.62      15.00   True      False
Spearman vs official order                  1.00    0.88       -0.12       0.15   True      False
mean stops                                  1.58    1.41       -0.17       0.35   True      False
passes per race                            32.00   32.75        0.75      10.00   True      False
invalid strategies %                        0.00    0.00        0.00       0.00   True      False
1-stop share %                             47.37   60.79       13.42      10.00  False       True
first stop lap median                      15.00   21.00        6.00       3.00  False       True
passes, laps 1-19                           5.00   11.55        6.55       3.00  False       True
front 6 laps within 1 s of the car ahead   36.00   89.22       53.22      20.00  False       True

                               real   sim  difference  tolerance    ok  known_gap
metric                                                                           
stops under SC %, real SC mix 10.40  9.40       -1.00       3.00  True      False
stops under VSC %              3.90  1.86       -2.04       3.00  True      False
SC stops on the call lap %    73.70 77.68        3.98      10.00  True      False
stops per SC                   6.53  5.74       -0.79       2.50  True      False

21/21 checks in tolerance; known gaps in tolerance: 0/4
```

## Reading it

- **Lap level:** green, compound, best-lap, lap-1, in-lap and out-lap medians are all within 0.3 s of the real race. The simulated race time is unbiased over the lead-lap drivers (+0.01 s), with a 5.3 s mean absolute error per driver.
- **Race level:** the finishing order (Spearman 0.88) and the gaps (winner time −3 s, P10 gap +3.6 s) match the real race closely, as do the passes per race (32.8 against 32).
- **Known gaps:** too many one-stops in green races (61% against 47%) and a first stop 6 laps late (median lap 21 against 15) both come from the pit decision model. V3 to V5 looked at track position, degradation shape, the fuel constant and pace uncertainty, and none of them closed the gap (README, Known limitations and Future improvements). Too many early passes (11.6 against 5 in laps 1–19) and front-runners running close behind another car for too long (89 against 36 laps) come from the start order and the strategy split ([Race Simulator](../README.md#race-simulator)).
- **Not compared here:** the number of SCs per race. The model's hazard is fitted on 41 dry races (0.66 SCs per race); the 37 races of the pit-model check had fewer (0.46), so the stop shares are compared at the real SC mix instead.
