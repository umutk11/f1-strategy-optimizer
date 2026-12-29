# Strategy brief: LEC (Ferrari), Monza 2024 (Italian Grand Prix)

From 1000 simulated races per plan, seed 0, Safety Car likelihood 1.00x.

## Recommendation

**M26 → H27**, 1 stop (plan M-H_p26~w0n0).

1. Medium, laps 1-26 (26 laps), then pit at the end of lap 26.
2. Hard, laps 27-53 (27 laps), to the flag.

Pit rules: stop on an SC/VSC call lap if the gain on the plan > 0 s. The stops can move from the planned laps in a race.

Expected: average finish P1.9, win 44%, podium 94%, top 10 100%. Average race time 4592.9 s; its time against the field varies by 21.8 s from race to race.

**Caution.** Its Medium stint of 26 laps on the set is longer than any Medium stint in the race data (21): the tyre model is extrapolated there.

## Against the next plans

The next plan, M25 → H28 (M-H_p25~w2c0n0a0t1), is -0.1 s (SE 0.1 s) on average over the same races. 7 other plans are within 0.5 s of this one or inside the simulation's noise: a near tie; treat the top of the table as a group.

| Rank | Near tie | Plan | Stints | Stops | Time vs best (s) | ± SE (s) | Mean finish | Win % |
|---|---|---|---|---|---|---|---|---|
| 1 | best | M-H_p26~w0n0 | M26 → H27 | 1 | +0.0 | 0.0 | 1.89 | 44% |
| 2 | ≈ best | M-H_p25~w2c0n0a0t1 | M25 → H28 | 1 | -0.1 | 0.1 | 1.87 | 45% |
| 3 | ≈ best | M-H_p25~w2c0n0a0 | M25 → H28 | 1 | -0.0 | 0.1 | 1.88 | 45% |
| 4 | ≈ best | M-H_p25~w2c0u0sn0 | M25 → H28 | 1 | -0.1 | 0.1 | 1.88 | 45% |
| 5 | ≈ best | M-H_p25~w2c0u0.5n0 | M25 → H28 | 1 | -0.0 | 0.1 | 1.89 | 44% |

Time vs best is the average difference to the first plan over the same races; SE is its standard error. A near tie is within 0.5 s or 2 standard errors of the first plan.

## Robustness

A 1-stop plan is the best under all 8 assumptions; the recommended plan itself is the best or within noise of it under 7 of 8.

One assumption changes at a time, 100 fresh races not used in the search per assumption; every plan runs the same races.

| Assumption | Best plan | This plan's rank | Gap to best (s) | ± SE (s) |
|---|---|---|---|---|
| As modelled | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |
| No Safety Car | M25 → H28 (M-H_p25~w2c0n0a0) | 5 of 7 | +0.8 | 0.3 |
| Safety Car x2 | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |
| Pit loss −2 s | M25 → H28 (M-H_p25~w2c0n0a0t1) | 3 of 7 | +0.3 | 0.4 |
| Pit loss +2 s | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |
| Tyre wear x0.8 | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |
| Tyre wear x1.2 | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |
| Rivals' tyre life: prior | M26 → H27 (M-H_p26~w0n0) | 1 of 7 | +0.0 | 0.0 |

## When to stop

With M-H + SC rule, stopping on any of laps 22-26 costs at most 1 s on average; 4 of its 15 laps are within noise (2 paired SEs) of the best.

Best first stop: lap 26 (M-H + SC rule), 4600.4 s on average over 200 races. The real stop, lap 15 on M-H + SC rule: +6.6 s (SE 0.5) against the best.

From 200 fresh races per first-stop lap, every lap on the same races; gaps are paired, with their standard error.

## Assumptions

- Safety Car likelihood 1.00x: a 47% chance of at least one Safety Car in the race (Virtual Safety Car: 27%).
- 1000 simulated races per plan, seeds 0-999.
- Ranked by average race time plus 0.5 x the spread of the time against the field (a small penalty for an unpredictable result).
- Each simulated race draws its own Safety Cars, traffic, pit-stop times and pace.

## Caveats

- A replay, not a forecast: the pace and tyre models are fitted to this race, so the plan is the best given how the race was run.
- The other cars follow fixed pit-stop habits from the 2023-2024 races; they do not optimise against this plan.
- The model's best first stops come later than the teams' (Monza 2024: 5-11 laps): its tyre wear is low and linear, and it is not verified past the longest stints in the race data.
- Traffic costs more than in the real race (about 8 s per car against about 4 s).
- No crashes, failures, penalties, team orders or weather; red flags run as Safety Cars.
