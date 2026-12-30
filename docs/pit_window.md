# Pit window: how much does the first stop lap matter?

`python -m src.pit_window --driver LEC --scenarios 200 --workers 4`

The search returns one lap. A strategist also wants the shape around it:
does a stop three laps earlier cost a tenth or three seconds? And how far is
the team's real stop from the curve's minimum? `src/pit_window.py` races
every one-stop plan of a few plan types at every first-stop lap the stint
bounds allow, all on the same races, and reports the gap of each lap to the
best lap with its paired standard error.

## Method

- **Plan types** (`SERIES`): Medium → Hard and Hard → Medium, each as a fixed
  plan and with the SC/VSC call rule alone (`~w0n0`, the search's
  `SWEEP_GRID` rule: stop at the end of an SC/VSC call lap when the
  plan-aware gain is positive). Every first-stop lap within the stint bounds
  (`setup_bounds`: Medium 10–26 laps, Hard 13–41 at Monza): M-H laps 12–26,
  H-M laps 27–41, so 4 × 15 = 60 plans.
- **Common random numbers.** Every plan runs the same seeds. A seed fixes the
  SC/VSC periods, the pace draws and every rival's luck, so the per-seed
  difference between two laps is the lap's effect only. `delta_s` is the
  mean paired difference to the plan with the lowest mean race time (over all
  plan types), `delta_se_s` its standard error. A lap is `within_noise` when
  its gap is within 2 paired SEs (the rule used across the project).
- **Fresh seeds.** The races start at `fresh_start(seed)` = seed + 12,000:
  past the search (seed ..), the optimiser's fresh-seed policy check
  (seed + 10,000 ..) and the robustness check (seed + 11,000 ..), so no plan is
  measured on the races that chose it.
- **Shared prefixes.** The plans of one seed are raced together
  (`optimizer.evaluate_group`, the V8 pool path), so the laps before their
  first different decision are simulated once; the rows equal single races
  (tested).
- **Extrapolation.** `extrapolated` is true when a stint's set ends older than
  any set of that compound in the race data (`stints_beyond_observed`:
  Medium 21, Hard 43 laps at Monza 2024): there the tyre model is extrapolated.
- **Markers.** The recommendation is rank 1 of `outputs/mc_table_LEC_1000.csv`
  (`recommended_stop`); the real stop is the first pit-in lap in the lap data
  (`real_first_stop`, via `backtest.real_strategies`).

Output: `outputs/pit_window_<driver>.csv`, one row per plan (`COLUMNS`).

## Result (LEC, V14 model, 200 races per lap, seeds 12,000–12,199)

12,000 races in **227 s with 4 workers** (228 s with the setup build, with
the sensitivity check and the one-process optimiser running alongside on a
machine about 1.5x slower than on 2026-12-29; V13 51 s, V9 336 s).

| first stop | M-H fixed | M-H + SC rule | | first stop | H-M fixed | H-M + SC rule |
|---|---|---|---|---|---|---|
| 12 | +11.6 (0.6) | +11.6 (0.6) | | 27 | +1.4 (0.6) | +1.4 (0.6) |
| 15 (real) | +7.5 (0.5) | +7.0 (0.4) | | 29 | +1.3 (0.6) | +1.4 (0.6) |
| 18 | +5.2 (0.6) | +3.7 (0.4) | | 32 | +2.2 (0.6) | +1.8 (0.6) |
| 21 | +3.3 (0.6) | +1.4 (0.3) | | 35 | +3.9 (0.6) | +2.6 (0.6) |
| 24 | +2.7 (0.5) | +0.4 (0.2) | | 38 | +6.5 (0.7) | +4.2 (0.6) |
| 25 | +2.4 (0.5) | **0** | | 41 | +9.9 (0.7) | +6.4 (0.7) |
| 26 (recommended) | +2.4 (0.5) | +0.02 (0.15) | | | | |

Seconds against the best lap (M-H + SC rule, lap 25), paired SE in brackets.

- **The window is flat only at its late end.** With the SC rule, laps 22–26
  are within 1 s of the best and laps 25–26 within noise; the recommended
  lap 26 is +0.02 s (SE 0.15) from lap 25, a tie (V13: lap 26 best, lap 25
  +0.05 s). Hard → Medium on laps 27–31 is about +1.3 to +1.8 s (SE 0.6),
  just outside noise (V13 +1.6 s).
- **Earlier is clearly worse in the model.** The curve falls by about 1 s
  per lap from lap 12 to 22. Ferrari's real stop (lap 15) costs **+7.0 s
  (SE 0.4)** with the SC rule and +7.5 s fixed (V13 +6.6 / +7.0 s, V9
  +7.1 / +7.4 s): far outside the noise, not a near tie.
- **The flat part is where the model extrapolates.** Every M-H lap from 22 on
  runs the Medium past its oldest set in the race (21 laps), and the curve is
  still falling at the Medium's stint bound (26): the minimum is a boundary
  solution. The model sees no cliff past 21 laps because the race data has
  none to show. The real teams stopped on laps 15–21 (track position,
  undercut threat, and a tyre they could not see past), so the gap to them is
  better read as "the model's tyre wear past lap 21 is unverified" than as a
  7 s mistake by Ferrari.
- **The SC rule is worth most late in a long first stint** (M-H: nothing at
  lap 12, 2.3 s at lap 26): a later planned stop leaves more laps for a
  Safety Car to make the stop cheap. On H-M it adds 0–3.5 s, most at the
  late laps for the same reason.

## Dashboard

The "When to stop" section shows the stored window under a 1x Safety Car run
of the same driver (`dashboard.stored_window`); otherwise **Compute the pit
window** races it for this run (50 races per lap, `PIT_WINDOW_SCENARIOS`:
3,000 races, about 1.5 min with 4–8 processes) on the run's setup. One accent
line (the recommendation's pit rules) with a ±2 SE band, the other rules as a
thin dotted line, dashed markers at the recommended and the real lap, and a
light shade over the laps past the race data's tyre life.

## Limits

- One-stop plans only, and only the fixed plan or the SC rule alone; the
  search's reactive policies (cover, undercut, traffic) are not swept.
- The curve stops at the stint bounds (Medium 26 laps); later Medium stops are
  invalid plans in the simulator.
- The mean race time is the measure (no risk term): the score's risk term
  differs little between neighbouring laps.
