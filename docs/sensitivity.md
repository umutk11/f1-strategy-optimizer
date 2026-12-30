# Strategy robustness: what if the assumptions are off?

`python -m src.sensitivity --driver LEC --scenarios 100 --workers 8`

A strategist's question: *how sure is this recommendation if my assumptions
are wrong?* `src/sensitivity.py` changes one assumption at a time and races
the same short list of plans again, on the same fresh scenario seeds, so each
row reads directly against the baseline row.

## Method

- **Short list, not a new search.** The full staged search costs about 11,600
  races at 1000 scenarios (V14; 14,400 in V13, 18,600 in V8). Here the plans
  come from the baseline result (`outputs/mc_table_LEC_1000.csv`, the V14 final
  run of 2026-12-30). The list holds its best 3, the best of every stop count, and the
  recommendation with its first stop moved by -6, -3, +3 and +6 laps. It keeps
  the recommendation's pit rules and only keeps moves that stay inside the
  stint bounds. The recommendation stops on lap 26, the Medium's maximum
  stint, so +3 and +6 are dropped: that gives 7 plans (M-H_p26~w0n0,
  M-H_p25~w0n0, M-H_p24~w0n0, H-H-M_p18-39, M-M-H-H_p12-24-39,
  M-H_p20~w0n0, M-H_p23~w0n0).
- **Common fresh seeds.** Every setup runs the 7 plans on the same seeds, and
  `src.optimizer.rank` ranks them with the usual score (mean race time + 0.5 x
  the std of the time vs the field). Gaps are paired on those seeds, the same
  way as in the optimiser. The seeds are fresh races not used in the search:
  the short list was chosen on the search's seeds (`seed` .. `seed + n - 1`),
  and racing it there again favours the plan that won on them (winner's
  curse). `robustness(..., seed=s)` (the search's first seed) starts at
  `fresh_start(s)` = s + `ROBUSTNESS_SEED_OFFSET` (11,000: past a search of up
  to 10,000 scenarios and past the optimiser's fresh-seed policy check at
  s + 10,000 .. s + 10,199), so the default run uses seeds 11,000-11,099.
  `fresh=False` races the given seeds instead. The summary's `first_seed`
  column records the first seed.
- **Perturbations** (`PERTURBATIONS`). Each is a copy of the setup. The shared
  setup is never mutated: `apply_perturbation` replaces only the changed part.

| name | what changes |
|---|---|
| `baseline` | nothing (the reference row) |
| `sc_x0` / `sc_x2` | every SC and VSC call hazard x0 / x2 (`dashboard.with_sc_scale`) |
| `pit_loss_-2s` / `pit_loss_+2s` | pit-lane loss -2 s / +2 s. This covers both the physical loss (`pit_loss_s`) and the pit decision model's lane loss (`pit_model_pit_lane_s`), so every car pays the new loss and every car's decision sees it. The in-lap part is fixed, so the out-lap carries the change. |
| `deg_x0.8` / `deg_x1.2` | the pace model's tyre degradation rate x0.8 / x1.2 on every compound, for every car. The stop gain reads the same rates. |
| `life_prior` | the field's tyre life is drawn from the pit model's prior instead of this race's own posterior (`build_setup(race_life="prior")`) |

- **One process pool** serves every perturbation. The workers load the
  unchanged setup once from a temporary file (`monte_carlo.start_pool`, as in
  the Monte Carlo pool) and build each perturbed copy on first use, so 8
  setups cost one pool start. Each row depends only on (setup, plan, seed),
  so pooled rows equal in-process rows (tested).

## Results (LEC, V14 model, 2026-12-30: 100 fresh scenarios 11,000-11,099, 8 workers, 5,600 races in 275 s)

The run time is with the one-process optimiser and the pit window running
alongside, on a machine about 1.5x slower than on 2026-12-29 (V13 90 s).

Recommendation: **M-H_p26~w0n0** (M26 -> H27, stop on an SC/VSC call lap if the gain on the plan > 0 s), the same as V8 and V13.

| perturbation | best plan | best first stop | recommendation's rank (of 7) | its gap to the best (paired SE) | SC share |
|---|---|---|---|---|---|
| baseline | M-H_p26~w0n0 | 26 | 1 | 0 | 48% |
| sc_x0 | M-H_p23~w0n0 | 23 | 4 | +0.52 s (0.34) | 0% |
| sc_x2 | M-H_p26~w0n0 | 26 | 1 | 0 | 80% |
| pit_loss_-2s | M-H_p24~w0n0 | 24 | 3 | +0.46 s (0.44) | 48% |
| pit_loss_+2s | M-H_p26~w0n0 | 26 | 1 | 0 | 48% |
| deg_x0.8 | M-H_p26~w0n0 | 26 | 1 | 0 | 48% |
| deg_x1.2 | M-H_p26~w0n0 | 26 | 1 | 0 | 48% |
| life_prior | M-H_p24~w0n0 | 24 | 2 | +0.28 s (0.32) | 48% |

In the baseline row the other one-stops are within noise of the
recommendation: M-H_p24~w0n0 −0.01 s (0.40), M-H_p23~w0n0 +0.07 s (0.47),
M-H_p25~w0n0 +0.37 s (0.38); the V7 recommendation M-H_p20~w0n0 is +1.30 s
(0.56).

V13 (2026-12-29, same seeds, 90 s): the recommendation was first in six of
eight setups; with no SC the lap-25 policy `M-H_p25~w2c0n0a0` was best
(+0.78 s, SE 0.33) and with a 2 s shorter pit loss `M-H_p25~w2c0n0a0t1`
(+0.27 s, SE 0.37). V8: with no SC `M-H_p20~w0n0` (+0.66 s, SE 0.58) and with
the prior tyre life `M-H_p25~w2c0u0sn0` (+0.49 s, SE 0.37). In V14 the short
list holds only the SC/VSC rule (the V14 search's top 5 are laps 22-26 with
that rule), and every gap to the recommendation is within 2 SE.

**In-sample vs fresh seeds.** The first version of this table (V7
recommendation M-H_p20~w0n0) ran on seeds 0-99, inside the 1000-seed search;
on those seeds the baseline gap of lap 20 to lap 26 was +1.28 s (0.53), on the
fresh seeds 11,000-11,099 +1.02 s (0.51) with the V7 model, +1.02 s (0.51)
again with the V8 model, +0.63 s (0.55) with the V13 model, and +1.30 s
(0.56) with the V14 model above. The V8 search, which now tries the SC/VSC rule
on every pit lap of the best base plan, finds lap 26 itself.

Every row uses 1 stop, Medium then Hard. The 2-stop (H-H-M_p18-39, +16.2 to
+20.8 s; V13 M-H-H_p15-36, +18.8 to +22.7 s; V8 H-H-M_p18-39, +15.6 to
+21.8 s) and 3-stop plans (+43.4 to +51.7 s; V13 +42.0 to +51.6 s) stay well behind under every perturbation, including degradation
x1.2.

The per-row summaries (`summary` column of `outputs/sensitivity_LEC.csv`) read
like this: "With no Safety Car or VSC the best first stop moves to lap 23,
M-H_p23~w0n0 (M23 -> H30); the recommendation M-H_p26~w0n0 ranks 4 of 7,
0.5 s (SE 0.3) slower (within noise)." Every plan under every perturbation is
in `outputs/sensitivity_LEC_plans.csv`.

## Interpretation

- **The plan type is robust.** A 1-stop Medium -> Hard with the SC/VSC call
  rule wins under all 8 setups. No perturbation in this range brings a 2-stop
  close.
- **The pit lap is settled within the one-stops' noise.** The recommendation
  ranks first under five of eight setups (V14) and is within noise under all
  eight. With no SC lap 23 leads (+0.52 s, SE 0.34), with a 2 s shorter pit
  loss lap 24 (+0.46 s, SE 0.44) and with the prior tyre life lap 24
  (+0.28 s, SE 0.32). V13: first under six, no SC the lap-25 policy best by
  +0.78 s (SE 0.33), just over 2 SE. V8: no SC lap 20 best (+0.66 s, SE 0.58),
  prior tyre life lap 25 best (+0.49 s, SE 0.37). In V7 the staged search built the reactive
  policies only on the top 3 *fixed* base plans after stage 2, so the SC-call
  rule was only tried on lap 20 and this check found lap 26 better; V8 sweeps
  the rule over every pit lap of the best base plan. A later planned stop
  leaves a longer window for an SC/VSC to come and give a cheap stop, and
  that window is what the rule exploits.
- **Lap 26 is the Medium's maximum stint at Monza** (stint bounds Medium
  10-26, Hard 13-41), so the recommendation sits on a bound of the search
  space: a later stop is not tried.
- **Out-of-sample check, V7** (seeds 100-399, which the V7 table above did
  not use, 300 scenarios; V7 model):

  | plan | mean race time | gap to M-H_p26~w0n0 (paired SE) | mean position |
  |---|---|---|---|
  | M-H_p26~w0n0 | 4600.74 s | 0 | 2.03 |
  | M-H_p23~w0n0 | 4601.10 s | +0.36 s (0.24) | 2.05 |
  | M-H_p20~w0n0 | 4602.12 s | +1.38 s (0.30) | 2.09 |
  | M-H_p20 (fixed) | 4603.77 s | +3.02 s (0.50) | 2.36 |
  | M-H_p23 (fixed) | 4603.50 s | +2.75 s (0.53) | 2.48 |
  | M-H_p26 (fixed) | 4603.50 s | +2.75 s (0.52) | 2.55 |

  The 1.4 s gain is 4.5 paired SEs on fresh seeds. Lap 26 is the Medium's
  maximum stint at Monza (stint bounds Medium 10-26, Hard 13-41). Laps 29 and
  32 would break that bound, and they are slower anyway: +0.45 s (0.18) and
  +1.68 s (0.29) on seeds 100-299.
- **Pit loss and degradation do not change the best plan type.** In V14
  lap 20's gap to lap 26 is +1.0 to +1.8 s across the setups with an SC
  (V13 +0.6 to +1.5 s, V8 +0.7 to +1.7 s), +2.1 s with a 2x SC likelihood, so
  the late stop with the SC rule matters more the more neutralisations are
  expected. With no SC at all the rule never fires and lap 23 is best, laps
  20-26 within 1.1 s (V13: lap 25 best; V8: lap 20 best, laps 23-26 within
  noise).

## Limits

- 100 scenarios per setup. Gaps under about 1 s (2 SE) are not resolved;
  the 1000-scenario search (V8, again in V13 and V14) and the V7 out-of-sample check above are what
  settle the lap-26 result.
- The short list holds only the plans named above. A perturbation that favours
  a plan outside it (another compound order, a reaction other than the 3 in the
  list) cannot show it. The shifts are only applied to the recommendation's
  first stop.
- The perturbations are uniform: the same factor on every compound's
  degradation, and the same pit-loss change for every car. A Hard-only or
  Medium-only degradation error would shift the Medium/Hard balance more, but
  it is not in the default set.
- `life_prior` changes the field's stop timing (the pit decision model). It
  does not change the target, whose stints are forced.
- This is single-seed-set sensitivity, not a confidence interval on the
  assumptions themselves. Each row answers "if this were the truth".
