# Strategy robustness: what if the assumptions are off?

`python -m src.sensitivity --driver LEC --scenarios 100 --workers 8`

A strategist's question: *how sure is this recommendation if my assumptions
are wrong?* `src/sensitivity.py` changes one assumption at a time and races
the same short list of plans again, on the same fresh scenario seeds, so each
row reads directly against the baseline row.

## Method

- **Short list, not a new search.** The full staged search costs about 13,500
  races at 1000 scenarios. Here the plans come from the baseline result
  (`outputs/mc_table_LEC_1000.csv`, the V7 final run). The list holds its best
  3, the best of every stop count, and the recommendation with its first stop
  moved by -6, -3, +3 and +6 laps. It keeps the recommendation's pit rules and
  only keeps moves that stay inside the stint bounds. That gives 9 plans.
- **Common fresh seeds.** Every setup runs the 9 plans on the same seeds, and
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

## Results (LEC, 100 fresh scenarios 11,000-11,099, 8 workers, 7,200 races in 324 s)

Recommendation: **M-H_p20~w0n0** (M20 -> H33, stop on an SC/VSC call lap if the gain on the plan > 0 s).

| perturbation | best plan | best first stop | recommendation's rank (of 9) | its gap to the best (paired SE) | SC share |
|---|---|---|---|---|---|
| baseline | M-H_p26~w0n0 | 26 | 3 | +1.02 s (0.51) | 48% |
| sc_x0 | M-H_p20~w0n0 | 20 | 1 | 0 | 0% |
| sc_x2 | M-H_p26~w0n0 | 26 | 4 | +1.70 s (0.54) | 80% |
| pit_loss_-2s | M-H_p26~w0n0 | 26 | 3 | +1.15 s (0.52) | 48% |
| pit_loss_+2s | M-H_p26~w0n0 | 26 | 5 | +1.65 s (0.68) | 48% |
| deg_x0.8 | M-H_p26~w0n0 | 26 | 3 | +0.68 s (0.52) | 48% |
| deg_x1.2 | M-H_p26~w0n0 | 26 | 3 | +1.33 s (0.58) | 48% |
| life_prior | M-H_p23~w0n0 | 23 | 3 | +1.85 s (0.43) | 48% |

The first version of this table ran on seeds 0-99, inside the 1000-seed
search; on those seeds the baseline gap was +1.28 s (0.53), on the fresh
seeds above it is +1.02 s (0.51). The runtime is with the test suite running
on the same machine.

Every row uses 1 stop, Medium then Hard. The 2-stop (M-H-H_p18-39) and 3-stop
plans stay well behind under every perturbation, including degradation x1.2.

The per-row summaries (`summary` column of `outputs/sensitivity_LEC.csv`) read
like this: "With 2x Safety Car / VSC likelihood the best first stop moves to
lap 26, M-H_p26~w0n0 (M26 -> H27); the recommendation M-H_p20~w0n0 ranks 4 of
9, 1.7 s (SE 0.5) slower." Every plan under every perturbation is in
`outputs/sensitivity_LEC_plans.csv`.

## Interpretation

- **The plan type is robust.** A 1-stop Medium -> Hard with the SC/VSC call
  rule wins under all 8 setups. No perturbation in this range brings a 2-stop
  close.
- **The pit lap is not settled, and the baseline row shows why.** Even with
  the assumptions unchanged, the same plan with a later stop (lap 26) beats
  lap 20 by about 1.0 s on the fresh seeds. This is not a perturbation effect.
  The staged search only builds the reactive policies on the top 3 *fixed*
  base plans after stage 2. M-H_p20/p23/p26 run as fixed plans are within
  about 0.3 s of each other, so the SC-call rule was only ever tried on the p20
  variants. A later planned stop leaves a longer window for an SC/VSC to come
  and give a cheap stop, and that window is what the rule exploits.
- **Out-of-sample check** (seeds 100-399, which the table above did not use,
  300 scenarios):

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
- **Pit loss and degradation move the gap by under 1 s** (from +0.7 to +1.7 s)
  and do not change the best plan. A 2x SC likelihood raises the gap to
  +1.7 s, so the late stop with the SC rule matters more the more
  neutralisations are expected. The prior tyre life for the field moves the
  best stop to lap 23 (+1.85 s for lap 20, lap 26 +0.47 s, SE 0.44, within
  noise). With no SC at all the rule never fires and lap 20 itself is the best
  (lap 23 +0.16 s, SE 0.42; lap 26 +0.66 s, SE 0.58, both within noise).

## Limits

- 100 scenarios per setup. Gaps under about 1 s (2 SE) are not resolved;
  only the out-of-sample check above settles the lap-26 result.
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
