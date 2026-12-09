# Non-linear tyre degradation (V2 reactions, measurement only)

`python -m src.degradation_shape` checks whether a non-linear tyre degradation shape predicts held-out laps better than the linear tyre-life term of the pace models. It also measures how far such a shape would move the Monza 2024 one-stop optimum. The run takes about 6 minutes and writes no file.

**Nothing in the simulator was changed.** `pace_model`, `overtake_data`, the race simulator, the optimiser and every config file are unchanged, and no shape is used anywhere. Adopting a shape would be a separate decision for the user, because it would change every downstream result (stop gain, pit decisions, optimiser, Monte Carlo, backtest).

**Result: no improvement.** No shape improves all four checks. The best changes are below 0.001 s of lap MAE, both for all laps and for old-tyre laps. Under every shape the Monza 2024 one-stop M → H optimum for LEC stays at lap 24–26. The late first stop in the backtest (`docs/backtest.md`) does not come from the linear shape.

## Question

The optimiser puts the first stop 5–10 laps later than the teams did: LEC 25 against 15 (Monza 2024), VER 25 against 20 and SAI 25 against 19 (Monza 2023). The reviewers suspected the linear tyre degradation. The Monza 2024 fit has Medium 0.045 s/lap, Hard 0.052 s/lap and a Medium offset of only +0.29 s, which puts the one-stop optimum at about lap 25.

## Method

- **Shapes.** Tyre life `t` is replaced by a shaped tyre life `g(t)`. The existing per-race fits are not changed and still fit their own rate per compound, now on `g(t)`:
  - linear: `g = t` (the current model)
  - quadratic: `g = t + c·t²`
  - cliff: `g = t + r·max(0, t − knot)`. The knot comes from the grid 8, 12, …, 40 and is chosen by a race-grouped 5-fold CV inside the training races, not by hand.
  - log: `g = τ·log(1 + t/τ)`. This is concave and becomes linear as τ grows. τ is searched in 0.5–5000.
  - `*_per_compound`: the same shape with c, r or τ fitted per compound. The cliff variant uses one shared knot.
- **Pooled shape, per-race scale.** The shape parameters (c, r, knot, τ) are fitted by least squares pooled over the training races. Each race keeps its own driver terms, compound offsets, rates and lap slope. Because the shape multiplies each race's own rate, a low-degradation circuit like Monza gets a correspondingly small curvature.
- **Data.** These are the 2023–2024 OpenF1 laps (`pit_data.LAPS_PATH`, 46 races) and the clean-air laps of `overtake_data.clean_air_laps`, the same laps as `docs/fresh_tyre_analysis.md`.
- **Checks** (in the style of `fresh_tyre`; the shape is always fitted on training races only, and all shapes are scored on the same laps):
  1. Race-grouped 5-fold (`fresh_tyre.race_fold_splits`). This is the lap MAE of the per-race fit `overtake_data.fit_race_pace` on each test race, with the shape from the other folds.
  2. Cross-season, 2023 → 2024 and 2024 → 2023 (`fresh_tyre.season_splits`).
  3. Rolling-origin on Monza 2024 (`pace_validation.rolling_splits`). This is `pace_model.fit_pace_model` on the laps up to laps 30, 35, 40 and 45, tested on the next 8 laps. The shape is fitted on the 45 races other than Monza 2024.

  Each check also reports the MAE on old-tyre laps only (tyre life ≥ 20), where a cliff would show. The old-tyre MAE is reported, not part of the rule.
- **Rule.** A shape counts as better only if it improves the all-lap MAE of all four checks: the 5-fold check, both cross-season checks and the rolling-origin check (old-tyre MAE is reported, not part of the rule).
- **Exactness.** With the linear shape, `race_shape_errors` is exactly `fit_race_pace` / `predict_race_pace`, and `monza_rolling_origin` is exactly `pace_validation.lap_mae` (both are tested). The linear column below reproduces `docs/fresh_tyre_analysis.md` (5-fold 0.3634 s, rolling-origin 0.4729 s).

## Held-out lap MAE (s): all laps / laps with tyre life ≥ 20

| Shape | 5-fold (18,056 / 6,857 laps) | 2023 → 2024 (9,672 / 3,810) | 2024 → 2023 (8,384 / 3,047) | Rolling-origin Monza 2024 (567 / 217) | Better on all four? |
|---|---|---|---|---|---|
| linear (current) | **0.3634** / **0.3884** | 0.3796 / 0.4128 | 0.3447 / 0.3579 | 0.4729 / 0.4393 | – |
| quadratic | 0.3647 / 0.3901 | 0.3795 / 0.4138 | 0.3448 / 0.3577 | 0.4732 / 0.4399 | no |
| cliff | 0.3641 / 0.3897 | 0.3795 / 0.4133 | 0.3444 / 0.3573 | 0.4726 / 0.4385 | no (5-fold worse) |
| log | 0.3638 / 0.3886 | 0.3796 / 0.4128 | 0.3447 / 0.3576 | 0.4729 / 0.4392 | no |
| quadratic per compound | 0.3648 / 0.3900 | 0.3793 / 0.4133 | 0.3451 / 0.3579 | 0.4731 / 0.4399 | no |
| cliff per compound | 0.3644 / 0.3897 | 0.3794 / 0.4128 | 0.3449 / 0.3580 | 0.4736 / 0.4423 | no |
| log per compound | 0.3641 / 0.3886 | 0.3796 / 0.4128 | 0.3450 / 0.3580 | 0.4728 / 0.4391 | no |

Every difference to linear is at most 0.0014 s on all laps and 0.003 s on old-tyre laps. The 5-fold check has 18,056 laps with a lap std of about 0.45 s, so these differences are noise. The linear shape is best on the 5-fold check, including the old-tyre laps.

## Fitted shape parameters

| Shape | All 46 races | Without Monza 2024 (used for Monza) |
|---|---|---|
| quadratic | c = 0.00048 | c = 0.00066 |
| cliff | knot 40, r = −0.50 | knot 40, r = −0.50 |
| log | τ = 5000 (search bound, i.e. linear) | τ = 5000 |
| quadratic per compound | H 0.00091, M −0.0044, S 0.040 | H 0.0010, M −0.0044, S 0.040 |
| cliff per compound | knot 20; H 0.09, M 0.23, S 0.85 | knot 20; H 0.10, M 0.23, S 0.85 |
| log per compound | H 2484, M 334, S 5000 | H 2715, M 372, S 5000 |

The pooled data show no common cliff. The single-cliff CV picks the last knot (40), and there the slope flattens (r < 0) for the few very long stints. The pooled log runs to its linear bound. Only Soft has a clear curvature (a quadratic of 0.04, or a cliff 0.85 × the rate after 20 laps), and Soft is not modelled at Monza 2024. Medium and Hard are close to linear.

## Monza 2024 one-stop curve (LEC, M → H)

This is a deterministic calculation, not an optimiser run. `one_stop_curve` sums `pace_model.predict_lap_time` for LEC over the 53 laps, in clean air, without noise, plus the 25.0 s pit loss. The Medium is new at the start (tyre life 1 on lap 1). The stop is at the end of lap s. As in `race_simulator.lap_tyre`, the out-lap is driven on the old set one lap older, and the new Hard is 2 laps old on the lap after it. The pace model is `fit_pace_model` on Monza 2024 with each shape fitted without Monza 2024. Under the linear shape it is the simulator's own fit.

| Shape | Monza rates H / M (s/lap) | M offset (s) | Argmin stop lap | lap 15 − lap 25 | lap 20 − lap 25 | Laps within 1 s of the minimum |
|---|---|---|---|---|---|---|
| linear (current) | 0.0520 / 0.0453 | +0.289 | **25** | **+4.80 s** | +1.19 s | 21–29 |
| quadratic | 0.0508 / 0.0448 | +0.282 | 25 | +4.81 s | +1.17 s | 21–29 |
| cliff | 0.0521 / 0.0453 | +0.289 | 25 | +4.82 s | +1.19 s | 21–29 |
| log (best non-linear by 5-fold MAE) | 0.0522 / 0.0453 | +0.289 | 25 | +4.80 s | +1.19 s | 21–29 |
| quadratic per compound | 0.0502 / 0.0486 | +0.268 | 26 | +5.26 s | +1.47 s | 22–30 |
| cliff per compound | 0.0500 / 0.0452 | +0.270 | 24 | +4.81 s | +1.05 s | 21–28 |
| log per compound | 0.0523 / 0.0462 | +0.288 | 25 | +4.89 s | +1.25 s | 21–29 |

The linear curve relative to its minimum, by stop lap: 10: +10.9, 12: +8.1, 14: +5.8, 16: +3.9, 18: +2.3, 20: +1.2, 22: +0.4, 24: +0.04, 26: +0.05, 28: +0.5, 30: +1.3, 32: +2.4, 34: +4.0, 36: +6.0, 38: +8.3, 40: +11.0 s.

- **Argmin.** The argmin is lap 25 under the linear fit and lap 24–26 under every candidate shape. Even shapes that fail the rule would move the stop by at most one lap.
- **Flatness.** Stopping on lap 15, as LEC did, costs 4.8 s of pure tyre time against lap 25 (4.8–5.3 s under the other shapes). Every stop from lap 21 to lap 29 is within 1 s of the minimum.
- **Why it is lap 25.** With the rates nearly equal and an offset of only +0.29 s, the tyre time is close to symmetric around mid-race. A non-linear term pooled from 45 races and scaled by Monza's low rates is too small to move it. A first stop at lap 15 would need Monza's Medium to degrade much faster than the 2024 race laps show, or a cost of staying out that is not in the tyre term (undercut pressure, track position, the cover rules). `docs/backtest.md` already names those.

## Decision

**No improvement. A non-linear shape would not be adopted.** No shape meets the rule. The linear shape is best on the race-grouped 5-fold check, and the others are within noise elsewhere. The Monza one-stop optimum does not move by more than one lap under any shape. Nothing was tuned to the Monza backtest outcomes: the shape grid, bounds, knot grid and rule were fixed before the run, and the Monza shape is fitted without Monza 2024.

## Interface

- `SHAPES` lists the shape names. `LINEAR` is the identity shape. `shape_tyre_life(params, compound, tyre_life)` returns `g(t)`.
- `fit_shape(clean_air_laps, shape, knots=KNOTS)` returns `{"shape", "kind", "theta", "knot"}`.
- `race_shape_errors(laps, params)` gives the per-race fit's absolute errors. `held_out(laps, splits)` and `monza_rolling_origin(params)` give `{"mae_s", "old_mae_s", "laps", "old_laps"}`. `adopted(checks)` applies the rule.
- `one_stop_curve(model, params, driver, total_laps, pit_loss_s, stop_laps)` and `monza_curve(params)` give the expected race time by stop lap.
