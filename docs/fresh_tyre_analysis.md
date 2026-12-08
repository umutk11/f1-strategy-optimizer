# Fresh-tyre effect (V2 reactions, Task 1)

`python -m src.fresh_tyre` measures what a new set is worth in the first laps after a stop, beyond the pace model's linear tyre-life term. It writes `config/fresh_tyre.json`. Result: **not adopted**. The measured delta makes held-out laps slightly worse, so the linear model already covers the first laps on a new set.

## Method

- **Data:** the 2023–2024 OpenF1 laps (`pit_data.LAPS_PATH`, 46 races). Each lap's expected clean-air time comes from the per-race fit `overtake_data.add_expected_pace` (driver + compound + compound degradation × tyre life + lap slope).
- **Laps used:** the clean-air laps of `overtake_data.clean_air_laps`: green or yellow, no in-lap or out-lap, no restart lap, dry, gap ahead > 3 s, within 107% of the race median.
- **Stints:** only new sets fitted at a stop (`add_laps_on_set`: stint > 1 and tyre life at the stint start ≤ 1). `laps_on_set` = tyre life − tyre life at the stint start + 1, so the out-lap is 1. The out-lap is not measured, because its time is part of the measured pit loss (`split_pit_loss`: 5.0 s on the in-lap, the rest on the out-lap, relative to staying out on the old set). First stints are left out. The start is not a stop, and few laps 2–5 of a race run in clean air (21–26 Medium laps per cell). Those laps are 0.1–0.4 s slower than expected, which comes from the start and the bunched field, not from the tyres.
- **Profile:** residual = lap time − expected lap. The per-race fit takes in each stint's average shift, so the profile is relative to the mean residual on laps 6–10 of the same stint. Stints without such laps are dropped.
- **Delta:** `delta_s[compound]` = [0 (out-lap), mean residual on laps 2..5]. A cell with fewer than 20 laps would get 0, but no cell is that small.

## Measured profile (s, relative to laps 6–10 of the same stint; ± one standard error)

| Lap on set | HARD | MEDIUM | SOFT |
|---|---|---|---|
| 2 | −0.064 ± 0.044 (259) | +0.070 ± 0.099 (103) | −0.108 ± 0.202 (42) |
| 3 | −0.065 ± 0.050 (252) | −0.035 ± 0.072 (105) | +0.068 ± 0.149 (44) |
| 4 | +0.015 ± 0.048 (262) | −0.059 ± 0.062 (105) | +0.131 ± 0.122 (47) |
| 5 | −0.017 ± 0.046 (263) | −0.126 ± 0.055 (113) | +0.100 ± 0.108 (47) |
| 6–10 (reference) | −0.076 … +0.027 | −0.051 … +0.075 | −0.064 … +0.069 |

Laps per cell are in brackets. No compound has a consistent new-tyre peak or warm-up loss larger than about 1.5 standard errors. Hard is 0.06 s faster on laps 2–3. Medium and Soft change sign from lap to lap. The reference laps themselves vary by ±0.08 s.

## Adoption checks

The delta is adopted only if both checks improve (plan Task 1, Step 4). In each check the delta is measured on the training races only. It is removed from the training laps before the pace fit and added to the prediction, and both variants are scored on the same laps.

| Check | Without delta | With delta |
|---|---|---|
| Race-grouped 5-fold, lap MAE of the per-race fit (18,056 clean-air laps) | **0.3634 s** | 0.3646 s |
| same, laps 2–5 on a new set only (1,902 laps) | **0.4156 s** | 0.4231 s |
| Cross-season 2023 ⇄ 2024, lap MAE (information only) | **0.3634 s** | 0.3644 s |
| Rolling-origin, Monza 2024 (`pace_validation`, delta measured without Monza 2024) | **0.4729 s** | 0.4757 s |

**Decision: not adopted** (`"adopted": false`). Both checks get worse, most of all on the laps the delta changes. The measured delta is mostly noise, so the linear tyre-life term already covers the first laps on a new set. In the stop gain and the simulator, a fresh set is therefore worth only the lower tyre life (degradation rate × age difference), and the cold out-lap stays inside the pit loss.

## Interface

- `FRESH_LAPS = 5`. `measure_fresh_tyre_effect(laps)` returns `compound, laps_on_set, mean_residual_s, se_s, n`. `fit_fresh_tyre(laps)` returns `{"delta_s", "adopted", "checks", "profile"}`. `load_fresh_tyre()` reads the config.
- `fresh_tyre_delta(params, compound, laps_on_set)` is 0.0 when the delta is not adopted, the compound is unknown, `laps_on_set` is None, out of 1..`FRESH_LAPS`, or the params are None.
- `pace_model.predict_lap_time(..., fresh_tyre=None, laps_on_set=None)`. With `fresh_tyre=None` the result is exactly the old one. With the saved (not adopted) parameters it is unchanged too.
