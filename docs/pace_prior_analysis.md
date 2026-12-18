# Tyre prior from other races (V5, measurement only)

`python -m src.pace_prior` (about 45 s) checks whether the tyre terms of the pace fit should borrow strength from the other 2023-2024 races. Spec: `docs/superpowers/specs/2026-12-18-pace-uncertainty-design.md`.

**Result: not adopted.** The prior helps on average over other races but not on Monza 2024, and the average gain is below the 2 SE the rule asks for. The simulator still uses the plain fit.

## Method

- **Prior.** Each race's least-squares fit gives a degradation rate per compound and an offset to Hard. Over the training races, each term gets a mean (median of the estimates) and a between-race variance (squared MAD spread less the median sampling variance).
- **Fit.** `pace_model.fit_pace_model(..., prior=...)` adds one penalty row per tyre term, weighted noise variance / between-race variance, times a strength from 0, 0.3, 1, 3, 10, 30. The strength is chosen on the training races. Driver terms and the dirty-air term are not penalised. `prior=None` is the old fit.
- **Score.** Rolling-origin inside each test race: fit the clean-air laps up to 50, 60, 70 and 80% of the distance, predict the next 8 laps. The Monza 2024 check is the one of `pace_validation`.
- **Rule (fixed before the run).** All four checks must improve, and the 5-fold gain must exceed 2 standard errors over races.

## Held-out lap MAE

| Check | Without prior (s) | With prior (s) | Gain (SE over races) |
|---|---:|---:|---:|
| 5-fold, 44 races, 10,525 laps | 0.5315 | 0.4813 | 0.050 (0.030) |
| 2023 to 2024, 22 races | 0.5423 | 0.5166 | 0.026 (0.013) |
| 2024 to 2023, 22 races | 0.5188 | 0.4444 | 0.074 (0.064) |
| Monza 2024 rolling-origin | 0.4729 | 0.4747 | −0.002 |

The gains have large errors because they differ a lot between races. Two of the 46 races have too few clean-air laps before the splits to be scored.

## Fitted prior (without Monza 2024, strength 10)

| Term | Mean | Between-race std |
|---|---:|---:|
| Hard rate (s/lap) | 0.050 | 0.032 |
| Medium rate (s/lap) | 0.060 | 0.043 |
| Soft rate (s/lap) | 0.093 | 0.060 |
| Medium offset to Hard (s) | −0.04 | 0.22 |
| Soft offset to Hard (s) | −0.34 | 0.54 |

Monza 2024 with and without it, on all its clean laps:

| | Hard rate | Medium rate | Medium offset |
|---|---:|---:|---:|
| without | 0.052 | 0.045 | +0.29 |
| with | 0.050 | 0.060 | +0.08 |

The prior would make the Medium look more normal: faster when new and wearing faster. That trade between rate and offset is what one race fixes badly.

## Where it could be used

The gain is in fits from part of a race or from little data, as a pre-race or in-race forecast would need. The current case fits a whole race. The question should be reopened with a forecast mode, with its own rule.
