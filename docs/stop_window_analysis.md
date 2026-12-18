# How well the race fixes the one-stop lap (V5, reporting only)

`python -m src.stop_window` (about 45 s) measures the uncertainty of the best Medium to Hard stop lap that comes from the pace fit. Spec: `docs/superpowers/specs/2026-12-18-pace-uncertainty-design.md`.

## Method

The driver stints of the race are drawn with replacement within each driver (laps of one stint are correlated, so they stay together). The pace model is refitted on each of 2,000 resamples and the noise-free one-stop curve of `docs/degradation_shape_analysis.md` is recomputed. The curve has no traffic, rivals or Safety Car, so this is the uncertainty of the tyre term alone.

## Result

| | Monza 2024 LEC | Monza 2023 VER | Monza 2023 SAI |
|---|---:|---:|---:|
| best stop lap, point fit | 25 | 25 | 25 |
| best stop lap, 80% interval | 23-29 | 24-26 | 24-26 |
| laps within 1 s of the best | 21-29 | 22-28 | 22-28 |
| real stop lap | 15 | 20 | 19 |
| cost of the real lap (s), 80% interval | 4.8 (3.1-8.0) | 2.5 (1.4-3.8) | 3.6 (2.2-5.1) |
| resamples with the best lap at or before the real one | 0% | 0% | 0% |

The fuel effect (0.03 s/kg) is assumed, not fitted, and trades against the tyre rates:

| Fuel effect (s/kg) | LEC best lap, real lap's cost | VER | SAI |
|---|---|---|---|
| 0.02 | 27, 3.5 s | 25, 1.7 s | 25, 2.5 s |
| 0.03 | 25, 4.8 s | 25, 2.5 s | 25, 3.6 s |
| 0.04 | 24, 6.3 s | 25, 3.3 s | 25, 4.7 s |

## Reading

- **Sampling error and the fuel constant do not explain the late stop.** No resample puts the best lap as early as the teams' stops, and neither does a fuel effect a third higher or lower.
- **What is left is outside this curve:** the value of track position, the threat of an undercut, or a tyre risk the teams saw that the lap times do not show. The analysis does not say which.
- **The window is the useful output, not the single lap.** Lap 25 stands for laps 21-29 in 2024 and 22-28 in 2023, all within 1 s.
