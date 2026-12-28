# Driver character in the simulated races (V13)

The V12 traits and the V13 stint length (`config/driver_traits.json`, [driver research](driver_research_2024.md), [audit](driver_traits_audit.md)) are inputs. This note measures what they do on track: `src/driver_character.py` races the same 1,000 green Monza 2024 seeds twice, traits on and traits off, and sums each driver's signature per race. The effect of a trait is the on-minus-off signature on the same seeds (paired), its SE a bootstrap over seeds (400 resamples). The expected effect is what the trait value alone predicts. A trait is **visible** when |effect| ≥ 2 SE.

```
python -m src.driver_character --races 1000 --workers 4    # 2 x 1,000 races, about 5 min with 4 processes
```

Output: `outputs/driver_character.csv` (one row per driver and metric: trait value and basis, the signature with the traits on and off, its gap to the field, effect, SE, z, expected effect). The dashboard's **Drivers** tab reads it.

## Signatures

| Metric | How it is measured | Expected effect of the trait |
|---|---|---|
| lap1_places | grid rank − position after lap 1 | −start_s / 0.61 s per place |
| deg_slope | within-stint OLS slope of the clean-air lap (lap time − traffic part) on tyre age, green racing laps, stints of 4+ laps, mistakes left out (it holds the fuel burn, the same in both arms) | (multiplier − 1) × the mean compound slope (0.049 s/lap) |
| lap_sd | residual sd around that line | (multiplier − 1) × the traits-off sd |
| mistakes | clean-air laps > 3 s above the line, per race, against the field's mean (races without traits have none) | base rate × (multiplier − field mean) × eligible laps |
| pass_lift / concede_lift | per battle within 1.0 s: the pass probability the driver's attack (defence) trait added, read exactly from the logged probability because the overtake model takes the ratings as a logit offset | attack × p(1 − p), − defence × p(1 − p) |
| pass_rate / concede_rate | passes made (conceded) / battles within 1.0 s, as they happen | as the lifts |
| traffic_loss | traffic part of a held-up lap (≤ 1.5 s behind, not passed), held-up laps flagged as mistakes left out | follow_loss_s |
| first_stop_lap | lap of the driver's first stop (every car is model-driven here) | (multiplier − 1) × the traits-off first stop lap |
| stop_tyre_life | the set's age at a stop, over all the driver's stops | (multiplier − 1) × the traits-off age |

## Does each trait show?

1,000 races per arm, 19 drivers (TSU has no pace in the Monza replay).

| Metric | Trait | Drivers with a non-neutral trait | Visible (≥ 2 SE) | Of those, the expected way | corr(effect, expected) | median abs z |
|---|---|---|---|---|---|---|
| lap1_places | start_s | 19 | 19 | 17 | 0.97 | 14.8 |
| deg_slope | degradation_multiplier | 13 | 10 | 10 | 0.92 | 2.6 |
| lap_sd | consistency_multiplier | 12 | 12 | 12 | 1.00 | 18.5 |
| mistakes | error_multiplier | 12 | 4 | 4 | 0.84 | 1.8 |
| pass_rate | attack | 10 | 2 | 0 | -0.12 | 0.9 |
| pass_lift | attack | 10 | 10 | 10 | 1.00 | 62.3 |
| concede_rate | defence | 16 | 5 | 5 | 0.90 | 0.8 |
| concede_lift | defence | 16 | 16 | 16 | 1.00 | 57.3 |
| traffic_loss | follow_loss_s | 13 | 6 | 5 | 0.84 | 2.0 |
| first_stop_lap | stint_length_multiplier | 19 | 7 | 7 | 0.79 | 1.6 |
| stop_tyre_life | stint_length_multiplier | 19 | 8 | 8 | 0.86 | 1.3 |

- **Start: clearly visible.** Every driver's lap-1 effect is beyond 2 SE (median z 15) and the effects track the trait (corr 0.97). NOR loses 0.63 places on lap 1 against no traits, RIC 0.75 and PER 0.60; VER gains 0.64, ALO 0.48 and PIA 0.39. The two "wrong way" drivers (COL +0.01 s, MAG +0.03 s) have near-zero traits and gain about 0.04 places because the slow starters around them lose theirs.
- **Consistency: clearly visible** where the trait is not 1 (12 of 12, median z 18): ×1.05 adds about 0.02 s of lap-time sd (PER, STR, COL, MAG), ×0.975 takes off about 0.01 s.
- **Tyre wear: visible but small.** 10 of 13 non-neutral drivers move the right way at ≥ 2 SE (corr 0.92), but the range ×0.92–1.08 is at most ±0.004 s/lap of slope: HAM and ALB (×0.96) lose about 0.002 s/lap less per lap of tyre age, about 0.5 s over a 25-lap stint. At 300 races only 5 of 13 pass 2 SE.
- **Mistakes: partly visible.** With the field at 0.07 mistakes per race, ×1.25 drivers (PER, COL, MAG, STR) make about +0.01 to +0.025 per race more than the field and the ×0.93 drivers about 0.01 fewer: 4 of the 12 drivers with a multiplier other than ×1.00 are beyond 2 SE (PER, COL, GAS, HUL), all the expected way (corr 0.84). The 7 drivers at ×1.00 count as neutral (their field-centred expected effect is never exactly zero, so the neutral test is on the trait value). One mistake per 14 races per driver is the measured 2023-24 rate, so mistakes cannot be a frequent signature at that rate.
- **Attack and defence: visible in the pass chance, not in the pass count.** Inside a battle the trait moves the pass probability exactly as intended (VER's defence −1.0 pp, NOR's +0.7 pp, ZHO's +2.1 pp; VER's and ALO's attack +0.5 to +0.6 pp; median z 60). The passes actually made or conceded in close battles have a SE of 0.3–0.5 pp at 1,000 races, and the race path (a slow starter meets other cars) moves them by more than the trait: only 2 of 10 attack effects pass 2 SE, both the other way (NOR −3.2 pp, VER −1.1 pp made: both start well up the order or drop back and meet faster cars), and 5 of 16 defence effects, all the expected way (ZHO +3.8 pp conceded, NOR +0.8 pp, VER −1.1 pp, HAM −0.8 pp, RUS −0.6 pp). Inside the audit range (±0.15 / ±0.2 logit) attack and defence are too small to see in the race result; wider values would go beyond what the 2023-24 battle data allows, so they are not widened here.
- **Traffic: partly visible.** 6 of 13 at ≥ 2 SE, 5 the expected way (VER −0.06 s per held-up lap, PER +0.05 s, STR +0.05 s, ALO −0.04 s, ALB −0.03 s; GAS is the exception at +0.03 s against −0.0075 s). The trait range is ±0.03 s, the same size as the measurement noise on a held-up lap.
- **Stint length (V13): visible for the drivers at the ends of the range, small.** The 2023-24 team-mate stint lengths show no driver tendency beyond car and race and bound it at a per-driver sd of 0.039 (log) ([audit section 5](driver_traits_audit.md)), so the trait is a research prior (the Tyre mgmt rating) inside ×0.92–1.08, centred on the simulated grid (the 19 drivers with a car; `load_driver_traits(grid=...)`). The tyre savers rated strong with high confidence stop later: ALB (×1.028) first stop +0.39 ± 0.09 laps, set age at a stop +0.20 ± 0.09; HAM (×1.028) +0.05 ± 0.09 and +0.25 ± 0.09. The weak manager STR (×0.968) stops earlier: −0.65 ± 0.18 and −0.55 ± 0.13. 7 of 19 first-stop effects and 8 of 19 age-at-stop effects pass 2 SE, all the expected way (corr 0.79 / 0.86). The effect is below the expected (multiplier − 1) × stint (HAM +0.05 against +0.51 laps), because the pit hazard also reads the car behind, the car ahead and the team-mate (a team-mate stop last lap gives odds ×3): a driver's stop is pulled toward the cars around it, as the data's team-mate pairs show. The car still sets most of the stint (VER 24.2 laps to the first stop, GAS 16.6); the trait moves a driver by at most half a lap.

## Per driver

Trait value: effect ± SE (traits on − off; **bold** = visible the expected way, ✗ = visible the other way). pp = percentage points.

| Driver | start → lap-1 places | tyre wear → deg slope (s/lap) | consistency → lap sd (s) | errors → mistakes/race vs field | attack → pass chance (pp) | attack → passes made (pp) | defence → concede chance (pp) | defence → passes conceded (pp) | traffic → held-up lap loss (s) | stint length → first stop lap | stint length → set age at a stop (laps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ALB | -0.04 s: **+0.15 ± 0.02** | ×0.96: **-0.0023 ± 0.0003** | ×1.000: -0.000 ± 0.001 | ×1.00: +0.014 ± 0.010 | +0.000: +0.03 ± 0.00 | +0.000: -0.3 ± 0.3 | +0.100: **-0.74 ± 0.01** | +0.100: -0.3 ± 0.3 | -0.0150 s: **-0.029 ± 0.009** | ×1.028: **+0.39 ± 0.09** | ×1.028: **+0.20 ± 0.09** |
| ALO | -0.21 s: **+0.48 ± 0.02** | ×0.98: **-0.0009 ± 0.0003** | ×0.975: **-0.011 ± 0.001** | ×0.93: +0.007 ± 0.010 | +0.075: **+0.58 ± 0.01** | +0.075: +0.7 ± 0.4 | +0.100: **-0.68 ± 0.01** | +0.100: +0.2 ± 0.4 | -0.0075 s: **-0.036 ± 0.009** | ×1.008: +0.07 ± 0.09 | ×1.008: +0.11 ± 0.09 |
| BOT | -0.17 s: **+0.29 ± 0.02** | ×0.99: -0.0006 ± 0.0003 | ×0.975: **-0.012 ± 0.001** | ×0.93: -0.006 ± 0.008 | +0.000: +0.01 ± 0.00 | +0.000: -0.2 ± 0.3 | +0.000: +0.02 ± 0.00 | +0.000: -0.4 ± 0.5 | +0.0000 s: +0.005 ± 0.008 | ×0.998: -0.18 ± 0.13 | ×0.998: -0.04 ± 0.11 |
| COL | +0.01 s: +0.04 ± 0.02 ✗ | ×0.98: **-0.0008 ± 0.0003** | ×1.050: **+0.020 ± 0.001** | ×1.25: **+0.022 ± 0.009** | +0.000: -0.00 ± 0.00 | +0.000: +0.4 ± 0.2 | +0.000: +0.01 ± 0.00 | +0.000: +0.2 ± 0.4 | +0.0000 s: +0.012 ± 0.007 | ×1.008: +0.12 ± 0.08 | ×1.008: +0.02 ± 0.09 |
| GAS | +0.17 s: **-0.27 ± 0.02** | ×1.00: +0.0001 ± 0.0003 | ×0.975: **-0.011 ± 0.001** | ×0.93: **-0.030 ± 0.007** | +0.000: +0.01 ± 0.00 | +0.000: +0.4 ± 0.3 | +0.000: +0.02 ± 0.00 | +0.000: -0.5 ± 0.4 | -0.0075 s: +0.027 ± 0.008 ✗ | ×0.988: **-0.31 ± 0.08** | ×0.988: **-0.17 ± 0.07** |
| HAM | +0.13 s: **-0.29 ± 0.02** | ×0.96: **-0.0018 ± 0.0003** | ×0.975: **-0.009 ± 0.001** | ×0.93: -0.002 ± 0.008 | +0.075: **+0.48 ± 0.01** | +0.075: -0.4 ± 0.4 | +0.100: **-0.46 ± 0.01** | +0.100: **-0.8 ± 0.3** | -0.0075 s: -0.002 ± 0.008 | ×1.028: +0.05 ± 0.09 | ×1.028: **+0.25 ± 0.09** |
| HUL | -0.05 s: **+0.20 ± 0.02** | ×0.99: **-0.0006 ± 0.0003** | ×0.975: **-0.012 ± 0.001** | ×0.93: **-0.016 ± 0.007** | +0.000: -0.02 ± 0.00 | +0.000: -0.6 ± 0.4 | +0.050: **-0.38 ± 0.00** | +0.050: -0.1 ± 0.4 | -0.0075 s: -0.004 ± 0.008 | ×0.998: **-0.33 ± 0.09** | ×0.998: +0.00 ± 0.09 |
| LEC | -0.13 s: **+0.14 ± 0.02** | ×0.98: **-0.0008 ± 0.0003** | ×1.000: -0.000 ± 0.001 | ×1.00: -0.003 ± 0.008 | +0.037: **+0.27 ± 0.00** | +0.037: -0.4 ± 0.4 | +0.050: **-0.17 ± 0.00** | +0.050: +0.2 ± 0.3 | -0.0075 s: -0.003 ± 0.008 | ×1.008: +0.19 ± 0.10 | ×1.008: +0.17 ± 0.09 |
| MAG | +0.03 s: +0.04 ± 0.02 ✗ | ×0.99: -0.0003 ± 0.0004 | ×1.050: **+0.024 ± 0.001** | ×1.25: +0.018 ± 0.010 | +0.000: +0.03 ± 0.00 | +0.000: +0.2 ± 0.4 | +0.100: **-0.52 ± 0.01** | +0.100: -0.5 ± 0.4 | -0.0075 s: +0.003 ± 0.008 | ×0.998: **-0.19 ± 0.09** | ×0.998: **-0.20 ± 0.10** |
| NOR | +0.40 s: **-0.63 ± 0.03** | ×0.98: **-0.0012 ± 0.0003** | ×1.000: +0.001 ± 0.001 | ×1.00: +0.005 ± 0.009 | +0.037: **+0.28 ± 0.00** | +0.037: -3.2 ± 0.5 ✗ | -0.185: **+0.71 ± 0.01** | -0.185: **+0.8 ± 0.3** | +0.0000 s: +0.012 ± 0.011 | ×1.008: +0.01 ± 0.11 | ×1.008: **+0.21 ± 0.10** |
| OCO | -0.09 s: **+0.28 ± 0.02** | ×0.98: **-0.0009 ± 0.0004** | ×1.000: -0.000 ± 0.001 | ×1.00: -0.006 ± 0.008 | +0.000: +0.00 ± 0.00 | +0.000: +0.3 ± 0.3 | +0.050: **-0.46 ± 0.01** | +0.050: -0.0 ± 0.4 | -0.0075 s: -0.007 ± 0.007 | ×1.008: -0.10 ± 0.16 | ×1.008: -0.04 ± 0.12 |
| PER | +0.34 s: **-0.60 ± 0.02** | ×1.00: +0.0006 ± 0.0003 | ×1.050: **+0.018 ± 0.001** | ×1.25: **+0.025 ± 0.010** | +0.000: -0.03 ± 0.00 | +0.000: +0.7 ± 0.4 | +0.110: **-0.75 ± 0.01** | +0.110: -0.4 ± 0.5 | +0.0075 s: **+0.054 ± 0.009** | ×0.988: **-0.37 ± 0.17** | ×0.988: **-0.41 ± 0.13** |
| PIA | -0.31 s: **+0.39 ± 0.02** | ×1.00: +0.0001 ± 0.0003 | ×0.975: **-0.010 ± 0.001** | ×0.93: -0.004 ± 0.007 | +0.037: **+0.34 ± 0.01** | +0.037: +0.4 ± 0.6 | +0.185: **-0.58 ± 0.01** | +0.185: +0.2 ± 0.3 | -0.0075 s: +0.020 ± 0.010 | ×0.988: -0.01 ± 0.11 | ×0.988: -0.12 ± 0.10 |
| RIC | +0.40 s: **-0.75 ± 0.03** | ×1.00: +0.0007 ± 0.0003 | ×1.000: +0.000 ± 0.001 | ×1.00: -0.006 ± 0.008 | +0.009: **+0.09 ± 0.00** | +0.009: +0.2 ± 0.3 | +0.025: **-0.17 ± 0.00** | +0.025: +0.0 ± 0.4 | +0.0000 s: +0.045 ± 0.008 | ×0.988: -0.10 ± 0.10 | ×0.988: -0.03 ± 0.09 |
| RUS | -0.16 s: **+0.19 ± 0.02** | ×1.00: -0.0006 ± 0.0003 | ×0.975: **-0.009 ± 0.000** | ×0.93: -0.013 ± 0.007 | +0.000: +0.01 ± 0.00 | +0.000: -0.6 ± 0.5 | +0.185: **-0.95 ± 0.01** | +0.185: **-0.6 ± 0.3** | +0.0000 s: +0.005 ± 0.009 | ×0.988: -0.14 ± 0.09 | ×0.988: -0.03 ± 0.08 |
| SAI | +0.02 s: **-0.10 ± 0.02** | ×0.98: **-0.0006 ± 0.0003** | ×1.000: -0.000 ± 0.001 | ×1.00: +0.007 ± 0.009 | +0.037: **+0.21 ± 0.00** | +0.037: -0.1 ± 0.4 | +0.050: **-0.28 ± 0.00** | +0.050: -0.0 ± 0.3 | -0.0075 s: +0.004 ± 0.009 | ×1.008: +0.06 ± 0.09 | ×1.008: +0.03 ± 0.09 |
| STR | +0.11 s: **-0.11 ± 0.02** | ×1.02: +0.0003 ± 0.0004 | ×1.050: **+0.020 ± 0.001** | ×1.25: +0.010 ± 0.009 | -0.019: **-0.12 ± 0.00** | -0.019: -0.1 ± 0.3 | -0.025: **+0.16 ± 0.00** | -0.025: -0.4 ± 0.4 | +0.0075 s: **+0.046 ± 0.008** | ×0.968: **-0.65 ± 0.18** | ×0.968: **-0.55 ± 0.13** |
| VER | -0.34 s: **+0.64 ± 0.02** | ×0.98: **-0.0009 ± 0.0003** | ×1.000: +0.001 ± 0.001 | ×1.00: -0.001 ± 0.008 | +0.075: **+0.45 ± 0.01** | +0.075: -1.1 ± 0.4 ✗ | +0.200: **-1.02 ± 0.02** | +0.200: **-1.1 ± 0.4** | -0.0150 s: **-0.056 ± 0.008** | ×1.008: -0.24 ± 0.16 | ×1.008: -0.02 ± 0.14 |
| ZHO | +0.15 s: **-0.10 ± 0.01** | ×1.00: +0.0001 ± 0.0002 | ×0.988: **-0.006 ± 0.000** | ×0.96: -0.016 ± 0.008 | -0.009: **-0.02 ± 0.00** | -0.009: -0.0 ± 0.3 | -0.168: **+2.10 ± 0.02** | -0.168: **+3.8 ± 0.7** | +0.0000 s: +0.026 ± 0.009 | ×0.988: **-0.24 ± 0.06** | ×0.988: **-0.18 ± 0.06** |

## Limits

- Green races only (Monza 2024 had no SC or VSC), so restart starts are not measured.
- The traits-on and traits-off races share their seeds, but a trait changes the race path, so the other drivers' traits also move a driver's signature (the start effects of the near-zero drivers above). The lifts avoid this by reading the counterfactual probability from the same battle.
- The expected tyre-wear effect uses the mean of the two race compounds' slopes, not the driver's own stint mix.
- The stint-length trait moves only model-driven cars; the optimiser's target keeps its forced or reactive plan, so this signature is of the rivals.
