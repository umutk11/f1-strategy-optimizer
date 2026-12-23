# Traffic calibration (V3 track position, Task 1)

Spec: `docs/superpowers/specs/2026-12-10-track-position-design.md` §1 and §7. Traffic calibration is not a hard gate. The target is the best held-out fit on the battle dataset (all 45 races, race-grouped CV), adopted only if the README 200-race metrics (Spearman, position MAE, top-6 bias, early passes) are no worse beyond their 200-race noise. The Monza figure is a check, not a fit target. Nothing below was fitted to Monza 2024. Its two races enter the 45-race fit like any other race.

## 1. Diagnosis

**Method.** A wrapper around `resolve_traffic` records every car-lap of the 200 validation races (seeds 0–199, the README V2 run): start-of-lap gap to the car ahead on the same lap, pace advantage (expected clean-air laps, as in `resolve_traffic`), final lap − expected lap, laps since the car's last out-lap, and the in-lap flag. The simulated rows use the battle dataset's definitions:

- green races only (69), since the data leaves out SC/VSC laps;
- gap ≤ 5 s;
- no in-laps (out-laps are already excluded);
- loss clipped to ±2 s.

The real rows are `data/processed/overtake_battles_2023_2024.csv.gz`, with `time_lost_s` clipped to ±2 s. Laps since the out-lap come from the pit lap dataset (`stint_lap − 1` in stints after the first).

**Lap phases:**

- *laps 2–3*: lap 1 has no battles;
- *5 laps after rejoin*: 1–5 laps after the out-lap;
- *mid-stint*: everything else.

"s/car" is the summed loss per car per race: 19 simulated cars, 20 real.

**What "real traffic" means here.** On this definition Monza 2024 loses **2.05 s per car** on its battle laps (Monza 2023: −1.28 s; pooled: 4.58 s). The README's ≈ 3.6 s uses another definition. The simulated equivalent is 6.97 s (the whole-lap `traffic_penalty` of the green races is 7.20 s).

### Decomposition, before the change (V2)

| Lap phase | Sim: laps/race | s/lap | s/car | Monza 2024: laps | s/lap | s/car | Monza 2023: s/car | Pooled 45: laps/race | s/lap | s/car |
|---|---|---|---|---|---|---|---|---|---|---|
| laps 2–3 | 36.0 | 0.71 | 1.35 | 34 | 0.62 | 1.06 | 0.33 | 18.3 | 0.68 | 0.62 |
| mid-stint | 516.8 | 0.14 | 3.68 | 449 | 0.01 | 0.23 | −1.98 | 392.2 | 0.18 | 3.45 |
| 5 laps after rejoin | 81.8 | **0.39** | 1.68 | 70 | 0.22 | 0.76 | 0.37 | 65.4 | **0.16** | 0.51 |

| Gap (s) | Sim: laps/race | s/lap | s/car | Monza 2024: laps | s/lap | s/car | Monza 2023: s/lap | Pooled: laps/race | s/lap | s/car |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–0.5 | 73.7 | 0.50 | 1.92 | 53 | 0.43 | 1.13 | 0.33 | 40.0 | 0.59 | 1.19 |
| 0.5–1 | 172.2 | 0.31 | 2.81 | 119 | 0.15 | 0.91 | −0.16 | 102.3 | 0.35 | 1.79 |
| 1–1.5 | 112.3 | 0.15 | 0.88 | 89 | −0.03 | −0.15 | −0.12 | 69.2 | 0.24 | 0.83 |
| 1.5–2 | 71.0 | 0.13 | 0.47 | 78 | −0.13 | −0.49 | −0.13 | 59.2 | 0.15 | 0.45 |
| 2–2.5 | 52.1 | 0.09 | 0.26 | 44 | 0.07 | 0.16 | −0.08 | 50.3 | 0.09 | 0.22 |
| 2.5–5 | 153.3 | 0.05 | 0.38 | 170 | 0.06 | 0.48 | −0.06 | 154.6 | 0.01 | 0.10 |

| Pace advantage (s/lap) | Sim: laps/race | s/lap | s/car | Monza 2024: laps | s/lap | s/car | Pooled: laps/race | s/lap | s/car |
|---|---|---|---|---|---|---|---|---|---|
| < −0.5 | 120.1 | −0.03 | −0.22 | 138 | −0.05 | −0.33 | 110.0 | −0.01 | −0.05 |
| −0.5–0 | 209.2 | 0.10 | 1.11 | 180 | −0.05 | −0.42 | 146.6 | 0.06 | 0.41 |
| 0–0.3 | 127.9 | 0.23 | 1.54 | 96 | 0.04 | 0.22 | 76.4 | 0.21 | 0.81 |
| 0.3–1 | 116.7 | 0.37 | 2.30 | 61 | 0.37 | 1.11 | 95.2 | 0.39 | 1.87 |
| > 1 | 60.6 | 0.62 | 1.98 | 78 | 0.38 | 1.47 | 47.8 | 0.65 | 1.55 |

### Per-lap cost or state?

The excess splits into a per-lap cost part, Σ sim laps × (sim − real s/lap), and a state part, Σ (sim − real laps) × real s/lap, by gap bin:

| Against | Sim s/car | Real s/car | Per-lap cost part | Laps-in-state part |
|---|---|---|---|---|
| Monza 2024 | 6.97 | 2.05 | **+3.94** | +0.88 |
| Pooled 45 races | 6.97 | 4.58 | −0.83 | **+2.99** |

- **The simulator applies the follow model faithfully.** On its own held-up laps, the 6b-style regression (loss on the defender's loss and the pace advantage, by gap bin) matches the pooled data:
  - intercept 0.30 / 0.10 / 0.03 / 0.05 / 0.06 s against 0.27 / 0.08 / 0.08 / 0.08 / 0.04 s;
  - share of the defender's loss 0.84 / 0.79 / 0.69 / 0.53 / 0.40 against 0.78 / 0.83 / 0.63 / 0.53 / 0.37.
- **The gap dynamics also match.** The mean gap change on held-up laps by gap × pace cell (equal pace at 0.5–1 s: +0.09 sim, +0.11 pooled, +0.02 Monza) and the gap diffusion (residual sd 0.37–0.56 s sim, 0.41–0.59 s pooled, 0.36–0.51 s Monza) do too.
- **Against Monza 2024, most of the excess (≈ 3.9 of 4.9 s/car) is Monza's cheaper following.** Monza's held-up laps at 1–2.5 s have intercepts −0.12 / −0.15 / −0.03 s against +0.08 pooled. This is the tow that Phase 6d's top-speed covariate explains only in part. The model still over-predicts Monza's held-up loss by 0.11 s/lap out of sample.
- **The rest (≈ 0.9 s/car) is state.** The sim spends 358 laps per race within 1.5 s against 261 (Monza 2024) and 218 (2023). This is the Phase 6d finding: the lap-1 draw and the one-stop / two-stop split, not the per-lap cost.
- **Rejoin laps are the one place where the per-lap cost is off against the pooled data.** At the same pace advantage, a real car in the 5 laps after its out-lap loses much less than in mid-stint:
  - 0.3–1 s/lap faster: 0.17 against 0.41 s/lap;
  - > 1 s/lap faster: 0.41 against 0.74 s/lap.

  The sim charged them the mid-stint rate (0.37 / 0.64 against 0.34 / 0.61 s/lap).

## 2. Candidates, held-out

All candidates are fitted on held-up laps of the 45 races. The tables show RMSE of the time lost on held-up laps within 2.5 s. Below, the sim's convention is used: the fitted constant, which absorbs the pace-estimate bias, is dropped from the predictions.

| Follow-model candidate | Race CV | Cross-season | Leave-circuit-out | Result |
|---|---|---|---|---|
| Current (top speed, Phase 6d) | 0.4490 | 0.4481 | 0.4498 | baseline |
| Asymmetric share of the defender's slow / quick laps | 0.4472* | 0.4459* | — | no gain (*with the constant; current 0.4469 / 0.4455) |
| Separate share for the defender's loss and the pace advantage | 0.4470* | 0.4459* | — | no gain |
| Concave (quadratic) pull weight | 0.4474* | 0.4460* | — | no gain |
| Laps 2–3 intercept | 0.4470* | 0.4455* | — | no gain |
| Second circuit covariate (full-throttle share, qualifying full-throttle share, DRS share, DRS zones, average speed) | 0.4496–0.4504 | 0.4482–0.4493 | 0.4501–0.4504 | worse |
| Offset within the follow reach (+0.101 s × ramp(gap, 4 s)) | **0.4464** | **0.4450** | — | held-out better, **rejected in the simulator** (below) |
| Tyre-age difference × pace advantage | 0.4484 | 0.4513 | 0.4491 | worse cross-season |
| **Rejoin × pace advantage** (5 laps after the out-lap) | **0.4483** | **0.4476** | **0.4491** | **adopted** |

- **Offset within the reach.** Better held-out, but it raises the per-lap cost everywhere within 4 s. In the 200 races (green subset), traffic rises from 7.2 to 9.6 s per car, the top-6 bias from +5.8 to +7.5 s, and the lead-lap race-time MAE from 5.9 to 7.0 s. Rejected.
- **Rejoin term.** In a race-cluster bootstrap of the paired squared-error difference, it is better in 97.6% (race CV), 93.4% (cross-season) and 97.5% (leave-circuit-out) of draws. For comparison, Phase 6d's adopted covariate scored 63 / 93 / 71%.

**The selection rule in `overtake_model.main()`** (`choose_rejoin_term`, `follow_scores` convention with the constant, rule set before the run): keep the term only if it beats the chosen follow model in race CV, cross-season and leave-circuit-out.

| Scheme | Chosen: RMSE / MAE | + rejoin: RMSE / MAE | Rejoin laps RMSE / bias: chosen → + rejoin | Monza RMSE: chosen → + rejoin |
|---|---|---|---|---|
| Race CV | 0.4469 / 0.3137 | **0.4455 / 0.3123** | 0.4227 / +0.079 → 0.4132 / +0.022 | 0.4042 → 0.4051 |
| Cross-season | 0.4455 / 0.3122 | **0.4447 / 0.3119** | 0.4205 / +0.077 → 0.4146 / +0.018 | 0.3998 → 0.4023 |
| Leave-circuit-out | 0.4478 / 0.3142 | **0.4465 / 0.3133** | 0.4224 / +0.078 → 0.4140 / +0.021 | 0.4042 → 0.4054 |

## 3. The change

```text
follow_loss = … (Phase 6d terms, refitted)
            − 0.239 × rejoining × max(1 − gap/4.25, 0) × max(pace advantage, 0)
```

- **When it applies.** `rejoining` holds on the `REJOIN_FOLLOW_LAPS` = 5 laps after the follower's out-lap. In the battle dataset this is `laps_since_out_lap` in 1–5, from `add_laps_since_out_lap` with the pit lap dataset. In the simulator, `race_simulator.rejoining(car, lap)` uses the car's completed pit laps.
- **What it does.** A faster car that has just rejoined takes on 0.95 − 0.24 = 0.71 of its pace advantage behind a slower car, instead of 0.95. A slower car, the defender's loss and the dirty air are unchanged. At Monza 2024, a car 0.5 s/lap faster loses 0.61 s at 0.5 s and 0.30 s at 1 s in mid-stint, and 0.50 s and 0.21 s in the 5 laps after its out-lap.
- **The refit.** With the term in the design, the reach on the 2.5–8 s grid moves from 4.0 to 4.25 s. The other terms barely move: dirty air 0.251 → 0.264, pull 0.953 → 0.948, tow 0.488 → 0.486, wake per sd 0.160 → 0.150, slipstream per sd −0.061 → −0.055. `FOLLOW_PARAMS` follows the saved model, and Monza 2024 gives dirty_air 0.539 s and slipstream −0.101 s.
- **Compatibility.** Stored as `follow.rejoin_pace_share` / `follow.rejoin_laps` in `config/overtake_model.json`. A model without the key gives 0, so old files load and behave as before. `follow_loss(gap, pace, defender_loss, params)` and `circuit_follow_params` keep their signatures: `rejoining=False` is a new optional argument, and `circuit_follow_params` passes `rejoin_pace_share` through when present.
- **Where it does not apply.** The stop gain (`stop_gain`) calls `follow_loss` with a pace advantage of 0, so it is unchanged. A rejoin projection can pass `rejoining=True` for the stopping car.
- **Common random numbers.** No new random draws.
- **Why it is plausible.** A car on a fresh set behind a car on old tyres can attack under braking and out of slow corners, where its tyre advantage counts most. The pace advantage alone, as a lap-average, overstates how much of it a follower loses.

## 4. Simulator, 200 races (same seeds, paired)

Before = V2 follow model, after = refitted with the rejoin term. "Δ 95%" is a paired race bootstrap (500 draws) of after − before.

| Metric | All 200: before | after | Δ 95% | Green 69: before | after | Δ 95% | Real Monza 2024 |
|---|---|---|---|---|---|---|---|
| Spearman | 0.842 | 0.843 | −0.004 … +0.006 | 0.874 | 0.876 | −0.004 … +0.008 | 1.00 |
| Mean abs. position error | 2.289 | 2.283 | −0.039 … +0.028 | 2.119 | 2.102 | −0.082 … +0.038 | 0.2 |
| Top-6 race-time bias | — | — | — | +5.83 s | +6.37 s | −0.97 … +1.50 | — |
| Lead-lap race-time MAE | — | — | — | 5.88 s | 5.93 s | −0.77 … +0.84 | — |
| Passes, laps 1–19 | 13.17 | 13.17 | −0.25 … +0.23 | 13.01 | 13.14 | −0.26 … +0.49 | 5 |
| Passes per race | 39.3 | 39.4 | −0.41 … +0.56 | 36.3 | 36.2 | −0.92 … +0.72 | 32 |
| **Traffic per car** | **8.91 s** | **8.61 s** | **−0.47 … −0.13** | **7.21 s** | **6.94 s** | **−0.52 … −0.02** | ≈ 3.6 s (2.05 s on battle laps) |

- **Traffic falls; nothing else moves beyond the noise.** Traffic per car falls by 0.3 s, a significant drop. Spearman and position MAE improve slightly. The top-6 bias (+0.54 s) and early passes (+0.13) move the other way, all within the paired 95% intervals.
- **Rejoin laps.** Simulated rejoin laps now lose 0.33 s/lap (was 0.39). The remaining gap to the pooled 0.16 s/lap is mostly in who rejoins behind whom: the simulated rejoiners are faster than the car ahead by 0.67 s/lap on average, against 0.40 in the pooled data and 0.53 at Monza.
- **Decomposition after the change** (s/car): laps 2–3 1.39, mid-stint 3.64, 5 laps after rejoin 1.44 (was 1.68). Battle-lap total 6.72 (was 6.97).
- **Outputs.** `outputs/simulated_*.csv` (seed 0) are regenerated. The full `python -m src.race_simulator` validation reproduces the "after" columns.

## 5. What is left and why it was not changed

- **Monza's cheaper following** (≈ 3.9 s/car of the gap to Monza 2024) is circuit-specific. Phase 6d's per-circuit residual and the second covariates above do not improve held-out races, so a Monza fit would be tuning to the backtest circuit.
- **The front group's extra close laps** (state part, ≈ 0.9 s/car against Monza, 3.0 s against the pooled data) come from the lap-1 draw and the strategy split (README Phase 6d). They are left to the strategist work (Tasks 3–4), which changes the stops, and traffic is to be measured again after it (spec §7).

## V8 update (2026-12-23)

The follow model now fits a pooled slipstream level in place of the constant it used to drop (`overtake_model.choose_shoulder_term`; [`realism_gaps.md`](realism_gaps.md) V8 §3): reach 4.25 s, dirty air **0.120 + 0.141 × z** s nose to tail, slipstream **0.137 − 0.051 × z** s fading out at 2.5 s, pull 0.941, tow 0.491, rejoin share −0.236 (`FOLLOW_PARAMS` and `config/overtake_model.json`). Monza 2024 (z = +1.84): dirty air 0.379 s, slipstream +0.043 s (it was 0.539 / −0.101 s above). On the battle definition of §1 the simulator now loses **7.54 s per car** (592 battle laps per race) against Monza 2024's 2.05 s and the pooled 4.58 s: +3.46 s/car per-lap cost and +1.93 s/car state against Monza 2024, +0.92 / +1.80 against the pooled races. The per-lap part is still Monza's tow (held-out Monza over-prediction 0.12 s with the new form, 0.09–0.13 s for every covariate); see `realism_gaps.md` V8 §7.

## Reproduce

- `python -m src.overtake_model`: refits and prints the rejoin table.
- `python -m src.race_simulator`: the 200-race validation.

The diagnosis and paired-run scripts were one-off analyses around `resolve_traffic`. The method is described above.
