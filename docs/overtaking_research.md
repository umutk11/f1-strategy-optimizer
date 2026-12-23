# Overtaking, DRS and Traffic Research

Purpose: inputs for Phase 6 (traffic, DRS and overtaking in the lap-loop simulator). The first part is a short literature and web review, tagged `[Sx]`. The second part is what the 2023–2024 OpenF1 data says (`src/overtake_data.py`, `src/overtake_model.py`). Where the two disagree, the simulator uses the data.

## 1. Rules and published numbers

| Topic | What the sources say | Used in the model |
|---|---|---|
| DRS activation | The attacker must be within **1.0 s** of the car ahead at the zone's **detection point**. The flap may then be opened from the activation line to the end of the zone [S1][S2]. | `DRS_GAP_S = 1.0`. The data only has the gap at the timing line, which is used as a proxy for the gap at the detection point. |
| DRS after the start / restart | Enabled after **2 racing laps** from 2011 to 2023 and after **1 lap** from 2024, after the start and after a Safety Car restart [S1][S3]. TUM's simulator uses `drs_allow_lap = 3` and `drs_sc_delay = 2` (2019 rules) [S6]. The race director can disable DRS, for example in the wet [S1]. | `DRS_LOCKOUT_LAPS`: 2 laps in 2023, 1 lap from 2024. A VSC is treated like an SC. Wet laps are excluded. |
| DRS zones | 1 to 4 zones per circuit. Melbourne and Singapore (2024) have 4 [S1]. | Not modelled separately. The circuit factor absorbs it. |
| DRS gain | The FIA quotes **10–12 km/h** at the end of the zone. Other sources say 4–5 km/h [S1]. Lap-time gain is about 0.5 s in qualifying [S1]. TUM's `t_drseffect` is −0.46 s/lap at Monza, −0.23 at Monaco, −0.53 at Bahrain and −0.76 at Barcelona [S6]. | Measured as a change in pass odds, not as lap time (see §2.3). |
| Following / dirty air | FIA CFD: a 2019 car kept about 65% of its downforce at 20 m and 55% at 10 m. The 2022 rules targeted about 95% at 20 m and 85% at 10 m [S4]. Later data shows the loss growing again as teams developed the cars [S4][S5]. | Measured: `traffic_penalty` (§2.2). |
| Overtaking threshold (TUM) | Deterministic rule. The attacker passes when its race-time advantage within the lap is at least `t_gap_overtake`. Values: Monza 1.76 s, Bahrain 1.38, Interlagos 2.03, Barcelona 2.31, Budapest 2.42, Monaco 3.75 s. The rule is adjusted for top-speed difference and team orders. Otherwise the attacker is held at `min_t_dist = 0.5 s`. A duel costs both cars `t_duel = 0.3 s` and the loser `t_overtake_loser = 0.3 s` [S6][S7]. | We use a probability instead of a hard threshold. The held-up gap `MIN_FOLLOW_GAP_S = 0.42 s` is close to TUM's 0.5 s. |
| Overtakes per circuit | 2023 counts (counting methods differ between sources): Monaco 13, Canada 17, Baku 18, Bahrain 22 (58 in 2022), Miami 60. The 2023 average was 39.1 per race against 45.6 in 2022 [S8][S9]. | The ranking agrees with our circuit factors at the bottom (Monaco, Montreal). |

## 2. What the 2023–2024 data says

**Data.** The data is `data/processed/pit_laps_2023_2024.csv.gz`, built from OpenF1 lap start times. A battle is a lap that a car starts no more than 5 s behind the car directly ahead on the same lap. Lapped cars are never on the same lap, so blue-flag pairs drop out. Both cars must be racing: lap 1, restart laps, SC/VSC/red laps, in/out laps of either car, wet laps and incident laps (more than 5 s slower than expected) are all left out. A battle is labelled as a pass when the follower crosses the line ahead at the end of the lap.

**Pass labels vs OpenF1 `overtakes`.** On 12 dry races (Bahrain, Barcelona, Austria, Hungary, Monza, Suzuka, 2023 and 2024), OpenF1's own `overtakes` endpoint has a record for 334 of our 341 passes (98%). It also has a record for 39 of 4,019 non-passes (1%), which are passes taken back within the same lap. The endpoint also counts position changes from pit stops, so it is used only for this check.

**Expected pace.** For each race, a fit on clean-air laps only (no car within 3 s ahead): `lap = driver + compound + compound degradation × tyre_life + slope × lap`. It has the same shape as `pace_model`. `pace_advantage_s` is the defender's expected lap minus the attacker's. A follower's battle laps are never in its own pace fit, so the result of a lap does not leak into the prediction for that lap.

### 2.1 Traffic threshold

Mean time lost against the expected clean-air lap, on laps without a pass:

| Start gap (s) | 0–0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–1 | 1–1.25 | 1.25–1.5 | 1.5–2 | 2–2.5 | 2.5–3 | 3–4 | 4–5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Attacker not faster | 0.82 | 0.47 | 0.13 | 0.04 | 0.05 | 0.01 | −0.03 | −0.03 | −0.05 | −0.01 | −0.01 |
| Attacker faster | 1.43 | 0.92 | 0.64 | 0.56 | 0.53 | 0.46 | 0.37 | 0.27 | 0.15 | 0.09 | 0.01 |

- **Dirty air on its own** (a car that is not faster) is measurable only **below 1.0 s**. This matches `pace_model.DIRTY_AIR_GAP_S`.
- **Held-up loss** for a faster car is measurable out to **2.75 s**. The rule: a car 0.5 s/lap faster loses at least 0.1 s more than its clean-air reference (gap > 4 s). That is `TRAFFIC_GAP_S = 2.75`. In the bins: 0.13 s at 2.5–2.75 s, 0.06 s at 2.75–3 s. This is wider than the 1.2 s in the TODO, and it fits the "can't follow within about 2 s" picture of the ground-effect cars [S4][S5].

### 2.2 Traffic penalty

A least-squares fit on 20,257 laps without a pass (pace estimate within ±3 s) gives:

```text
traffic_penalty(gap, pace_adv) = 0.61 s x max(1 - gap/1.0, 0)
                               + 1.01 x max(pace_adv, 0) x max(1 - gap/2.75, 0)
```

Nose to tail, a faster car loses its **whole** pace advantage, as TUM's hard minimum distance assumes. At 1 s it still loses 64% of it, and at 2 s 27%. After a lap stuck behind, the gap at the line has a median of 0.56 s (p5 0.20, p25 **0.42**, p75 0.73). This uses 1,135 attackers faster by more than 0.5 s that started within 0.8 s.

### 2.3 DRS

Pass rate by start gap, on laps with DRS enabled vs DRS still locked out:

| Gap | 0–0.5 | 0.5–0.75 | 0.75–1.0 | 1.0–1.25 | 1.25–1.5 |
|---|---|---|---|---|---|
| DRS enabled | 35.3% (1,679) | 10.6% (2,298) | 5.4% (2,136) | 3.3% | 1.6% |
| DRS locked out | 16.4% (134) | 2.7% (112) | 3.4% (58) | 0% (24) | 0% (20) |

There is no visible step at 1.0 s in the line gap. The pass rate falls smoothly, by about 2× per 0.25 s, because the gap at the line is only a proxy for the gap at the detection point. What does show the effect is the lockout contrast: within 1 s, cars without DRS pass much less often. In the model this is the `drs_lockout` term: −1.09 ± 0.24 logit with the DRS-train term below (−0.64 without it), so **DRS multiplies the pass odds by ×3.0** at the same gap and pace when the defender has no DRS of its own. On normal laps the gap curve already includes DRS, since almost every battle under 1 s has it.

**DRS trains (Phase 6b).** The battle dataset now also holds the defender's own start-of-lap gap to the car ahead of it (`opponent_gap_s`) and `defender_drs_available` (that gap < 1 s with DRS enabled). In 23% of battles the defender has DRS too, so the attacker's DRS gain is cancelled. Within 0.5–1 s these battles end in a pass 2.8% of the time (1,906 battles), against 12.1% otherwise (2,598). The `drs_train` term (attacker and defender both have DRS) is −1.35 ± 0.11 logit (odds ×0.26). It lowers the race-grouped CV log-loss from 0.14743 to 0.14079 (Brier 0.04325 → 0.04110), and dropping it costs +6.6e-3, more than tyre age (+2.5e-3).

### 2.4 Following given the defender's lap (Phase 6b)

`traffic_penalty` (§2.2) is the *unconditional* time lost on a held-up lap. Part of it is the defender's own loss on that lap, passed back to the follower: in a train, the follower's lap moves with the car ahead on its slow and on its fast laps. A slower follower within 1 s (pooled) loses −0.47 s when the defender has a quick lap (−0.53 s), and +1.00 s when the defender loses 1.68 s. A least-squares fit on the 20,257 held-up laps (losses clipped to ±2 s; a constant absorbs the pace-estimate bias) gives:

```text
follow_loss = 0.237 × max(1 − gap/1.0, 0)
            + 0.956 × max(1 − gap/4.0, 0) × (defender_loss + max(pace_adv, 0))
            + 0.486 × max(1 − gap/4.0, 0) × min(pace_adv, 0)
```

- The reach (4.0 s) has the smallest squared error on a 2.5–8 s grid.
- Fitted per gap bin with separate slopes, the slope on the defender's loss and the slope on the positive pace advantage are the same (0.78/0.75, 0.83/0.85, 0.63/0.64, 0.53/0.48 and 0.37/0.34 at 0–0.5, 0.5–1, 1–1.5, 1.5–2 and 2–2.75 s). So a held-up car is pulled toward the defender's *actual* lap. A slower car is towed along at about half that rate.
- Once the defender's lap is known, the direct dirty-air cost is 0.24 s nose to tail, not 0.61 s.
- Race-grouped 5-fold CV of the time lost on held-up laps: RMSE 0.456 s against 0.565 s for `traffic_penalty` (MAE 0.321 vs 0.411 s).
- **Monza** follows more cheaply than average (slipstream). On its held-up laps the intercept is −0.03 to −0.18 s at 0.5–2 s, and a faster car held up sits closer (median 0.34 s against 0.56 s pooled). But the two Monza races disagree: the held-up loss is −0.30 × (2023) and 0.49 × (2024) the pooled `traffic_penalty`, and other circuits vary just as much between seasons. A per-circuit scale shrunk toward 1 does not improve race-grouped CV (squared error is best with none). So the following model is pooled.

### 2.5 Circuit difficulty

The overtake factor is each circuit's odds multiplier against the average circuit, after controlling for gap, DRS, pace and tyre age. It is shrunk with a Normal(0, 0.5) prior on the log-odds, the prior with the best grouped-CV log-loss. With the DRS-train term (Phase 6b): Monaco 0.06, Singapore 0.37, Imola 0.38, Montreal 0.40, Baku 0.49, Hungaroring 0.56, Zandvoort 0.83, Jeddah 0.84, **Monza 0.87**, Barcelona 1.96, Bahrain 2.04, Shanghai 2.21, Austin 2.42, Las Vegas 2.69, Abu Dhabi 3.34.

The bottom of the ranking (Monaco, Montreal, Singapore, Hungary, Imola) matches TUM's large `t_gap_overtake` values and the overtake counts in [S8]. Barcelona and Bahrain come out easier than TUM's 2019 values suggest. In 2023–2024 these were high-degradation races, and the model's tyre-age term covers only part of that.

## 3. Circuit-aware following (Phase 6d)

### 3.1 Literature: slipstream vs dirty air by circuit type

| Topic | What the sources say | Used in the model |
|---|---|---|
| Tow value, ground-effect cars | At Monza the qualifying tow was worth "six tenths, seven tenths" with the 2019–2021 cars and is "maximum one or two tenths" with the 2022+ cars (Norris, 2023) [S10]. Hughes puts a well-executed Monza tow at 0.25–0.3 s and says getting it wrong can swing a lap by much more [S11]. | Measured, not imported: the race data gives about −0.1 s/lap at 1–2.5 s at Monza (§3.3), the same order as the 0.1–0.2 s qualifying figure. |
| Dirty air vs downforce | The ground-effect cars keep more downforce in the wake than the 2019 cars, but the loss grew again as the cars developed [S4][S5]. The wake costs most where the lap is made in corners; the tow pays where it is made on straights. | The covariate terms: a dirty-air term within 1 s and a slipstream term out to 2.5 s, both scaled by a circuit covariate. |
| Full-throttle share | Monza about 80% of the lap (Williams, McLaren, F1.com), a 2025 analysis quotes 77.6% at Monza, 76.1% at Jeddah and 44.0% at Monaco [S12][S13]. Definitions (time or distance, threshold) are not stated and differ. | Measured from OpenF1 telemetry with one definition for every circuit (§3.2). Our values are lower (Monza qualifying 74–75%, race 64–70%, throttle ≥ 99% by time) but rank the circuits the same way. |
| DRS zones | 1 zone at Monaco, Imola, Suzuka and Lusail; 3 at Montreal; Singapore went from 3 to 4 in 2024; Melbourne has 4 [S14][S15]. | The telemetry count (open-flap runs on the pole lap) matches all of these. |
| TUM race simulator | One DRS time effect and one overtaking threshold per circuit, no separate tow [S6][S7]. | We keep the per-circuit pass factor and add a circuit-aware following cost. |

### 3.2 Circuit covariate table

`config/circuit_features.json` (built by `python -m src.circuit_features` from OpenF1 `car_data`, cached under `data/cache/openf1/<race>/`) holds, for each of the 46 circuit-seasons of 2023–2024:

- from the race's fastest lap: `full_throttle_share` (share of the lap time with throttle ≥ 99%), `top_speed_kph`, `lap_length_km` (integrated speed, 1–2.5% short of the official lengths) and `average_speed_kph`;
- from the fastest qualifying lap (free DRS in every zone): `qualifying_full_throttle_share`, `drs_zones` (runs with the flap open) and `drs_share` (share of the lap distance with the flap open).

| Covariate | Range (circuit-seasons) | Lowest | Highest |
|---|---|---|---|
| Top speed, race fastest lap | 287–339 km/h (mean 313.8, sd 13.7) | Monaco 287/288 | Las Vegas 336/339, Monza 2024 339 |
| Full throttle, race | 0.33–0.70 | Monaco | Monza 2024 0.70 |
| Full throttle, qualifying | 0.43–0.77 | Monaco | Jeddah 2024 0.77, Monza 0.74/0.75 |
| DRS zones | 1–4 | Monaco, Imola, Suzuka, Lusail 1 | Melbourne, Singapore 2024 4 |
| DRS share of the distance | 0.10–0.43 | Monaco 0.10 | Montreal 2024 0.43, Spielberg 0.42 |

Not sourced: three qualifying sessions were wet (Montreal 2023, Spa 2024, Interlagos 2024), so their DRS values are `null` and the circuit's other season is used. Interlagos 2024 has no battles (wet race). Top speed on a single lap includes any tow or DRS on that lap (Monza 323 km/h in 2023, 339 in 2024).

### 3.3 Diagnosis: follow loss by circuit

Residual of the pooled follow model on held-up laps (lost − predicted, s/lap), by start gap:

| Circuit-seasons | 0–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.5 | 4–5 (reference) |
|---|---|---|---|---|---|---|
| Top speed 287–306 km/h (third) | −0.02 | 0.00 | +0.07 | +0.07 | +0.01 | −0.06 |
| 307–320 km/h | +0.04 | −0.03 | +0.06 | +0.02 | +0.01 | −0.02 |
| 321–339 km/h | +0.06 | −0.03 | +0.04 | −0.01 | 0.00 | −0.04 |
| **Monza 2023** | −0.13 | −0.18 | −0.13 | −0.13 | −0.14 | −0.06 |
| **Monza 2024** | +0.08 | −0.09 | −0.07 | −0.14 | 0.00 | 0.00 |

- **Shape:** on fast circuits the nose-to-tail loss is larger and the loss at 1–2 s smaller than on slow ones (a difference of about 0.05–0.08 s/lap). Correlation of the circuit-season residual at 0.5–2.5 s with the covariates: −0.19 (top speed), −0.20/−0.26 (full throttle, qualifying/race), −0.21 (DRS zones), −0.30 (DRS share, average speed). Weak, and of the same sign for every covariate.
- **Tow gain, absolute.** A free fit per circuit-season (pooled terms + dirty-air + slipstream ramp to 2.5 s) gives Monza a slipstream of **−0.23 s in both seasons**, with a nose-to-tail dirty air of 0.57/0.59 s (pooled 0.24). So at Monza a car 1–2.5 s back gains about 0.1 s/lap, and loses more right behind. Other negative slipstream fits: Interlagos −0.31, Las Vegas −0.20/−0.15, Montreal −0.08, Mexico −0.08/−0.03. Baku (+0.01/−0.05), Jeddah (+0.06/+0.20) and Spa (+0.60/+0.04) do **not** show it. Positive (cost out to 2.5 s): Lusail, Singapore, Hungaroring, Barcelona 2024, Silverstone 2024.
- **0.5–1 s:** the Monza loss is smaller than pooled (slower followers −0.22 s against the circuit's far reference, residual −0.13), but across fast circuits as a group it is not (−0.03 vs 0.00).

### 3.4 Model and validation

`fit_circuit_follow_model` adds two terms to the pooled follow model, each × z (the circuit-season covariate standardised over the 46 circuit-seasons):

```text
follow_loss = pooled terms + (dirty_air_per_sd × z) × max(1 − gap/1.0, 0)
                           + (slipstream_per_sd × z) × max(1 − gap/2.5, 0)
              [+ a circuit's own offsets on the same two shapes, Normal(0, prior_sd)]
```

An unknown circuit has z = 0 (the average circuit), a missing season takes the circuit's other seasons. `choose_follow_model` picks the covariate with the lowest race-CV RMSE and keeps it only if it beats the pooled model in race CV, cross-season and leave-circuit-out. The circuit residual is kept only if it beats the covariate model in race CV and cross-season. Held-up laps within 2.5 s (losses clipped to ±2 s), RMSE / MAE in s:

| Model | Race CV (5 folds) | Cross-season (2023↔2024) | Leave-circuit-out (24) | Monza RMSE: race CV / cross-season / LCO | Monza mean over-prediction (race CV) |
|---|---|---|---|---|---|
| Pooled (Phase 6b) | 0.4471 / 0.3138 | 0.4465 / 0.3135 | 0.4481 / 0.3145 | 0.4035 / 0.4026 / 0.4044 | +0.110 |
| Full throttle, race | 0.4479 / 0.3148 | 0.4464 / 0.3132 | 0.4488 / 0.3151 | 0.4045 / 0.3994 / 0.4032 | +0.114 |
| Full throttle, qualifying | 0.4482 / 0.3152 | 0.4464 / 0.3133 | 0.4487 / 0.3151 | 0.4056 / 0.3992 / 0.4039 | +0.117 |
| DRS share | 0.4481 / 0.3138 | 0.4476 / 0.3142 | 0.4486 / 0.3145 | 0.4041 / 0.4024 / 0.4048 | +0.112 |
| DRS zones | 0.4482 / 0.3141 | 0.4474 / 0.3141 | 0.4487 / 0.3149 | 0.4049 / 0.4040 / 0.4057 | +0.115 |
| Average speed | 0.4480 / 0.3147 | 0.4463 / 0.3130 | 0.4486 / 0.3148 | 0.4037 / 0.3978 / 0.4024 | +0.111 |
| **Top speed (chosen)** | **0.4469 / 0.3137** | **0.4455 / 0.3122** | **0.4478 / 0.3142** | 0.4042 / 0.3998 / 0.4042 | +0.111 |
| Top speed + circuit, sd 0.025 | 0.4472 / 0.3142 | 0.4458 / 0.3127 | — | 0.4041 / 0.3953 / — | +0.113 |
| Top speed + circuit, sd 0.05 | 0.4480 / 0.3153 | 0.4467 / 0.3144 | — | 0.4029 / 0.3946 / — | +0.111 |
| Top speed + circuit, sd 0.1 | 0.4501 / 0.3177 | 0.4488 / 0.3171 | — | 0.3993 / 0.3957 / — | +0.099 |
| Top speed + circuit, sd 0.2 | 0.4529 / 0.3208 | 0.4512 / 0.3199 | — | 0.3960 / 0.3972 / — | +0.084 |

- **Chosen: top speed, no circuit residual.** Fitted on all 45 races: dirty air 0.251 + 0.160 × z s nose to tail, slipstream −0.061 × z s fading out at 2.5 s, z = (top speed − 313.8) / 13.7 km/h; the pull (0.953), tow (0.488) and reach (4.0 s) are unchanged. At Monza 2024 (z = +1.84) an equal car loses 0.43 s nose to tail, 0.18 s at 0.5 s, and **gains** 0.07 s at 1.0 s and 0.05 s at 1.5 s (pooled: 0.25, 0.13, 0, 0). At Monaco (z = −1.9) the cost is spread out: 0.07 s at 0–1 s, 0.05 s at 1.5 s.
- **The gain is small and not significant.** A race-cluster bootstrap (2,000 draws) of the squared-error difference against the pooled model: race CV −0.0002 (95% CI −0.0012 to +0.0008, better in 63% of draws), cross-season −0.0009 (−0.0020 to +0.0002, 93%), leave-circuit-out −0.0003 (−0.0015 to +0.0007, 71%). The lap-to-lap noise (RMSE 0.45 s) dwarfs the circuit effect. The covariate model is kept because it passes the pre-set rule in all three schemes, agrees in sign with every covariate, and generalises to unseen circuits through the covariate alone.
- **A per-circuit residual does not generalise.** It fits Monza better as the prior widens (cross-season Monza RMSE 0.3998 → 0.3946), but overall race-CV error rises with every prior sd. The Monza tow is stable across its two seasons, while most other circuits are not (Spa slipstream +0.60 / +0.04, Silverstone −0.71 / +0.30 dirty air). Monza's remaining tow (about −0.1 s/lap at 0.5–2.5 s beyond the covariate) therefore stays unexplained rather than fitted to the target race.

- **V8 update.** The fit's constant, documented as a pace-estimate bias and dropped by `follow_loss`, was kept by the validation above; it is a loss 1–2.5 s back (held-out laps there lose 0.05–0.10 s more than the model as simulated, laps 3.5–5 s back none). Since V8 a pooled slipstream level replaces it: dirty air 0.120 + 0.141 × z s, slipstream 0.137 − 0.051 × z s, pull 0.941, tow 0.491, reach 4.25 s, rejoin share −0.236. Race CV / cross-season / leave-circuit-out RMSE 0.4458 / 0.4447 / 0.4467 against 0.4484 / 0.4477 / 0.4493 for the model as simulated before. At Monza 2024 an equal car loses 0.38 s nose to tail and 0.017 s at 1.5 s (a 0.04 s gain before); Monza stays over-predicted (held-out bias 0.12 s). Re-running the covariate choice under this form keeps top speed ([`realism_gaps.md`](realism_gaps.md) V8 §3 and §7).

### 3.5 Why the front-runners sit within 1 s so long

Battles of the official top 6 started within 1 s of the car ahead, per race (sim: 40 races, battle log; real: battle dataset, both cars racing):

| | Sim (Phase 6d) | Real Monza 2024 |
|---|---|---|
| All, within 1 s | 87.6 | 36 |
| … behind a car outside the top 6 | 35.3 (RUS 13.2, PER 6.2, ALB 3.6) | 3 (all passed on the lap) |
| … behind another top-6 car | 52.3 | 33 |
| Pass rate within 1 s, top-6 vs top-6 | 20% at 0–0.5 s, 5% at 0.5–0.75 s, 1% at 0.75–1 s | 2 of 33 |

- **Midfield defenders, mostly RUS.** RUS starts P3 and his race pace is only 0.2 s/lap slower than the top 6 (median pace advantage of his attackers), so in the sim he holds the front group for long stretches. In the real race he was P7 after lap 1 and two-stopped from lap 11, so the top 6 never raced him. This is the lap-1 draw and the strategy, not the following cost.
- **Front group stays together.** Top-6 pairs at equal pace (mean pace advantage 0.02–0.11 s) sit at 0.5–1 s with 1–5% pass chance per lap. In reality the top 6 split into one- and two-stoppers (McLarens, HAM, VER two stops; LEC, SAI one), which opened the gaps. The sim makes fewer two-stops and stops later (median lap 20 vs 15), so pairs stay together. This belongs to the pit-timing work.
- **Not the cause:** the pass model's Monza factor (0.87) predicts 4.8 early passes on the real 2024 battles (real 5), so it is calibrated. A Monza-specific held-up gap distribution would make it worse: a held faster car sits closer at Monza (median 0.34 s vs 0.56 s pooled). Neither was changed.

## Sources

- [S1] Wikipedia, "Drag reduction system": https://en.wikipedia.org/wiki/Drag_reduction_system
- [S2] Autosport, "What is DRS in F1 and how does it work?": https://www.autosport.com/f1/news/what-is-drs-f1-how-does-it-work/10307184/
- [S3] GPFans, "F1 confirm historic rule change for the 2024 season" (DRS one lap after start/restart): https://www.gpfans.com/us/f1-news/1012666/f1-race-starts-drs-rule-changes-commission/
- [S4] The Race, "Revealed: the data on F1's worsening dirty air problem": https://www.the-race.com/formula-1/exclusive-new-data-f1-aero-losses-ruining-close-racing
- [S5] "The Persistence of the Dirty Air Penalty: A Causal Analysis of Formula 1's 2022 Ground Effect Regulations", arXiv 2608.03192: https://arxiv.org/pdf/2608.03192
- [S6] TUMFTM race-simulation (Heilmeier et al.), `racesim/src/race.py` and `racesim/input/parameters/pars_*_2019.ini`: https://github.com/TUMFTM/race-simulation
- [S7] Heilmeier, Graf, Betz, Lienkamp, "Application of Monte Carlo Methods to Consider Probabilistic Effects in a Race Simulation for Circuit Motorsport", Applied Sciences 10(12) 4229, 2020: https://www.mdpi.com/2076-3417/10/12/4229
- [S8] Sportskeeda, "5 F1 races with the least overtakes" (2023): https://hindi3.sportskeeda.com/f1/ranked-5-f1-races-least-overtakes
- [S9] "Overtakes in Formula 1 – the 2023 season update" (season averages): https://259506.selcdn.ru/sites-static/site946310%2FOvertakes%20in%20Formula%201%20%2D%20the%202023%20season%20update%2Epdf
- OpenF1 API (`laps`, `overtakes`): https://openf1.org
- [S10] Motorsport.com, "Why Monza F1 qualifying has moved away from a chaotic slipstream bonanza" (2023, Norris on tow value): https://www.motorsport.com/f1/news/why-monza-f1-qualifying-moved-away-chaotic-slipstream-bonanza/10515495/
- [S11] Motor Sport Magazine, Mark Hughes, "Monza tow is worth a massive 1.5sec": https://www.motorsportmagazine.com/articles/single-seaters/f1/mark-hughes-monza-tow-is-worth-a-massive-1-5sec-prepare-for-f1-qualifying-controversy/
- [S12] Williams F1, "In Numbers: 10 Monza statistics" (full throttle at least 80%): https://www.williamsf1.com/articles/31b602a4-d6ce-4329-be94-722a4067aa16/in-numbers-10-monza-statistics
- [S13] F1Technical, "F1MATHS: Which circuits might be critical in the heavily-revamped power unit era?" (full-throttle % per circuit, 2025 data; page not reachable for automated reading, figures as quoted in search results): https://www.f1technical.net/news/28121
- [S14] Motorsport Week, "FIA reveals fourth DRS zone to be available in F1 Singapore GP" (2024): https://www.motorsportweek.com/2024/09/17/fia-reveals-fourth-drs-zone-to-be-available-in-f1-singapore-gp
- [S15] Flow Racers, "F1 DRS zone" (zone counts, e.g. Monaco 1, Canada 3): https://flowracers.com/blog/f1-drs-zone
- OpenF1 `car_data` (throttle, speed, DRS at about 3.7 Hz): https://openf1.org
