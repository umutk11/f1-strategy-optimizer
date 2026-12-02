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
