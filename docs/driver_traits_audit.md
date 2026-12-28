# Driver Traits Audit (V12)

Purpose: before any reputation-based driver ratings go in, find out which driver-level behaviours the simulator already has, which ones the 2023–2024 data can measure **beyond the car**, and how large each one plausibly is in the simulator's own units. Research-based ratings can set priors where the data is silent, so every trait also gets a plausible size range and a note on whether the simulator can express it today.

Data: 45 races of 2023–2024 (OpenF1), `data/processed/pit_laps_2023_2024.csv.gz` (51,108 laps), `overtake_battles_2023_2024.csv.gz` (14,460 model battles), `data/reference/lap1_order_2023_2024.csv` (523 driver-starts in 27 dry races with a green lap 1) and the OpenF1 `race_control` messages in `data/cache/openf1`. Target: the 20 drivers of Monza 2024. The analysis scripts were one-off (scratchpad, not in `src/`); no model or config was changed.

## 1. Per-driver parameters in the simulator today

| Parameter | Where | How it is fitted | Driver beyond car? |
|---|---|---|---|
| Race pace level `driver_base_pace` | `pace_model.fit_pace_model` (Monza replay) | least squares on the replayed race's own clean laps, per driver | in-sample per race; holds car + driver together |
| Compound offset and degradation | `pace_model` | shared by all drivers (per compound) | no |
| Degradation slope deviation | `pace_variability.sample_pace_deviation` | random Normal(0, 0.0133 s/lap per lap of tyre life at Monza), drawn once per driver and race | random, not a driver identity |
| Lap-noise scale `driver_scale` | `config/pace_variability.json` | REML scale on the AR(1) lap noise per driver, shrunk with k = 500 laps; validated across seasons (README Pace Variability) | per driver, but car included (range 0.79 VER – 1.18 BOT) |
| Attack / defence ratings | `config/driver_profiles.json` | MAP logistic on the base overtake logit: car (team-season, sd 0.3) + driver own part (CV-chosen sd 0.025, so ≈ 0) | own part exists but is ≈ 0 |
| Pass draw spread | `race_simulator` (`std = lap_std × hypot(scale_att, scale_def)`) | uses `driver_scale` | via `driver_scale` |
| Start model | `StartModel(loss_s 3.27, grid_slot_s 0.380, noise_std 1.00)` | fitted on the replay race's lap 1 | **no driver term** |
| Pit decision | `config/pit_decision_model.json` | per-lap logistic; features are tyre, race state, rivals, team-mate stop | **no driver or team term** (strategist layer is team-level and ships off) |
| Following loss | `overtake_model.follow_loss` (circuit, season) | held-up laps | **no driver term** |
| Retirements / incidents | `retirements` dict (forced only) | none | **no incident model** |
| Grid | real grid of the replay | data | — |

## 2. Method

Every trait uses the same test, so the numbers are comparable:

- **Beyond the car:** each observation is centred on its car-in-race mean (same race, same team; for degradation also the same compound). What is left is the team-mate contrast. Groups with only one driver are dropped.
- **Shrinkage:** a driver's effect is `mean residual × n / (n + k/2)`. k is chosen from a grid (0 … 3000, and ∞ = no driver term) by **grouped 5-fold CV by race**. The score is the weighted MSE of the held-out team-mate residuals; *CV gain* is the % MSE reduction against no driver term.
- **Season split:** effects fitted on 2023 (k as in CV) predict the 2024 residuals, and the other way round (*season gain*, %). The **season correlation** is the Pearson / Spearman correlation of the raw per-season team-mate gaps for the 20 drivers with at least 8 observations in both seasons.
- **Effect size:** *true gap sd* is the sd of the team-mate gap after removing sampling noise (method of moments; 0 = no detectable spread). A driver's own effect has about `true gap sd / √2` spread.
- **Caveat (identification):** with fixed pairs (VER–PER, HAM–RUS, NOR–PIA, LEC–SAI, ALO–STR, GAS–OCO) a driver's estimate is only relative to the team-mate, so the pair's two values are mirror images. Only drivers who changed team-mate (RIC/TSU/LAW/DEV, ALB/SAR/COL, HUL/MAG/BEA, BOT/ZHO) link the pairs.

## 3. Results per trait

### (a) Tyre degradation rate

Fuel-corrected slope of lap time on tyre life per stint (green, clean air > 2 s, ≥ 8 laps and ≥ 8 laps of tyre-life range, laps within 3% of the driver's race median): 1,081 stints, 765 in team-mate groups. Median slope HARD 0.058, MEDIUM 0.064, SOFT 0.091 s/lap; residual sd 0.027 s/lap.

- CV gain **+0.53%** (k = 50); season gain +0.11% (2023→2024) / +0.57% (2024→2023); season correlation 0.26 Pearson, **0.02 Spearman**; true gap sd **0** (raw driver sd 0.0051 against sampling sd 0.0063).
- Shrunk Monza 2024 drivers: −0.005 (ALO) … +0.006 s/lap (STR). Largest: ALO −0.0053, ZHO −0.0025, VER −0.0021 (gentler); STR +0.0059, BOT +0.0025, PER +0.0024 (harder).
- **Verdict: not supported.** The data cannot see a driver tyre-management effect beyond the car; the upper bound is about ±0.005 s/lap (±8% of the median slope). The random per-race slope (sd 0.013) already exceeds it.

### (b) Lap-time consistency

log of the residual sd of clean-air laps around a per-stint fit (tyre life + lap), per driver-race (≥ 15 laps): 579 driver-races, median sd 0.366 s.

- CV gain **+3.5%** (k = 20); season gain **−2.9%** (2023→2024) / +1.4% (2024→2023); season correlation 0.44 / 0.33 Spearman; true gap sd 0.12 log units (team-mate sd ratio about ×0.89–×1.13).
- Shrunk multipliers (exp): ALB ×0.88, NOR ×0.92, GAS ×0.94, TSU ×0.95 (steadier than the team-mate); PIA ×1.08, OCO ×1.06, RIC ×1.05, BOT ×1.04 (less steady). Correlation with the stored `driver_scale` (which includes the car) is 0.35.
- **Verdict: partly supported, already in the model.** The stored `driver_scale` (car + driver, cross-season validated) covers it. A beyond-car split is not stable across seasons. Keep `driver_scale`; research can nudge it within about ×0.9–×1.1.

### (c) Start / lap 1

Places gained from grid to end of lap 1, minus what the grid slot (bin means) and the pace order (pooled β = 0.24, as in `src/start_order.py`) explain: 508 starts in team-mate groups, residual sd 2.35 places.

- CV gain **+2.9%** (k = 20); season gain **+3.0% / +3.0%** both ways; season correlation **0.54 / 0.51 Spearman**; true gap sd **0.71 places** per start (own effect about ±0.5 places).
- Shrunk, places per start (positive = gains more than team-mate): TSU +0.85, VER +0.40, PIA +0.34, OCO +0.31, BOT +0.28, RUS +0.26, ALB +0.23, ALO +0.18, HUL +0.17; RIC −0.94, PER −0.40, NOR −0.34, GAS −0.31, ZHO −0.28, HAM −0.26, MAG −0.21, STR −0.18. NOR's weak 2024 starts and PER's lap-1 losses match the common reputation.
- **Verdict: supported** (the only lap-time trait with a CV gain that holds in both season directions). In model units: 1 place ≈ `grid_slot_s` 0.38 s of lap-1 time, so the shrunk effects are about −0.32 … +0.36 s; recommended per-driver `start_s` offset within ±0.4 s (calibrate with `start_order.simulated_stats`).

### (d) Attack / defence (re-check)

Driver own parts on top of the car (team-season) ratings, on the current base model's out-of-fold logit (`src/driver_profiles.py` functions). Season split: car fitted on the target season, driver parts from the other season.

| Battles | 2023→2024 log-loss change (driver sd 0.1 / 0.2) | 2024→2023 (sd 0.1 / 0.2) | season corr. attack / defence (sd 0.3) |
|---|---|---|---|
| all 14,460 | −0.02e-3 / −0.02e-3 | +0.11e-3 / +0.52e-3 | −0.00 / **0.42** |
| first DRS laps of a pair (battle lap 1–2 under 1 s; 3,882 battles, pass rate 20.5% vs 2.6%) | −0.22e-3 / −0.47e-3 | −0.09e-3 / +0.03e-3 | 0.10 / **0.47** |

- Grouped CV (stored, Phase 6b): driver term +0.01e-3 log-loss on top of the car (worse) → CV prior sd 0.025.
- Largest own parts, all battles, loose sd 0.3 (z): attack SAI +0.26 (1.5), HUL +0.18 (1.0), PER +0.14 (1.0); ALB −0.31 (−1.8), RIC −0.24 (−1.2). Defence RUS +0.37 (2.0), PIA +0.27 (1.5), PER +0.22, VER +0.21; ZHO −0.31 (−1.9), NOR −0.27 (−1.2). First DRS laps: attack LEC/SAI +0.24, HUL +0.24, GAS +0.14; ALB/RIC/SAR/ZHO about −0.2.
- **Verdict: attack not supported; defence weakly stable** (season correlation 0.42–0.47 but no out-of-season log-loss gain beyond ±0.5e-3). The first DRS laps are where a driver term helps most (2023→2024 −0.47e-3), but the other direction does not confirm it. Model units: logit on the pass odds; detectability ≈ ±0.15 logit (±16% odds). Research-based own parts should stay within ±0.15 (attack) and ±0.2 (defence); the simulator expresses them today (`driver_attack`, `driver_defence` in `config/driver_profiles.json`).

### (e) Errors and incidents

| Measure | Rate | CV gain | Season gain | Season corr. (P / S) | Verdict |
|---|---|---|---|---|---|
| green racing laps > 5 s slower than expected (spins, offs, damage) | 0.22 per 100 laps | +0.07% (k 500) | +0.02 / +0.02% | 0.14 / −0.04 | not supported |
| race-control "incident noted / under investigation" involving the driver | 0.21 per race | best = no term | −0.7 / −0.6% | 0.07 / 0.16 | not supported |
| stewards' penalties | 0.12 per race | best = no term | −5.1 / −2.4% | −0.56 / −0.52 | not supported |
| DNF, any cause (no cause labels) | 12.6% per race | +0.16% (k 200) | −0.2 / −0.1% | 0.01 / −0.11 | not supported |
| **track-limits lap deletions** | 0.85 per race | **+2.0%** (k 50) | **+2.9 / +2.5%** | **0.65 / 0.59** | supported, but no lap-time use |

- Track limits (shrunk, deletions per race vs team-mate): GAS +0.29, ALB +0.13, NOR +0.13, MAG +0.13; OCO −0.30, HUL −0.14, PIA −0.13, RIC −0.10.
- **Verdict:** incident, penalty and error rates are too rare for a driver signal in 45 races (about 9 incidents and 5 penalties per driver). Track-limit deletions are a real, stable driver habit, but in a race they only cost time after the fourth offence (5 s), so they do not matter for strategy. An incident model would need research priors: base rates from this data (0.22 big-loss laps per 100 green laps, 12.6% DNF per race, any cause) and a driver multiplier of about ×0.7–×1.5 at most.

### (f) Performance in traffic (following)

Time lost on held-up laps (≤ 1.5 s behind, no pass, not team-mates; 7,677 laps, mean 0.386 s) minus a race fixed effect, pace advantage, gap and DRS; also averaged per driver-race (681).

- Per lap: CV best = no driver term (k 50: −0.16%); season gain −0.41 / +0.04%. Per driver-race: CV best = no term; season gain +0.13 / +0.13%; season Spearman −0.01 (the per-lap Pearson 0.65 comes from a few drivers, Spearman 0.10).
- Shrunk per-lap effects (s): ALO −0.035, TSU −0.03, LEC −0.03 (lose less); ALB +0.07, SAI +0.05, STR +0.03 (lose more).
- **Verdict: not supported.** Upper bound about ±0.03 s per held-up lap (±8% of the mean loss). The following model has no driver term.

## 4. Summary and recommendation

| Trait | Supported? | CV gain | Season gain (23→24 / 24→23) | Season corr. (Spearman) | Plausible own-effect range (model units) | Simulator today |
|---|---|---|---|---|---|---|
| (a) degradation | no | +0.5% | +0.1 / +0.6% | 0.02 | ±0.005 s/lap per lap (×0.92–×1.08 of the compound slope) | random slope only; fixed driver mean needs a small code change |
| (b) consistency | partly (in model) | +3.5% | −2.9 / +1.4% | 0.33 | lap-noise multiplier ×0.9–×1.1 (beyond car); stored car+driver 0.79–1.18 | yes, `driver_scale` |
| (c) start / lap 1 | **yes** | **+2.9%** | **+3.0 / +3.0%** | **0.51** | ±0.5 places per start ≈ ±0.2–0.4 s of lap-1 time | **no**: needs a per-driver term in `StartModel` |
| (d) attack | no | ≈ 0 | ≈ 0 / worse | 0.0 (corr.) | ±0.15 logit | yes, `driver_attack` |
| (d) defence | weak | ≈ 0 | ≈ 0 / worse | 0.42 (corr.) | ±0.2 logit | yes, `driver_defence` |
| (e) errors / incidents / penalties / DNF | no | ≤ +0.2% | ≤ 0 | ≤ 0.16 | driver multiplier ×0.7–×1.5 on base rates (research only) | **no** incident model |
| (e) track limits | yes | +2.0% | +2.9 / +2.5% | 0.59 | ±0.3 deletions per race | not needed (no lap-time effect) |
| (f) following | no | ≤ 0 | ≈ 0 | −0.01 | ±0.03 s per held-up lap | **no** driver term in `follow_loss` |

Recommendation:

1. **Add a per-driver start term** (data-supported). In `raw_lap_time` on lap 1, add `start_s[driver]` = −(shrunk places) × about 0.38 s (tune the scale so that `start_order.simulated_stats` reproduces the places shift), fitted beyond the car with k = 20. Biggest: TSU +0.85 places, VER +0.40, PIA +0.34; RIC −0.94, PER −0.40, NOR −0.34. Validation: the lap-1 reorder statistics (`tests/test_start_order.py`) and the season split above.
2. **Keep `driver_scale` for consistency**; research can nudge it within ×0.9–×1.1.
3. **Attack / defence:** keep the car ratings; research-based own parts are acceptable inside ±0.15 logit (attack) and ±0.2 (defence), because the data neither confirms nor rules out effects of that size. Defence has the more stable driver signal (RUS, PIA, PER, VER positive; ZHO, NOR negative).
4. **Degradation, following and incidents** are not visible in the data. If the simulator should show reputations (for example "tyre whisperer", "error-prone"), use research priors inside the bounds above: degradation ×0.92–×1.08 (needs a fixed driver mean on the per-race slope draw), following ±0.03 s per held-up lap (needs a driver term in the following loss), incident multiplier ×0.7–×1.5 on 0.22 big-loss laps per 100 green laps (needs a new incident model). Effects larger than these would contradict the 2023–2024 data.
5. **Pace level** stays per race from the replay fit; it already carries each driver's real speed at Monza 2024.

Limits: two seasons, mostly fixed team-mate pairs (estimates are relative to the team-mate), dry races only, no cause labels for DNFs and no contact labels in the battle data.

## 5. Stint length (V13)

Question: do drivers run longer or shorter stints than the car and the race explain (the research's "tyre savers", for example LEC 38 laps on hards at Monza 2024, ALB 36, COL 37, MAG 39)? `python -m src.stint_length_audit` (a few seconds).

Design: team-mate pairs in the same race, team, stint number and compound, both stints ending in a green-flag strategy stop (set age ≥ 3). The difference log(age_A / age_B) cancels the car, the race, its tyre life and the compound. 294 pairs in 36 races, 25 drivers. The pair differences are large (sd 0.35 log, 5.8 laps; median |difference| 2 laps): teams split their cars' strategies.

| Test | Result |
|---|---|
| Ridge driver effects, held-out squared error vs no driver effect (5-fold by race / 2023→2024 / 2024→2023) | worse at every ridge: +8.6 / +7.6 / +9.8% (ridge 1) to +1.4 / +0.6 / +0.9% (ridge 100) |
| Season-to-season correlation of the driver effects (19 drivers with ≥ 8 pairs in both seasons) | −0.30 |
| Sign-flip permutation of the 12 team-mate couples' mean differences | p = 0.94 |
| sd of the couple effect d_A − d_B, profile likelihood | MLE 0; 95% upper 0.055 log, so **≤ 0.039 log per driver** (0.65 laps on a Monza Medium, target 16.9; 0.88 on a Hard, 22.8) |

The ridge-10 effects run the other way from the reputations for some drivers (ALB −1.1 laps at 20 laps, against Sargeant; ALO +0.75, against Stroll): the team-mate who extends depends on the team's split, not on the driver.

**Verdict: not supported.** No driver tendency in stint length beyond car and race; the data bound it at a per-driver sd of 0.039 (log). Plausible own-effect range: ×0.92–×1.08 on the pit model's target tyre life (2 × that bound: ±1.4 laps on a Monza Medium, ±1.8 on a Hard). The simulator's `stint_length_multiplier` (V13) is a research prior inside this range (README "Driver traits (V12)", `config/driver_traits.json`).
