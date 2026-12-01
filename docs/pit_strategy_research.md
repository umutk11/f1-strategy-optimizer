# Pit Strategy Research (literature / web review)

Purpose: inputs for a **per-lap pit-decision model** in the simulator (V1: Monza 2024, dry, SC in scope; VSC/red flag out of V1 scope but listed for later).
Companion to the empirical FastF1 study (`docs/pit_stop_analysis.md`). Every number below has a source tag `[Sx]` (see *Sources*). Items marked **UNVERIFIED** could not be confirmed from a primary or credible source during this review.

---

## 1. Pit triggers: summary table

| # | Trigger | Mechanism | When it fires | Suggested model parameter / value | Source |
|---|---|---|---|---|---|
| 1 | **Planned window (tyre life)** | Degradation + fuel burn make an old tyre slower than a new tyre by more than the pit loss amortised over the remaining laps | Tyre age reaches the compound's planned stint length | Hazard rises sharply around a compound target age. Monza 2024 Pirelli plan: C4 (M) → C3 (H) stop **laps 20–26**; H → M stop **laps 26–32** | [S5] |
| 2 | **Tyre cliff / wear-out** | Lap time loss accelerates; driver reports ("front left is pretty dead") | Age past target or wear faster than planned (graining, heat) | Hard cap: forced stop at `max_stint[compound]`; soft cap: extra hazard after target. Monza 2024: Isola noted graining "could open the door to a two-stop" | [S5][S7] |
| 3 | **Undercut** | Car that pits first gains from new-tyre pace on its out-lap while rival does its in-lap on old tyres | Car within ~pit-window of a rival ahead, tyres warm up quickly, high degradation | Trigger when `gap_ahead < undercut_gain` (estimate gain = (old-tyre lap − new-tyre lap) × laps until rival reacts − warm-up penalty). Monza 2024: Norris pitted lap 14 (undercut) and got ahead of Leclerc (pitted lap 15) | [S7][S8][S12] |
| 4 | **Overcut** | Stay out in clean air while rival pits into traffic or onto cold tyres | Low degradation, slow tyre warm-up (hard compound), traffic at rejoin point | Lower hazard when compound being fitted warms slowly (Monaco 2019: Hamilton's new hard "didn't complete its warm-up on the out-lap") | [S12][S13] |
| 5 | **Cover a rival** | Respond to the car directly ahead/behind pitting, to protect position | Rival within ~1.5 s just pitted (TUM VSE uses "close ahead" = within 1.5 s and "tire change of pursuer" as inputs) | `p_pit += cover_bonus` on the lap after a rival within `cover_gap` pits | [S1] |
| 6 | **Safety Car (cheap stop)** | Field runs ~160% of race lap time, pit-lane time fixed by speed limit → loss shrinks | Lap SC is newly deployed (or still active) and car has not just pitted | Monza pit loss: **20.60 s green → 10.16 s SC** (≈ 49% of green) and **15.42 s VSC**. Hazard multiplier high on SC-deploy lap; pre-SC tyre age matters | [S2] |
| 7 | **VSC stop** (not in V1) | Same idea, smaller saving | VSC deployed | Monza: VSC stop "nine seconds less costly" (Ferrari, 2022); 2025 Monza VSC stops cost ~15 s | [S2][S10][S11] |
| 8 | **Red flag free tyre change** (not in V1) | Tyres may be changed in the pit lane during suspension → stop is free | Race suspended | `pit_loss = 0`, two-compound rule can be satisfied | [S4 Art. 57.4b)vii] |
| 9 | **Double-stack** | Second car waits for first car's service | Teammates close on road under SC | Extra loss ≈ stationary time of car 1 + queuing; at Saudi 2024 drivers close behind teammates stayed out to avoid it | [S14] |
| 10 | **Late "free stop"** | Gap to car behind > pit loss → stop without losing place; until 2024 for fastest-lap point | Last few laps, gap behind > pit loss + margin | Applies **2019–2024 only** (point removed for 2025). Only top-10 finishers could score it | [S4 Art. 6.4][S15] |
| 11 | **Damage / puncture** | Unplanned | Random event | Rare event, out of V1 decision scope; model as random forced stop if desired (TUM: accident/failure probabilities per driver/team) | [S2] |
| 12 | **Weather** | Change to intermediates/wets | Rain | Out of V1 scope (dry only) | — |
| 13 | **Regulatory: two-compound rule** | Must use two dry specifications or be disqualified | Car has not yet used a second compound | Force a stop before the finish if unsatisfied (Fieni et al. force a compound change if unsatisfied in last 20 laps) | [S4 Art. 30.5l][S16] |

Ranking of importance for a dry Monza race (judgement from the sources above): **1 tyre-life window > 13 two-compound rule > 6 SC > 3/5 undercut & cover > 2 cliff > 9 double-stack > 10 late free stop**.

---

## 2. Regulations relevant to the simulator

| Rule | Detail | Seasons | Source |
|---|---|---|---|
| Two dry compounds | "Unless he has used intermediate or wet-weather tyres during the race, each driver must use at least two different specifications of dry-weather tyres during the race, at least one of which must be a mandatory dry-weather race tyre specification". Non-compliance = disqualification; if race suspended and not restarted, +30 s instead | 2024 text (rule in force throughout 2022–2025) | [S4 Art. 30.5l] |
| Tyre allocation | Non-sprint event: **13 dry sets** (+ 4 inter, 3 wet in Issue 4 text); sprint event: 12 dry sets. Monza 2024 compounds: **C3 (H), C4 (M), C5 (S)** | 2024 | [S4 Art. 30.2a][S6] |
| Mandatory race sets | Two sets of the mandatory race specification(s) may not be returned before the race | 2024 | [S4 Art. 30.5h)ii] |
| Starting tyre | Free choice for all drivers. The top-10 "start on Q2 tyre" rule (from 2014) was **dropped for 2022** | 2022+ | [S17] |
| Pit lane speed | Default **80 km/h** for the whole event, may be amended by Race Director. Monza 2023 F1 was 80 km/h; 2024 F1 Monza value **UNVERIFIED** (F2/F3 used 60 km/h that weekend) | 2024 | [S4 Art. 34.7][S18] |
| Unsafe release | Race: penalty under Art. 54.3d) | 2024 | [S4 Art. 34.14d] |
| VSC pit entry | Under VSC, "no car may enter the pits ... unless it is for the purpose of changing tyres" | 2024 | [S4 Art. 56.4] |
| Pit entry closed | Race Director may close pit entry for safety; then only essential repairs allowed | 2024 | [S4 Art. 34.15] |
| Red flag | Tyre/wheel change allowed in the pit lane while suspended | 2024 | [S4 Art. 57.4b)vii] |
| Fastest-lap point | 1 point if fastest lap and classified top-10 | **2019–2024**; removed for 2025 | [S4 Art. 6.4][S15] |
| Event mandate: max stint | **Qatar 2023**: max **18 laps** total tyre life per set (safety, sidewall separation) → de facto 3 stops | Qatar 2023 only | [S19] |
| Event mandate: min stops | **Monaco 2025**: at least three sets of tyres → minimum two stops, plus two-compound rule in the dry | Monaco 2025 only | [S20] |

Implication: the model needs an optional per-event `max_stint_laps` and `min_stops`; both are `None` for Monza 2022–2024.

---

## 3. Quantitative reference values

### 3.1 Pit loss (Monza highlighted)

| Quantity | Value | Notes | Source |
|---|---|---|---|
| **Monza pit loss, green** | **20.60 s** | 2018–2019 data, TUM race simulation (pit-lane loss vs. racing through) | [S2 Table 6] |
| **Monza pit loss, VSC** | **15.42 s** | same | [S2] |
| **Monza pit loss, SC** | **10.16 s** | same; authors warn the reduction "cannot simply be halved" in general (Melbourne SC 12.61 vs 17.85 green) | [S2] |
| Monza VSC saving | "nine seconds less costly than a normal pit stop" | Ferrari strategy director I. Rueda, 2022 Italian GP | [S10] |
| Monza 2025 VSC stop | 14.9 s / 15.1 s (Verstappen / Antonelli) | Autosport analysis | [S11] |
| **Monza 2024 pit-lane transit time** | median **24.7 s** over 30 stops; 23 of 30 between 23.8 and 25.7 s; 7 of 30 between 26.3 and 38.9 s (max Hülkenberg 38.9 s) | Official pit stop summary ("Time" = entry-to-exit time in pit lane, not net loss) | [S9] |
| Other circuits (illustrative) | Catalunya 19.04 / 10.03 / 7.88 s; Melbourne 17.85 / 12.95 / 12.61; Suzuka 19.48 / 15.05 / 13.60 (green / VSC / SC) | 2018–2019 | [S2] |
| SC saving, Jeddah 2024 | "around 10 sec" | Mark Hughes | [S14] |

Note: project config currently has `pit_loss_s = 25.0` for Monza. That is closer to pit-lane transit time [S9] than to the literature net loss of 20.6 s [S2]. The difference depends on the definition (whether in-lap/out-lap tyre and traffic effects are included), so it should be checked against the FastF1 measurement.

### 3.2 Stationary time

- Record stop 1.80 s (McLaren, Qatar 2023); fastest 2024 stops 1.90 s (Red Bull China, McLaren Mexico) [S21].
- TUM models stop-time variability as a **team-specific Fisk (log-logistic) distribution**, added to pit loss. Example parameters (shape, loc, scale) from 2014–2019: Mercedes (1.563, −0.046, 0.480), Red Bull (2.045, −0.094, 0.598), Ferrari (2.414, −0.153, 0.737), Williams (2.562, −0.240, 0.966) [S2]. This is a right-skewed distribution, which gives slow-stop tails naturally. It is a possible alternative to the current normal + uniform slow-stop mix in `src/pit_model.py`.
- "Typical 2–3 s" stationary time and slow-stop rate: **not verified from a primary source** in this review. Calibrate from FastF1/official pit summaries.

### 3.3 Safety Car / VSC effects (TUM)

- Lap time under VSC ≈ **140%**, under SC ≈ **160%** of normal; tyre degradation and fuel use reduced to 50% (VSC) / 25% (SC) [S2]. The VSE's "tyre age progress" grows 50% / 75% more slowly under VSC / SC [S1].
- SC count per race (2014–2019): P(0)=0.455, P(1)=0.413, P(2)=0.099, P(≥3)=0.033. SC start lap distribution: lap 1 = 0.364; lap 2–20% = 0.136; 20–40% = 0.136; 40–60% = 0.080; 60–80% = 0.193; 80–100% = 0.091. SC length 2–8 laps, mode 3 laps (0.250) [S2]. These are all-track averages, not Monza-specific.

### 3.4 Monza 2024: predicted vs actual strategy

- Pirelli (Isola, Sat 31 Aug 2024): "a one-stop is almost obligatory here" because of the long pit lane. Quickest: one set C4 + one set C3, stop **laps 20–26**; reversed order (C3 → C4) stop **laps 26–32**; two-stop (1 M + 2 H) "cannot be ruled out" [S5]. A preview quoted by GPblog also listed M→H and H→M one-stops and said a two-stop "is also said to be fast" [S7].
- Race (53 laps), from the official pit summary [S9] and race reports [S8][S22]:
  - Leclerc (winner): one stop, lap 15, then **38 laps on hard**.
  - Sainz: one stop, lap 19.
  - Norris: two stops, laps 14 and 32. Piastri: two stops, laps 16 and 38. Verstappen: two stops, laps 22 and 41.
  - Much of the front of the field two-stopped, against Pirelli's one-stop prediction.
- Lap numbering: F1.com's race report gives Norris's stops as laps 14/33 and Piastri's as 17/39, which is one lap off the pit summary in some cases. Use FastF1 `PitInTime` as the ground truth.

### 3.5 Tyre warm-up / out-lap and undercut magnitude

- No primary source with a general number for out-lap warm-up penalty or undercut gain was found. **UNVERIFIED**; calibrate from data.
- Qualitative: hard tyres can fail to warm up on the out-lap, which kills the undercut (Monaco 2019, Mercedes) [S12][S13].
- Illustrative values from a simulation paper (not Monza): nominal lap 93.1 s, in-lap 104.6 s, out-lap 108.2 s [S16].
- Monza 2025: new tyres gave 0.88–1.23 s/lap of raw gain mid-race (Autosport) [S11].

---

## 4. How published simulators model the pit decision

### 4.1 TUM Virtual Strategy Engineer (Heilmeier et al., 2020) [S1]
- Called **once per lap per driver**. Two neural networks:
  1. **Pit NN** (binary: pit this lap?). Final model: feed-forward network (3 × 64) with one LSTM neuron over 4-lap sequences.
  2. **Compound NN** (only if pitting; soft/medium/hard), 1 hidden layer of 32.
- **Pit NN inputs:** race progress; tyre age progress (scaled down under VSC/SC); position (leader vs pursuer split); relative compound (S/M/H); race track category (1–3); FCY status (5 values: none / starting this lap / active, for SC and VSC); remaining planned pit stops; "tire change of pursuer" (car behind just pitted); "close ahead" (within 1.5 s).
- **Compound NN inputs:** race progress; remaining pit stops; relative compound; track (or category); "fulfilled second compound"; number of available compounds.
- **Data:** 2014–2019, 121 races. Pit laps = **3.1%** of laps (heavy class imbalance) → class weights, large batches, stratified CV, F1 metric. Filtered out wet races, >3 stops, stops after 90% race distance, results outside top 10.
- **Performance:** pit NN F1 ≈ 0.59 (2,048 false positives, 537 missed stops); compound NN accuracy ≈ 0.77.

### 4.2 TUM Monte Carlo race simulation (Heilmeier et al., 2020) [S2]
- Strategy is a **fixed input** (laps and compounds). No in-race adaptation (listed as future work, then solved by the VSE).
- Probabilistic: lap-time noise per driver, start performance, Fisk pit stop durations, accidents/failures → SC/VSC, SC/VSC pit loss tables.

### 4.3 Fieni et al. (ETH, arXiv 2512.21570) [S16]
- RL agent; per-lap action = {no pit, pit→S, pit→M, pit→H} (+ energy allocation).
- State: tyre compound, tyre wear, out-lap flag, compound-change flag, race time, laps remaining, last lap time (+ fuel/battery/mass).
- Two-compound rule: environment forces a change if not satisfied within the last 20 laps. No Safety Car modelled; pit stop deterministic.

### 4.4 Others
- Bekker & Lotz (2009, JORS): discrete-event simulation with pit stops planned up front by the team; no per-lap decision model [S23].
- Boettinger & Klotz (2023): RL pit/refuel agent for GT endurance racing (Nürburgring); "fuel mass and current race position" was the most effective observation [S24]. Not F1-specific.

---

## 5. Recommendations for our simulator

### 5.1 Per-lap decision structure (mirror the VSE: "pit?" then "which compound?")

For each car on each lap `k` (decision made at end of lap = in-lap):

```
if must_pit (max_stint reached, or rule unsatisfied and laps_remaining <= min_laps_to_satisfy):
    pit = True
else:
    logit = b0
          + f_age(age / target_age[compound])          # main term; steep near 1.0
          + w_sc  * sc_deployed_this_lap * (pit_loss_green - pit_loss_sc) / pit_loss_green
          + w_sc_age * sc_active * age_fraction        # older tyre -> more likely to take cheap stop
          + w_cover * rival_ahead_or_behind_pitted_last_lap * (gap < cover_gap_s)
          + w_under * (gap_ahead < undercut_gain_s) * in_window
          - w_traffic * (rejoin_gap_s < clean_air_gap_s)   # would rejoin in traffic
          + w_rule * (second_compound_not_used) * (1 - laps_remaining / total_laps)
          - w_end * (laps_remaining < min_useful_stint)    # no stop near the end
          + w_free * late_free_stop(gap_behind > pit_loss + margin)  # only seasons 2019–2024
          - w_stack * teammate_pitting_this_lap * (gap_to_teammate < stack_gap_s)
    p_pit = sigmoid(logit)
```

- Use a **discrete-time hazard / logistic model** (interpretable, easy to fit on FastF1 with 3% positive class) rather than a NN. The TUM feature set (Section 4.1) is the feature checklist.
- Starting values from literature: Monza `pit_loss_green ≈ 20.6 s`, `pit_loss_sc ≈ 10.2 s` (≈ 0.49 × green), `pit_loss_vsc ≈ 15.4 s` [S2]; `cover_gap_s = 1.5` [S1]; target stop windows M→H laps 20–26 / H→M laps 26–32 [S5].
- `late_free_stop` term: only when simulating 2019–2024 seasons, top-10 cars, last ~3 laps (exact window to be calibrated).

### 5.2 Compound choice rules
1. If second compound not yet used → must pick a different compound from those already used.
2. Pick the compound whose expected life covers `laps_remaining` (one-stop finish) if possible; if not, the softest compound that makes the planned next stop.
3. Late (e.g. under SC near the end) → softer compound.
4. Respect available sets (13 dry sets per weekend, typically 2 H / 1 M / 0 S **new** sets left for top-8 at Monza 2024 [S7]).
5. Start tyre: free choice (2022+); Monza 2024 most of the field started on medium [S8].

### 5.3 What to calibrate from the FastF1 data (other agent)
- Empirical hazard of pitting vs tyre age, per compound (Monza and pooled 2022–2024); stint length distributions per compound → `target_age`, `max_stint`.
- Fraction of cars pitting on SC deployment lap vs. their tyre age at deployment; actual SC/VSC pit loss at Monza vs. the 10.2 / 15.4 s literature values.
- Green pit loss definition and value (20.6 s literature vs 25.0 s config vs 24.7 s pit-lane transit) — decide which quantity the simulator subtracts.
- Stationary time distribution (fit Fisk/log-normal; slow-stop rate) per team.
- Undercut response: P(rival within X s pits within 1–2 laps after the car ahead/behind pits); typical gap at which undercuts are attempted.
- Out-lap and in-lap penalties per compound (warm-up), new-tyre delta on the first 1–3 laps.
- Double-stack frequency and the extra loss for the second car.
- Late free-stop frequency in 2022–2024 (last 5 laps, gap behind > pit loss).
- Number of stops per driver distribution (Monza 2022–2024) for validation.

---

## Sources

- [S1] Heilmeier, A., Thomaser, A., Graf, M., Betz, J. (2020). *Virtual Strategy Engineer: Using Artificial Neural Networks for Making Race Strategy Decisions in Circuit Motorsport.* Applied Sciences 10(21):7805. https://www.mdpi.com/2076-3417/10/21/7805
- [S2] Heilmeier, A., Graf, M., Betz, J., Lienkamp, M. (2020). *Application of Monte Carlo Methods to Consider Probabilistic Effects in a Race Simulation for Circuit Motorsport.* Applied Sciences 10(12):4229. https://www.mdpi.com/2076-3417/10/12/4229/html
- [S3] Heilmeier, A. (2022). *Simulation of Circuit Races for the Objective Evaluation of Race Strategy Decisions* (TUM dissertation). https://mediatum.ub.tum.de/doc/1647512/1647512.pdf (table of contents only seen)
- [S4] FIA (2024). *2024 Formula 1 Sporting Regulations, Issue 4, 13 Feb 2024* (Art. 6.4, 30.2, 30.5, 34.7, 34.14, 34.15, 56.4, 57.4). https://www.fia.com/sites/default/files/fia_2024_formula_1_sporting_regulations_-_issue_4_-_2024-02-13.pdf
- [S5] Pirelli press (31 Aug 2024). *A high-speed thriller* (Italian GP qualifying, Isola strategy note). https://press.pirelli.com/a-high-speed-thriller/
- [S6] Formula1.com. *What tyres will the teams and drivers have for the 2024 Italian Grand Prix?* https://www.formula1.com/en/latest/article/what-tyres-will-the-teams-and-drivers-have-for-the-2024-italian-grand-prix.2oO1jaVl2vB25F16qcFMPH
- [S7] GPblog. *Pirelli on the fastest strategy for the F1 Italian Grand Prix 2024.* https://www.gpblog.com/en/news/pirelli-on-the-fastest-strategy-for-the-f1-italian-grand-prix-2024.html
- [S8] Formula1.com. *Leclerc thrills the Tifosi as he triumphs at Monza...* https://www.formula1.com/en/latest/article/leclerc-thrills-the-tifosi-to-triumph-at-monza-ahead-of-piastri-and-norris.1aiYZF3rWZp2Q9yQtcuvqV
- [S9] Formula1.com. *2024 Italian GP Pit Stop Summary.* https://www.formula1.com/en/results/2024/races/1244/italy/pit-stop-summary
- [S10] GPfans. Ferrari (Iñaki Rueda) on 2022 Italian GP strategy. https://www.gpfans.com/en/f1-news/91661/ferrari-charles-leclerc-strategy
- [S11] Autosport. *Should Ferrari have pitted Hamilton under the VSC at the Italian GP?* (2025). https://www.autosport.com/f1/news/should-ferrari-have-pitted-hamilton-under-the-vsc-at-the-italian-gp/10853535/
- [S12] Formula1.com. *Undercut vs overcut – Why tyre strategy was so finely poised in Monaco...* https://www.formula1.com/en/latest/article/undercut-vs-overcut-why-tyre-strategy-was-so-finely-poised-in-monaco-and-why.1YYMDkEBnFols8bDWtSXiz.1YYMDkEBnFols8bDWtSXiz (seen via search excerpt only)
- [S13] Sky Sports. *Monaco GP: Mercedes explain Lewis Hamilton's lack of pace...* https://www.skysports.com/f1/news/12433/12317702/monaco-gp-mercedes-explain-lewis-hamiltons-lack-of-pace-the-wrong-call-and-valtteri-bottas-pit-stop (seen via search excerpt only)
- [S14] Motor Sport Magazine (Mark Hughes). *F1's pitstop conundrum at 2024 Saudi Arabian GP.* https://www.motorsportmagazine.com/archive/article/may-2024/36/f1s-pitstop-conundrum-at-2024-saudi-arabian-gp
- [S15] Formula1.com. *Fastest lap point to be scrapped in 2025...* https://www.formula1.com/en/latest/article/fastest-lap-point-to-be-scrapped-in-2025-after-latest-fia-world-motor-sport.4pUjDzWnGRN7KVWENLc1BY
- [S16] Fieni, G., Wüthrich, J., Neumann, M.-P., Moradi, M. H., Onder, C. H. *Benchmarking Learning-Based Formula 1 Race Strategies.* arXiv:2512.21570. https://arxiv.org/html/2512.21570
- [S17] Autosport. *F1 regulations update confirms removal of Q2 tyre rule* (2022). https://www.autosport.com/f1/news/f1-regulations-update-confirms-removal-of-q2-tyre-rule/8313153/ ; RaceFans: https://www.racefans.net/2022/02/18/f1s-q3-tyre-rule-which-drivers-claimed-helped-top-teams-is-dropped-for-2022/
- [S18] FIA. *2023 Italian Grand Prix – Infringement – Car 1 – Pit Lane Speeding* (80 km/h). https://www.fia.com/sites/default/files/decision-document/2023%20Italian%20Grand%20Prix%20-%20Infringement%20-%20Car%201%20-%20Pit%20Lane%20Speeding.pdf (seen via search excerpt only)
- [S19] FIA. *FIA Statement – Treatment of tyres for the 2023 Qatar Grand Prix – UPDATE.* https://www.fia.com/news/fia-statement-treatment-tyres-2023-fia-formula-1-qatar-grand-prix ; Motorsport.com: https://www.motorsport.com/f1/news/fia-mandates-maximum-18-lap-stints-in-qatar-gp-due-to-tyre-issues/10530448/ (seen via search excerpts)
- [S20] Formula1.com. *EXPLAINED: What is the new two-stop rule for the Monaco Grand Prix?* https://www.formula1.com/en/latest/article/explained-what-is-the-new-two-stop-rule-for-the-monaco-grand-prix-and-how.1qropbdmR05S3BqgYsHtpE
- [S21] DHL. *Formula One 2024 season concludes* (fastest pit stops). https://group.dhl.com/en/media-relations/press-releases/2024/formula-one-2024-season-concludes.html (seen via search excerpt only)
- [S22] FIA. *F1 – Leclerc wins ahead of McLaren duo as Ferrari's one-stop Monza gamble pays off.* https://www.fia.com/news/f1-leclerc-wins-ahead-mclaren-duo-ferraris-one-stop-monza-gamble-pays (seen via search excerpt only)
- [S23] Bekker, J., Lotz, W. (2009). *Planning Formula One race strategies using discrete-event simulation.* JORS 60(7). DOI 10.1057/palgrave.jors.2602626 (abstract-level only)
- [S24] Boettinger, M., Klotz, D. (2023). *Mastering Nordschleife: A comprehensive race simulation for AI strategy decision-making in motorsports.* arXiv:2306.16088. https://arxiv.org/abs/2306.16088
