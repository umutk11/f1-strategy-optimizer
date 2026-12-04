# Pit Stop Analysis (2023–2024)

Empirical study of **when and why** teams pit, to give the simulator realistic pit-stop decisions.

- Build the data: `python -m src.pit_data` (downloads into `data/cache/openf1/`, which is git-ignored)
- Reproduce every table below: `python -m src.pit_analysis`

## Data

| Item | Value |
|---|---|
| Source | [OpenF1](https://openf1.org) API (the public F1 live-timing feed) |
| Seasons | 2023 (22 races) and 2024 (24 races), Grand Prix races only, no sprints |
| Lap rows | 51,108 (`data/processed/pit_laps_2023_2024.csv.gz`, 1.6 MB, 16 MB uncompressed) |
| Pit entries | 1,737 (`data/processed/pit_stops_2023_2024.csv`) |
| Real strategy stops | 1,494 (`pitted_this_lap`) |
| Model rows (`usable_for_model`) | 44,460 laps with 1,237 stops (2.8% positive rate) |
| Wet races (intermediates or wets used) | 5: Monaco 2023, Zandvoort 2023, Montreal 2024, Silverstone 2024, Interlagos 2024 |

**Why OpenF1 instead of FastF1.** FastF1 3.9 now needs an F1TV subscription token to read live timing. `livetiming.formula1.com` returns HTTP 401 without one. OpenF1 serves the same timing feed (laps, stints, pit, race control, weather and results) with no login, but **it starts in 2023, so 2022 is missing**. The loader still asks for 2022 and logs that no sessions were found. No new dependency was added: downloads use the standard library `urllib`. `requests` fails here because of a TLS-inspecting proxy, and `urllib` uses the Windows certificate store.

**Check against FastF1 (Monza 2024, cached FastF1 data in `data/raw/`).** 1,008 matching driver-laps. Compound, `TyreLife`, stint, position and lap time match on 100% of laps, and the track status matches too (all green). Pit-in laps match on 1,007 of 1,008. The one miss is TSU's retirement pit entry, which OpenF1 does not record. Our 30 strategy stops are the same 30 green-flag stops used in `src/pit_model.py`.

### Main columns (lap table)

One row per driver per lap. Each row describes the decision "pit at the end of this lap?".

| Column | Meaning |
|---|---|
| `pitted_this_lap` | **Target.** In-lap of a real stop: the car came in, went out on another set, and it was not a red-flag change |
| `next_compound` | Compound after the stop (only on pit laps) |
| `tyre_life`, `stint_lap`, `fresh_tyre` | Laps on the set including pre-race use (same as FastF1 `TyreLife`), laps on the set in this race, and whether the set was new at fitting |
| `track_status` | Worst status during the lap: `red` > `sc` > `vsc` > `yellow` > `green`. `track_status_raw` holds FastF1-style codes, rebuilt from race-control messages |
| `sc_new`, `vsc_new`, `neutral_lap_count` | Neutralisation started on this lap; `neutral_lap_count` is the number of SC/VSC laps in a row up to this one (1 = first lap) |
| `gap_ahead`, `gap_behind`, `car_ahead`, `car_behind` | Race interval at the start of the lap, from lap start times as in `add_gap_ahead`. NaN on lap 1 and when there is no car on the same lap |
| `ahead_pitted_lag1/2`, `behind_pitted_lag1/2` | The car directly ahead or behind at the start of lap N-k pitted at the end of lap N-k |
| `teammate_pitted_last_lap` / `teammate_pitted_this_lap` | Teammate pitted on the previous lap / on the same lap. Same lap = double stack, **known only afterwards, so do not use it as a model feature** |
| `dry_compounds_used` | Distinct dry compounds used so far, including the current set (two-compound rule) |
| `pace_drop_s` | Pace-degradation signal, see below |
| `circuit_pit_lane_s` | Median pit-lane time of green-flag stops at the circuit, used as a crude pit loss |
| `wet_race`, `rain_race`, `wet_lap`, `rainfall` | Wet tyres used in the race / any rain reported / wet tyre or rain on this lap |
| `retirement_pit`, `no_tyre_change`, `red_flag_stop`, `early_stop`, `pit_in_raw` | Pit entries that are not strategy decisions: retirement, drive-through or same set, red-flag change, or a stop on lap 1–2 (likely damage) |
| `usable_for_model` | Dry race, dry compound, no red flag, not an excluded pit entry, not an early stop, tyre data present |

**`pace_drop_s`** is how much slower the driver's last 3 clean laps in this stint are than the best 3-lap average earlier in the same stint. Clean laps are green or local-yellow laps that are not in-laps, out-laps or lap 1. Lap times are first corrected for fuel with the pace model's rule: 3.3 s over the race distance, linear. Only laps before the current lap are used, so the value is known when the pit call is made. It is NaN for the first 3 clean laps of each stint.

### Pit-entry flags

| Flag | Count | Note |
|---|---|---|
| Strategy stops (`pitted_this_lap`) | 1,494 | 1,237 in dry races without lap 1–2 stops |
| `red_flag_stop` | 177 | Free tyre changes (Melbourne 2023 ×3, Monaco 2024, Zandvoort 2023, Mexico 2023, ...) |
| `no_tyre_change` | 109 | Drive-throughs and fields led through the pit lane (for example Spielberg 2023 lap 2) |
| `early_stop` | 60 | Lap 1–2 stops, mostly lap-1 damage. They stay in the stop count but are left out of the model rows |
| `retirement_pit` | 0 | OpenF1 does not record pit entries that are followed by a retirement, so they never become stops |

## 1. Tyre life at pit

Dry races, strategy stops. `tyre_life` includes laps on the set before the race.

| Compound | n | p10 | p25 | median | p75 | p90 |
|---|---|---|---|---|---|---|
| SOFT | 180 | 6 | 9 | **14** | 19 | 24 |
| MEDIUM | 642 | 9 | 12 | **18** | 23 | 30 |
| HARD | 415 | 14 | 18 | **22** | 28 | 34 |

Green-flag stops only give almost the same values: S 14, M 18, H 22.5. Stops under SC/VSC come a little earlier on Medium (p10 9 vs 10).

**First stint vs later stints** (`stint_lap`, laps on the set in this race):

| Compound | First stint median (IQR) | Later stint median (IQR) |
|---|---|---|
| SOFT | 12 (9–14) | 18 (12–24) |
| MEDIUM | 17 (11–23) | 18 (13–23) |
| HARD | **30 (22–37)** | 21 (17–25) |

A Hard start means a long first stint, and an early stop is usually forced (SC, damage, undercut). A Hard used later is the "run to the end" tyre, so its stint length is set by the laps left. Softs used later are short end-of-race or SC sprints, often on used sets.

**Per-circuit median stint laps at a green-flag stop**, (n stops). The simulator's per-circuit tyre-life targets come from this table. Read cells with n < 5 as indications only.

| Circuit | Races | Wet | SOFT | MEDIUM | HARD |
|---|---|---|---|---|---|
| Austin | 2 | 0 | - | 19 (40) | 20 (18) |
| Baku | 2 | 0 | - | 12 (13) | 34 (5) |
| Catalunya | 2 | 0 | 16 (40) | 24 (30) | 22 (14) |
| Hungaroring | 2 | 0 | 9 (7) | 17 (31) | 27 (37) |
| Imola | 1 | 0 | 8 (2) | 22 (17) | 31 (7) |
| Interlagos | 2 | 1 | 22 (20) | 26 (13) | - |
| Jeddah | 2 | 0 | 16 (1) | 15 (13) | 28 (1) |
| Las Vegas | 2 | 0 | 7 (2) | 12 (28) | 19 (22) |
| Lusail | 2 | 0 | 18 (1) | 14 (37) | 18 (18) |
| Melbourne | 2 | 0 | 6 (3) | 9 (16) | 26 (15) |
| Mexico City | 2 | 0 | 11 (1) | 28 (30) | 43 (7) |
| Miami | 2 | 0 | 5 (3) | 17 (20) | 36 (10) |
| Monte Carlo | 2 | 1 | - | 41 (3) | 56 (3) |
| Montreal | 2 | 1 | 10 (1) | 18 (7) | 26 (10) |
| **Monza** | 2 | 0 | - | **15 (32)** | **22 (23)** |
| Sakhir | 2 | 0 | 12 (42) | 10 (1) | 19 (40) |
| Shanghai | 1 | 0 | 9 (5) | 11 (14) | 17 (3) |
| Silverstone | 2 | 1 | 27 (3) | 28 (8) | 7 (1) |
| Singapore | 2 | 0 | 12 (3) | 29 (16) | 34 (7) |
| Spa-Francorchamps | 2 | 0 | 8 (16) | 12 (41) | 18 (12) |
| Spielberg | 2 | 0 | - | 21 (35) | 27 (36) |
| Suzuka | 2 | 0 | 8 (14) | 17 (29) | 16 (23) |
| Yas Marina | 2 | 0 | 25 (1) | 14 (34) | 24 (26) |
| Zandvoort | 2 | 1 | 15 (3) | 28 (17) | 31 (6) |

Monza detail (`tyre_life` at stop, all stops green):

| Season | Medium median (IQR) | Hard median (IQR) |
|---|---|---|
| 2023 | 20 (17–21), n=17 | 24.5 (23–28.5), n=8 |
| 2024 | 15 (12–16), n=15 | 22 (19.5–23.5), n=15 |

The 2024 Medium stint was 5 laps shorter than in 2023, which matches the Medium graining seen in the Monza 2024 EDA. A per-circuit target should therefore have a spread of a few laps, not a fixed value.

Caveat: a stint is counted only when it ends in a stop. Final stints end at the flag and are left out, so very long Hard stints are under-represented.

## 2. Number of stops

Dry-race finishers (n = 718):

| Stops | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| Share | 1.5% | 40.3% | **48.7%** | 8.8% | 0.7% |

The 0-stop cases are red-flag races (Melbourne 2023 and Mexico 2023), where the free red-flag change met the tyre rule.

Share by circuit (%):

| Circuit | 1 stop | 2 stops | 3+ | Circuit | 1 stop | 2 stops | 3+ |
|---|---|---|---|---|---|---|---|
| Austin | 44 | 53 | 3 | Mexico City | 84 | 6 | 3 |
| Baku | 88 | 9 | 3 | Miami | 82 | 18 | 0 |
| Catalunya | 0 | 88 | 12 | Monte Carlo | 62 | 31 | 6 |
| Hungaroring | 3 | 92 | 6 | Montreal | 28 | 72 | 0 |
| Imola | 84 | 11 | 5 | **Monza** | **57** | **41** | 3 |
| Interlagos | 0 | 93 | 7 | Sakhir | 0 | 70 | 30 |
| Jeddah | 89 | 8 | 3 | Shanghai | 18 | 59 | 24 |
| Las Vegas | 23 | 74 | 3 | Silverstone | 71 | 29 | 0 |
| Lusail | 28 | 19 | 53 | Singapore | 79 | 18 | 3 |
| Melbourne | 11 | 54 | 4 (32% 0-stop) | Spa | 19 | 69 | 11 |
| Spielberg | 0 | 77 | 23 | Suzuka | 9 | 78 | 12 |
| Yas Marina | 40 | 57 | 3 | Zandvoort | 70 | 30 | 0 |

Lusail 2023 had a mandatory 18-lap limit per set, which explains its 3-stop share.

## 3. Safety Car and VSC

Share of dry strategy stops: **green 83.8%, SC 9.7%, VSC 3.9%**, yellow 2.6%.

Pit rate per lap:

| Lap state | Laps | Pits | Pit rate |
|---|---|---|---|
| Green | 42,476 | 1,069 | **2.5%** |
| SC newly deployed this lap | 365 | 101 | **27.7%** (×11) |
| SC, later laps | 1,079 | 17 | 1.6% |
| VSC newly deployed this lap | 302 | 41 | **13.6%** (×5.4) |
| VSC, later laps | 238 | 9 | 3.8% |

Pit rate in the first two SC or VSC laps by tyre life. The second lap is included because an SC called after the car passed pit entry can only be used one lap later.

| Tyre life | SC laps 1–2 | VSC laps 1–2 | Green | SC / green | VSC / green |
|---|---|---|---|---|---|
| 1–10 | 5.3% | 1.9% | 0.8% | 6.6× | 2.3× |
| 11–20 | 58.5% | 19.3% | 3.4% | **17×** | 5.8× |
| 21–30 | 62.5% | 17.3% | 4.8% | **13×** | 3.6× |
| 31–40 | 88.2% | 10.0% | 3.4% | **26×** | 3.0× |

- **An SC is the strongest pit trigger in the data.** With more than 10 laps on the tyres, most cars pit in the first two SC laps (58–88%). Cars on fresh tyres mostly stay out.
- After the first SC laps the pit rate falls below the green rate: everyone who wanted the cheap stop has already taken it.
- A VSC is a weaker trigger: it saves less time, and it can end before the car reaches pit entry.

## 4. Reactions to rivals and teammates

Green laps. The baseline is the pit rate on laps without the trigger, weighted to the same compound and tyre-life mix.

| Trigger (previous lap) | Laps | Pit rate | Baseline | Ratio |
|---|---|---|---|---|
| Car **behind** pitted last lap (undercut threat) | 977 | **15.1%** | 2.6% | **5.7×** |
| Car behind (< 3 s) pitted last lap | 470 | 13.6% | 2.5% | 5.6× |
| Car ahead pitted last lap | 1,029 | 8.6% | 2.4% | 3.5× |
| Car ahead (< 3 s) pitted last lap | 615 | 8.9% | 2.7% | 3.4× |
| Car behind pitted 2 laps ago | 997 | 6.4% | 2.5% | 2.6× |
| Car ahead pitted 2 laps ago | 1,045 | 4.2% | 2.3% | 1.8× |
| Teammate pitted last lap | 992 | 13.4% | 2.2% | 6.1× |

"Car behind pitted last lap", by tyre life:

| Tyre life | No trigger | Trigger |
|---|---|---|
| 1–10 | 0.8% | 3.0% |
| 11–20 | 2.9% | 19.4% |
| 21–30 | 4.3% | 24.9% |
| 31–40 | 2.8% | **42.9%** |

- **Covering the undercut is real.** A rival behind pitting raises the next-lap pit probability about 6×, and to 20–40% once the tyres are past ~10 laps. The effect fades by the second lap after the rival's stop.
- Part of the effect is shared timing: cars on the same strategy reach their window together, and the ratio only partly controls for that through tyre life. Treat ×3–6 as an upper bound for a pure reaction.
- Teammates: 8.4% of stops are double stacks (same lap), 11.9% come one lap after the teammate, and 42.8% are within 2 laps of a teammate stop.

## 5. Pit windows (race fraction of the stop)

Dry-race finishers:

| Plan | Stop | n | p10 | p25 | median | p75 | p90 |
|---|---|---|---|---|---|---|---|
| 1-stop | 1 | 273 | 0.19 | 0.29 | **0.39** | 0.51 | 0.62 |
| 2-stop | 1 | 338 | 0.14 | 0.18 | **0.24** | 0.30 | 0.37 |
| 2-stop | 2 | 350 | 0.47 | 0.54 | **0.60** | 0.67 | 0.73 |
| 3-stop | 1 | 56 | 0.11 | 0.15 | 0.19 | 0.22 | 0.31 |
| 3-stop | 2 | 62 | 0.33 | 0.39 | 0.46 | 0.54 | 0.61 |
| 3-stop | 3 | 63 | 0.64 | 0.68 | 0.74 | 0.83 | 0.95 |

The 1-stop window is wide (IQR 0.29–0.51) because it moves with the SC timing and with the compound the car started on. At Monza, the 1-stop cars made their stop at a median race fraction of 0.38 in 2023 and 0.30 in 2024. The 2-stop cars made their first stop at 0.24–0.26.

## 6. Late-race stops

Only **2.3%** of dry stops (28 of 1,237) come in the last 10% of laps:

- 96% are to **Softs**: a fastest-lap attempt, which earned a point in 2023–2024, or a cheap stop.
- 36% had a gap behind larger than the circuit's pit-lane time, or no car behind on the same lap. Only 7% were under SC/VSC.
- 18% were the car's first stop, made late to meet the two-compound rule.

Pit rate per green lap in the last 10% of the race:

| Gap behind vs pit-lane time | In top 10 | Laps | Pits | Pit rate |
|---|---|---|---|---|
| gap ≤ pit loss | yes | 2,087 | 3 | 0.14% |
| gap ≤ pit loss | no | 1,329 | 13 | 1.0% |
| **gap > pit loss (free stop)** | **yes** | 85 | 7 | **8.2%** |
| gap > pit loss | no | 309 | 3 | 1.0% |

Top-10 cars almost never stop late unless the stop is free. With a free stop, about 1 in 12 laps sees a stop for Softs.

## 7. Pace degradation and pitting

Pit rate per green lap by `pace_drop_s`:

| Pace drop | < 0.25 s | 0.25–0.5 | 0.5–1 | 1–2 | > 2 s |
|---|---|---|---|---|---|
| Laps | 11,042 | 4,996 | 8,516 | 8,124 | 1,978 |
| Pit rate | 1.2% | 1.6% | 3.0% | 5.6% | **7.0%** |

By tyre life:

| Tyre life | < 0.25 | 0.25–0.5 | 0.5–1 | 1–2 | > 2 |
|---|---|---|---|---|---|
| 11–20 | 1.7% | 1.6% | 3.4% | 5.5% | 8.3% |
| 21–30 | 0.9% | 1.6% | 2.8% | 6.7% | 8.4% |
| 31–40 | 0.7% | 2.1% | 2.3% | 3.9% | 5.9% |

A drop-off in lap time comes before stops. At the same tyre age, a drop of 1 s or more triples to quintuples the pit rate. It is a weaker signal than an SC or a rival's stop, and it is noisy: traffic also slows laps. In the simulator it can be modelled as a hazard multiplier of about ×2 for 0.5–1 s and ×4 for more than 1 s, relative to less than 0.25 s.

## 8. Two-compound rule

- 97.9% of dry finishers used at least 2 dry compounds. The 15 who did not are almost all **Monaco 2024**. There, the lap-1 red-flag change met the rule, but OpenF1 records only the tyre fitted after the restart, which is a data artefact. The rest are single lap-1 or SC data cases.
- Stops that bring the second compound happen at a median race fraction of 0.30, and only 2% are in the last 25% of the race. Because the rule is easy to meet with the first planned stop, it rarely forces a late stop.
- Cars still on their first compound pit at 7–8% per green lap when 10–40 laps remain, against 3% earlier. A car that has not stopped is "due".

## 9. Pit-lane time by circuit

Median pit-lane time (PitIn → PitOut) of green-flag stops, used as a crude pit loss:

| Circuit | s | Circuit | s | Circuit | s |
|---|---|---|---|---|---|
| Austin | 24.2 | Las Vegas | 21.8 | Monza | **24.6** |
| Baku | 20.6 | Lusail | 28.6 | Sakhir | 24.7 |
| Catalunya | 22.5 | Melbourne | 17.9 | Shanghai | 23.0 |
| Hungaroring | 21.8 | Mexico City | 22.8 | Silverstone | 28.6 |
| Imola | 30.0 | Miami | 22.7 | Singapore | 29.6 |
| Interlagos | 25.3 | Monte Carlo | 24.2 | Spa | 23.0 |
| Jeddah | 22.2 | Montreal | 24.0 | Spielberg | 21.6 |
| Suzuka | 23.3 | Yas Marina | 21.8 | Zandvoort | 21.2 |

Monza's 24.6 s agrees with the 24.98 s pit loss measured in `src/pit_model.py`. OpenF1 has no pit timing for the first six races of 2023, so those races use the circuit's 2024 value.

## Implications for the simulator

Triggers, ranked by evidence. All rates are per lap in dry races.

1. **Tyre age vs circuit target (base hazard).** Green-flag hazard rises with tyre life: Soft 2.4% → 5.8% → 10% per lap over 1–10 / 11–20 / 21–30 laps, Medium 1.1% → 5.2% → 7.4% → 9.2% (31–40), Hard 0.1% → 1.7% → 3.3%. Use the per-circuit median stint table as the centre of a per-compound hazard: almost zero below ~60% of the target, then rising to ~10–15% per lap past it, with an SD of about ±5 laps (IQR) between races. Hard first stints run about 40% longer than later Hard stints.
2. **SC multiplier.** On the first SC lap (or the first two) use a pit probability of about 60% for tyres older than 10 laps (up to ~90% past 30 laps) and about 5% for fresh tyres. That is roughly 13–26× the green hazard. On later SC laps use the green rate or lower. For a **VSC** use about 15–20% for tyres older than 10 laps (×3–6).
3. **Undercut cover.** If the car directly behind pitted last lap, multiply the hazard by about 5× (absolute 20–40% once the tyres are past 10 laps). If the car ahead pitted, use about 3.5×. Both effects halve by the second lap.
4. **Teammate.** About 8% double stacks. If the teammate pitted last lap, use about 6× (shared timing as well as reaction). Do not let both cars pit on the same lap unless a double stack is chosen on purpose.
5. **Pace drop-off.** Hazard ×2 for a fuel-corrected drop of 0.5–1 s and ×4 for more than 1 s.
6. **Stop count prior.** 1-stop 40%, 2-stop 49%, 3-stop 9%, with strong circuit effects. **Monza: 57% 1-stop, 41% 2-stop.** First-stop windows: 1-stop at a median race fraction of 0.39 (IQR 0.29–0.51); 2-stop at 0.24 and 0.60.
7. **Free late stop.** In the last 10% of the race, if the gap behind is larger than the pit loss and the car is in the top 10, give an ~8% per-lap chance of a stop for Softs. Otherwise about 0.1–1%.
8. **Two-compound rule.** This is a hard constraint: force a stop if only one dry compound has been used and the remaining laps are close to a stop's worth. In practice it almost never binds late.

## Caveats

- 2022 is missing because OpenF1 has no 2022 data, and FastF1 live timing needs an F1TV login.
- Retirement pit entries are not in OpenF1. They therefore never become stops, but the last lap of a retiring car may still look like a normal racing lap.
- Track status is rebuilt from race-control messages, and a status counts if it was active at any point during the lap. A late SC call can therefore mark the lap as `sc_new` even when the car had already passed pit entry. This is why the first two SC laps are analysed together here. The pit decision model fits the call lap and the later SC laps apart since Phase 7c (README, Pit Decision Model): per lap, the call lap has 7× the stop rate of the second SC lap.
- In about 300 stints, OpenF1 starts the new stint on the in-lap. Most are in Melbourne, Monaco and Montreal in both seasons, Suzuka 2024 and Interlagos 2023. `expand_stints` moves the start to the pit-out lap, so the in-lap keeps the old tyre. Monza 2024 matches FastF1 on every lap.
- `rain_race` is true for 3 more races (Spa 2023, Interlagos 2023, Catalunya 2024) with light rain but no wet tyres. These races are treated as dry.
- Gaps are race intervals at the line, not distances on the road. Lapped cars are not counted as "behind".
- Reaction ratios mix true reactions with shared strategy timing.
