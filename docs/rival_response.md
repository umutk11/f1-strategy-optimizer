# Reactive rivals (V14)

`src/rival_response.py` asks a game-theory question about the recommended plan: does LEC's plan still hold when the cars around him answer it the way strategists would? In the default model every other car's stop comes from the data-fitted pit decision model (`src/pit_decision.py`). That model reacts to rival stops only on average, through its "car ahead / behind pitted last lap" terms. The V3 strategist layer for the rivals (`src/strategist.py`) is fitted but ships off, and the stop-gain cover and undercut terms failed the pit model's acceptance rule (`docs/stop_gain_model.md`). This module is an **optional scenario mode** for a robustness check. It is not a change to the default model: `simulate_race`, the optimiser and the Monte Carlo run never call it, the golden hashes are unchanged, and no core file was edited.

Run: `python -m src.rival_response --driver LEC --workers 3` (options `--scenarios`, `--grid-scenarios`, `--seed`). It writes `outputs/rival_response_LEC.csv`.

## Design

The module runs its own lap loop from the simulator's existing steps: `start_race`, `lap_before_stops`, `run_stops` (the data-model decisions and the target's plan), then the rival rules, then `lap_after_stops`. After the data model has decided each green lap, every **direct rival** may override its own decision. A direct rival is a car that is running, is not forced, is on LEC's lap and is within `window_s` of him at the start of the lap (default: the circuit's 25 s pit loss), using the pit dataset's start-of-lap convention. It must also still owe its compound change and have run the circuit's minimum stint.

| rule | who | fires when | effect |
|---|---|---|---|
| cover | a rival ahead of LEC | LEC stopped last lap, and on that lap LEC's undercut threat on the rival (`stop_gain` `undercut_threat_behind_s`, with LEC as the car behind on his real new set) was above `cover` | the rival stops now |
| overcut | a rival behind LEC | LEC stops now, the rival's data model stops it on the same lap, and the overcut value (stay out one lap, then stop) is above `overcut` | the rival stays out and stops next lap on the same set |
| undercut | a rival behind LEC | LEC still owes his stop and does not stop now, and the rival's undercut margin on LEC (the rival stops now, LEC next lap) is above `undercut` | the rival stops now |

The projections are the stop gain's expected values (`src/stop_gain.py`) for the (rival, LEC) pair. They use the physical pit loss (what a strategist knows) and the one-car rejoin cost, and they draw no random numbers. A stop made by a rule draws its compound (`pit_decision.choose_compound`) and its pit loss from the rival's own stop stream (`CarStreams.stop_rng`), the same stream its data-model stop would use. The common random numbers therefore hold: a seed gives the same SC/VSC periods, pace deviations and per-car streams in every mode. With the rules off, a race is exactly `simulate_race`'s race (tested).

Modes in the study:

- `data`: the default model, with no rule.
- `cover`: the cover rule only, threshold 0 s.
- `reactive`: cover 0, overcut 0 and undercut 0 s. Each rival reacts when the projection says the reaction pays.
- `aggressive`: cover −3, overcut −1 and undercut −1 s. These are risk-averse strategists who also react when the projection says they are within a few seconds of it paying, which is about the projection's own error.

## Study

The study runs on the current main model (a44845e: the V14 §2 pass term and the refitted pit model), which is also the final V14 model: later commits added no core change, so the study was not rerun after the final V14 outputs (2026-12-30). It uses fresh seeds from 30 000, which neither the search (0 …) nor the fresh-seed check (10 000 …) used. All gaps are paired on common seeds and given with their SE. Time is LEC's race time, so negative means LEC is faster.

1. **Plans.** The top 8 policies of `outputs/mc_table_LEC_1000.csv` as it was then (the V13 final run; the V14 rerun's top 5 are `M-H_p22`–`p26~w0n0`, the same rank 1) plus rank 1's fixed base plan `M-H_p26`, in all 4 modes, 1000 races each (36 000 races).
2. **Best response.** One-stop M-H plans with the first stop on laps 14, 16, … 34, each fixed and with the SC rule (`~w0n0`), against the `data`, `reactive` and `aggressive` rivals, 400 races each (26 400 races). LEC re-optimises against the reactive rivals. The rivals' rules are fixed responses, not strategies that are optimised in turn, so one best-response step is the whole iteration.

Runtime: 62 400 races, about 45 minutes of compute on 3 workers (about 0.13 s of CPU per race). The stored run's wall clock is 52 350 s because the machine was paused overnight during the run.

### How often the rules fire (per race)

| plan | cover (reactive / aggressive) | undercut (reactive / aggressive) | overcut hold |
|---|---|---|---|
| `M-H_p26~w0n0` (rank 1) | 0.015 / 0.022 | 0.17 / 0.50 | 0 |
| `M-H_p20~w0n0` | 0.12 / 0.23 | 0.15 / 0.46 | 0 |
| `M-H_p16~w0n0` | 0.27 / 0.58 | 0.11 / 0.36 | 0 |
| `M-H_p14~w0n0` | 0.35 / 0.83 | 0.08 / 0.30 | 0 |

The overcut rule never fired in 62 400 races. It needs a direct rival behind LEC whose data model stops it on the same lap as LEC, and an overcut that pays. At Monza a fresh set beats an old one over the stop gain's 3-lap horizon, so the overcut value is negative in almost every case. Covers are rare against the late plan because by lap 26 most direct rivals have already stopped. Undercut attempts are the rule that fires most, about once every 6 races in `reactive` and every 2 races in `aggressive`.

### LEC's recommended plans against reactive rivals (1000 races each)

Change of each plan's race time against the data-model rivals (same plan, same seeds):

| plan | `cover` | `reactive` | `aggressive` |
|---|---|---|---|
| `M-H_p26~w0n0` (rank 1 of the stored search) | +0.005 s (SE 0.008) | **−0.116 s (SE 0.056)** | −0.154 s (SE 0.076) |
| `M-H_p25~w2c0n0a0t1` | +0.020 (0.032) | −0.008 (0.053) | −0.020 (0.084) |
| `M-H_p25~w0n0` | −0.007 (0.021) | −0.063 (0.047) | −0.082 (0.074) |
| `M-H_p26` (fixed, no SC rule) | +0.005 (0.008) | −0.141 (0.063) | −0.144 (0.093) |

Ranking within each mode (score = mean time + 0.5 × the SD of the time vs the field, as in the optimiser):

- `data`: `M-H_p25~w2c0n0a0t1` first, `M-H_p26~w0n0` sixth. The top 8 are within 0.15 s (gap SE about 0.09 s), a statistical tie as in the search.
- `reactive` and `aggressive`: `M-H_p26~w0n0` is first. The next policies are within 0.03 s (SE about 0.09).
- In every mode the SC/VSC rule is worth the same: the fixed `M-H_p26` loses 2.50–2.53 s (SE 0.26–0.27) to `M-H_p26~w0n0`.

LEC's win share with rank 1 goes from 44.3% (`data`) to 46.5% (`reactive`) and 49.2% (`aggressive`). His mean position goes from 1.89 to 1.87 and 1.82.

### Best response (one-stop grid, 400 races each)

Change of each plan's race time against the data-model rivals:

| first stop | fixed: reactive / aggressive | with the SC rule: reactive / aggressive |
|---|---|---|
| lap 14 | +0.45 (0.16) / +1.43 (0.23) | +0.45 (0.16) / +1.43 (0.23) |
| lap 16 | +0.21 (0.12) / +0.89 (0.18) | +0.20 (0.12) / +0.89 (0.18) |
| lap 18 | +0.31 (0.10) / +0.71 (0.15) | +0.31 (0.10) / +0.68 (0.15) |
| lap 20 | +0.22 (0.10) / +0.42 (0.14) | +0.19 (0.10) / +0.38 (0.14) |
| lap 22 | +0.11 (0.08) / +0.29 (0.15) | +0.09 (0.08) / +0.27 (0.14) |
| lap 24 | +0.07 (0.08) / +0.23 (0.14) | +0.09 (0.08) / +0.24 (0.13) |
| lap 26 | −0.23 (0.09) / −0.31 (0.13) | −0.22 (0.09) / −0.29 (0.13) |
| lap 28 | −0.03 (0.06) / −0.01 (0.12) | −0.05 (0.07) / −0.04 (0.12) |
| lap 30 | −0.15 (0.06) / −0.21 (0.13) | −0.16 (0.07) / −0.24 (0.11) |

Best plan in each mode (by score): `M-H_p28~w0n0` in all three, with `M-H_p26~w0n0` second. The gap from `M-H_p26~w0n0` to it is +0.14 s (SE 0.16) in `data`, −0.03 s (0.14) in `reactive` and −0.11 s (0.15) in `aggressive`, a tie in each case. Laps 28–34 are past the search's Medium bound (26 laps, the longest Medium stint observed), so the search would not offer them. They are in the grid only to show the shape of the curve. Within the bound, the best response is `M-H_p26~w0n0` in all three modes.

## Findings

- **Reactive rivals do not change the call.** The recommended plan stays a one-stop M → H that waits for an SC/VSC up to the Medium bound (lap 26). The SC rule is worth the same 2.5 s whatever the rivals do. The differences between the top policies stay within noise.
- **They make the late plan slightly better.** Against `reactive` rivals, `M-H_p26~w0n0` gains 0.12 s (SE 0.06) and LEC wins 2 points more often. The gain most likely comes from the undercut attempts, the rule that fires against this plan: a rival that stops early to undercut LEC runs a longer stint on its second set, and with Monza's low degradation the stop gain's 3-lap undercut margin overstates what the early stop is worth over the whole race. This mechanism is inferred from the fire rates and was not measured separately.
- **They punish early stops.** An early stop now gets covered (a lap-14 stop draws 0.35 covers per race in `reactive` and 0.83 in `aggressive`), so the undercut it was aiming for is taken away. The lap-14 plan loses 0.45 s (SE 0.16) and 1.43 s (SE 0.23). The penalty shrinks with the stop lap and turns into a small gain from lap 26 on. Reactive rivals therefore push the best response later, not earlier, and they **widen** the gap between the recommendation and LEC's real lap-15 stop. The rivals' behaviour does not explain the gap between the team's stop and the recommended one (README Known limitations, "late first stop").
- **The overcut rule never fires at Monza.** On a track with low degradation, a fresh set is worth more than the clear air of staying out.

## Limitations

- The rules use the stop gain's expected values for the pair: a 3-lap horizon and one-car rejoin cost. The V3 multi-car rejoin projection is not used.
- Only LEC's rivals react, and only to LEC. The rivals do not react to each other, and their own plans are not optimised. This is a best response to fixed reaction rules, not an equilibrium.
- A rule moves only a stop the rival still owes before its compound change. Second stops are left to the data model.
- The candidate list comes from the stored 1000-scenario table of the V13 model. The races themselves run on the current model. The V14 table has the same rank 1 (`M-H_p26~w0n0`), and its other top policies are the SC/VSC rule on laps 22–25; the study's one-stop grid has that rule on laps 22 and 24.
- The mode is not wired into the dashboard, and it is not wired into the live-strategy work, which lives on another branch.
