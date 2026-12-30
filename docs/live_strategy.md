# In-race re-optimisation (V14)

`src/live_strategy.py` runs a new strategy search for the target from a decision lap L. The question it answers: when something happens on lap L, does a new search beat simply continuing the pre-race plan, with that plan's own reactions? The pre-race plan is LEC's stored final recommendation, `M-H_p26~w0n0`: Medium to lap 26, then Hard, plus the SC/VSC call-lap rule.

## What a live call is

- **Decision point.** The end of lap L, before that lap's stops. A plan may therefore stop on lap L itself, which is the classic stop on the lap the SC is called.
- **Events.**
  - `sc` / `vsc`: an SC or VSC is called on lap L. Its length is drawn per race from the circuit's duration model, or fixed with `--sc-laps`.
  - `rival`: a rival stops at the end of lap L for `--rival-compound`. It is forced onto that single stop from the start, so it never stops earlier.
  - `pace`: from lap L + 1 the target's clean-air lap changes by `--pace-delta` s/lap and by `--degradation-delta` s per lap of tyre life, i.e. tyres that wear faster than modelled. The degradation term applies to every set the target runs after L, not only the current one, and counts the set's whole age: at +0.15 a Medium that is 13 laps old is 1.95 s slower from lap L + 1 on, and a new Hard fitted later loses 0.15 s more with each lap it ages.
  - `none`: a control case with no event.
- **Race state.** Seed s is the optimiser's race of seed s (same pace draws and car streams) with the event imposed. Nothing is neutralised before the event. The seed's own SC/VSC periods are kept only after it: from the first lap after L, or from the event's restart lap for an SC/VSC event. So the state at L (gaps, the rivals' stops) differs between seeds. The plan found is the best single decision given what is known at L (the lap, the event, the stops made and the tyres), averaged over the races that could have led there. It is not a forecast for one exact frozen state.
- **Candidates** (`live_candidates`). Every full-race plan that keeps the pre-race plan's stops before L and adds 0 to 2 stops at or after L:
  - The current set ends within its max age, and at least `sc_stop_min_laps` (7) laps after it was fitted. Its green minimum is waived, because cutting a stint short is the point of a live call.
  - Every later stint stays within the stint bounds.
  - Two dry compounds over the race, at most 3 stops.
  - The next stop is searched on every lap. Later stops use the optimiser's 3-lap grid.
  - After the second stage, the best three plans also run as reactive policies (the full `POLICY_GRID`), as in the pre-race search.
- **Fair comparison.** Every candidate on a seed shares the laps up to L and the laps before its first different decision (`race_simulator.run_riders`, the prefix sharing of `simulate_group`). Plans are therefore paired on common random numbers. A candidate's row is the same whether it is raced alone or with the others (tested).
  - Before L every candidate makes the pre-race plan's stops (`LiveRider`). A reactive candidate still computes its features there, so its cover rule has the last lap's threat.
- **Search and check.**
  - The search is the optimiser's staged search (`optimizer.search`: successive halving and the policy stage).
  - The best plan is then raced against the pre-race plan on fresh seeds (seed + 10,000 onwards) that took no part in choosing it. Gains are paired race-time differences with their SE.
  - A plan whose score ties the pre-race plan's (it races identically on every seed) does not replace it.
  - The pre-race plan's own reactions are also measured against its base plan run as fixed, on the same fresh seeds: this is what the pre-race rules already capture.
- **Lap 0.** With no event, the live race of a seed is exactly the optimiser's race: the rows equal `optimizer.evaluate_group` for fixed plans and reactive policies (tested). A lap-0 live search is still not the pre-race search, because its candidate set differs: the next stop is searched on every lap, there is no refine or sweep stage, and the first stint's minimum is 7 laps. Given `optimise`'s candidate list and stages it would rank the same way.

```
python -m src.live_strategy --driver LEC --at-lap 20 --event sc --workers 4          # writes outputs/live_LEC_sc_L20.csv
python -m src.live_strategy --at-lap 18 --event rival --rival PIA
python -m src.live_strategy --at-lap 12 --event pace --degradation-delta 0.15
python -m src.live_strategy --study --scenarios 200 --workers 4                      # writes outputs/live_study_LEC.csv
```

**Runtime.** At 100 scenarios plus 100 fresh, an SC on lap 20 is 5,070 races in 57 s with 3 workers on a machine shared with other runs (29 s with 4 workers on the earlier model, a quieter machine). Rerun on the final V14 model with the final V14 pre-race table (2026-12-30): 25 s for the search with 8 workers on an idle machine (27 s wall with the setup), and `outputs/live_LEC_sc_L20.csv` comes out byte-identical. In the study (200 + 200 scenarios, 3 workers, shared machine) a case took 41–134 s, 5,240–9,730 races, 20 minutes in all. An early decision lap has the most candidates (215 at lap 10) and is the slowest. The dashboard's Live call tab defaults to 40 scenarios, roughly 15–40 s.

## Study: when does re-optimising pay?

Setup: LEC, pre-race plan `M-H_p26~w0n0`, 200 search seeds and 200 fresh seeds per case. The study was rerun on the model of main `a44845e` (V14 pass terms, rejoin projection on the measured scale, refitted pit model); the pre-race plan is the stored V13 final run's rank 1. The model has not changed since (`711b14a` added only this module and `src/rival_response.py`), and the final V14 1000-scenario run on that model keeps `M-H_p26~w0n0` as rank 1, so the study stands as it is on the final V14 model; it was not rerun.

- **Gain**: the race time saved by the best plan over continuing the pre-race plan, on the fresh seeds (> 0: re-optimising is faster).
- **Rules worth**: the pre-race plan's reactions against its base plan run as fixed, on the same fresh seeds.
- **Stops on L**: the share of fresh races in which the plan stops at the end of lap L (pre-race plan / best plan).

| Case | Best plan from lap L | Gain (s) | SE | Places | Rules worth (s) | Stops on L |
|---|---|---|---|---|---|---|
| SC lap 10 | M-H-H_p10-36~w2c0u0sn0: Hard now, Hard again on lap 36 | **+4.30** | 0.86 | +0.58 | +1.8 | 0% / 100% |
| SC lap 15 | keep the plan | 0 | – | 0 | **+22.7** (0.96) | 100% / 100% |
| SC lap 20 | keep the plan | 0 | – | 0 | **+29.5** (0.90) | 100% / 100% |
| SC lap 25 | keep the plan | 0 | – | 0 | +4.1 (0.45) | 100% / 100% |
| SC lap 30 (after the stop) | keep the plan, no second stop | 0 | – | 0 | 0 | 0% / 0% |
| VSC lap 20 | M-H_p25~w2c0n0a0 | +0.27 | 0.14 | −0.02 | +3.7 | 48% / 48% |
| PIA stops lap 18 | M-H_p25~w2c0n0a0t1 | +0.39 | 0.21 | +0.03 | +1.7 | 0% / 0% |
| NOR stops lap 20 | M-H_p25~w0n0 | +0.22 | 0.20 | +0.03 | +0.8 | 0% / 0% |
| Pace +0.5 s/lap from lap 21 | M-H_p25~w2c0u0sn0 | +0.12 | 0.21 | +0.11 | +0.7 | 0% / 0% |
| Degradation +0.05 s/lap² from lap 13 | M-H_p25~w0n0 | −0.15 | 0.19 | +0.05 | +2.5 | 0% / 0% |
| Degradation +0.15 s/lap² from lap 13 | M-H-H_p17-36~w0n2: two stops | **+14.04** | 0.76 | **+2.13** | +0.5 | 0% / 0% |
| No event, lap 20 (control) | M-H_p25~w2c0n0a0t1 | +0.35 | 0.23 | +0.02 | +0.7 | 0% / 0% |
| SC lap 15, fixed pre-race plan M-H_p26 | M-H_p15: stop now | **+22.75** | 0.96 | +3.64 | – | 0% / 100% |
| SC lap 20, fixed pre-race plan M-H_p26 | M-H_p20: stop now | **+29.49** | 0.90 | +5.56 | – | 0% / 100% |

### Findings

- **The pre-race reactive policy already captures the SC call in most of the window.**
  - For an SC on laps 15–25, the plan's call-lap rule stops under the SC in every race. That is worth 22.7 s (lap 15) and 29.5 s (lap 20) over the fixed plan, and a new search finds nothing better.
  - For a fixed pre-race plan, re-optimising gains exactly what the rule gains (22.75 and 29.49 s): the same stop, found live instead of pre-planned.
  - At lap 25 the plan is a lap from its stop anyway, so the rule is worth only 4.1 s.
  - After the stop (lap 30), a second stop under the SC does not pay.
- **Where re-optimising adds value: an SC too early for the plan's rule.**
  - On lap 10 a single stop cannot reach the flag: Hard from lap 10 is 43 laps, over the 41-lap maximum. The rule therefore stays out.
  - The live search switches to two stops: Hard now, Hard again on lap 36. That is +4.3 s (SE 0.9) and about half a place on fresh seeds; the in-sample gain is +5.0 s.
- **Tyres that fall away are the other clear case.**
  - At +0.15 s per lap of tyre life from lap 13 (every set the car runs from there), the search moves to two stops, M-H-H on laps 17 and 36: +14.0 s (SE 0.8), +2.1 places.
  - At +0.05 the one-stop holds. The best plan is lap 25 instead of 26, −0.15 s (SE 0.19) on fresh seeds, which is noise.
  - The pre-race rules cannot react to wear: no rule reads the target's own pace drop.
- **Rival stops and a uniform pace loss: no call to make.**
  - PIA stopping on lap 18 and NOR on lap 20 give +0.39 and +0.22 s, both within two SEs. Covering does not pay at Monza in this model: neither the plan nor the best plan stops on the rival's lap.
  - A 0.5 s/lap slower car gives +0.12 s (SE 0.21). A uniform pace loss hardly moves the stop.
  - The VSC on lap 20 gives +0.27 s (SE 0.14), at the edge of two SEs and without a place gained. The plan's rule stops under the VSC in 48% of races, when its plan-aware gain is positive.
- **The control case bounds the noise.** With no event at lap 20, the best of 57 plans plus their policies is +0.33 s in sample and +0.35 s (SE 0.23) on fresh seeds: a stop on lap 25 instead of 26, the pre-race run's own near tie. Most of the small gains above are this same lap-25 move. A fresh-seed gain under about 0.5 s (two SEs) means "no change".

**In short.** Re-optimising mid-race matters when the event makes the pre-race plan's structure wrong: an SC before a one-stop can reach the flag, or tyres that wear much faster than modelled. For the SC on laps 15–25 it matters only for a fixed plan; the stored reactive policy already makes that call. It does not pay for rival stops or a uniform pace loss.

## Limits

- **Average over race states.** The state at L is averaged over the races that lead to it with no neutralisation before L. A real pit wall decides from one exact state. That would need a resample of every stream after L (pace noise, pit draws, traffic), which the simulator does not expose.
- **The rival does not react.** The rival is forced onto a single stop from the start.
- **Rival policies.** The other cars' stop decisions after L are the pit model's. They do not re-optimise ("rivals that optimise their own plans" is still open).
- **Coarse later stops.** Later stops use a 3-lap grid, and the gains are those of the plan found on 200 seeds. The keep-the-plan cases run the Medium to lap 25–26, past the oldest Medium in the race data (21 laps), as the pre-race plan does: the tyre model is extrapolated there (`docs/pit_window.md`).
- **Pace events.** A pace event changes only the target's clean-air lap. The model's expected pace, which the pit features read, does not know about it.
