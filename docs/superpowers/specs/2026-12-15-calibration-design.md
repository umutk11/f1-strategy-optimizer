# V4 Calibration — Design

Date: 2026-12-15. Status: approved by the PM (the user delegated every decision for this session).

## 1. Goal

Close three measured gaps listed as open in the README (Known limitations, Future improvements) without changing the model families:

1. **Runtime.** The V3 `final` run took 1,897 s for 18,400 races (0.103 s/race, 12 workers) against the 10-minute target.
2. **SC call-lap gain.** `sc_gain` is linear and too steep at a high gain (Monza ≈ 9.5 s): 14.2% of simulated stops come under SC against 10.4% real; on top-quartile call laps 41% of cars stopped against 57% predicted.
3. **Pit-loss consistency.** The simulator feeds `circuits.json` `pit_loss_s` (25.0 s) to the pit decision model, which was fitted on `circuit_pit_lane_s` (24.6 s at Monza).

## 2. Non-goals

New circuits, a pre-race forecast, in-race re-optimisation, a new degradation model, new dependencies, any parameter chosen by a backtest or Monte Carlo outcome.

## 3. Decisions

### 3.1 Runtime (Task 1)

- Profile one race (`cProfile`, serial) and the `final` pipeline; optimise the hot paths (vectorise per-car Python loops, cache per-race constants, avoid DataFrame work inside the lap loop).
- **Behaviour must not change:** for fixed seeds the simulator snapshots, pit log, overtake log and the Monte Carlo table are identical (exact equality on the CSV outputs, or ≤ 1e-9 s if float reassociation is unavoidable — then documented). A regression test pins a hash or a small golden output of one seeded race.
- Target: the `final` run ≤ 600 s with 12 workers; report the paired serial speed-up per race. If the target is missed, report the remaining hot spots.

### 3.2 SC call-lap gain (Task 2)

- Candidates, each **replacing** `sc_gain` in the current saved (V3) feature set; the reference is the V3 model:
  - `sc_gain_log`: log1p(max(gain, 0)) on a call lap;
  - `sc_gain_cap4`, `sc_gain_cap6`: min(max(gain, 0), c) on a call lap, c fixed a priori at 4 s and 6 s (the median SC / VSC call-lap gains are about 7.7 / 4.4 s; caps are not searched);
  - `sc_gain` + `sc_gain_sq` (gain² / 10) as the additive alternative.
- Acceptance rule = the V3 rule (spec 2026-12-10 §7, `rejoin_term_comparison` with `real_reference=True`): the held-out race log-likelihood improves in 5-fold **and** both cross-season splits against V3, **and** the replay stays within real-data noise. If more than one passes, take the one with the largest 5-fold gain; ties within 1 SE go to the simpler term (log1p, then cap, then square).
- If one is adopted: refit and save `config/pit_decision_model.json`, old model files still load, and the 200-race simulator validation reports the SC stop share (target: closer to 10.4% than 14.2%, reported, not tuned). If none passes: record the table, keep `sc_gain`.

### 3.3 Pit-loss consistency (Task 3)

- `circuits.json` gains `pit_model_pit_lane_s`: the dataset's `circuit_pit_lane_s` for the circuit (Monza 24.6). The pit decision model's features (`pit_loss_s`, `green_pit_loss_s`, `stop_pit_loss_s`, the rejoin projection that feeds model terms) read it; a missing key falls back to `pit_loss_s` (old configs keep working).
- The race-time cost of a stop stays `pit_loss_s` (+ stationary draw). The target's reactive policy keeps the physical `pit_loss_s` (it is the optimiser's knowledge of the true cost).
- `monza_2023.pit_loss_s` stays 25.0 s. `docs/backtest.md` already decided this: the race's own measured 23.2 s would tune the backtest to its answer. Only the model-input value (`pit_model_pit_lane_s`, the circuit's dataset value, not the race's) is added.

### 3.4 Validation and docs (Task 4)

Rerun with the final code: simulator validation (200 races), `reaction_stats`, `monte_carlo --mode final --workers 12`, `backtest`. Update README (new "Calibration (V4)" section, Known limitations, Future improvements, test count, runtime), `docs/backtest.md`, regenerated `outputs/`.

## 4. Verification

Full suite 0 failures before every commit; reviewer after each wave; the byte-identical test for Task 1; acceptance tables for Task 2; unit tests for the config fallback and feature routing for Task 3.
