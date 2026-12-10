# Track position, rejoin traffic and undercut/overcut attempts for every car (V3) — design

Date: 2026-12-10. Status: draft for approval.

## Intent and why

V2 gave the target car a reactive policy, and every car an SC/VSC-aware stop. Rivals still decide from tyre life, SC status and "the car ahead/behind pitted" flags. No car asks where it will rejoin, what traffic it will meet there, or whether stopping now gets it ahead of the car in front. The backtest still recommends Monza's first stop 5–10 laps later than the teams did. `docs/degradation_shape_analysis.md` shows the cause is not the tyre model. Teams stop early for track position and undercut pressure, and the simulator has almost none of that.

The user wants every pit decision, for every car, to weigh:

- the position on track after the stop;
- the traffic at the rejoin point (slower cars, a DRS train), with both its costs and its benefits (a tow, free air);
- deliberate undercut and overcut attempts, and the reactions to them.

The goal is a numerically more realistic race. Visuals are out of scope.

## What exists (V2)

- **Traffic.** The simulator already has a following model (dirty air, approach loss, slipstream), DRS and DRS trains in the pass model (×0.26 odds), and a rejoin cost of about 2.5 s in the 5 laps after an out-lap.
- **Known bias.** Simulated traffic is about 7.7 s per car against ≈3.6 s in the real race. Front-runners are about 6 s too slow (README, Race Simulator limitations).
- **`src/stop_gain.py`.** Gives the per-lap undercut margin, threat, overcut value, neutralised gain, and a rejoin cost against one car only.
- **Pit model data.** Undercut/threat/cover/overcut terms failed the held-out acceptance rule (`docs/stop_gain_model.md`). Only `sc_gain` was adopted.
- **Reaction statistics.** Measured in data and in simulation (`src/reaction_stats.py`):
  - cover 0.245 vs a base rate of 0.057 in the data;
  - weaker in the sims, with the gap slope inverted;
  - undercut success too low at 0–1 s and too high at 3–5 s.

## Goals

1. Traffic costs in the simulator match the real race closely enough that pit decisions built on them are not biased toward avoiding traffic.
2. A rejoin projection for every car on every lap. If it stops now, the projection gives:
   - the projected position;
   - the cars within reach ahead and behind at the rejoin;
   - whether it rejoins into a DRS train;
   - the expected time cost or gain over a short horizon.
3. Every car, rivals included, can attempt an undercut, an overcut or a cover, and can avoid or accept rejoin traffic, based on that projection and its pace.
4. The target's policy uses the same projection, with its thresholds searched by the optimiser.
5. Validation shows realistic numbers: reaction statistics, undercut/overcut success by gap, stop timing and stop counts. The backtest first stop is reported.

## Non-goals

- UI changes beyond keeping the dashboard working.
- New circuits, wet races.
- Team orders.

## Anti-goals

- **Breaking the validated aggregates.** Stop-count shares, first-stop timing, SC/VSC stop shares and the SC call-lap share must stay within the V2 tolerances (stop shares ±3 pts, first-stop quantiles ±0.02, SC/VSC ±1.5 pts, call-lap share ≥ 58%) on the 37-race replay. The full simulator's position metrics (Spearman, position MAE) must not get worse.
- **Tuning to the Monza backtest outcomes.**
- **Hand-picked reaction thresholds for rivals.** Every rival parameter is fitted to data statistics.
- **Information a strategist would not have at that lap.**

## Constraints

- No new dependencies. Common random numbers stay intact: strategist logic consumes no random draws.
- Runtime: the 1000-scenario run with 12 workers stays under 10 minutes (it is about 8 minutes now). Per-race cost may rise by at most about 1.5×.
- Old model files still load.

## Approaches considered

- **A. Data-fitted only.** Add richer features (projected position change, cars in the rejoin window, DRS train at the rejoin) to the logistic pit hazard and keep the acceptance rule. This is honest, but the V2 attempt with similar features failed, and it cannot produce deliberate multi-lap undercut or overcut plays.
- **B. Rule-based strategist for every car.** Each car compares "stop now" against "stay out k more laps" using the rejoin projection, and attempts an undercut or overcut when the projected gain clears a threshold. The thresholds are calibrated to aggregate statistics. This gives realistic behaviour but risks the validated distributions.
- **C. Hybrid (PM's choice).**
  1. Try A first.
  2. If A's features fail the acceptance rule, rivals keep the V2 data hazard as the baseline timing model.
  3. On top of that baseline, a strategist layer (B) adjusts each car's per-lap stop probability from the projected gain. Its strength and thresholds are calibrated to the measured reaction statistics.
  4. The anti-goal table bounds the result.

  Why C: the user wants deliberate undercut and overcut attempts by every car, which A alone cannot deliver. Using the baseline hazard keeps the validated timing distributions as an anchor.

## Design

### 1. Traffic calibration (first)

Find where the simulated traffic excess comes from: about 7.7 s against 3.6 s, and front-runners too slow. Fix it with a data-driven change, for example a following-model or pass-model recalibration validated on held-out races.

The README Race Simulator table defines the metrics, and they must not get worse:

- position Spearman and MAE;
- top-6 bias;
- early passes.

Traffic per car should move toward the real value. The rest of the work depends on the rejoin cost being right.

### 2. Rejoin projection

`project_rejoin(car, state, setup)` is deterministic and uses no random draws. Inputs:

- the start-of-lap gaps;
- the pit loss, including the SC/VSC factor;
- the expected pace of the stopping car and of the cars around its rejoin point;
- the following and DRS-train models.

It returns:

- the projected position after the stop;
- the cars within 1 s and 2.5 s ahead and behind at the rejoin;
- whether it rejoins into a DRS train;
- the expected time lost to traffic, or gained from a tow, over a short horizon;
- the projected position against the car currently directly ahead and behind after both cars' expected stops (the undercut and overcut outcome).

It extends `stop_gain`'s single-car rejoin cost.

### 3. Data features (approach A, tried first)

Candidate pit-hazard terms built from the projection, evaluated with the V2 protocol: race-grouped 5-fold, both cross-season splits, the replay check and the per-feature rule. Examples:

- projected position loss;
- cars in the rejoin window;
- DRS train at the rejoin;
- projected undercut success.

### 4. Strategist layer for every car (approach B, on top of the baseline)

Each lap, each deciding car evaluates three options from the projection and pace: stop now, stop next lap, stay out k laps (k ≤ 3).

It then adjusts its baseline stop probability:

- **Undercut attempt:** raise the probability when stopping now is projected to put it ahead of the car directly ahead after that car's expected stop.
- **Cover:** raise it when the car behind has just stopped and threatens to come out ahead.
- **Overcut / stay out:** lower it when staying out keeps clean air or gains on a car that has just stopped.
- **Traffic avoidance:** lower it when stopping now rejoins into slower traffic or a DRS train, and raise it when a gap opens.

The adjustment is a small set of calibrated parameters, such as logit shifts per projected-gain unit. They are fitted to statistics measured in the 2023–2024 data:

- cover rate and base rate by gap;
- undercut attempt rate and success by gap;
- overcut attempt rate and success;
- first-stop timing.

### 5. Target policy

The V2 policy gains rules that use the same projection: undercut attempt, traffic avoidance and position-based cover. The optimiser searches their thresholds, and the gains are reported on fresh seeds.

### 6. Validation

- Anti-goal table: 37-race replay and Monza full simulator.
- Reaction statistics, data against simulator, by gap bin: cover, undercut attempts and success, overcut attempts and success.
- Traffic per car, rejoin cost, position metrics.
- Backtest: real-plan rank and first-stop error, reported but not fitted.

### 7. Decisions after the builder check (PM's calls, 2026-12-10)

- **Anti-goal reference.** The real data, not V2, is the reference. A replay-check row may move toward the real value freely. It fails only if it ends up further from the real value than V2 is by more than the V2 tolerance (stop shares 3 pts, first-stop quantiles 0.02, SC/VSC 1.5 pts). The SC call-lap share must stay ≥ 58%. Full-simulator position metrics (Spearman, position MAE) must not get worse than V2 by more than their 200-race noise.
- **Fallback.** If the calibrated strategist breaks the anti-goal, refit it with the anti-goal rows as constraints, which lowers its strength. If even the constrained fit cannot pass, ship the layer switched off by default, with the measurements reported. The target's projection-based rules ship either way.
- **Calibration targets and environment.**
  - Fit the strategist parameters on the 37-race held-out replay (`pit_decision.simulate_driver` with real gaps and real neighbour states). Decision statistics can be measured there: cover rate vs base rate by gap, undercut/overcut attempt rate by gap, first-stop timing, stop counts.
  - Use the same race-grouped folds and pooled 2023–2024 data as the pit model.
  - Monza is never a target.
  - Interaction outcomes (undercut/overcut success, positions) cannot be measured in the replay. They are reported for the Monza full simulator against the pooled data and the small Monza sample, and they are not fitted.
- **Traffic calibration.** It is not a hard gate. The target is the best held-out fit that leaves the README position metrics no worse, measured first on its own and then again after the strategist layer, since stops change traffic. It is fitted on the battle dataset (all races, race-grouped CV), as in Phases 6b–6d. The 3.6 s Monza figure is a check, not a fit target. If no data-driven change helps, record that and continue.
- **A and B together.** If approach-A terms pass the rule, they enter the baseline hazard. The strategist is then calibrated on top of the baseline that includes them, so the calibration targets the remaining gap to the statistics and nothing is counted twice. The strategist's unique role is multi-lap plays: stop now vs stay out k laps.
- **Runtime.** The binding limit is the 1000-scenario run under 10 minutes with 12 workers. That is a per-race budget of about 1.25× today's cost. The projection runs only for cars inside their pit window (the stint limits allow a stop), vectorised over cars.

## Left to the builder

- Horizon length.
- Exact feature forms.
- Calibration method for the strategist parameters (for example simulated method of moments).
- Module layout.
- Option grid for the target.
- Order of work, except that traffic calibration comes first and the anti-goal check comes before the optimiser work.
