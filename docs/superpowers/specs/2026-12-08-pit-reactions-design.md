# Undercut, overcut, cover and reactions (V2) — design

Date: 2026-12-08. Status: draft for approval (builder check done; decisions in section 7).

## Intent and why

Today every car's pit stop comes from a per-lap logistic hazard (`src/pit_decision.py`). Its rival terms only say "the car behind / ahead pitted one or two laps ago" (odds ×2.7 / ×1.4). They do not know whether that stop is a real threat (gap, tyre age, pace). The target car in the optimiser runs a plan fixed before the start and never reacts (`race_simulator.choose_stops`: forced cars skip `decide_pit`). A fresh tyre only gains through the linear degradation term; the cold out-lap sits inside a fixed pit loss.

The user wants:

1. pit decisions of **every car** to depend on the situation on track and on pace (undercut, overcut, cover, and the reaction to them);
2. a **numerically more realistic race simulation** (statistics, not visuals);
3. optimiser recommendations closer to what teams do. The backtest (`docs/backtest.md`) shows the optimiser recommends stopping 5–12 laps later than the teams did, with no undercut or cover logic.

## Goals

- Measure from the 2023–2024 data what a fresh set is worth (out-lap, first laps on new tyres) and put it in the lap-time model if it predicts held-out laps better.
- Compute, each lap and for each car, the expected time/position gain of stopping now against the cars around it (the "stop gain"), from the models the simulator already has.
- Let the pit decision model use the stop gain (undercut opportunity, undercut threat from behind, overcut) as data-fitted features, so how strongly teams react is measured, not hand-set.
- Give the optimiser's target car a reactive policy: a base plan plus reaction rules (cover, undercut, stay out), searched like today's candidates.
- Validate against new reaction statistics measured in the data.

## Non-goals

- In-race recommendation UI or any dashboard change beyond what is needed to keep it working.
- Visual changes.
- New circuits, wet races, red-flag tyre rules.

## Anti-goals (failure even if it "works")

- The validated aggregate behaviour gets worse: 1/2/3-stop shares, first-stop timing, stops under SC/VSC, SC call-lap share (the "Simulation check" table in the README Pit Decision Model section) must stay within the real values' noise on held-out races.
- Tuning to the backtest races: Monza 2023/2024 outcomes are evaluation only, never fitted.
- Hand-picked thresholds for how often cars react. Reaction strength comes from the data; only the target's policy parameters are searched by the optimiser.
- Using information a strategist would not have at that lap (future draws, other cars' future decisions).

## Constraints

- Python, existing stack, no new dependencies.
- Same validation protocol as today: race-grouped 5-fold CV, cross-season (2023 → 2024 and back), held-out race log-likelihood with the race tyre life integrated out. A feature is kept only if it improves held-out scores (the rule the project has used since Phase 5).
- Common random numbers must keep working (per-car streams); the target's reactions must not consume rivals' random draws.
- Runtime: a race is ~0.02–0.1 s now. Budget: at most ~2× slower per race; the 1000-scenario run must stay under the README's 10-minute target with the process pool.
- The old pit model file must still load (as `test_model_with_the_pooled_phase_7b_terms_still_predicts` does today), so old and new can be compared.
- Results of Phases 8–11 (optimiser tables, Monte Carlo, backtest, README numbers) will change. That is intended; they are regenerated and the README updated.

## Approaches considered

- **A. Add raw situation features to the hazard model** (gap behind, tyre age difference, pace difference). Simple and data-driven, but Phase 5 already tried gap-filtered rival terms and they did not improve CV, and the target car still would not react.
- **B. Rule-based strategist for every car**: each car computes the gain of stopping and stops above a threshold calibrated to the data. Mechanistic undercuts and covers, but the calibration is hard and it risks breaking the validated stop distributions.
- **C. Hybrid (chosen by the user).** The stop gain from B is computed physically each lap and enters the logistic model as features fitted on data (A's method). The target gets a reactive policy searched by the optimiser. Reason: keeps the validated statistics, ties decisions to the situation on track, and lets the data set the reaction strength. A raw gap failed before because it does not say whether a stop is a threat; the stop gain combines gap, pit loss, tyre age and pace into the quantity a strategist actually looks at.

## Design (decided)

### 1. Fresh-tyre model (measure first)

From the 2023–2024 dry laps, measure per compound the lap-time effect of a new set for the first laps after a stop (warm-up on the out-lap, the new-tyre peak afterwards) against the pace model's prediction, and the in/out-lap split of the pit loss. Add a `fresh_tyre_delta(compound, laps_on_set)` term to the lap-time model only if it lowers the held-out lap error (rolling-origin, as in `pace_validation`); otherwise document that the linear model already covers it.

### 2. Stop gain

A function that, at the end of lap L for car i, uses only what is known then (current gaps, tyre ages, compounds, the pace model's expected lap times, pit loss incl. the SC/VSC factor, the traffic/following model for the rejoin) and returns expected values over a short horizon:

- **undercut opportunity**: time gained on the car directly ahead if i stops now and that car stops next lap (or k laps later);
- **undercut threat**: time the car directly behind would gain on i if it stopped now and i a lap later;
- **overcut / stay-out value**: time gained by staying out while the car ahead stops (clean air vs its out-lap);
- **rejoin cost**: expected traffic loss at the rejoin position.

These are deterministic expected values (no random draws).

### 3. Pit decision model with the stop gain

Add stop-gain features to the logistic hazard (e.g. undercut opportunity and threat relative to the gap, interacted with tyre life). They may replace or condition the current `behind_pitted_*` / `ahead_pitted_*` terms (a cover is "the car behind pitted and its undercut threat exceeds my margin"). The training data is the existing pit dataset (44,460 laps, 41 races); the features are computed there with the same function the simulator uses. Same CV and the anti-goal check above decide what is kept.

### 4. Simulator

`pit_features` computes the new features for every deciding car each lap. Rival cars use the refitted model.

### 5. Target policy in the optimiser

A candidate becomes a policy: the current base plan (compounds and planned pit laps) plus reaction rules that can move a stop within a window around the planned lap:

- **cover**: stop now if the car directly behind stopped last lap and its undercut threat exceeds the gap margin;
- **undercut**: stop now if the undercut opportunity on the car ahead exceeds a threshold;
- **stay out**: delay the planned stop while the overcut value is positive;
- **neutralisation**: stop under an SC/VSC when the stop gain at the reduced pit loss is positive (see section 7).

The window and thresholds are policy parameters the optimiser searches (successive halving as today). A plan with no reactions is the special case equal to today's candidates. The two-compound rule and stint limits still hold.

### 6. Validation

- The held-out simulation check table (stop shares, first-stop timing, SC stops, tyre life at stop) stays within the real values' noise.
- New reaction statistics, measured in the data and in held-out simulations: cover rate (a car stops within 1–2 laps after the car directly behind, within X s, stops), undercut success rate (positions swapped through the pit cycle), overcut success rate, the gap distribution at which these happen.
- Backtest re-run: where the real plan ranks and how far the recommended pit lap is from the real one. Reported, not fitted.

### 7. Decisions after the builder check (2026-12-08)

- **Pace for the stop gain in the 41 training races** (PM's call): fit each race's pace on its own laps, as the simulator and `overtake_data` already do (reuse those per-race fits). This stands in for the pace a team knows from practice; it uses the race's own laps, which is a documented limitation, not a lookahead on the decision itself (no future gaps, positions or decisions are used).
- **Where validation runs** (PM's call): the anti-goal table on the existing held-out replay check (`pit_decision.simulate_driver`, 37 races), extended with the stop-gain features computed from the replayed state. Reaction statistics (cover rate, undercut/overcut success, gaps) are measured in the 2023–2024 data and in the full race simulator at Monza 2023 and 2024. Extending the full simulator to other races is out of scope.
- **Monza in the training data** (PM's call): kept, as today. "Never fitted" means no parameter is chosen by its backtest outcome. The backtest's pit model is therefore in-sample; `docs/backtest.md` says so.
- **Acceptance rule** (user delegated to PM): a stop-gain feature is kept only if it improves the held-out race log-likelihood (5-fold and both cross-season splits) and the replay check does not get worse than the current Phase 7c model on any row by more than its noise (stop shares ±3 points, first-stop fraction quantiles ±0.02, SC/VSC stop shares ±1.5 points; the SC call-lap share must not fall below 58%). If no form passes after trying the variants, rivals keep the current model, the target's reactive policy is still delivered (it only needs the stop gain, not the refit), and the result is reported with the measurements.
- **SC/VSC reaction for the target** (user's decision): included. The policy gets a rule to stop under an SC or VSC (e.g. on the call lap) when the stop gain under the reduced pit loss is positive, with its threshold searched by the optimiser.

## Left to the builder

- Horizon length, exact feature forms and interactions, which of the variants survive CV.
- Policy parameter grid and how it is added to the successive-halving search.
- Module layout (e.g. a new `src/stop_gain.py`), file names, test structure.
- The order of work, as long as the fresh-tyre measurement and the stop gain come before the model refit, and the anti-goal check runs before the optimiser work.
