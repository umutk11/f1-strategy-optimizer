# Undercut, Overcut, Cover and Reactions — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every car's pit decision depends on the situation on track and on pace (undercut, overcut, cover, SC/VSC), measured from data, and the optimiser's target car runs a reactive policy instead of a fixed plan.

**Architecture:** A measured fresh-tyre term enters the lap-time model; a deterministic "stop gain" function turns gaps, tyre ages, compounds, pace and pit loss into undercut/overcut quantities; these become candidate terms of the existing logistic pit hazard (kept only if they pass the acceptance rule); the simulator feeds them every lap; the target's candidates become plan + reaction-rule policies searched by the existing successive-halving optimiser.

**Tech Stack:** Python 3.11, numpy, pandas, scikit-learn (existing), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-08-pit-reactions-design.md` (read it first; section 7 holds the acceptance rule and the PM's calls).

## Global Constraints

- No new dependencies; Windows; run everything with `.venv\Scripts\python.exe`.
- Validation protocol: race-grouped 5-fold CV, cross-season 2023 → 2024 and 2024 → 2023, held-out race log-likelihood with the race tyre life integrated out (`pit_decision.held_out_race_log_loss`, `race_log_likelihood`).
- Acceptance rule (spec §7): keep a stop-gain term only if it improves the held-out race log-likelihood in 5-fold and both cross-season splits AND the replay check (`simulation_check`) is not worse than the Phase 7c model by more than: stop shares ±3 points, first-stop fraction quantiles ±0.02, SC/VSC stop shares ±1.5 points; SC call-lap share ≥ 58%.
- No information from after the decision lap; stop-gain values are deterministic expected values (no random draws).
- Common random numbers: the target's reactions must not consume any rival's random draws (`CarStreams`).
- Runtime: ≤ ~2× the current per-race time; the 1000-scenario run stays under 10 minutes with the process pool.
- Old model files must still load and predict.
- Monza 2023/2024 stay in training; no parameter is chosen by its backtest outcome.
- Every task ends with the FULL suite `.venv\Scripts\python.exe -m pytest -q` at 0 failures/errors before its commit. Agents commit; `git push` is blocked for agents by the permission system, so the PM pushes from the main session.
- Commit message style: `created: … (V2 reactions)` / `fixed: …`, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- A car with nobody ahead (leader) or nobody behind (last), or a neighbour that has retired: stop-gain features must be 0 (no opportunity/threat), never NaN, in data and simulator.
- A lapped car as the neighbour on the road: undercut/cover is only against cars on the same lap; a lapped car ahead gives no opportunity.
- SC/VSC laps: pit loss uses the SC/VSC factor, gaps are the compressed ones, and the neutralisation rule of the target's policy fires on the call lap only when the gain at the reduced loss is positive.
- The final laps: a stop that cannot pay back before the flag must give a negative stop gain (horizon clipped to laps remaining), so no late "undercut".
- A compound the pace model does not know at the circuit (e.g. SOFT at Monza): stop gain uses the same fallback as the simulator's compound choice and never raises.

Each item has a test in the owning task below (marked **[RF]**).

## Execution waves and owners

| Wave | Tasks (parallel) | Agents | Reviewer after |
|---|---|---|---|
| 1 | Task 1, Task 2 | E1, E2 | yes |
| 2 | Task 3 | E3 | yes |
| 3 | Task 4, Task 6a | E4, E6 | yes |
| 4 | Task 5 | E5 | yes |
| 5 | Task 6b | E6 | yes (whole-branch) |

Each agent edits only its task's files. The reviewer is read-only.

---

### Task 1: Fresh-tyre effect (measure, then adopt or reject)

**Files:**
- Create: `src/fresh_tyre.py`, `tests/test_fresh_tyre.py`, `docs/fresh_tyre_analysis.md`, `config/fresh_tyre.json`
- Modify: `src/pace_model.py` (optional `fresh_tyre` argument to `predict_lap_time`), `src/pace_validation.py` (one comparison row)

**Interfaces:**
- Consumes: `overtake_data.add_expected_pace(laps)` (per-race expected clean-air lap, column `expected_lap_s`), `pit_data.LAPS_PATH`.
- Produces:
  - `FRESH_LAPS = 5` (laps on a new set measured, out-lap excluded; it sits in the pit loss)
  - `measure_fresh_tyre_effect(laps: pd.DataFrame) -> pd.DataFrame` columns `compound, laps_on_set, mean_residual_s, se_s, n`
  - `fit_fresh_tyre(laps) -> dict` `{"delta_s": {compound: [d1..dFRESH_LAPS]}, "adopted": bool}`; saved to `config/fresh_tyre.json`
  - `load_fresh_tyre() -> dict`; `fresh_tyre_delta(params: dict, compound: str, laps_on_set: int) -> float` (0.0 when not adopted, unknown compound, or laps_on_set > FRESH_LAPS)
  - `pace_model.predict_lap_time(..., fresh_tyre=None)`: `None` → unchanged results.

- [ ] **Step 1: Write failing tests** in `tests/test_fresh_tyre.py`:
  - `test_measure_recovers_a_planted_fresh_tyre_effect`: synthetic laps where laps 2–3 on a set are 0.4 s / 0.2 s faster than `expected_lap_s` → `mean_residual_s` ≈ −0.4, −0.2 (abs tol 0.05), later laps ≈ 0.
  - `test_delta_is_zero_when_not_adopted_or_unknown`: `fresh_tyre_delta({"adopted": False, ...}, "MEDIUM", 1) == 0.0`; unknown compound → 0.0; `laps_on_set=FRESH_LAPS+1` → 0.0. **[RF]**
  - `test_predict_lap_time_unchanged_without_fresh_tyre`: Monza model, several inputs, `fresh_tyre=None` equals current output exactly.
- [ ] **Step 2:** Run `.venv\Scripts\python.exe -m pytest tests/test_fresh_tyre.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement `src/fresh_tyre.py`. Residual = `lap_time_s − expected_lap_s` on green, clean-air, non-pit laps, by `(compound, laps_on_set)` where `laps_on_set = tyre_life − tyre_life at stint start + 1`; only stints on new sets (start tyre_life ≤ 1). The per-race fit absorbs a stint-average shift, so report the profile relative to laps 6–10 of the same stints.
- [ ] **Step 4:** Adoption: rolling-origin check (extend `pace_validation` with a "+ fresh tyre" row) and a race-grouped 5-fold check of lap MAE on the 2023–2024 laps; `adopted = True` only if both improve. Write `config/fresh_tyre.json` and `docs/fresh_tyre_analysis.md` (table, decision, numbers).
- [ ] **Step 5:** Run the new tests, then the full suite → 0 failures.
- [ ] **Step 6:** Commit `src/fresh_tyre.py src/pace_model.py src/pace_validation.py config/fresh_tyre.json docs/fresh_tyre_analysis.md tests/test_fresh_tyre.py` together with the spec and this plan (`docs/superpowers/specs/2026-12-08-pit-reactions-design.md`, `docs/superpowers/plans/2026-12-08-pit-reactions.md`).

### Task 2: Stop gain function

**Files:**
- Create: `src/stop_gain.py`, `tests/test_stop_gain.py`

**Interfaces:**
- Consumes: `fresh_tyre.fresh_tyre_delta` (Task 1; until it lands, pass `fresh=None` → 0).
- Produces:
  - `HORIZON_LAPS = 3`
  - `stop_gain(state: dict, pace: dict, fresh: dict | None = None) -> dict[str, np.ndarray]`. `state` keys (arrays, one entry per deciding car): `compound, tyre_life, laps_remaining, pit_loss_s, gap_ahead, gap_behind, ahead_compound, ahead_tyre_life, ahead_same_lap, behind_compound, behind_tyre_life, behind_same_lap, pace_diff_ahead, pace_diff_behind` (base clean-air pace of the neighbour minus own, s/lap). `pace`: `{"compound": {c: offset}, "degradation": {c: s_per_lap}}` (the shape of `overtake_data.fit_race_pace` and `PaceModel`).
  - Returned keys: `undercut_margin_ahead_s` (expected time gained on the car ahead if I stop now and it stops next lap, minus `gap_ahead`), `undercut_threat_behind_s` (the same seen from the car behind against me, minus `gap_behind`), `overcut_value_s` (time gained by staying out one lap while the car ahead stops, minus its rejoin gap), each over `min(HORIZON_LAPS, laps_remaining)` laps.
  - `NO_CAR = 0.0`: the value for no neighbour / not on the same lap / unknown compound.
  - Rejoin cost (spec §2): optional state key `rejoin_gap_s` (gap to the car I would rejoin behind, computed by the caller from the start-of-lap order and the pit loss; NaN = clear track) and returned key `rejoin_cost_s` = expected following loss over the horizon from `overtake_model.follow_loss` at that gap (0 when clear). The three margins above subtract it.

- [ ] **Step 1: Write failing tests** in `tests/test_stop_gain.py`:
  - `test_old_tyres_ahead_give_a_positive_undercut_margin`: me MEDIUM age 5, ahead MEDIUM age 20, degradation 0.1 s/lap, gap 1.0 s → `undercut_margin_ahead_s > 0`; with gap 5.0 s → `< 0`.
  - `test_threat_mirrors_opportunity`: swapping roles of me and the car behind gives `undercut_threat_behind_s` equal to the other car's `undercut_margin_ahead_s`.
  - `test_missing_or_lapped_neighbour_gives_zero`: `gap_ahead = nan` (leader) → 0.0; `ahead_same_lap = False` → 0.0; `gap_behind = nan` → 0.0. No NaN in any output. **[RF]**
  - `test_no_payback_at_the_flag`: `laps_remaining = 1` → `undercut_margin_ahead_s ≤ −gap_ahead`. **[RF]**
  - `test_unknown_compound_does_not_raise`: `compound = "SOFT"` absent from `pace` → returns 0.0 for that car. **[RF]**
  - `test_vectorised_matches_scalar`: arrays of 50 random states equal the element-wise results.
- [ ] **Step 2:** Run `pytest tests/test_stop_gain.py -v` → FAIL.
- [ ] **Step 3:** Implement with numpy only (no pandas in the hot path); per-lap tyre loss = `degradation[c] × age + compound[c] + fresh_tyre_delta`.
- [ ] **Step 4:** Run the tests → PASS; full suite → 0 failures.
- [ ] **Step 5:** Commit `src/stop_gain.py tests/test_stop_gain.py`.

### Task 3: Stop-gain terms in the pit decision model

**Files:**
- Modify: `src/pit_decision.py` (TERMS, candidate comparison, `simulate_driver` features), `src/pit_data.py` (neighbour columns if missing)
- Create: `src/stop_gain_data.py` (dataset features), `tests/test_stop_gain_data.py`, `docs/stop_gain_model.md`
- Modify (only if accepted): `config/pit_decision_model.json`; tests in `tests/test_pit_decision.py`

**Interfaces:**
- Consumes: `stop_gain.stop_gain`, `overtake_data.add_expected_pace`/`fit_race_pace`, `fresh_tyre.load_fresh_tyre`.
- Produces:
  - `stop_gain_data.add_stop_gain(laps: pd.DataFrame) -> pd.DataFrame` adding the three Task 2 columns to the pit dataset (neighbours from the start-of-lap order; per-race pace fit; pit loss `circuit_pit_lane_s`-based value the dataset already uses × `pit_loss_by_status` factor).
  - New TERMS (names fixed): `undercut_opportunity` = `max(undercut_margin_ahead_s, 0)`, `undercut_threat` = `max(undercut_threat_behind_s, 0)`, `cover_threat` = `behind_pitted_lag1 × (undercut_threat_behind_s > 0)`, `overcut` = `max(overcut_value_s, 0)`; builder may add `× capped_life` interactions.
  - `STOP_GAIN_CANDIDATES: dict[str, list[str]]` and `stop_gain_term_comparison(laps, fold_of) -> pd.DataFrame` (same columns as `neutral_term_comparison` plus the replay-check rows).
  - `FEATURE_GROUPS["stop gain"]` only if a candidate passes the acceptance rule.
  - Wave-1 review amendment: `pit_decision.expected_next_compound(compound, laps_remaining, dry_compounds_used, model) -> str` = the highest-weight option of `choose_compound` without drawing (shared by the dataset features and the simulator; a rival's real next compound would be a lookahead). The dataset passes `new_compound` keys from it and `green_pit_loss_s` / `pit_loss_s` as in Task 4. Candidate terms may also use `neutralised_gain_s` (e.g. `sc_gain = max(neutralised_gain_s, 0) × neutral lap 1`).

- [ ] **Step 1: Write failing tests** in `tests/test_stop_gain_data.py`:
  - `test_leader_and_last_car_get_zero_features`: a synthetic race of 3 cars × 4 laps → leader's `undercut_margin_ahead_s == 0`, last car's `undercut_threat_behind_s == 0`, no NaN. **[RF]**
  - `test_features_use_only_the_start_of_lap_state`: changing a lap's own `lap_time_s` or a later lap's data does not change that lap's features.
  - `test_old_model_file_still_predicts`: load the committed Phase 7c JSON, `pit_probability` on a state without the new columns works.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `add_stop_gain`; add TERMS; add `stop_gain_term_comparison` (5-fold, 2023→2024, 2024→2023 race log-likelihood vs the current FEATURES, with race-level paired SE); extend `simulate_driver` so the replay computes the new features from the replayed tyre state and the real gaps.
- [ ] **Step 4:** Run the comparison (`python -m src.pit_decision`), apply the acceptance rule; if a candidate passes, add it to `FEATURE_GROUPS`, refit, save the model, update `tests/test_pit_decision.py` expectations; if none passes, keep the model and record why. Write `docs/stop_gain_model.md` with the comparison and replay tables either way.
- [ ] **Step 5:** Full suite → 0 failures.
- [ ] **Step 6:** Commit the task's files.

### Task 4: Simulator uses fresh tyres and stop gain

**Files:**
- Modify: `src/race_simulator.py` (`pit_features`, lap time), `tests/test_race_simulator.py`
- Regenerate: `outputs/simulated_*.csv`

**Interfaces:**
- Consumes: `stop_gain.stop_gain`, `fresh_tyre.fresh_tyre_delta`, the Task 3 model.
- Produces: `pit_features(...)` returns the Task 2 keys as well (incl. `neutralised_gain_s`); `RaceSetup` gains `fresh_tyre: dict | None`.
- Wave-1 review amendment: the simulator passes `new_compound` / `ahead_new_compound` / `behind_new_compound` from `pit_decision.expected_next_compound` (deterministic, no rng; the target uses its plan's next compound), `green_pit_loss_s` = the green pit loss, `pit_loss_s` = the current lap's loss incl. SC/VSC factor, and `rejoin_gap_s`; neighbours are the first same-lap cars on the road (lapped cars skipped).

- [ ] **Step 1: Failing tests** in `tests/test_race_simulator.py`:
  - `test_pit_features_include_stop_gain_without_nan`: one simulated race, every lap's features have the three keys and no NaN, including laps where the leader or a lapped car is a neighbour. **[RF]**
  - `test_sc_lap_stop_gain_uses_the_reduced_pit_loss`: forced SC period → the stop gain on the call lap is computed with `pit_loss_s × stop_loss_factor`. **[RF]**
  - `test_runtime_budget`: 20 races per-race time ≤ 2 × the baseline measured in the same test with the stop-gain features disabled (`setup` flag), skipped never.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; neighbours from `history[lap]` start-of-lap order; pace from `setup.pace_model`.
- [ ] **Step 4:** Regenerate `outputs/simulated_*.csv` (`python -m src.race_simulator`), run the full suite → 0 failures, record the 200-race validation table before/after.
- [ ] **Step 5:** Commit.

### Task 5: Reactive policy for the target car

**Files:**
- Modify: `src/strategy_generator.py` (policies), `src/race_simulator.py` (`choose_stops` for policy cars), `src/optimizer.py` (search over policies), `src/dashboard.py` (`strategy_stints` / labels accept policy ids)
- Test: `tests/test_policy.py` (new), existing optimizer/dashboard tests updated only where ids change

**Interfaces:**
- Consumes: Task 4 `pit_features` with stop-gain keys.
- Produces:
  - `Reaction(NamedTuple)`: `window: int` (laps a stop may move before/after the planned lap), `cover: float | None`, `undercut: float | None`, `stay_out: bool`, `neutralised: float | None` (threshold on the stop gain at the SC/VSC pit loss); `None` = rule off.
  - `Candidate` gains `reaction: Reaction | None = None`; `id` suffix for reactive candidates: `"M-H_p21~w3c0u0.5sn0"` style (builder fixes the exact format, documents it, and `dashboard.strategy_stints` parses it).
  - `generate_policies(base_candidates, grid) -> list[Candidate]`; `POLICY_GRID` constant.
  - In `simulate_race`, `forced_strategies={driver: Candidate}` with a reaction: each lap the policy decides deterministically from the car's features; stints still obey two-compound rule and stint limits; no rival random draw is consumed.
- [ ] **Step 1: Failing tests** in `tests/test_policy.py`:
  - `test_no_reaction_equals_fixed_plan`: `Reaction` all off → identical race to today's forced strategy (snapshots equal).
  - `test_cover_fires_when_threatened`: forced scenario where the car behind stops with a positive threat inside the window → the target stops the next lap.
  - `test_sc_rule_stops_on_the_call_lap_when_gain_positive`: forced SC → stop at the end of the call lap; with threshold above the gain → no stop. **[RF]**
  - `test_rivals_draws_unchanged`: two policies for the target on one seed leave every rival's `CarStreams` draws identical.
  - `test_policy_respects_rules`: two-compound rule and max stint hold for every generated policy over 20 seeds.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; add policies to the search after stage 2 for the top base plans (like `refine`), keeping the stage structure.
- [ ] **Step 4:** Run the optimiser debug mode and the full suite → 0 failures.
- [ ] **Step 5:** Commit.

### Task 6: Reaction statistics, validation, docs

**6a (wave 3, parallel with Task 4) — Files:** Create `src/reaction_stats.py`, `tests/test_reaction_stats.py`.
- Produces: `cover_rate(laps, max_gap_s=3.0) -> float`, `undercut_success(laps) -> pd.DataFrame` (attempts, successes, by gap bin), `overcut_success(laps) -> pd.DataFrame`, `reaction_table(data_laps, sim_laps) -> pd.DataFrame` comparing data vs simulation; works on the pit dataset and on simulator snapshots + pit log (adapter `sim_to_laps(result)`).
- [ ] Failing tests on hand-made races (an undercut that swaps positions counts as success; a stop with no car within `max_gap_s` behind is not a cover), implement, full suite, commit.

**6b (wave 5) — Files:** Modify `README.md`, `docs/backtest.md`, regenerate `outputs/mc_*_1000*`, `outputs/strategy_top5_LEC.csv`, `outputs/backtest_*`.
- [ ] Measure the reaction table (data vs Monza 2023/2024 simulations) and the replay check; rerun `python -m src.backtest --workers 8`, `python -m src.monte_carlo --mode final --workers 12`, `python -m src.optimizer`.
- [ ] Update README (pit model, simulator, optimiser, Monte Carlo, backtest, metrics, V2 list) and `docs/backtest.md` (note: pit model in-sample for Monza).
- [ ] Full suite → 0 failures; commit.
