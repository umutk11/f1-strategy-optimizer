# Track Position, Rejoin Traffic and Undercut/Overcut for Every Car — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every car's pit decision weighs its projected rejoin position and traffic, and attempts undercuts, overcuts and covers, calibrated to data statistics; the simulator's traffic cost is closer to reality.

**Architecture:** A deterministic rejoin projection (`src/rejoin.py`) built on the existing following / DRS-train models feeds (a) candidate data terms of the logistic pit hazard and (b) a calibrated strategist logit shift (`src/strategist.py`) applied on top of the baseline hazard for every deciding car; the target's V2 policy gains projection-based rules. Traffic is recalibrated first on the battle dataset.

**Tech Stack:** Python 3.11, numpy, pandas, scikit-learn (existing), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-10-track-position-design.md` (section 7 holds the binding decisions).

## Global Constraints

- No new dependencies; Windows; `.venv\Scripts\python.exe`.
- Anti-goal reference is the REAL data (spec §7): a replay-check row fails only if it ends further from real than V2 by more than 3 pts (stop shares), 0.02 (first-stop quantiles), 1.5 pts (SC/VSC); SC call-lap share ≥ 58%; full-simulator Spearman / position MAE no worse than V2 beyond 200-race noise.
- Strategist parameters are fitted on the 37-race replay (race-grouped folds, pooled 2023–2024); Monza is never a fit target; interaction outcomes (success rates) are reported only.
- Strategist and projection consume no random draws (CRN intact); old model files still load.
- Runtime: 1000 scenarios, 12 workers, < 10 min (≈1.25× today's per-race cost); projection only for cars inside their pit window, vectorised.
- No tuning to Monza backtest outcomes.
- Every task: full suite `.venv\Scripts\python.exe -m pytest -q` at 0 failures before commit; reviewer after each wave; the agent pushes its own commits after the reviewer approves (if blocked, report; the PM pushes).
- Commit style `created|fixed|measured: … (V3 track position)` + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never stage `.playwright-mcp/` or untracked `outputs/mc_*_LEC_10*`/`_100*`.

## Review Focus

- Pit loss so large or small that the rejoin lands beyond the last car or ahead of the leader: projection returns last/first position, counts 0 cars beyond, never indexes out of range. **[RF]** Task 2.
- Lapped cars and cars in the pit lane at the rejoin point: they are traffic on the road (count as cars to pass) but not position rivals; out-lap cars ahead are not a DRS train. **[RF]** Task 2.
- SC/VSC laps: the field is compressed and passing is off; traffic cost under neutralisation is 0 for the neutral laps of the horizon. **[RF]** Task 2.
- A car outside its pit window (stint limits forbid a stop): strategist shift is 0 and projection is not computed. **[RF]** Task 4.
- Strategist strength 0 (layer off): simulator output byte-identical to the baseline. **[RF]** Task 4.

## Waves

| Wave | Tasks | Agents | Reviewer |
|---|---|---|---|
| 1 | Task 1, Task 2 (parallel) | F1, F2 | yes |
| 2 | Task 3 | F3 | yes |
| 3 | Task 4 | F4 | yes |
| 4 | Task 5 | F5 | yes |
| 5 | Task 6 | F6 | yes (whole) |

---

### Task 1: Traffic calibration

**Files:** Modify `src/overtake_model.py`, `src/race_simulator.py` (traffic resolution only), `config/*` traffic/follow params, tests in `tests/test_overtake_model.py` / `tests/test_race_simulator.py`; create `docs/traffic_calibration.md`.

**Interfaces:** Produces unchanged function names (`follow_loss`, `circuit_follow_params`, `resolve_traffic`); any new parameter is read from config and documented.

- [ ] Step 1: Diagnose where 7.7 s/car (real ≈3.6 s) and the front-runners' +6 s come from: decompose simulated traffic by lap phase (lap 1–3, stint, after rejoin), gap bin and pace advantage, against the battle dataset's held-up laps (same definitions as Phases 6b–6d). Write the decomposition table to the doc.
- [ ] Step 2: Write failing tests for the chosen data-driven change (e.g. `test_follow_loss_matches_held_out_battles` on a fixture, `test_traffic_per_car_not_worse`).
- [ ] Step 3: Implement the change; fit on the battle dataset with race-grouped CV; adopt only if held-out error improves AND the 200-race README metrics (Spearman, position MAE, top-6 bias, early passes) are no worse. If nothing helps, record it and leave behaviour unchanged.
- [ ] Step 4: Regenerate `outputs/simulated_*.csv`; full suite; commit `… traffic calibration (V3 track position)`.

### Task 2: Rejoin projection

**Files:** Create `src/rejoin.py`, `tests/test_rejoin.py`.

**Interfaces — Produces:**
```python
HORIZON_LAPS = 3
def project_rejoin(order_start_s: np.ndarray,   # start-of-lap cumulative time of every running car, race order
                   expected_lap_s: np.ndarray,  # expected clean-air lap time of every car (same order)
                   on_lead_lap: np.ndarray,     # bool, same order
                   in_pit: np.ndarray,          # bool: car is on its in/out lap this lap
                   stopping: np.ndarray,        # int indices (into order) of the cars to project
                   pit_loss_s: np.ndarray,      # per stopping car, incl. SC/VSC factor
                   new_lap_s: np.ndarray,       # per stopping car, expected lap on the new set
                   neutral_laps: np.ndarray,    # per stopping car, neutral laps in the horizon (0..H)
                   follow: dict, drs_enabled: bool,
                   horizon: int = HORIZON_LAPS) -> dict[str, np.ndarray]
```
Returned keys (per stopping car): `rejoin_position` (1-based), `positions_lost`, `cars_ahead_1s`, `cars_ahead_2_5s`, `cars_behind_1s`, `drs_train_ahead` (bool: the car directly ahead at rejoin is itself within 1 s of the car ahead of it), `traffic_cost_s` (expected follow loss minus tow over the horizon; negative = net gain), `clear_air` (bool: nobody within 2.5 s ahead).

- [ ] Step 1: Failing tests: `test_rejoin_into_a_train_costs_more_than_clear_air`; `test_tow_can_make_cost_negative` (slipstream circuit params); `test_rejoin_beyond_last_car_and_ahead_of_leader` **[RF]**; `test_lapped_and_pit_lane_cars_are_traffic_not_rivals` **[RF]**; `test_neutral_laps_cost_nothing` **[RF]**; `test_vectorised_matches_scalar`; `test_no_random_draws` (same output twice, no rng argument).
- [ ] Step 2: Implement with numpy (searchsorted on `order_start_s + pit_loss`), costs from `overtake_model.follow_loss`, passing assumed only when the stopping car's pace advantage exceeds the model's hold-up threshold (use the existing pass/follow parameters, no new constants).
- [ ] Step 3: Run tests; full suite; commit `created: rejoin projection … (V3 track position)`.

### Task 3: Projection terms in the pit model (approach A)

**Files:** Modify `src/pit_decision.py` (TERMS, comparison, replay), `src/stop_gain_data.py` or new `src/rejoin_data.py` (dataset features), tests; `docs/rejoin_model.md`.

**Interfaces — Consumes:** `rejoin.project_rejoin`. **Produces:** dataset columns `rejoin_positions_lost`, `rejoin_traffic_cost_s`, `rejoin_drs_train`, `rejoin_clear_air`, `undercut_projected_ahead` (bool: stopping now projects ahead of the car directly ahead after its expected stop, from stop_gain + projection); TERMS of the same names; `rejoin_term_comparison(laps, fold_of) -> DataFrame` (V2 protocol); replay computes them from replayed state.

- [ ] Step 1: Failing tests: features use start-of-lap info only; leader/last/lapped cases; old model files (Phase 7c fixture and the V2 model) still predict.
- [ ] Step 2: Implement features and comparison; apply the V2 per-feature rule with the §7 real-data anti-goal; adopt passing terms (refit, save model, update tests) or record failure.
- [ ] Step 3: Doc with tables; full suite; commit.

### Task 4: Strategist layer for every car (approach B)

**Files:** Create `src/strategist.py`, `config/strategist.json`, `tests/test_strategist.py`, `docs/strategist_calibration.md`; modify `src/race_simulator.py` (apply shift in `choose_stops`), `src/pit_decision.py` (replay applies the shift).

**Interfaces — Produces:**
```python
STRATEGIST_TERMS = ("undercut_attempt", "cover", "stay_out", "traffic")
def strategist_shift(features: dict, params: dict) -> np.ndarray   # logit shift per deciding car; 0 outside pit window
def stopped_probability(base_p: np.ndarray, shift: np.ndarray) -> np.ndarray
def fit_strategist(laps, fold_of, targets: pd.DataFrame, anti_goal) -> dict   # simulated method of moments on the replay
def load_strategist(path=STRATEGIST_PATH) -> dict | None                     # None or strength 0 = off
```
Term inputs: `undercut_attempt` ← `undercut_margin_ahead_s` & `undercut_projected_ahead`; `cover` ← `behind_pitted_lag1` × `threat_behind_lag1_s`; `stay_out` ← `overcut_value_s` & `rejoin_clear_air` of staying out; `traffic` ← `rejoin_traffic_cost_s`. Calibration targets measured on the replay data: cover rate and base rate by gap bin, undercut and overcut attempt rates by gap bin, first-stop timing quantiles, stop-count shares (from `reaction_stats` definitions).

- [ ] Step 1: Failing tests: `test_zero_strength_is_byte_identical` **[RF]**; `test_outside_pit_window_no_shift` **[RF]**; `test_undercut_attempt_raises_stop_probability`; `test_traffic_lowers_it_and_clear_air_raises_it`; `test_rivals_draws_unchanged` (CRN); `test_fit_recovers_planted_params` (synthetic replay).
- [ ] Step 2: Implement shift and the fit (race-grouped folds; anti-goal rows as constraints; fallback per §7 = constrained fit, else ship off).
- [ ] Step 3: Integrate into `choose_stops` and the replay; measure the anti-goal table, the reaction table (data vs Monza sims), traffic per car, runtime; write the doc.
- [ ] Step 4: Full suite; commit.

### Task 5: Target policy rules from the projection

**Files:** Modify `src/strategy_generator.py` (`Reaction` new optional fields), `src/race_simulator.py` (`policy_stop`), `src/optimizer.py` (grid), `tests/test_policy.py`.

**Interfaces:** `Reaction` gains `undercut_attempt: float | None = None` (stop when projected ahead of the car ahead with margin > value), `avoid_traffic: float | None = None` (delay within window while `rejoin_traffic_cost_s` > value), id suffix letters documented in `split_policy_id`; reaction-less and V2 ids unchanged.

- [ ] Step 1: Failing tests: old ids round-trip and replay byte-identical; new rules fire in forced scenarios; rules respected over 20 seeds.
- [ ] Step 2: Implement; extend `POLICY_GRID` keeping the final run < 10 min; fresh-seed gain reported.
- [ ] Step 3: Full suite; commit.

### Task 6: Validation and docs

**Files:** README, `docs/backtest.md`, regenerated outputs, plan Outcome.

- [x] Regenerate: reduced on request to the quick Monte Carlo run (100 scenarios, 12 workers, 575 s); final run, backtest and reaction_stats not rerun.
- [x] README (Track Position (V3) section): Traffic, Rejoin projection, Strategist, Reactions (V3 vs data), Backtest first-stop error, Known limitations, metrics — measured numbers only.
- [x] Full suite (558 passed on the Task 5 code; docs-only change after it); commit; push. Reviewer skipped on request.
