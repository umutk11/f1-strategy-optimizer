# V4 Calibration — Implementation Plan

**Goal:** Faster runs with identical results, a calibrated SC call-lap gain (only if it passes the acceptance rule), and consistent pit-loss inputs.

**Spec:** `docs/superpowers/specs/2026-12-15-calibration-design.md`.

## Global Constraints

- No new dependencies; Windows; `.venv\Scripts\python.exe`.
- No parameter chosen by a backtest or Monte Carlo outcome; Monza is never a fit target.
- Full suite `.venv\Scripts\python.exe -m pytest -q` at 0 failures before every commit; the agent pushes its own commits after the reviewer approves (if blocked, report; the PM pushes).
- Commit style `created|fixed|measured: … (V4 calibration)` + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Stage only your own files; never stage `.playwright-mcp/`, `F1_Pit_Strategy_Optimizer_V1_TODO.txt` or untracked `outputs/mc_*_LEC_10*` / `_100*`.

## Waves

| Wave | Tasks | Agents |
|---|---|---|
| 1 | Task 1 (runtime), Task 2 (SC gain) in parallel | G1, G2 + reviewer |
| 2 | Task 3 (pit loss) | G3 + reviewer |
| 3 | Task 4 (validation, docs) | G4 |

### Task 1: Runtime (G1)

**Files:** `src/race_simulator.py`, `src/rejoin.py`, `src/overtake_model.py`, `src/stop_gain.py`, `src/strategist.py`, `src/monte_carlo.py`, `src/optimizer.py`, `src/models.py`, tests for them. Not `src/pit_decision.py` (G2) — report hot spots there instead.

- [ ] Golden test first: one seeded race (and one small optimiser/MC run) produce identical outputs before and after.
- [ ] Profile; optimise the top hot spots; rerun the golden test after each.
- [ ] Paired serial benchmark (interleaved old/new, same seeds); write numbers in the commit message and the report.
- [ ] Full suite; commit `fixed: faster race simulation with identical results (V4 calibration)`.

### Task 2: SC call-lap gain (G2)

**Files:** `src/pit_decision.py`, `tests/test_pit_decision.py`, `docs/stop_gain_model.md`; `config/pit_decision_model.json` only after the PM's go (Task 1 must not see the model change mid-benchmark).

- [ ] Terms `sc_gain_log`, `sc_gain_cap4`, `sc_gain_cap6`, `sc_gain_sq` in `TERMS` (+ `STOP_GAIN_TERMS`, inputs); tests for their values.
- [ ] `SC_GAIN_CANDIDATES` (V3 reference first; each replaces / adds per spec §3.2); comparison via `stop_gain_term_comparison(..., real_reference=True)`; decision helper per spec.
- [ ] Run it; write the table and the decision to `docs/stop_gain_model.md` (new section "V4: SC call-lap gain shape").
- [ ] If adopted: on the PM's go, refit/save the model, regenerate the affected `config` file, simulator 200-race SC share; full suite; commit.

### Task 3: Pit-loss consistency (G3)

**Files:** `config/circuits.json`, `src/race_simulator.py` (pit-model inputs only), tests.

- [ ] Failing tests: model features read `pit_model_pit_lane_s`; missing key falls back to `pit_loss_s`; the race-time cost and the target policy keep `pit_loss_s`.
- [ ] Implement (Monza 2023 `pit_loss_s` stays 25.0 s, spec §3.3).
- [ ] Full suite; commit `fixed: pit decision inputs use the pit-lane time the model was fitted on (V4 calibration)`.

### Task 4: Validation and docs (G4)

- [x] Rerun simulator validation, reaction stats, final MC (12 workers), backtest; regenerate `outputs/`.
- [x] README "Calibration (V4)" section, Known limitations, Future improvements, Testing count, runtime; `docs/backtest.md`.
- [x] Full suite; commit `measured: V4 validation run, README and backtest updated (V4 calibration)` (done as three pushes: simulator and reactions, final MC, backtest).
