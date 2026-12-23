import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

import src.optimizer as optimizer
from src import sensitivity
from src.dashboard import strategy_candidate
from src.optimizer import Evaluations
from src.sensitivity import (
    PERTURBATIONS,
    SUMMARY_COLUMNS,
    Perturbation,
    SerialPerturbed,
    apply_perturbation,
    evaluate_perturbations,
    first_stop_shifts,
    robustness,
    short_list,
)


@pytest.fixture(scope="module")
def monza_setup():
    from src.race_simulator import build_setup

    return build_setup("monza")


# ---------------------------------------------------------------- perturbations

def snapshot(setup):
    return (copy.deepcopy(setup.circuit), dict(setup.pace_model.degradation_rate), copy.deepcopy(setup.safety_car),
            copy.deepcopy(setup.race_life))


def test_perturbations_do_not_change_the_setup(monza_setup):
    before = snapshot(monza_setup)
    perturbed = {p.name: apply_perturbation(monza_setup, p) for p in PERTURBATIONS}
    assert snapshot(monza_setup) == before
    circuit, rates = monza_setup.circuit, monza_setup.pace_model.degradation_rate
    # each one changes what it says
    assert perturbed["pit_loss_+2s"].circuit["pit_loss_s"] == circuit["pit_loss_s"] + 2
    assert perturbed["pit_loss_-2s"].circuit["pit_model_pit_lane_s"] == pytest.approx(
        circuit["pit_model_pit_lane_s"] - 2)
    assert perturbed["pit_loss_+2s"].circuit["pit_loss_in_lap_s"] == circuit["pit_loss_in_lap_s"]
    for compound, rate in rates.items():
        assert perturbed["deg_x1.2"].pace_model.degradation_rate[compound] == pytest.approx(1.2 * rate)
        assert perturbed["deg_x0.8"].pace_model.degradation_rate[compound] == pytest.approx(0.8 * rate)
    assert perturbed["deg_x1.2"].pace_model.compound_offset == monza_setup.pace_model.compound_offset
    assert perturbed["life_prior"].race_life is None and monza_setup.race_life is not None
    hazards = perturbed["sc_x0"].safety_car["hazard"]
    assert all(p == 0 for by_bucket in hazards.values() for p in by_bucket.values())
    # ... and only that
    assert perturbed["deg_x1.2"].circuit == circuit
    assert perturbed["pit_loss_+2s"].pace_model is monza_setup.pace_model


def test_unknown_perturbation_kind_raises(monza_setup):
    with pytest.raises(ValueError):
        apply_perturbation(monza_setup, Perturbation("x", "wind", 1.0, "wind"))


def test_identity_perturbations_reproduce_the_baseline_rows(monza_setup):
    candidate = strategy_candidate(monza_setup, "LEC", "M-H_p20~w0n0")
    seeds = [0, 1]
    direct = optimizer.evaluate_strategy(monza_setup, "LEC", candidate, seeds)
    serial = SerialPerturbed(monza_setup, "LEC")
    for perturbation in (PERTURBATIONS[0], Perturbation("sc_x1", "sc", 1.0, "1x SC")):
        evaluations = Evaluations(monza_setup, "LEC", runner=serial.runner_for(perturbation))
        rows = evaluations.get(candidate, seeds).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, direct)


# ---------------------------------------------------------------- short list

def test_short_list_starts_with_the_recommendation(monza_setup):
    table = pd.DataFrame({"rank": [1, 2, 3, 4], "id": ["M-H_p20~w0n0", "M-H_p20~w0n2", "M-H-H_p18-39", "H-M_p20"],
                          "stops": [1, 1, 2, 1]})
    candidates = short_list(monza_setup, "LEC", table, top=1)
    ids = [c.id for c in candidates]
    assert ids[0] == "M-H_p20~w0n0"
    assert "M-H-H_p18-39" in ids and "M-H_p20~w0n2" not in ids
    moved = [c for c in candidates if c.id.startswith("M-H_p") and c.id != "M-H_p20~w0n0"]
    assert {c.pit_laps[0] for c in moved} <= {14, 17, 23, 26} and moved
    # the moves keep the reaction and the stints add up to the race
    assert all(c.reaction == candidates[0].reaction and c.id.endswith("~w0n0") for c in moved)
    assert all(sum(s.laps for s in c.stints) == monza_setup.circuit["total_laps"] for c in candidates)


def test_first_stop_shifts_stay_within_the_stint_bounds(monza_setup):
    # a move to lap 1 gives a too-short first stint and is left out
    candidate = strategy_candidate(monza_setup, "LEC", "M-H_p20")
    laps = [c.pit_laps[0] for c in first_stop_shifts(monza_setup, "LEC", candidate, shifts=(-19, -3, 3))]
    assert laps == [17, 23]


# ---------------------------------------------------------------- ranking (stub races)

OFFSETS = {"A": 1.0, "B": 0.0, "C": 3.0}
# the unchanged setup's SC model: any SC perturbation makes a new one
BASE_SC = [None]


def fake_rows(setup, driver, candidate, seeds):
    # a large common race-to-race noise and a small per-plan offset; under an
    # SC perturbation plan A becomes the fastest
    rng = np.random.default_rng(0)
    common = rng.normal(0, 50, 1000)
    offset = OFFSETS[candidate.id[0]]
    if setup.safety_car is not BASE_SC[0] and candidate.id[0] == "A":
        offset -= 2.0
    return pd.DataFrame({
        "seed": seeds, "race_time": [4600 + common[s % 1000] + offset + 0.01 * (s % 3) for s in seeds],
        "time_vs_field": [offset + 0.01 * (s % 3) for s in seeds], "position": [2] * len(seeds),
        "traffic_s": [0.0] * len(seeds), "kind": ["green"] * len(seeds), "valid": [True] * len(seeds),
    })


@pytest.fixture
def stub(monkeypatch, monza_setup):
    monkeypatch.setattr(optimizer, "evaluate_strategy", fake_rows)
    monkeypatch.setattr(sys.modules[__name__], "BASE_SC", [monza_setup.safety_car])
    return [strategy_candidate(monza_setup, "LEC", i)._replace(id=f"{name}{i}")
            for name, i in (("A", "M-H_p20"), ("B", "M-H_p26"), ("C", "M-H-H_p18-39"))]


def test_robustness_ranks_on_paired_gaps(monza_setup, stub):
    summary = robustness(monza_setup, "LEC", stub, PERTURBATIONS[:1], n_scenarios=20, log=lambda *_: None)
    row = summary.iloc[0]
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert row["best_id"] == "BM-H_p26" and row["baseline_id"] == "AM-H_p20"
    assert row["baseline_rank"] == 2 and row["best_first_pit"] == 26 and not row["same_plan"]
    # paired: the 50 s common noise cancels, so the gap is the offset with ~0 SE
    assert row["baseline_time_gap"] == pytest.approx(1.0)
    assert row["baseline_time_gap_se"] < 0.01
    assert "first stop moves to lap 26" in row["summary"] and "1.0 s (SE 0.0) slower" in row["summary"]
    tables = summary.attrs["tables"]
    assert list(tables["baseline"]["id"]) == ["BM-H_p26", "AM-H_p20", "CM-H-H_p18-39"]


def test_robustness_reports_a_changed_best(monza_setup, stub):
    sc = Perturbation("sc_x9", "sc", 9.0, "9x SC")
    summary = robustness(monza_setup, "LEC", stub, [PERTURBATIONS[0], sc], n_scenarios=10, log=lambda *_: None)
    assert list(summary["best_id"]) == ["BM-H_p26", "AM-H_p20"]
    assert summary.loc[1, "baseline_rank"] == 1
    assert summary.loc[1, "summary"] == "With 9x SC the best plan is still AM-H_p20 (M20 -> H33)."


def test_robustness_races_fresh_seeds_by_default(monza_setup, stub, monkeypatch):
    seen = []
    real = sensitivity.evaluate_perturbations

    def spy(setup, driver, candidates, perturbations, n_scenarios, seed, *args):
        seen.append(seed)
        return real(setup, driver, candidates, perturbations, n_scenarios, seed, *args)

    monkeypatch.setattr(sensitivity, "evaluate_perturbations", spy)
    fresh = robustness(monza_setup, "LEC", stub, PERTURBATIONS[:1], n_scenarios=5, seed=7, log=lambda *_: None)
    same = robustness(monza_setup, "LEC", stub, PERTURBATIONS[:1], n_scenarios=5, seed=7, log=lambda *_: None,
                      fresh=False)

    start = sensitivity.fresh_start(7)
    assert seen == [start, 7]
    assert (fresh["first_seed"] == start).all() and (same["first_seed"] == 7).all()
    # past a 1000-scenario search and past the fresh-seed policy check
    assert start >= 7 + optimizer.FRESH_SEED_OFFSET + optimizer.FRESH_SCENARIOS
    assert start > 7 + 1000


def test_perturbed_pool_that_cannot_start_leaves_no_setup_file(monza_setup, monkeypatch):
    import src.monte_carlo as monte_carlo
    written = []
    real_write = monte_carlo.write_setup

    def spy_write(setup):
        written.append(real_write(setup))
        return written[-1]

    def failing_pool(**kwargs):
        raise ValueError("max_workers must be <= 61")

    monkeypatch.setattr(monte_carlo, "write_setup", spy_write)
    monkeypatch.setattr(monte_carlo, "ProcessPoolExecutor", failing_pool)
    with pytest.raises(ValueError):
        sensitivity.PerturbedPool(monza_setup, "LEC", 4)
    assert len(written) == 1 and not Path(written[0]).exists()


def test_evaluate_perturbations_uses_common_seeds(monza_setup, stub):
    tables = evaluate_perturbations(monza_setup, "LEC", stub, PERTURBATIONS[:2], n_scenarios=7, seed=5,
                                    log=lambda *_: None)
    assert set(tables) == {"baseline", "sc_x0"}
    assert all((t["scenarios"] == 7).all() for t in tables.values())


def test_cli_writes_the_csvs(monza_setup, stub, monkeypatch, tmp_path):
    baseline = tmp_path / "table.csv"
    pd.DataFrame({"rank": [1, 2, 3], "id": ["M-H_p20", "M-H_p26", "M-H-H_p18-39"], "stops": [1, 1, 2]}).to_csv(
        baseline, index=False)
    # the stub keys on the first letter: A = the recommendation
    monkeypatch.setattr(sensitivity, "short_list", lambda *a, **k: stub)
    monkeypatch.setattr(sensitivity, "build_setup", lambda circuit: monza_setup)
    monkeypatch.setattr(sensitivity, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sensitivity", "--scenarios", "5", "--table", str(baseline),
                                      "--perturbations", "deg_x1.2"])
    sensitivity.main()
    summary = pd.read_csv(tmp_path / "sensitivity_LEC.csv")
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert list(summary["perturbation"]) == ["baseline", "deg_x1.2"]
    plans = pd.read_csv(tmp_path / "sensitivity_LEC_plans.csv")
    assert len(plans) == 2 * len(stub)


# ---------------------------------------------------------------- process pool

def test_pool_rows_equal_serial_rows(monza_setup):
    candidate = strategy_candidate(monza_setup, "LEC", "M-H_p20")
    perturbation = sensitivity.BY_NAME["deg_x1.2"]
    pool = sensitivity.PerturbedPool(monza_setup, "LEC", 2)
    try:
        pooled = pool.runner_for(perturbation)([(candidate, [3])], None)[0]
    finally:
        pool.close()
    serial = SerialPerturbed(monza_setup, "LEC").runner_for(perturbation)([(candidate, [3])], None)[0]
    pd.testing.assert_frame_equal(pooled, serial)
    # the setup went through a temporary file, removed on close
    assert not Path(pool.setup_path).exists()
