import numpy as np
import pandas as pd
import pytest

from src.pit_decision import (
    FEATURES,
    choose_compound,
    circuit_max_stint_laps,
    decide_pit,
    fit_pit_model,
    forced_and_blocked,
    load_model,
    pit_probability,
    save_model,
    with_max_stint_limits,
)


def synthetic_laps(rows=20_000, seed=1):
    # independent laps whose pit chance rises with tyre age and jumps on an SC lap
    rng = np.random.default_rng(seed)
    compound = rng.choice(["SOFT", "MEDIUM", "HARD"], rows)
    tyre_life = rng.integers(1, 40, rows)
    sc = rng.random(rows) < 0.05
    total_laps = 50
    laps = pd.DataFrame({
        "circuit": rng.choice(["Alpha", "Beta"], rows),
        "compound": compound,
        "tyre_life": tyre_life,
        "laps_remaining": rng.integers(0, total_laps, rows),
        "total_laps": total_laps,
        "track_status": np.where(sc, "sc", "green"),
        "neutral_lap_count": np.where(sc, 1, 0),
        "behind_pitted_lag1": rng.random(rows) < 0.05,
        "ahead_pitted_lag1": rng.random(rows) < 0.05,
        "behind_pitted_lag2": rng.random(rows) < 0.05,
        "ahead_pitted_lag2": rng.random(rows) < 0.05,
        "teammate_pitted_last_lap": rng.random(rows) < 0.05,
        "gap_behind": rng.uniform(0, 30, rows),
        "pit_loss_s": 22.0,
        "position": rng.integers(1, 21, rows),
        "dry_compounds_used": rng.integers(1, 3, rows),
        "stops_so_far": rng.integers(0, 3, rows),
        "pace_drop_s": rng.uniform(0, 2, rows),
    })
    logit = -6 + 0.2 * tyre_life + 3 * sc
    laps["pitted_this_lap"] = rng.random(rows) < 1 / (1 + np.exp(-logit))
    laps["next_compound"] = np.where(laps["pitted_this_lap"], rng.choice(["MEDIUM", "HARD"], rows), None)
    return laps


@pytest.fixture(scope="module")
def model():
    return fit_pit_model(synthetic_laps())


def state(**overrides):
    car = {
        "compound": "MEDIUM", "tyre_life": 10, "target_laps": 18.0, "laps_remaining": 30, "total_laps": 50,
        "track_status": "green", "neutral_lap_count": 0,
        "behind_pitted_lag1": False, "ahead_pitted_lag1": False,
        "behind_pitted_lag2": False, "ahead_pitted_lag2": False, "teammate_pitted_last_lap": False,
        "gap_behind": 1.0, "pit_loss_s": 22.0, "position": 5,
        "dry_compounds_used": 2, "stops_so_far": 1, "pace_drop_s": 0.0,
    }
    car.update(overrides)
    return car


def test_fit_stores_every_feature_and_targets(model):
    assert list(model["coefficients"]) == FEATURES
    assert set(model["target_stint_laps"]["global"]) == {"SOFT", "MEDIUM", "HARD"}
    assert model["target_stint_laps"]["circuits"]["Alpha"]["MEDIUM"] > 0


def test_probability_increases_with_tyre_life(model):
    probabilities = [pit_probability(state(tyre_life=life), model) for life in (2, 10, 18, 25)]

    assert probabilities == sorted(probabilities)
    assert probabilities[-1] > 2 * probabilities[0]


def test_new_safety_car_raises_probability(model):
    green = pit_probability(state(), model)
    sc = pit_probability(state(track_status="sc", neutral_lap_count=1), model)

    assert sc > 2 * green


def test_probability_is_vectorised(model):
    laps = pd.DataFrame([state(tyre_life=5), state(tyre_life=20)])

    probabilities = pit_probability(laps, model)

    assert probabilities.shape == (2,)
    assert probabilities[0] == pytest.approx(pit_probability(state(tyre_life=5), model))


def test_forced_stop_for_two_compound_rule(model):
    rng = np.random.default_rng(0)
    car = state(dry_compounds_used=1, stops_so_far=0, laps_remaining=1, tyre_life=2)

    assert all(decide_pit(car, model, rng) for _ in range(20))
    assert not decide_pit(state(dry_compounds_used=1, laps_remaining=0), model, rng)


def test_event_limits_force_a_stop(model):
    rng = np.random.default_rng(0)
    limited = {**model, "constraints": {"max_stint_laps": 18, "min_stops": 2}}

    assert decide_pit(state(tyre_life=18, laps_remaining=30), limited, rng)
    assert decide_pit(state(tyre_life=1, stops_so_far=0, laps_remaining=2), limited, rng)


def test_never_pits_on_first_or_last_lap(model):
    rng = np.random.default_rng(0)
    certain = {**model, "intercept": 50.0}

    assert not decide_pit(state(laps_remaining=49), certain, rng)
    assert not decide_pit(state(laps_remaining=0), certain, rng)
    assert decide_pit(state(laps_remaining=20), certain, rng)


def test_decisions_reproducible_with_seed(model):
    cars = pd.DataFrame([state(tyre_life=life) for life in range(1, 40)] * 20)

    first = decide_pit(cars, model, np.random.default_rng(7))
    second = decide_pit(cars, model, np.random.default_rng(7))

    assert np.array_equal(first, second)
    assert 0 < first.sum() < len(cars)


def test_choose_compound_respects_two_compound_rule(model):
    rng = np.random.default_rng(0)

    picks = {choose_compound("MEDIUM", 25, 1, model, rng) for _ in range(200)}
    free = {choose_compound("MEDIUM", 25, 2, model, rng) for _ in range(500)}

    assert "MEDIUM" not in picks
    assert picks <= {"SOFT", "HARD"}
    assert "MEDIUM" in free


def test_model_json_round_trip(model, tmp_path):
    path = tmp_path / "model.json"

    save_model(model, path)
    loaded = load_model(path)

    assert loaded == model
    assert pit_probability(state(), loaded) == pytest.approx(pit_probability(state(), model))


def test_per_compound_max_stint_forces_a_stop(model):
    limited = {**model, "constraints": {"max_stint_laps": {"SOFT": 20, "HARD": 40}, "min_stops": None}}
    cars = pd.DataFrame([state(compound="SOFT", tyre_life=20), state(compound="HARD", tyre_life=20),
                         state(compound="HARD", tyre_life=40), state(compound="MEDIUM", tyre_life=60)])

    forced, blocked = forced_and_blocked(cars, limited)

    assert forced.tolist() == [True, False, True, False]
    assert not blocked.any()
    assert forced_and_blocked(state(compound="SOFT", tyre_life=21), limited)[0]


def test_circuit_limits_fall_back_to_global_and_respect_a_scalar_mandate(model):
    table = {"global": {"SOFT": 28, "MEDIUM": 35, "HARD": 48}, "circuits": {"Monza": {"HARD": 41}}}
    with_table = {**model, "max_stint_laps": table, "constraints": {"max_stint_laps": 30, "min_stops": None}}

    limits = with_max_stint_limits(with_table, "Monza")["constraints"]["max_stint_laps"]

    assert circuit_max_stint_laps(table, "Monza") == {"SOFT": 28, "MEDIUM": 35, "HARD": 41}
    assert limits == {"SOFT": 28, "MEDIUM": 30, "HARD": 30}
