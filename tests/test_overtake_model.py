import numpy as np
import pandas as pd
import pytest

from src.overtake_data import BATTLES_PATH
from src.overtake_model import (
    DIRTY_AIR_GAP_S,
    FEATURES,
    FOLLOW_GAP_QUANTILES_S,
    GAP_LEVELS,
    MAX_ATTACK_GAP_S,
    MIN_FOLLOW_GAP_S,
    PASS_GAP_QUANTILES_S,
    TRAFFIC_GAP_S,
    TRAFFIC_PARAMS,
    circuit_overtake_factor,
    drs_available,
    fit_overtake_model,
    held_up_gaps,
    load_overtake_model,
    overtake_probability,
    passed_gaps,
    sample_gap,
    save_model,
    traffic_penalty,
)
from src.pace_model import load_circuit


def synthetic_battles(rows=20_000, seed=1):
    # pass odds fall with the gap and rise with pace, tyre age and DRS;
    # circuit "Tight" is much harder to pass at than "Open"
    rng = np.random.default_rng(seed)
    gap = rng.uniform(0, MAX_ATTACK_GAP_S, rows)
    drs = (gap < 1) & (rng.random(rows) < 0.9)
    pace = rng.normal(0, 0.8, rows)
    tyre = rng.integers(-20, 20, rows)
    circuit = rng.choice(["Tight", "Open"], rows)
    logit = -0.5 - 4 * gap + 0.8 * drs + 1.4 * pace + 0.1 * tyre + np.where(circuit == "Tight", -2.0, 0.5)
    return pd.DataFrame({
        "race_id": rng.integers(0, 40, rows).astype(str), "circuit": circuit, "gap_s": gap,
        "drs_available": drs, "pace_advantage_s": pace, "tyre_age_diff": tyre,
        "compound_step": rng.integers(-1, 2, rows),
        "passed": rng.random(rows) < 1 / (1 + np.exp(-logit)),
    })


@pytest.fixture(scope="module")
def model():
    return fit_overtake_model(synthetic_battles())


def battle(**overrides):
    state = {"gap_s": 0.6, "drs_available": True, "pace_advantage_s": 0.5, "tyre_age_diff": 5,
             "circuit_overtake_factor": 1.0}
    state.update(overrides)
    return state


def test_fit_stores_terms_and_circuit_factors(model):
    assert list(model["coefficients"]) == FEATURES
    factors = model["circuit_overtake_factors"]
    assert factors["Tight"]["factor"] < 0.5 < 1 < factors["Open"]["factor"]
    assert circuit_overtake_factor(model, "Unknown") == 1.0


def test_probability_rises_as_the_gap_closes(model):
    probabilities = [overtake_probability(battle(gap_s=gap, drs_available=gap < 1), model)
                     for gap in (2.0, 1.5, 0.9, 0.5, 0.2)]
    assert probabilities == sorted(probabilities)
    assert overtake_probability(battle(gap_s=MAX_ATTACK_GAP_S + 0.1, drs_available=False), model) == 0.0


def test_probability_rises_with_pace_tyres_and_drs(model):
    assert overtake_probability(battle(pace_advantage_s=1.0), model) > overtake_probability(battle(), model)
    assert overtake_probability(battle(tyre_age_diff=15), model) > overtake_probability(battle(), model)
    assert overtake_probability(battle(drs_available=True), model) > overtake_probability(
        battle(drs_available=False), model)


def test_low_circuit_factor_makes_passing_harder(model):
    monaco_like = overtake_probability(battle(circuit_overtake_factor=0.05), model)
    assert monaco_like < 0.2 * overtake_probability(battle(), model)


def test_driver_ratings_shift_the_logit(model):
    base = overtake_probability(battle(), model)
    assert overtake_probability(battle(attacker_rating=0.5), model) > base
    assert overtake_probability(battle(defender_rating=0.5), model) < base
    assert np.isclose(overtake_probability(battle(attacker_rating=0.3, defender_rating=0.3), model), base)


def test_vectorised_probability(model):
    gaps = np.array([0.3, 0.8, 3.0])
    probabilities = overtake_probability(battle(gap_s=gaps, drs_available=gaps < 1), model)
    assert probabilities.shape == (3,) and probabilities[2] == 0.0
    assert np.isclose(probabilities[0], overtake_probability(battle(gap_s=0.3), model))


def test_model_json_round_trip(model, tmp_path):
    path = tmp_path / "overtake_model.json"
    save_model(model, path)
    loaded = load_overtake_model(path)
    assert loaded == model
    assert overtake_probability(battle(), loaded) == overtake_probability(battle(), model)


def test_drs_available_needs_gap_and_enabled_lap():
    assert drs_available(0.8, 2) and not drs_available(1.2, 5)
    assert not drs_available(0.8, 1)
    assert not drs_available(0.8, 2, season=2023)
    assert drs_available(np.array([0.5, 0.5]), np.array([1, 3])).tolist() == [False, True]


def test_traffic_penalty_behaviour():
    # a faster car close behind loses most of its advantage, none far back
    close = traffic_penalty(0.3, 1.0)
    assert close > traffic_penalty(0.3, 0.5) > traffic_penalty(0.3, 0.0) > 0
    assert traffic_penalty(1.5, 1.0) < close
    assert traffic_penalty(TRAFFIC_GAP_S, 1.0) == 0.0
    # a car that is not faster only feels dirty air, within 1 s
    assert traffic_penalty(DIRTY_AIR_GAP_S, -0.5) == 0.0
    assert traffic_penalty(0.5, -0.5) == traffic_penalty(0.5, 0.0) > 0
    assert traffic_penalty(np.array([0.3, 5.0]), np.array([1.0, 1.0])).tolist() == [close, 0.0]


def test_saved_model_matches_constants_and_circuit_config():
    model = load_overtake_model()
    assert model["traffic"] == TRAFFIC_PARAMS
    assert model["thresholds"]["min_follow_gap_s"] == MIN_FOLLOW_GAP_S
    monza = load_circuit("monza")
    assert monza["overtake_factor"] == circuit_overtake_factor(model, monza["pit_model_circuit"])
    # the hardest circuit in the data is a Monaco-like low value
    assert circuit_overtake_factor(model, "Monte Carlo") < 0.1 < monza["overtake_factor"]


def test_gap_quantiles_match_the_battle_data():
    battles = pd.read_csv(BATTLES_PATH)
    assert held_up_gaps(battles, GAP_LEVELS).tolist() == pytest.approx(FOLLOW_GAP_QUANTILES_S, abs=0.005)
    assert passed_gaps(battles).tolist() == pytest.approx(PASS_GAP_QUANTILES_S, abs=0.005)
    assert FOLLOW_GAP_QUANTILES_S[GAP_LEVELS.index(0.25)] == MIN_FOLLOW_GAP_S


def test_sampled_gaps_follow_the_quantiles():
    rng = np.random.default_rng(3)
    draws = np.array([sample_gap(PASS_GAP_QUANTILES_S, rng) for _ in range(20000)])
    assert draws.min() >= PASS_GAP_QUANTILES_S[0] and draws.max() <= PASS_GAP_QUANTILES_S[-1]
    assert np.median(draws) == pytest.approx(np.interp(0.5, GAP_LEVELS, PASS_GAP_QUANTILES_S), abs=0.03)
