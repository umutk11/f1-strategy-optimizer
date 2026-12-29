import numpy as np
import pandas as pd
import pytest

from src.circuit_features import load_circuit_features
from src.overtake_data import BATTLES_PATH
from src.overtake_model import (
    DIRTY_AIR_GAP_S,
    DRS_LAPS_CAP,
    FEATURES,
    FITTED_FEATURES,
    FOLLOW_GAP_QUANTILES_S,
    FOLLOW_PARAMS,
    GAP_LEVELS,
    MAX_ATTACK_GAP_S,
    MIN_FOLLOW_GAP_S,
    PACE_HIGH_KNEE_S,
    PASS_GAP_QUANTILES_S,
    REJOIN_FOLLOW_LAPS,
    TRAFFIC_GAP_S,
    TRAFFIC_PARAMS,
    TRUE_PACE_CALIBRATION,
    add_drs_laps,
    circuit_follow_params,
    circuit_overtake_factor,
    drs_available,
    fit_circuit_follow_model,
    fit_follow_model,
    fit_overtake_model,
    follow_loss,
    follow_weight,
    held_up_gaps,
    load_overtake_model,
    measured_pace_advantage,
    overtake_probability,
    passed_gaps,
    rejoining,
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
    train = drs & (rng.random(rows) < 0.3)
    logit = (-0.5 - 4 * gap + 0.8 * drs - 1.2 * train + 1.4 * pace + 0.1 * tyre
             + np.where(circuit == "Tight", -2.0, 0.5))
    return pd.DataFrame({
        "race_id": rng.integers(0, 40, rows).astype(str), "circuit": circuit, "gap_s": gap,
        "drs_available": drs, "defender_drs_available": train, "pace_advantage_s": pace, "tyre_age_diff": tyre,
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
    assert list(model["coefficients"]) == FITTED_FEATURES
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


def test_drs_train_is_learned_and_lowers_the_probability(model):
    assert model["coefficients"]["drs_train"] == pytest.approx(-1.2, abs=0.3)
    assert overtake_probability(battle(defender_drs_available=True), model) < overtake_probability(battle(), model)
    # the defender's DRS only matters when the attacker has DRS too
    no_drs = battle(drs_available=False)
    assert overtake_probability({**no_drs, "defender_drs_available": True}, model) == overtake_probability(
        no_drs, model)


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


def test_one_battle_fast_path_equals_the_array_path_exactly():
    # the scalar path (one battle of plain numbers) must give the bits of
    # the array path on a one-battle array: same design row, same logit
    saved = load_overtake_model()
    rng = np.random.default_rng(3)
    for _ in range(300):
        scalars = {
            "gap_s": float(rng.uniform(0, 3)), "pace_advantage_s": float(rng.normal(0, 2)),
            "tyre_age_diff": float(rng.integers(-40, 40)), "drs_available": bool(rng.random() < 0.5),
            "defender_drs_available": bool(rng.random() < 0.5),
            "circuit_overtake_factor": float(rng.uniform(0.3, 2)),
            "attacker_rating": float(rng.normal(0, 0.3)), "defender_rating": float(rng.normal(0, 0.3)),
            "drs_laps": int(rng.integers(0, 9)),
        }
        arrays = {key: np.array([value]) for key, value in scalars.items()}
        assert overtake_probability(scalars, saved) == overtake_probability(arrays, saved)[0]


def test_drs_laps_count_consecutive_laps_within_drs_range_of_the_same_car():
    battles = pd.DataFrame({
        "race_id": ["r"] * 9, "driver": ["B"] * 9,
        "lap_number": [1, 2, 3, 4, 5, 7, 8, 9, 10],
        "opponent": ["A", "A", "A", "A", "C", "C", "C", "C", "C"],
        "gap_s": [1.4, 0.8, 0.6, 0.9, 0.5, 0.7, 0.4, 1.2, 0.3],
    })
    # the first lap under 1 s is 0; a new defender, a skipped lap or a lap
    # started at 1 s or more restarts the count
    assert add_drs_laps(battles)["drs_laps"].tolist() == [0, 0, 1, 2, 0, 0, 1, 0, 0]


def test_saved_pass_model_falls_with_the_laps_in_drs_range():
    saved = load_overtake_model()
    assert saved["coefficients"]["drs_laps"] < 0
    base = {"gap_s": 0.6, "pace_advantage_s": 0.5, "tyre_age_diff": 0.0, "drs_available": True}
    first = overtake_probability(base, saved)
    assert overtake_probability({**base, "drs_laps": 2}, saved) < first
    assert overtake_probability({**base, "drs_laps": DRS_LAPS_CAP + 4}, saved) == pytest.approx(
        overtake_probability({**base, "drs_laps": DRS_LAPS_CAP}, saved))


def test_saved_pass_model_pace_gap_and_pace_low_terms():
    # a slower or equal-pace attacker passes less than the linear pace term
    # says (pace_low), and the pace advantage counts more beyond 0.5 s (pace_gap)
    saved = load_overtake_model()
    coefficients = saved["coefficients"]
    assert coefficients["pace_low"] < 0 < coefficients["pace_gap"]
    no_terms = {**saved, "coefficients": {**coefficients, "pace_low": 0.0, "pace_gap": 0.0}}
    battle_at = lambda gap, pace: {"gap_s": gap, "pace_advantage_s": pace, "tyre_age_diff": 0.0,
                                   "drs_available": True}
    assert overtake_probability(battle_at(0.4, 0.0), saved) < overtake_probability(battle_at(0.4, 0.0), no_terms)
    assert overtake_probability(battle_at(0.4, 0.8), saved) == overtake_probability(battle_at(0.4, 0.8), no_terms)
    assert overtake_probability(battle_at(0.9, 1.5), saved) > overtake_probability(battle_at(0.9, 1.5), no_terms)


def test_saved_pass_model_pace_high_term_saturates_the_pace_advantage():
    # the pass rate rises less with the pace advantage beyond the knee
    # (pace_high, a fitted term); below it the term is 0
    saved = load_overtake_model()
    assert list(saved["coefficients"]) == FEATURES and "pace_high" in FITTED_FEATURES
    assert saved["coefficients"]["pace_high"] < 0
    no_term = {**saved, "coefficients": {**saved["coefficients"], "pace_high": 0.0}}
    battle_at = lambda pace: {"gap_s": 0.6, "pace_advantage_s": pace, "tyre_age_diff": 0.0, "drs_available": True}
    below = PACE_HIGH_KNEE_S - 0.2
    assert overtake_probability(battle_at(below), saved) == overtake_probability(battle_at(below), no_term)
    assert overtake_probability(battle_at(2.0), saved) < overtake_probability(battle_at(2.0), no_term)
    assert overtake_probability(battle_at(2.0), saved) > overtake_probability(battle_at(1.5), saved)


def test_follow_loss_scalar_path_equals_the_array_path_exactly():
    params = circuit_follow_params(load_overtake_model()["follow"], "Monza", 2024, load_circuit_features())
    rng = np.random.default_rng(4)
    gaps, paces, losses = rng.uniform(0, 5, 300), rng.normal(0, 1.5, 300), rng.normal(0, 0.5, 300)
    for rejoining_now in (False, True):
        vector = follow_loss(gaps, paces, losses, params, np.full(300, rejoining_now))
        for i in range(300):
            assert follow_loss(float(gaps[i]), float(paces[i]), float(losses[i]), params, rejoining_now) == vector[i]
    assert [follow_weight(float(g), params) for g in gaps] == list(follow_weight(gaps, params))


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


def synthetic_held_up_laps(rows=20_000, seed=2, params=FOLLOW_PARAMS):
    # held-up laps generated from follow_loss plus noise
    rng = np.random.default_rng(seed)
    gap = rng.uniform(0, 5, rows)
    pace = rng.normal(0, 0.8, rows)
    defender = rng.normal(0.1, 0.4, rows)
    expected = 90.0
    lost = follow_loss(gap, pace, defender, params) + rng.normal(0, 0.3, rows)
    return pd.DataFrame({
        "gap_s": gap, "pace_advantage_s": pace, "passed": False, "time_lost_s": lost,
        "opponent_expected_lap_s": expected, "opponent_lap_time_s": expected + defender,
    })


def test_fit_follow_model_recovers_planted_parameters():
    planted = {"follow_gap_s": 3.5, "follow_share": 0.8, "tow_share": 0.4, "dirty_air_s": 0.3}
    fitted = fit_follow_model(synthetic_held_up_laps(params=planted))
    assert fitted["follow_gap_s"] == planted["follow_gap_s"]
    for key in ("follow_share", "tow_share", "dirty_air_s"):
        assert fitted[key] == pytest.approx(planted[key], abs=0.05)


# full-throttle share per circuit-season; "Middle" is the average
FLAT_OUT = {"Fast": 0.75, "Middle": 0.6, "Twisty": 0.45}
SYNTHETIC_FEATURES = {"circuits": {
    name: {"2023": {"full_throttle_share": share}, "2024": {"full_throttle_share": share}}
    for name, share in FLAT_OUT.items()}}
PLANTED_FOLLOW = {**FOLLOW_PARAMS, "dirty_air_per_sd_s": -0.1, "slipstream_per_sd_s": -0.15}


def synthetic_circuit_laps(rows=30_000, seed=4):
    # held-up laps at three circuits whose dirty air and slipstream depend on
    # the full-throttle share (planted coefficients per sd of the covariate)
    rng = np.random.default_rng(seed)
    circuit = rng.choice(list(FLAT_OUT), rows)
    shares = np.array(list(FLAT_OUT.values()))
    z = (pd.Series(circuit).map(FLAT_OUT).to_numpy() - shares.mean()) / shares.std()
    laps = synthetic_held_up_laps(rows, seed)
    gap = laps["gap_s"].to_numpy()
    laps["time_lost_s"] += (PLANTED_FOLLOW["dirty_air_per_sd_s"] * z * np.clip(1 - gap, 0, 1)
                            + PLANTED_FOLLOW["slipstream_per_sd_s"] * z * np.clip(1 - gap / 2.5, 0, 1))
    return laps.assign(circuit=circuit, season=rng.choice([2023, 2024], rows))


@pytest.fixture(scope="module")
def circuit_follow():
    return fit_circuit_follow_model(synthetic_circuit_laps(), SYNTHETIC_FEATURES, "full_throttle_share")


def test_covariate_follow_model_recovers_planted_coefficients(circuit_follow):
    for key in ("dirty_air_per_sd_s", "slipstream_per_sd_s", "dirty_air_s", "follow_share", "tow_share"):
        assert circuit_follow[key] == pytest.approx(PLANTED_FOLLOW[key], abs=0.05)
    assert circuit_follow["follow_gap_s"] == FOLLOW_PARAMS["follow_gap_s"]


def test_slipstream_gain_only_where_the_lap_is_flat_out(circuit_follow):
    def loss(name, gap):
        return follow_loss(gap, 0.0, 0.0, circuit_follow_params(circuit_follow, name, 2024, SYNTHETIC_FEATURES))

    # a car 1.5 s behind, as fast as the car ahead, gains a tow on the fast
    # track and loses a little on the twisty one; from 2.5 s back nothing
    assert loss("Fast", 1.5) < -0.05
    assert loss("Twisty", 1.5) > 0
    assert loss("Fast", 0.5) < loss("Middle", 0.5) < loss("Twisty", 0.5)
    assert loss("Fast", 2.5) == loss("Twisty", 2.5) == 0.0


def test_unknown_circuit_falls_back_to_the_average_circuit(circuit_follow):
    unknown = circuit_follow_params(circuit_follow, "Nowhere", 2024, SYNTHETIC_FEATURES)
    middle = circuit_follow_params(circuit_follow, "Middle", 2024, SYNTHETIC_FEATURES)
    assert unknown["slipstream_s"] == 0.0 == pytest.approx(middle["slipstream_s"], abs=1e-12)
    assert unknown["dirty_air_s"] == circuit_follow["dirty_air_s"]
    # a season without data takes the circuit's other seasons
    assert circuit_follow_params(circuit_follow, "Fast", 2030, SYNTHETIC_FEATURES) == circuit_follow_params(
        circuit_follow, "Fast", 2024, SYNTHETIC_FEATURES)
    # the pooled model has no circuit terms
    assert circuit_follow_params(FOLLOW_PARAMS, "Fast", 2024, SYNTHETIC_FEATURES) == FOLLOW_PARAMS


def test_shrunk_circuit_residual_is_learned_and_shrinks(circuit_follow):
    laps = synthetic_circuit_laps()
    # plant an extra slipstream gain at one circuit, beyond the covariate
    laps.loc[laps["circuit"].eq("Middle"), "time_lost_s"] -= 0.2 * np.clip(
        1 - laps.loc[laps["circuit"].eq("Middle"), "gap_s"] / 2.5, 0, 1)
    wide = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share", circuit_prior_sd=0.2)
    narrow = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share", circuit_prior_sd=0.005)
    middle = wide["circuit_residuals"]["Middle"]
    assert middle["slipstream_s"] < -0.1
    assert abs(narrow["circuit_residuals"]["Middle"]["slipstream_s"]) < abs(middle["slipstream_s"]) / 3
    # the residual reaches the circuit's parameters
    params = circuit_follow_params(wide, "Middle", 2024, SYNTHETIC_FEATURES)
    assert params["slipstream_s"] == pytest.approx(middle["slipstream_s"], abs=1e-9)


def test_circuit_follow_model_json_round_trip(circuit_follow, tmp_path):
    path = tmp_path / "follow.json"
    save_model({"follow": circuit_follow}, path)
    loaded = load_overtake_model(path)["follow"]
    assert loaded == circuit_follow
    assert circuit_follow_params(loaded, "Fast", 2024, SYNTHETIC_FEATURES) == circuit_follow_params(
        circuit_follow, "Fast", 2024, SYNTHETIC_FEATURES)


def test_follow_loss_behaviour():
    # nose to tail a faster car takes on almost all of its advantage and the
    # defender's own loss; a slower car is towed; nothing from 4 s back
    assert follow_loss(0.0, 1.0, 0.0) == pytest.approx(FOLLOW_PARAMS["dirty_air_s"] + FOLLOW_PARAMS["follow_share"])
    assert follow_loss(0.5, 0.0, 1.0) > follow_loss(0.5, 0.0, 0.0) > 0
    assert follow_loss(0.5, -1.0, 0.0) < follow_loss(0.5, 0.0, 0.0)
    assert follow_loss(1.5, 0.0, 0.0) == 0.0
    assert follow_loss(FOLLOW_PARAMS["follow_gap_s"], 1.0, 1.0) == 0.0
    assert follow_weight(FOLLOW_PARAMS["follow_gap_s"]) == 0.0 < follow_weight(2.0) < follow_weight(0.5) < 1
    assert follow_loss(np.array([0.5, 5.0]), np.array([1.0, 1.0]), np.zeros(2)).tolist() == [
        follow_loss(0.5, 1.0, 0.0), 0.0]


def test_rejoin_term_lowers_a_faster_car_s_loss_after_its_stop():
    # in the 5 laps after its out-lap a faster car takes on less of its pace
    # advantage behind a slower one; a slower car and an old model are unchanged
    params = {**FOLLOW_PARAMS, "rejoin_pace_share": -0.2}
    reach = 1 - 0.8 / FOLLOW_PARAMS["follow_gap_s"]
    assert follow_loss(0.8, 0.6, 0.1, params, rejoining=True) == pytest.approx(
        follow_loss(0.8, 0.6, 0.1, params) - 0.2 * reach * 0.6)
    assert follow_loss(0.8, -0.6, 0.1, params, rejoining=True) == follow_loss(0.8, -0.6, 0.1, params)
    assert follow_loss(0.8, 0.6, 0.1, FOLLOW_PARAMS, rejoining=True) == follow_loss(0.8, 0.6, 0.1, FOLLOW_PARAMS)
    gaps, rejoin = np.array([0.5, 0.5, 5.0]), np.array([True, False, True])
    assert follow_loss(gaps, 1.0, 0.0, params, rejoining=rejoin).tolist() == pytest.approx([
        follow_loss(0.5, 1.0, 0.0, params, rejoining=True), follow_loss(0.5, 1.0, 0.0, params), 0.0])


def test_rejoining_laps_are_the_laps_after_the_out_lap():
    laps = pd.DataFrame({"laps_since_out_lap": [np.nan, 0, 1, REJOIN_FOLLOW_LAPS, REJOIN_FOLLOW_LAPS + 1]})
    assert rejoining(laps).tolist() == [False, False, True, True, False]
    # battles without the column (older datasets) have no rejoin laps
    assert not rejoining(pd.DataFrame({"gap_s": [0.5]})).any()


def test_fit_recovers_a_planted_rejoin_share():
    laps = synthetic_circuit_laps()
    rng = np.random.default_rng(7)
    laps["laps_since_out_lap"] = np.where(rng.random(len(laps)) < 0.3, rng.integers(1, 6, len(laps)), np.nan)
    reach = np.clip(1 - laps["gap_s"] / FOLLOW_PARAMS["follow_gap_s"], 0, 1)
    laps["time_lost_s"] += -0.25 * rejoining(laps) * reach * np.maximum(laps["pace_advantage_s"], 0)
    fitted = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share", rejoin=True)
    assert fitted["rejoin_pace_share"] == pytest.approx(-0.25, abs=0.05)
    assert fitted["slipstream_per_sd_s"] == pytest.approx(PLANTED_FOLLOW["slipstream_per_sd_s"], abs=0.05)
    # it reaches the circuit's parameters; a model without it gets none
    assert circuit_follow_params(fitted, "Fast", 2024, SYNTHETIC_FEATURES)["rejoin_pace_share"] ==         fitted["rejoin_pace_share"]
    without = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share")
    assert "rejoin_pace_share" not in circuit_follow_params(without, "Fast", 2024, SYNTHETIC_FEATURES)


def test_saved_follow_model_has_the_rejoin_term():
    follow = load_overtake_model()["follow"]
    assert follow["rejoin_laps"] == REJOIN_FOLLOW_LAPS
    assert -follow["follow_share"] < follow["rejoin_pace_share"] < 0


def test_saved_model_matches_constants_and_circuit_config():
    model = load_overtake_model()
    assert model["traffic"] == TRAFFIC_PARAMS
    assert {key: model["follow"][key] for key in FOLLOW_PARAMS} == FOLLOW_PARAMS
    assert model["coefficients"]["drs_train"] < 0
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


def test_shoulder_fit_recovers_a_planted_pooled_slipstream_level():
    # equal-pace followers 1-2.5 s back lose time at every circuit (V8): the
    # pooled slipstream level is fitted in place of the reference and reaches
    # the circuit's parameters; a model without it keeps a level of 0
    laps = synthetic_circuit_laps()
    laps["time_lost_s"] += 0.12 * np.clip(1 - laps["gap_s"] / 2.5, 0, 1)
    fitted = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share", shoulder=True)
    assert fitted["slipstream_base_s"] == pytest.approx(0.12, abs=0.03)
    assert fitted["slipstream_per_sd_s"] == pytest.approx(PLANTED_FOLLOW["slipstream_per_sd_s"], abs=0.05)
    assert fitted["dirty_air_s"] == pytest.approx(PLANTED_FOLLOW["dirty_air_s"], abs=0.05)
    middle = circuit_follow_params(fitted, "Middle", 2024, SYNTHETIC_FEATURES)
    assert middle["slipstream_s"] == pytest.approx(fitted["slipstream_base_s"], abs=1e-9)
    assert follow_loss(1.5, 0.0, 0.0, middle) == pytest.approx(fitted["slipstream_base_s"] * 0.4)
    without = fit_circuit_follow_model(laps, SYNTHETIC_FEATURES, "full_throttle_share")
    assert "slipstream_base_s" not in without
    assert circuit_follow_params(without, "Middle", 2024, SYNTHETIC_FEATURES)["slipstream_s"] == pytest.approx(0, abs=1e-12)


def test_saved_follow_model_has_the_pooled_slipstream_level():
    # V8: an equal-pace car 1.5 s back at the average circuit loses time
    # (held-out laps there lost 0.05-0.10 s more than the model without it)
    follow = load_overtake_model()["follow"]
    assert 0.05 < follow["slipstream_base_s"] < 0.25
    average = circuit_follow_params(follow, "Nowhere", 2024, load_circuit_features())
    assert follow_loss(1.5, 0.0, 0.0, average) > 0


def test_true_pace_calibration_maps_a_true_advantage_onto_the_measured_scale():
    saved = load_overtake_model()
    assert saved["true_pace"] == TRUE_PACE_CALIBRATION
    true, measured = np.array(saved["true_pace"]["true_s"]), np.array(saved["true_pace"]["measured_s"])
    assert (np.diff(true) > 0).all() and (np.diff(measured) > 0).all()
    assert true == pytest.approx(-true[::-1]) and measured == pytest.approx(-measured[::-1])
    # a measured advantage overstates the true one (regression to the mean)
    assert (np.abs(measured) >= np.abs(true)).all()
    assert measured_pace_advantage(saved, 0.0) == 0.0
    assert measured_pace_advantage(saved, true[10]) == pytest.approx(measured[10])
    midpoint = (true[10] + true[11]) / 2
    assert measured_pace_advantage(saved, midpoint) == pytest.approx((measured[10] + measured[11]) / 2)
    assert measured_pace_advantage(saved, true[-1] + 1) == pytest.approx(measured[-1] + 1)
    assert measured_pace_advantage(saved, true[0] - 1) == pytest.approx(measured[0] - 1)
    # without a calibration (the real battle rows) the value is used as is
    assert measured_pace_advantage({}, 0.37) == 0.37
