import numpy as np
import pandas as pd
import pytest

from src.pit_decision import (
    FEATURE_GROUPS,
    FEATURES,
    PHASE_7C_FEATURES,
    LAPS_REMAINING_BINS,
    LAPS_REMAINING_LABELS,
    choose_compound,
    circuit_max_stint_laps,
    add_target_laps,
    decide_pit,
    design_matrix,
    fit_pit_model,
    fit_race_life,
    fit_target_stint_laps,
    forced_and_blocked,
    laps_remaining_bucket,
    load_model,
    pit_probability,
    race_life_offsets,
    save_model,
    with_max_stint_limits,
)


def synthetic_laps(rows=20_000, seed=1):
    # independent laps whose pit chance rises with tyre age and jumps on the
    # SC call lap (later SC laps: no jump)
    rng = np.random.default_rng(seed)
    compound = rng.choice(["SOFT", "MEDIUM", "HARD"], rows)
    tyre_life = rng.integers(1, 40, rows)
    sc = rng.random(rows) < 0.08
    sc_lap = np.where(sc, rng.integers(1, 4, rows), 0)
    total_laps = 50
    laps = pd.DataFrame({
        "race_id": rng.integers(0, 40, rows).astype(str),
        "circuit": rng.choice(["Alpha", "Beta"], rows),
        "compound": compound,
        "tyre_life": tyre_life,
        "laps_remaining": rng.integers(0, total_laps, rows),
        "total_laps": total_laps,
        "track_status": np.where(sc, "sc", "green"),
        "neutral_lap_count": sc_lap,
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
        # stop gain (s): mostly negative margins, as in the data
        "undercut_margin_ahead_s": rng.normal(-2, 3, rows),
        "undercut_threat_behind_s": rng.normal(-2, 3, rows),
        "threat_behind_lag1_s": rng.normal(-2, 3, rows),
        "overcut_value_s": rng.normal(-3, 3, rows),
        "neutralised_gain_s": np.where(sc, rng.uniform(5, 12, rows), rng.uniform(0, 2, rows)),
    })
    # rejoin projection, from its own stream so the columns above keep their draws
    extra = np.random.default_rng(seed + 1000)
    laps["rejoin_positions_lost"] = extra.integers(0, 15, rows).astype(float)
    laps["rejoin_traffic_cost_s"] = np.maximum(extra.normal(0.5, 1.0, rows), -0.5)
    laps["rejoin_drs_train"] = extra.random(rows) < 0.04
    laps["rejoin_clear_air"] = extra.random(rows) < 0.7
    laps["undercut_projected_ahead"] = extra.random(rows) < 0.13
    logit = -6 + 0.2 * tyre_life + 3 * (sc_lap == 1)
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
        "undercut_margin_ahead_s": -2.0, "undercut_threat_behind_s": -2.0, "threat_behind_lag1_s": -2.0,
        "overcut_value_s": -3.0, "neutralised_gain_s": 1.0,
        "rejoin_positions_lost": 4.0, "rejoin_traffic_cost_s": 0.0, "rejoin_drs_train": False,
        "rejoin_clear_air": True, "undercut_projected_ahead": False,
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


def test_sc_call_lap_has_its_own_term(model):
    # the call lap and the later SC laps are fitted apart (Phase 7c)
    call = pit_probability(state(track_status="sc", neutral_lap_count=1), model)
    later = [pit_probability(state(track_status="sc", neutral_lap_count=n), model) for n in (2, 3)]

    assert call > 5 * max(later)
    assert later[0] == pytest.approx(later[1])


STOP_GAIN_KEYS = ("undercut_margin_ahead_s", "undercut_threat_behind_s", "threat_behind_lag1_s", "overcut_value_s",
                  "neutralised_gain_s", "rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_drs_train",
                  "rejoin_clear_air", "undercut_projected_ahead")


def without_stop_gain(car):
    return {k: v for k, v in car.items() if k not in STOP_GAIN_KEYS}


def test_stop_gain_group_is_in_the_model(model):
    # only the SC / VSC call-lap gain passes the acceptance rule on its own
    assert FEATURE_GROUPS["stop gain"] == ["sc_gain"]
    # the rejoin terms that pass on their own (docs/rejoin_model.md)
    assert FEATURE_GROUPS["rejoin"] == ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_clear_air"]
    assert FEATURES == PHASE_7C_FEATURES + FEATURE_GROUPS["stop gain"] + FEATURE_GROUPS["rejoin"]


def test_a_model_with_a_stop_gain_term_needs_its_input(model):
    # a missing input must not read as "no stop gain"
    with pytest.raises(KeyError, match="model uses sc_gain; pass neutralised_gain_s"):
        pit_probability(without_stop_gain(state()), model)
    with pytest.raises(KeyError, match="neutralised_gain_s"):
        decide_pit(pd.DataFrame([without_stop_gain(state())]), model, np.random.default_rng(0))


def test_sc_gain_counts_only_on_a_neutral_call_lap():
    gain = {"neutralised_gain_s": 9.0, "track_status": "sc"}
    values = {
        (status, lap): design_matrix({**gain, "track_status": status, "neutral_lap_count": lap}, ["sc_gain"])[0, 0]
        for status, lap in [("sc", 1), ("vsc", 1), ("sc", 2), ("vsc", 2), ("green", 0), ("green", 1)]
    }

    assert values[("sc", 1)] == values[("vsc", 1)] == 9.0
    assert values[("sc", 2)] == values[("vsc", 2)] == values[("green", 0)] == values[("green", 1)] == 0.0
    negative = {"neutralised_gain_s": -3.0, "track_status": "sc", "neutral_lap_count": 1}
    assert design_matrix(negative, ["sc_gain"])[0, 0] == 0.0


REPLAY_REFERENCE = {
    "0 stops_%": 0.0, "1 stops_%": 43.0, "2 stops_%": 46.0, "3+ stops_%": 11.0,
    "first_stop_p25": 0.21, "first_stop_median": 0.30, "first_stop_p75": 0.40,
    "stops_under_sc_%": 9.6, "stops_under_vsc_%": 4.4, "sc_stops_on_sc_lap_1_%": 60.0,
}


@pytest.mark.parametrize("row, step", [
    ("1 stops_%", 3.0), ("2 stops_%", 3.0), ("3+ stops_%", 3.0), ("0 stops_%", 3.0),
    ("first_stop_p25", 0.02), ("first_stop_median", 0.02), ("first_stop_p75", 0.02),
    ("stops_under_sc_%", 1.5), ("stops_under_vsc_%", 1.5),
])
def test_replay_noise_boundaries(row, step):
    from src.pit_decision import replay_within_noise

    for sign in (1, -1):
        inside = {**REPLAY_REFERENCE, row: REPLAY_REFERENCE[row] + sign * (step - 1e-6)}
        outside = {**REPLAY_REFERENCE, row: REPLAY_REFERENCE[row] + sign * (step + 1e-6)}
        assert replay_within_noise(inside, REPLAY_REFERENCE)
        assert not replay_within_noise(outside, REPLAY_REFERENCE)


def test_replay_needs_a_58_percent_sc_call_lap_share():
    from src.pit_decision import replay_within_noise

    assert replay_within_noise({**REPLAY_REFERENCE, "sc_stops_on_sc_lap_1_%": 58.0}, REPLAY_REFERENCE)
    assert not replay_within_noise({**REPLAY_REFERENCE, "sc_stops_on_sc_lap_1_%": 57.99}, REPLAY_REFERENCE)
    # the floor holds even when the reference is below it
    low = {**REPLAY_REFERENCE, "sc_stops_on_sc_lap_1_%": 57.0}
    assert not replay_within_noise(low, low)


def test_stop_gain_splits_refit_the_compound_table_per_split(monkeypatch):
    import src.pit_decision as pit_decision
    import src.stop_gain_data as stop_gain_data
    from src.pit_decision import fit_compound_choice, stop_gain_splits

    laps = synthetic_laps(rows=4_000)
    laps["season"] = np.where(laps["race_id"].astype(int) % 2 == 0, 2023, 2024)
    fold_of = laps["race_id"].astype(int).to_numpy() % 5
    tables = []

    def refresh(all_laps, model, contexts, fresh):
        tables.append(model["compound_choice"])
        return all_laps

    monkeypatch.setattr(stop_gain_data, "refresh_stop_gain", refresh)
    monkeypatch.setattr(pit_decision, "model_laps", lambda rows: rows)
    splits = stop_gain_splits(laps, fold_of, all_laps=laps)

    trains = [fold_of != fold for fold in range(5)] + [laps["season"].eq(2023), laps["season"].eq(2024)]
    assert [name for name, _, _ in splits] == ["5-fold"] * 5 + ["2023->2024", "2024->2023"]
    assert tables == [fit_compound_choice(laps[train]) for train in trains]
    assert tables[0] != fit_compound_choice(laps)


def test_phase_7c_model_still_predicts():
    old = fit_pit_model(synthetic_laps(rows=5_000), PHASE_7C_FEATURES)
    bare = without_stop_gain(state())

    assert 0 < pit_probability(bare, old) < 1


def test_model_with_the_pooled_phase_7b_terms_still_predicts():
    terms = [t for t in PHASE_7C_FEATURES if not t.startswith(("sc_", "vsc_"))] + [
        "sc_first_2_laps", "sc_first_2_laps_x_life", "sc_later", "vsc_first_2_laps", "vsc_first_2_laps_x_life"]
    old = fit_pit_model(synthetic_laps(rows=5_000), terms)

    lap_1, lap_2 = (pit_probability(state(track_status="sc", neutral_lap_count=n), old) for n in (1, 2))
    assert lap_1 == pytest.approx(lap_2)
    assert lap_1 > pit_probability(state(), old)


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


def test_worn_out_set_is_changed_on_the_expected_last_lap_unless_the_race_is_over(model):
    # a lapped car's flag lap is only expected: it may still run the race's
    # last lap, so the max-stint stop is not blocked there
    limited = {**model, "constraints": {"max_stint_laps": {"HARD": 41}, "min_stops": None}}
    car = state(compound="HARD", tyre_life=41, laps_remaining=0, total_laps=52)

    assert forced_and_blocked({**car, "race_laps_remaining": 1}, limited)[0]
    assert not forced_and_blocked({**car, "race_laps_remaining": 0}, limited)[0]
    assert not forced_and_blocked(car, limited)[0]
    assert not forced_and_blocked({**car, "tyre_life": 30, "race_laps_remaining": 1}, limited)[0]


def stops_with_race_life(sd=0.3, races=40, stops_per_race=24, seed=3):
    # green-flag stops at one circuit; each race's stops are spread around the
    # compound's life (14/18/22 laps) x its own log-normal race factor
    rng = np.random.default_rng(seed)
    race_log_factor = rng.normal(0, sd, races)
    race = np.repeat(np.arange(races), stops_per_race)
    compound = np.resize(["SOFT", "MEDIUM", "HARD"], len(race))
    base = pd.Series(compound).map({"SOFT": 14, "MEDIUM": 18, "HARD": 22}).to_numpy()
    life = base * np.exp(race_log_factor[race] + rng.normal(0, 0.2, len(race)))
    return pd.DataFrame({
        "race_id": race.astype(str), "circuit": "Alpha", "compound": compound, "track_status": "green",
        "pitted_this_lap": True, "tyre_life": life,
    }), race_log_factor


def test_race_life_spread_and_offsets_are_recovered():
    stops, race_log_factor = stops_with_race_life()

    life = fit_race_life(stops)
    offsets = race_life_offsets(stops, fit_target_stint_laps(stops), life)

    assert life["sd"] == pytest.approx(0.3, abs=0.08)
    assert life["noise_var"] == pytest.approx(0.04, abs=0.01)
    assert np.corrcoef([offsets[str(r)] for r in range(len(race_log_factor))], race_log_factor)[0, 1] > 0.95


def test_race_offsets_scale_the_target():
    stops, _ = stops_with_race_life(races=3)
    targets = fit_target_stint_laps(stops)

    laps = add_target_laps(stops.iloc[[1, 25]], targets, {"0": np.log(1.5)})

    assert laps["race_id"].tolist() == ["0", "1"]
    assert laps["target_laps"].tolist() == pytest.approx([1.5 * targets["circuits"]["Alpha"]["MEDIUM"],
                                                          targets["circuits"]["Alpha"]["MEDIUM"]])


@pytest.mark.parametrize("laps_remaining, label", [
    (0, "0-10"), (10, "0-10"), (11, "11-20"), (20, "11-20"), (21, "21-35"), (35, "21-35"), (36, "36+"),
    (70, "36+"), (-1, "nan"), (-5, "nan"),
])
def test_laps_remaining_bucket_bin_edges(laps_remaining, label):
    assert laps_remaining_bucket(laps_remaining) == label


def test_laps_remaining_bucket_matches_pd_cut():
    # the hand-written binning used per simulated stop equals the pd.cut the model was fitted with
    values = list(range(-3, 80))
    expected = pd.cut(values, LAPS_REMAINING_BINS, labels=LAPS_REMAINING_LABELS).astype(str)

    assert [laps_remaining_bucket(v) for v in values] == list(expected)


def test_only_terms_that_pass_on_their_own_are_adopted():
    from src.pit_decision import adopted_stop_gain_terms

    candidates = {
        "7c": PHASE_7C_FEATURES,
        "sc": PHASE_7C_FEATURES + ["sc_gain"],
        "threat": PHASE_7C_FEATURES + ["undercut_threat"],
        "all": PHASE_7C_FEATURES + ["undercut_threat", "sc_gain"],
    }
    table = pd.DataFrame({"accepted": [False, True, False, True]}, index=list(candidates))

    assert adopted_stop_gain_terms(table, candidates) == ["sc_gain"]
    assert adopted_stop_gain_terms(table.assign(accepted=[False, False, False, True]), candidates) == []


SC_GAIN_SHAPES = ["sc_gain", "sc_gain_log", "sc_gain_cap4", "sc_gain_cap6", "sc_gain_sq"]


def sc_gain_values(gain, status="sc", lap=1):
    car = {"neutralised_gain_s": gain, "track_status": status, "neutral_lap_count": lap}
    return dict(zip(SC_GAIN_SHAPES, design_matrix(car, SC_GAIN_SHAPES)[0]))


@pytest.mark.parametrize("gain, expected", [
    # linear, log1p, capped at 4 s, capped at 6 s, squared / 10
    (9.0, [9.0, np.log1p(9.0), 4.0, 6.0, 8.1]),
    (5.0, [5.0, np.log1p(5.0), 4.0, 5.0, 2.5]),
    (2.0, [2.0, np.log1p(2.0), 2.0, 2.0, 0.4]),
    (-3.0, [0.0, 0.0, 0.0, 0.0, 0.0]),
])
def test_sc_gain_shapes_on_a_call_lap(gain, expected):
    assert list(sc_gain_values(gain).values()) == pytest.approx(expected)
    assert list(sc_gain_values(gain, status="vsc").values()) == pytest.approx(expected)


@pytest.mark.parametrize("status, lap", [("sc", 2), ("vsc", 3), ("green", 0), ("green", 1)])
def test_sc_gain_shapes_are_zero_off_a_call_lap(status, lap):
    assert list(sc_gain_values(9.0, status, lap).values()) == [0.0] * len(SC_GAIN_SHAPES)


@pytest.mark.parametrize("term", SC_GAIN_SHAPES[1:])
def test_sc_gain_shapes_need_the_neutralised_gain(term):
    from src.pit_decision import STOP_GAIN_TERMS

    assert term in STOP_GAIN_TERMS
    with pytest.raises(KeyError, match=f"model uses {term}; pass neutralised_gain_s"):
        design_matrix({"track_status": "sc", "neutral_lap_count": 1}, [term])


def test_sc_gain_candidates_change_only_the_call_lap_gain():
    from src.pit_decision import SC_GAIN_CANDIDATES, V2_FEATURES, V3_FEATURES

    assert V3_FEATURES == V2_FEATURES + ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_clear_air"]
    names = list(SC_GAIN_CANDIDATES)
    assert SC_GAIN_CANDIDATES[names[0]] == V3_FEATURES
    for name, term in zip(names[1:4], ["sc_gain_log", "sc_gain_cap4", "sc_gain_cap6"]):
        assert SC_GAIN_CANDIDATES[name] == [term if t == "sc_gain" else t for t in V3_FEATURES]
    assert SC_GAIN_CANDIDATES[names[4]] == V3_FEATURES + ["sc_gain_sq"]


def sc_gain_table(accepted, gains, ses):
    names = ["V3", "log", "cap4", "cap6", "sq"]
    return pd.DataFrame({"accepted": accepted, "gain_5-fold": gains, "gain_5-fold_se": ses}, index=names)


SC_GAIN_TEST_CANDIDATES = {name: [] for name in ["V3", "log", "cap4", "cap6", "sq"]}


@pytest.mark.parametrize("accepted, gains, ses, chosen", [
    # nothing accepted: keep sc_gain
    ([False] * 5, [0, 9, 9, 9, 9], [1] * 5, None),
    # the reference is never chosen
    ([True, False, False, False, False], [0, 9, 9, 9, 9], [1] * 5, None),
    # one accepted
    ([False, False, False, True, False], [0, 1, 9, 2, 3], [1] * 5, "cap6"),
    # several accepted, no tie: the largest 5-fold gain
    ([False, True, True, False, True], [0, 2.0, 3.0, 9, 6.0], [1] * 5, "sq"),
    # a tie within one SE of the best goes to the simpler set
    ([False, True, True, False, True], [0, 5.5, 3.0, 9, 6.0], [1] * 5, "log"),
    ([False, False, True, True, True], [0, 9, 5.2, 6.0, 5.5], [1] * 5, "cap4"),
    # outside one SE: the best stays
    ([False, True, False, False, True], [0, 4.9, 0, 0, 6.0], [1] * 5, "sq"),
])
def test_chosen_sc_gain_candidate(accepted, gains, ses, chosen):
    from src.pit_decision import chosen_sc_gain_candidate

    table = sc_gain_table(accepted, gains, ses)
    assert chosen_sc_gain_candidate(table, SC_GAIN_TEST_CANDIDATES) == chosen


def test_chosen_sc_gain_candidate_without_replay_is_none():
    from src.pit_decision import chosen_sc_gain_candidate

    table = sc_gain_table([False] * 5, [0] * 5, [1] * 5).drop(columns="accepted")
    assert chosen_sc_gain_candidate(table, SC_GAIN_TEST_CANDIDATES) is None
