from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pit_decision import (
    FEATURES,
    MODEL_PATH,
    REJOIN_CANDIDATES,
    REJOIN_TERMS,
    V2_FEATURES,
    adopted_rejoin_terms,
    load_model,
    pit_probability,
    replay_within_real_noise,
    simulate_driver,
)
from src.rejoin_data import (
    COST_COLUMNS,
    REJOIN_COLUMNS,
    add_rejoin_state,
    expected_neutral_laps,
)
from src.stop_gain_data import add_stop_gain_state, refresh_stop_gain
from tests.test_stop_gain_data import CONTEXTS, LOSS_FACTORS, choice_table, row, synthetic_race

DURATIONS = {"sc": {"laps": [3, 4, 5], "p": [0.5, 0.3, 0.2]}, "vsc": {"laps": [1, 2], "p": [0.5, 0.5]}}


def features(laps, model=None, contexts=CONTEXTS):
    state = add_stop_gain_state(laps, contexts, LOSS_FACTORS)
    state = add_rejoin_state(state, contexts, durations=DURATIONS, fresh=None)
    return refresh_stop_gain(state, model or choice_table(), contexts)


def test_every_lap_row_gets_the_model_columns():
    laps = features(synthetic_race())
    assert set(REJOIN_COLUMNS) <= set(laps.columns)
    assert set(COST_COLUMNS.values()) <= set(laps.columns)
    assert laps[REJOIN_COLUMNS].notna().all().all()
    # lap 1 starts from the grid: no projection
    first = laps["lap_number"].eq(1)
    assert (laps.loc[first, "rejoin_positions_lost"] == 0).all()
    assert (laps.loc[first, "rejoin_traffic_cost_s"] == 0).all()


def test_features_use_only_the_start_of_lap_state():
    base = features(synthetic_race())
    changed = synthetic_race()
    changed.loc[changed["lap_number"].eq(3), "lap_time_s"] = 200.0
    lap_4 = changed["lap_number"].eq(4)
    changed.loc[lap_4, ["gap_ahead", "gap_behind"]] = 0.1
    changed.loc[lap_4, "compound"] = "HARD"
    changed.loc[lap_4, "tyre_life"] = 1.0
    changed["pitted_this_lap"] = changed["lap_number"].eq(3)
    after = features(changed)

    early = base["lap_number"].le(3)
    columns = REJOIN_COLUMNS + list(COST_COLUMNS.values())
    pd.testing.assert_frame_equal(base.loc[early, columns], after.loc[early, columns])
    # the lap-4 state does move them
    assert not base.loc[~early, columns].equals(after.loc[~early, columns])


def test_leader_last_car_and_lapped_car():
    # A leads B by 1 s and C by 3 s; a 22 s stop drops A and B behind C. D is
    # a lap down, 100 s behind A at the line: never a rival
    laps = synthetic_race()
    extra = laps[laps["driver"].eq("C")].copy()
    extra["driver"] = "D"
    extra["car_ahead"] = np.where(extra["lap_number"].gt(1), "C", None)
    extra["gap_ahead"] = np.where(extra["lap_number"].gt(1), 97.0, np.nan)
    laps.loc[laps["driver"].eq("C") & laps["lap_number"].gt(1), "car_behind"] = "D"
    laps.loc[laps["driver"].eq("C") & laps["lap_number"].gt(1), "gap_behind"] = 97.0
    laps = pd.concat([laps, extra], ignore_index=True)
    contexts = {key: {**value, "driver": {**value["driver"], "D": 0.0}} for key, value in CONTEXTS.items()}
    out = features(laps, contexts=contexts)

    for lap in range(2, 5):
        assert row(out, "A", lap)["rejoin_positions_lost"] == 2
        assert row(out, "B", lap)["rejoin_positions_lost"] == 1
        # the last car on the lead lap loses nothing, and neither does D
        assert row(out, "C", lap)["rejoin_positions_lost"] == 0
        assert row(out, "D", lap)["rejoin_positions_lost"] == 0
        assert row(out, "C", lap)["rejoin_clear_air"]
        # nobody to undercut: the leader has no car ahead
        assert not row(out, "A", lap)["undercut_projected_ahead"]


def test_traffic_cost_follows_the_expected_new_compound():
    hard = features(synthetic_race(), choice_table("HARD"))
    soft = features(synthetic_race(), choice_table("SOFT"))
    for laps in (hard, soft):
        picked = [laps.loc[i, COST_COLUMNS[c]] for i, c in laps["new_compound"].items()]
        assert laps["rejoin_traffic_cost_s"].tolist() == pytest.approx(picked)
    assert (hard["new_compound"] != soft["new_compound"]).any()


def test_expected_neutral_laps_in_the_horizon():
    status = np.array(["green", "sc", "sc", "sc", "vsc", "vsc"])
    count = np.array([0, 1, 3, 5, 1, 2])
    # SC call lap: horizon counts 3..5 neutral with P(D >= 3, 4, 5) = 1, 0.5, 0.2
    # -> 1.7 -> 2; SC lap 3: counts 5..7 given D >= 3 -> 0.2 -> 0; the last
    # possible lap -> 0; VSC: P(D >= 3) = 0
    assert expected_neutral_laps(status, count, DURATIONS).tolist() == [0, 2, 0, 0, 0, 0]


PHASE_7C_MODEL = Path(__file__).parent / "fixtures" / "pit_decision_model_phase7c.json"


def bare_state(**extra):
    return {
        "compound": "MEDIUM", "tyre_life": 15, "target_laps": 18.0, "laps_remaining": 30, "total_laps": 50,
        "track_status": "green", "neutral_lap_count": 0,
        "behind_pitted_lag1": False, "ahead_pitted_lag1": False,
        "behind_pitted_lag2": False, "ahead_pitted_lag2": False, "teammate_pitted_last_lap": False,
        "gap_behind": 1.0, "pit_loss_s": 22.0, "position": 5,
        "dry_compounds_used": 2, "stops_so_far": 1, "pace_drop_s": 0.0, **extra,
    }


def test_old_model_files_still_predict():
    # the Phase 7c fixture and the V2 model need none of the rejoin columns
    phase_7c = load_model(PHASE_7C_MODEL)
    assert 0 < pit_probability(bare_state(), phase_7c) < 1
    v2 = load_model(Path(__file__).parent / "fixtures" / "pit_decision_model_v2.json")
    assert not set(v2["coefficients"]) & set(REJOIN_TERMS)
    assert 0 < pit_probability(bare_state(neutralised_gain_s=1.0), v2) < 1
    current = load_model(MODEL_PATH)
    rejoin = {column: 0.0 for column in REJOIN_COLUMNS}
    assert 0 < pit_probability(bare_state(neutralised_gain_s=1.0, **rejoin), current) < 1


def test_a_model_with_a_rejoin_term_needs_its_input():
    model = {"intercept": -4.0, "coefficients": {"life": 1.0, "rejoin_positions_lost": -0.1}}
    with pytest.raises(KeyError, match="pass rejoin_positions_lost"):
        pit_probability(bare_state(), model)
    assert pit_probability(bare_state(rejoin_positions_lost=3.0), model) < pit_probability(
        bare_state(rejoin_positions_lost=0.0), model)


def replay_model(term, weight):
    coefficients = {t: 0.0 for t in FEATURES} | {term: weight}
    return {
        **choice_table(), "intercept": -6.0, "coefficients": coefficients,
        "target_stint_laps": {"global": {"SOFT": 14, "MEDIUM": 18, "HARD": 22}, "circuits": {}},
        "pace_drop_shares": [[1.0, 0.0, 0.0]] * 5, "constraints": {"max_stint_laps": None, "min_stops": None},
    }


def test_replay_computes_the_terms_from_the_replayed_state():
    # B sits 1 s behind A on 15 laps older Mediums: a stop now projects B
    # ahead of A after A's stop, so the term brings stops in the replay
    race = features(synthetic_race(laps=30, total_laps=30))
    driver = race[race["driver"].eq("B")].copy()
    driver["race_laps"] = 30
    for column in ("ahead_pitted_lag1", "behind_pitted_lag2", "ahead_pitted_lag2", "teammate_pitted_last_lap"):
        driver[column] = False
    driver["position"] = 2
    # (until the last laps, where A would not stop again)
    assert driver.loc[driver["lap_number"].between(2, 26), "undercut_projected_ahead"].all()

    stops = {}
    for weight in (0.0, 3.0):
        counts, _ = simulate_driver(driver, replay_model("undercut_projected_ahead", weight),
                                    np.random.default_rng(0), draws=200, context=CONTEXTS[(2024, 1)])
        stops[weight] = counts.mean()
    assert stops[3.0] > stops[0.0] + 0.2


REAL = {"0 stops_%": 2.0, "1 stops_%": 40.0, "2 stops_%": 49.0, "3+ stops_%": 9.0,
        "first_stop_p25": 0.19, "first_stop_median": 0.28, "first_stop_p75": 0.39,
        "stops_under_sc_%": 10.4, "stops_under_vsc_%": 3.9, "sc_stops_on_sc_lap_1_%": 72.0}
V2 = {"0 stops_%": 0.0, "1 stops_%": 43.0, "2 stops_%": 46.0, "3+ stops_%": 11.0,
      "first_stop_p25": 0.21, "first_stop_median": 0.30, "first_stop_p75": 0.40,
      "stops_under_sc_%": 9.6, "stops_under_vsc_%": 4.2, "sc_stops_on_sc_lap_1_%": 60.0}


@pytest.mark.parametrize("key, step", [("1 stops_%", 3.0), ("first_stop_median", 0.02), ("stops_under_sc_%", 1.5)])
def test_real_data_is_the_replay_reference(key, step):
    away = np.sign(V2[key] - REAL[key])
    # toward the real value, even past it by less than V2's distance, passes freely
    assert replay_within_real_noise({**V2, key: REAL[key]}, V2, REAL)
    assert replay_within_real_noise({**V2, key: V2[key] - 1.9 * (V2[key] - REAL[key])}, V2, REAL)
    # further from the real value than V2: allowed up to the row's noise
    assert replay_within_real_noise({**V2, key: V2[key] + away * (step - 1e-6)}, V2, REAL)
    assert not replay_within_real_noise({**V2, key: V2[key] + away * (step + 1e-6)}, V2, REAL)


def test_real_reference_keeps_the_sc_call_lap_floor():
    assert replay_within_real_noise({**V2, "sc_stops_on_sc_lap_1_%": 58.0}, V2, REAL)
    assert not replay_within_real_noise({**V2, "sc_stops_on_sc_lap_1_%": 57.9}, V2, REAL)


def test_rejoin_terms_are_adopted_per_feature():
    assert list(REJOIN_CANDIDATES)[0] == "V2 (current)"
    assert REJOIN_CANDIDATES["V2 (current)"] == V2_FEATURES
    table = pd.DataFrame({"accepted": [False] * len(REJOIN_CANDIDATES)}, index=list(REJOIN_CANDIDATES))
    assert adopted_rejoin_terms(table) == []
    table.loc["+ all rejoin terms", "accepted"] = True
    assert adopted_rejoin_terms(table) == []
    table.loc["+ DRS train", "accepted"] = True
    assert adopted_rejoin_terms(table) == ["rejoin_drs_train"]

