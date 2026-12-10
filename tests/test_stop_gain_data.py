from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.overtake_model import FOLLOW_PARAMS
from src.pit_decision import (
    FEATURES,
    MODEL_PATH,
    STOP_GAIN_TERMS,
    TERMS,
    V2_FEATURES,
    design_matrix,
    expected_next_compound,
    load_model,
    pit_probability,
    simulate_driver,
)
from src.stop_gain_data import (
    STOP_GAIN_COLUMNS,
    add_stop_gain,
    rejoin_gaps,
)

PACE = {"compound": {"MEDIUM": 0.0, "HARD": 0.3}, "degradation": {"MEDIUM": 0.1, "HARD": 0.05}}
CONTEXTS = {(2024, 1): {"pace": PACE, "driver": {"A": 0.0, "B": 0.0, "C": 0.0}, "follow": FOLLOW_PARAMS}}
LOSS_FACTORS = {"sc": 0.5, "vsc": 0.8}
LAP_TIME_S = 90.0


def choice_table(pick="HARD"):
    # every cell prefers `pick`, then MEDIUM, then SOFT
    weights = {"SOFT": 1, "MEDIUM": 2, "HARD": 3} if pick == "HARD" else {"SOFT": 3, "MEDIUM": 2, "HARD": 1}
    return {"compound_choice": {c: {label: dict(weights) for label in ["0-10", "11-20", "21-35", "36+"]}
                                for c in ["SOFT", "MEDIUM", "HARD"]}}


def synthetic_race(laps=4, total_laps=50):
    # A leads on old Mediums, B is 1.0 s behind on fresh Mediums, C 2.0 s
    # behind B on Hards; lap 1 starts from the grid (no gaps), as in pit_data
    rows = []
    order = ["A", "B", "C"]
    gaps = {"A": np.nan, "B": 1.0, "C": 2.0}
    for lap in range(1, laps + 1):
        for i, driver in enumerate(order):
            first = lap == 1
            rows.append({
                "season": 2024, "round": 1, "circuit": "Alpha", "driver": driver, "lap_number": lap,
                "total_laps": total_laps, "laps_remaining": total_laps - lap,
                "compound": {"A": "MEDIUM", "B": "MEDIUM", "C": "HARD"}[driver],
                "tyre_life": {"A": 15.0, "B": 2.0, "C": 5.0}[driver] + lap,
                "dry_compounds_used": 1,
                "car_ahead": None if first or i == 0 else order[i - 1],
                "car_behind": None if first or i == len(order) - 1 else order[i + 1],
                "gap_ahead": np.nan if first else gaps[driver],
                "gap_behind": np.nan if first or i == len(order) - 1 else gaps[order[i + 1]],
                "lap_time_s": LAP_TIME_S, "track_status": "green", "neutral_lap_count": 0,
                "circuit_pit_lane_s": 22.0, "behind_pitted_lag1": False,
            })
    return pd.DataFrame(rows)


def features(laps, **kwargs):
    kwargs = {"model": choice_table(), "contexts": CONTEXTS, "loss_factors": LOSS_FACTORS, **kwargs}
    return add_stop_gain(laps, **kwargs)


def row(laps, driver, lap):
    return laps[laps["driver"].eq(driver) & laps["lap_number"].eq(lap)].iloc[0]


def test_leader_and_last_car_get_zero_features():
    laps = features(synthetic_race())

    for lap in range(2, 5):
        assert row(laps, "A", lap)["undercut_margin_ahead_s"] == 0.0
        assert row(laps, "A", lap)["overcut_value_s"] == 0.0
        assert row(laps, "C", lap)["undercut_threat_behind_s"] == 0.0
        # B, 1 s behind a car on 15 laps older Mediums, has an undercut
        assert row(laps, "B", lap)["undercut_margin_ahead_s"] > 0
    for column in STOP_GAIN_COLUMNS:
        assert np.isfinite(laps[column]).all(), column


def test_features_use_only_the_start_of_lap_state():
    base = features(synthetic_race())
    changed = synthetic_race()
    lap_3 = changed["lap_number"].eq(3)
    changed.loc[lap_3, "lap_time_s"] = 200.0
    lap_4 = changed["lap_number"].eq(4)
    changed.loc[lap_4, ["gap_ahead", "gap_behind"]] = 0.1
    changed.loc[lap_4, "compound"] = "HARD"
    changed.loc[lap_4, "tyre_life"] = 1.0
    after = features(changed)

    early = base["lap_number"].le(3)
    columns = STOP_GAIN_COLUMNS + ["rejoin_gap_s", "ahead_same_lap", "behind_same_lap", "new_compound"]
    pd.testing.assert_frame_equal(base.loc[early, columns], after.loc[early, columns])


def test_a_car_a_lap_ahead_or_behind_is_not_a_neighbour():
    # B's car ahead started this lap more than a lap time earlier (it has
    # lapped B), and the car behind C is a lap down: no undercut, no threat
    laps = synthetic_race()
    laps.loc[laps["driver"].eq("B") & laps["lap_number"].ge(2), "gap_ahead"] = LAP_TIME_S + 5
    laps.loc[laps["driver"].eq("A") & laps["lap_number"].ge(2), "gap_behind"] = LAP_TIME_S + 5
    out = features(laps)

    for lap in range(2, 5):
        assert not row(out, "B", lap)["ahead_same_lap"]
        assert row(out, "B", lap)["undercut_margin_ahead_s"] == 0.0
        assert row(out, "A", lap)["undercut_threat_behind_s"] == 0.0
        assert row(out, "C", lap)["ahead_same_lap"]


def test_rejoin_gap_is_behind_the_last_car_within_the_pit_loss():
    # start-of-lap times 0, 1, 3 and 30 s; a 22 s stop rejoins behind the car at 3 s
    start = np.array([0.0, 1.0, 3.0, 30.0])

    gaps = rejoin_gaps(start, np.full(4, 22.0))

    assert gaps[0] == pytest.approx(19.0)
    assert gaps[1] == pytest.approx(20.0)
    assert gaps[2] == pytest.approx(np.nan, nan_ok=True)
    assert np.isnan(gaps[3])
    assert row(features(synthetic_race()), "A", 3)["rejoin_gap_s"] == pytest.approx(22.0 - 3.0)


def test_sc_lap_uses_the_reduced_pit_loss():
    laps = synthetic_race()
    sc = laps["lap_number"].eq(3)
    laps.loc[sc, "track_status"] = "sc"
    laps.loc[sc, "neutral_lap_count"] = 1
    out = features(laps)

    assert row(out, "B", 3)["stop_pit_loss_s"] == pytest.approx(11.0)
    assert row(out, "B", 3)["green_pit_loss_s"] == pytest.approx(22.0)
    assert row(out, "B", 2)["stop_pit_loss_s"] == pytest.approx(22.0)
    # the SC stop saves about half the green pit loss
    assert row(out, "B", 3)["neutralised_gain_s"] > 10.0
    assert row(out, "B", 2)["neutralised_gain_s"] < 2.0


def test_new_compound_is_the_expected_one_not_the_real_one():
    laps = synthetic_race()
    laps["next_compound"] = "SOFT"
    out = features(laps)

    assert (out.loc[out["compound"].eq("MEDIUM"), "new_compound"] == "HARD").all()
    # the two-compound rule: a Hard runner that has used one compound fits a Medium
    assert (out.loc[out["compound"].eq("HARD"), "new_compound"] == "MEDIUM").all()


def test_threat_of_the_last_lap_is_kept_for_the_cover_term():
    out = features(synthetic_race())

    a = out[out["driver"].eq("A")].sort_values("lap_number")
    assert a["threat_behind_lag1_s"].iloc[0] == 0.0
    assert a["threat_behind_lag1_s"].iloc[2] == pytest.approx(a["undercut_threat_behind_s"].iloc[1])


def test_expected_next_compound_is_deterministic_and_follows_the_rule():
    table = choice_table()

    assert expected_next_compound("MEDIUM", 30, 1, table) == "HARD"
    assert expected_next_compound("HARD", 30, 1, table) == "MEDIUM"
    assert expected_next_compound("HARD", 30, 2, table) == "HARD"
    assert expected_next_compound("SOFT", 5, 2, choice_table("SOFT")) == "SOFT"
    # a compound outside the table, or no laps left: keep the current one
    assert expected_next_compound("INTERMEDIATE", 30, 1, table) == "INTERMEDIATE"
    assert expected_next_compound("MEDIUM", -1, 1, table) == "MEDIUM"


PHASE_7C_MODEL = Path(__file__).parent / "fixtures" / "pit_decision_model_phase7c.json"


def test_old_model_file_still_predicts():
    # the committed Phase 7c model file (517dc1c) needs none of the new columns
    old = load_model(PHASE_7C_MODEL)
    car = {
        "compound": "MEDIUM", "tyre_life": 15, "target_laps": 18.0, "laps_remaining": 30, "total_laps": 50,
        "track_status": "green", "neutral_lap_count": 0,
        "behind_pitted_lag1": False, "ahead_pitted_lag1": False,
        "behind_pitted_lag2": False, "ahead_pitted_lag2": False, "teammate_pitted_last_lap": False,
        "gap_behind": 1.0, "pit_loss_s": 22.0, "position": 5,
        "dry_compounds_used": 2, "stops_so_far": 1, "pace_drop_s": 0.0,
    }

    assert not set(old["coefficients"]) & set(STOP_GAIN_TERMS)
    assert 0 < pit_probability(car, old) < 1
    # the current model has a stop-gain term, so the same state is refused
    current = load_model(MODEL_PATH)
    if set(current["coefficients"]) & set(STOP_GAIN_TERMS):
        with pytest.raises(KeyError):
            pit_probability(car, current)


def test_stop_gain_terms_are_zero_without_a_neighbour():
    laps = features(synthetic_race()).assign(target_laps=18.0)
    terms = [t for t in STOP_GAIN_TERMS if t in TERMS]
    matrix = pd.DataFrame(design_matrix(laps, terms), columns=terms)

    leader = laps["driver"].eq("A").to_numpy()
    for term in ("undercut_opportunity", "overcut"):
        assert (matrix.loc[leader, term] == 0).all()
    assert (matrix.loc[laps["driver"].eq("C").to_numpy(), "undercut_threat"] == 0).all()
    assert np.isfinite(matrix.to_numpy()).all()


def replay_laps(laps=30):
    race = synthetic_race(laps=laps, total_laps=laps)
    race = features(race)
    driver = race[race["driver"].eq("B")].copy()
    driver["race_laps"] = laps
    for column in ("ahead_pitted_lag1", "behind_pitted_lag2", "ahead_pitted_lag2", "teammate_pitted_last_lap"):
        driver[column] = False
    driver["position"] = 2
    return driver


def replay_model(weight):
    terms = V2_FEATURES + ["undercut_opportunity"]
    coefficients = {t: 0.0 for t in terms}
    coefficients["undercut_opportunity"] = weight
    return {
        **choice_table(), "intercept": -6.0, "coefficients": coefficients,
        "target_stint_laps": {"global": {"SOFT": 14, "MEDIUM": 18, "HARD": 22}, "circuits": {}},
        "pace_drop_shares": [[1.0, 0.0, 0.0]] * 5, "constraints": {"max_stint_laps": None, "min_stops": None},
    }


def test_replay_feeds_the_stop_gain_of_the_replayed_tyres():
    driver = replay_laps()
    context = CONTEXTS[(2024, 1)]

    stops = {}
    for weight in (0.0, 3.0):
        counts, _ = simulate_driver(driver, replay_model(weight), np.random.default_rng(0), draws=200,
                                    context=context)
        stops[weight] = counts.mean()

    # B sits 1 s behind a car on old tyres: the undercut term brings stops
    assert stops[3.0] > stops[0.0] + 0.2


STOP_LAP = {"A": 12, "B": 16, "C": 20}


def clean_stints(drivers, compound_of, laps=30, stop_lap=STOP_LAP):
    # clean-air laps of one race: each driver two stints on new sets, the
    # second from its own stop lap
    rows = []
    for driver in drivers:
        for lap in range(2, laps + 1):
            compound = compound_of(driver, lap >= stop_lap[driver])
            life = lap - 1 if lap < stop_lap[driver] else lap - stop_lap[driver] + 1
            rows.append({"driver": driver, "compound": compound, "tyre_life": float(life), "lap_number": lap,
                         "lap_time_s": 90 + 0.05 * life - 0.05 * lap})
    return pd.DataFrame(rows)


def test_pace_parts_need_an_identified_fit():
    from src.stop_gain_data import identified_laps

    two_stints = clean_stints(["A", "B", "C"], lambda d, second: "HARD" if second else "MEDIUM")
    assert identified_laps(two_stints) is not None
    # a compound only one driver ran is left out: its offset is that driver's
    one_soft = clean_stints(["A", "B", "C", "D"], lambda d, second: "SOFT" if d == "D" and second
                            else ("HARD" if second else "MEDIUM"), stop_lap={**STOP_LAP, "D": 14})
    assert set(identified_laps(one_soft)["compound"]) == {"MEDIUM", "HARD"}
    # every car changed tyres on the same lap (a red flag): tyre age moves
    # with the lap number, so degradation and fuel slope cannot be told apart
    same_lap = clean_stints(["A", "B", "C"], lambda d, second: "HARD" if second else "MEDIUM",
                            stop_lap={"A": 16, "B": 16, "C": 16})
    assert identified_laps(same_lap) is None
