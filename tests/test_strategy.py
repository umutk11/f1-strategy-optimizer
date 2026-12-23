import pandas as pd

from src.pit_decision import completed_stints, fit_max_stint_laps
from src.strategy import Stint, is_valid_strategy, pit_laps, strategy_from_pit_log, validate_strategy


MONZA_MAX = {"SOFT": 26, "MEDIUM": 26, "HARD": 41}


def stint_table(rows):
    return pd.DataFrame(rows, columns=["circuit", "compound", "tyre_life"])


def test_max_stint_is_a_high_quantile_shrunk_toward_global():
    rows = [("Alpha", "HARD", life) for life in range(1, 101)]
    rows += [("Beta", "HARD", 20)] * 10
    rows += [(c, compound, 10) for c in ("Alpha", "Beta") for compound in ("SOFT", "MEDIUM")]

    table = fit_max_stint_laps(stint_table(rows), quantile=0.9, prior_stints=10)

    pooled = pd.Series([life for _, _, life in rows[:110]]).quantile(0.9)
    assert table["global"] == {"SOFT": 10, "MEDIUM": 10, "HARD": round(pooled)}
    # Beta: 10 stints at 20, weighted equally with the pooled quantile
    assert table["circuits"]["Beta"]["HARD"] == round((10 * 20 + 10 * pooled) / 20)
    assert table["circuits"]["Alpha"]["HARD"] == round((100 * 90.1 + 10 * pooled) / 110)


def test_completed_stints_keep_stops_and_flag_but_not_retirements():
    def lap(driver, n, stint, compound, life, **flags):
        row = {"season": 2024, "round": 1, "circuit": "Alpha", "driver": driver, "lap_number": n,
               "stint_number": stint, "compound": compound, "tyre_life": life, "track_status": "green",
               "pit_in_raw": False, "pitted_this_lap": False, "early_stop": False, "red_flag_stop": False,
               "dnf": False, "wet_race": False}
        return {**row, **flags}

    laps = pd.DataFrame(
        [lap("AAA", n, 1, "MEDIUM", n, pit_in_raw=n == 2, pitted_this_lap=n == 2) for n in (1, 2)]
        + [lap("AAA", n, 2, "HARD", n - 2) for n in (3, 4, 5)]
        + [lap("BBB", n, 1, "SOFT", n + 3, dnf=True, pit_in_raw=n == 3) for n in (1, 2, 3)]
    )

    stints = completed_stints(laps)

    assert stints[["driver", "compound", "laps", "tyre_life"]].values.tolist() == [
        ["AAA", "MEDIUM", 2, 2], ["AAA", "HARD", 3, 3]]


def test_valid_one_and_two_stop():
    assert validate_strategy([("MEDIUM", 20), ("HARD", 33)], 53, MONZA_MAX) == []
    assert is_valid_strategy([("MEDIUM", 15), ("HARD", 23), ("MEDIUM", 15)], 53, MONZA_MAX)
    assert pit_laps([("MEDIUM", 15), ("HARD", 23), ("MEDIUM", 15)]) == [15, 38]


def test_too_long_stint_counts_used_tyre_age():
    problems = validate_strategy([("MEDIUM", 10), Stint("HARD", 40, start_age=3), ("SOFT", 3)], 53, MONZA_MAX)

    assert problems == ["stint 2 (HARD): tyres reach 43 laps old, over the 41-lap maximum"]
    assert is_valid_strategy([("MEDIUM", 12), ("HARD", 41)], 53, MONZA_MAX)
    assert not is_valid_strategy([("MEDIUM", 12), ("HARD", 41)], 53, 30)


def test_single_dry_compound_breaks_the_two_compound_rule():
    problems = validate_strategy([("HARD", 26), ("HARD", 27)], 53, MONZA_MAX)

    assert problems == ["dry race needs at least two different dry compounds (FIA two-compound rule)"]


def test_wrong_lap_sum_and_bad_stints():
    assert validate_strategy([("MEDIUM", 20), ("HARD", 30)], 53) == ["stints cover 50 laps, the race has 53"]
    assert "stint 2 (HARD): 0 laps, a stint needs at least 1 lap" in validate_strategy(
        [("MEDIUM", 53), ("HARD", 0)], 53)
    assert validate_strategy([("MEDIUM", 1), ("HARD", 52)], 53) == [
        "first stop at the end of lap 1, not allowed before lap 2"]
    assert validate_strategy([], 53) == ["strategy has no stints"]


def test_unknown_compound():
    problems = validate_strategy([("SUPERSOFT", 20), ("HARD", 33)], 53, MONZA_MAX)

    assert problems[0].startswith("stint 1 (SUPERSOFT): unknown compound")
    assert len(problems) == 2  # and only one known dry compound


def test_wet_race_waives_the_two_compound_rule():
    assert is_valid_strategy([("MEDIUM", 53)], 53, require_two_compounds=False)
    assert is_valid_strategy([("INTERMEDIATE", 10), ("MEDIUM", 43)], 53)
    assert not is_valid_strategy([("MEDIUM", 53)], 53)


def test_strategy_from_pit_log():
    pit_log = [
        {"lap": 38, "driver": "AAA", "old_compound": "HARD", "new_compound": "MEDIUM", "new_tyre_age": 3},
        {"lap": 20, "driver": "BBB", "old_compound": "MEDIUM", "new_compound": "HARD", "new_tyre_age": 0},
        {"lap": 15, "driver": "AAA", "old_compound": "MEDIUM", "new_compound": "HARD", "new_tyre_age": 0},
    ]

    stints = strategy_from_pit_log("AAA", "MEDIUM", 53, pit_log, start_tyre_age=2)

    assert stints == [Stint("MEDIUM", 15, 2), Stint("HARD", 23, 0), Stint("MEDIUM", 15, 3)]
    assert is_valid_strategy(stints, 53, MONZA_MAX)
    assert strategy_from_pit_log("CCC", "SOFT", 30, pit_log) == [Stint("SOFT", 30, 0)]


def test_pit_log_from_the_race_state_converts():
    from src.models import CarState, apply_pit_stop, complete_lap

    car = CarState(driver="AAA", team="T", compound="MEDIUM")
    for _ in range(20):
        complete_lap(car, 90.0)
    apply_pit_stop(car, "HARD", 5.0, 20.0, new_tyre_age=2)

    stints = strategy_from_pit_log("AAA", "MEDIUM", 53, [car.pending_stop])

    assert stints == [Stint("MEDIUM", 20), Stint("HARD", 33, 2)]


# ---------------------------------------------------------------- tyre data reach (V8)

from src import strategy as strategy_module  # noqa: E402
from src.race_simulator import strategy_text  # noqa: E402


def test_parse_strategy_text_round_trips():
    stints = [Stint("MEDIUM", 21, 1), Stint("HARD", 19), Stint("HARD", 13)]
    assert strategy_module.parse_strategy_text(strategy_text(stints)) == stints
    assert strategy_module.parse_strategy_text("M26 -> H27") == [Stint("MEDIUM", 26), Stint("HARD", 27)]


def test_observed_tyre_life_is_the_oldest_set_per_compound():
    laps = pd.DataFrame({"Compound": ["MEDIUM", "MEDIUM", "HARD", "HARD", None],
                         "TyreLife": [3.0, 21.0, 43.0, None, 50.0]})
    assert strategy_module.observed_tyre_life(laps) == {"MEDIUM": 21, "HARD": 43}


def test_fitted_race_tyre_life_at_monza_2024():
    life = strategy_module.fitted_race_tyre_life()
    assert life["MEDIUM"] == 21 and life["HARD"] == 43


def test_stints_beyond_observed_count_the_age_at_the_end_of_the_set():
    observed = {"MEDIUM": 21, "HARD": 43}

    assert strategy_module.stints_beyond_observed([("MEDIUM", 21), ("HARD", 32)], observed) == []
    beyond = strategy_module.stints_beyond_observed([("MEDIUM", 26), ("HARD", 27)], observed)
    assert beyond == [(1, Stint("MEDIUM", 26), 26, 21)]
    # a used set: 20 laps on a set that had 2 already is 22 laps old at the end
    assert strategy_module.stints_beyond_observed([("MEDIUM", 20, 2), ("HARD", 33)], observed)[0][2] == 22
    # a compound without data is not flagged
    assert strategy_module.stints_beyond_observed([("SOFT", 30)], observed) == []


def test_extrapolation_text():
    observed = {"MEDIUM": 21, "HARD": 43}
    assert strategy_module.extrapolation_text([("MEDIUM", 21), ("HARD", 32)], observed) == ""
    assert strategy_module.extrapolation_text([("MEDIUM", 26), ("HARD", 27)], observed) == (
        "its Medium stint of 26 laps on the set is longer than any Medium stint in the race data (21): "
        "the tyre model is extrapolated there")
