import math
import re

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    RACES,
    compare_strategy,
    fill_final_laps,
    in_candidate_set,
    load_race,
    modelled_strategy,
    openf1_results,
    position_errors,
    real_strategies,
    simulate_field,
    starting_grid,
    strategy_key,
    strategy_rank,
    time_errors,
    time_penalties,
)
from src.pace_model import load_circuit
from src.pit_data import CACHE_DIR
from src.race_simulator import build_setup, strategy_text
from src.strategy import Stint


# ---------------------------------------------------------------- comparison helpers

def test_position_errors_perfect_and_reversed_order():
    official = {"A": 1, "B": 2, "C": 3}
    assert position_errors({"A": 1, "B": 2, "C": 3}, official) == {"spearman": 1.0, "position_mae": 0.0, "drivers": 3}
    reversed_ = position_errors({"A": 3, "B": 2, "C": 1}, official)
    assert reversed_["spearman"] == pytest.approx(-1.0)
    assert reversed_["position_mae"] == pytest.approx(4 / 3)


def test_position_errors_use_only_drivers_in_both():
    result = position_errors({"A": 2, "B": 1, "X": 3}, {"A": 1, "B": 2, "Y": 3})
    assert result["drivers"] == 2
    assert result["position_mae"] == 1.0


def test_time_errors_bias_and_mae():
    result = time_errors({"A": 101.0, "B": 97.0, "C": 50.0}, {"A": 100.0, "B": 100.0})
    assert result == {"time_bias_s": -1.0, "time_mae_s": 2.0, "drivers": 2}


def test_strategy_rank_among_scores():
    scores = [10.0, 11.0, 12.0]
    assert strategy_rank(9.0, scores) == 1
    assert strategy_rank(11.5, scores) == 3
    assert strategy_rank(13.0, scores) == 4
    # a tie (the real strategy is itself a finalist) keeps the finalist's own rank
    assert strategy_rank(10.0, scores) == 1
    assert strategy_rank(11.0, scores) == 2
    table = pd.DataFrame({"id": ["X", "REAL", "Y"], "score": [10.0, 10.5, 12.0]})
    real = table.set_index("id").loc["REAL", "score"]
    assert strategy_rank(real, table["score"]) == 2


def rows(seeds, times, positions, time_vs_field=None):
    return pd.DataFrame({
        "seed": seeds, "race_time": times, "position": positions,
        "time_vs_field": time_vs_field if time_vs_field is not None else [t - 100 for t in times],
        "traffic_s": 0.0, "kind": "green", "valid": True,
    })


def test_compare_strategy_paired_gaps_on_common_seeds():
    best = rows([0, 1, 2, 3], [100.0, 102.0, 101.0, 103.0], [1, 2, 1, 2])
    # given in another seed order: aligned by seed
    real = rows([3, 2, 1, 0], [105.0, 102.0, 104.0, 101.0], [3, 2, 3, 1])
    result = compare_strategy(real, best, risk_weight=0.0)
    diff = np.array([1.0, 2.0, 1.0, 2.0])
    assert result["time_gap_s"] == pytest.approx(diff.mean())
    assert result["time_gap_se_s"] == pytest.approx(diff.std(ddof=1) / math.sqrt(4))
    assert result["position_gap"] == pytest.approx(0.75)
    assert result["score_gap"] == pytest.approx(1.5)
    assert result["mean_race_time_recommended"] == pytest.approx(101.5)


def test_compare_strategy_needs_the_same_seeds():
    with pytest.raises(ValueError):
        compare_strategy(rows([0, 1], [1.0, 2.0], [1, 2]), rows([0, 2], [1.0, 2.0], [1, 2]))


def test_strategy_key_matches_candidate_ids():
    assert strategy_key([Stint("MEDIUM", 15), Stint("HARD", 38)]) == "M-H_p15"
    assert strategy_key([("HARD", 18, 3), ("HARD", 21), ("MEDIUM", 14)]) == "H-H-M_p18-39"


def test_in_candidate_set_follows_the_stint_bounds():
    bounds = {"MEDIUM": (10, 26), "HARD": (13, 41)}
    assert in_candidate_set([Stint("MEDIUM", 15), Stint("HARD", 38)], 53, bounds)
    # a 43-lap Hard stint is over the 41-lap maximum
    assert not in_candidate_set([Stint("MEDIUM", 10), Stint("HARD", 43)], 53, bounds)


def test_modelled_strategy_runs_an_unknown_compound_on_the_softest_known_one():
    stints = [Stint("HARD", 19, 1), Stint("MEDIUM", 14, 1), Stint("SOFT", 2)]
    assert modelled_strategy(stints, {"HARD": 0.0, "MEDIUM": 0.29}) == [
        Stint("HARD", 19, 1), Stint("MEDIUM", 14, 1), Stint("MEDIUM", 2)]
    assert modelled_strategy(stints, {"HARD": 0.0, "MEDIUM": 0.29, "SOFT": 0.5}) == stints


# ---------------------------------------------------------------- data helpers

def hand_made_laps():
    # A: M3 -> H3 (stop at the end of lap 3, new set); B: H2(+2) -> M4 on a used set (+1)
    def lap(driver, number, compound, tyre_life, pit_in=False):
        return {"Driver": driver, "LapNumber": number, "Compound": compound, "TyreLife": tyre_life,
                "IsPitInLap": pit_in}
    laps = [lap("A", n, "MEDIUM", n, n == 3) for n in (1, 2, 3)] + [lap("A", n, "HARD", n - 3) for n in (4, 5, 6)]
    laps += [lap("B", n, "HARD", n + 2, n == 2) for n in (1, 2)] + [lap("B", n, "MEDIUM", n - 1) for n in (3, 4, 5, 6)]
    return pd.DataFrame(laps).sample(frac=1, random_state=0)


def test_real_strategies_from_the_lap_data():
    strategies = real_strategies(hand_made_laps())
    assert strategies["A"] == [Stint("MEDIUM", 3, 0), Stint("HARD", 3, 0)]
    assert strategies["B"] == [Stint("HARD", 2, 2), Stint("MEDIUM", 4, 1)]
    assert list(real_strategies(hand_made_laps(), ["B"])) == ["B"]


def test_openf1_results_status_grid_and_unclassified_order():
    raw = {
        "session_result": pd.DataFrame({
            "driver_number": [1, 2, 3, 4, 5],
            "position": [1.0, 2.0, np.nan, np.nan, 3.0],
            "number_of_laps": [51, 51, 39, 0, 50],
            "dnf": [False, False, True, False, False],
            "dns": [False, False, False, True, False],
            "dsq": [False] * 5,
            "duration": [4421.1, 4427.2, np.nan, np.nan, np.nan],
        }),
        "drivers": pd.DataFrame({"driver_number": [1, 2, 3, 4, 5], "name_acronym": ["AAA", "BBB", "CCC", "DDD", "EEE"],
                                 "team_name": ["T1", "T1", "T2", "T2", "T3"]}),
    }
    results = openf1_results(raw, {1: 2, 2: 1, 3: 3, 5: 4}).set_index("Abbreviation")
    assert results["Position"].to_dict() == {"AAA": 1, "BBB": 2, "EEE": 3, "CCC": 4, "DDD": 5}
    assert results["Status"].to_dict() == {"AAA": "Finished", "BBB": "Finished", "EEE": "+1 Lap",
                                           "CCC": "Retired", "DDD": "Did not start"}
    # not on the starting grid = pit-lane start (0)
    assert results.loc["DDD", "GridPosition"] == 0
    assert results.loc["AAA", "GridPosition"] == 2
    assert results.loc["BBB", "RaceTimeSeconds"] == 4427.2 and np.isnan(results.loc["EEE", "RaceTimeSeconds"])


def test_time_penalties_from_race_control_messages():
    race_control = pd.DataFrame({"message": [
        "FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 63 (RUS) - LEAVING THE TRACK",
        "FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 63 (RUS) - SPEEDING IN THE PIT LANE",
        "FIA STEWARDS: TURN 2 INCIDENT INVOLVING CARS 63 (RUS) AND 31 (OCO) UNDER INVESTIGATION",
        None,
    ]})
    assert time_penalties(race_control, {63: "RUS", 31: "OCO"}) == {"RUS": 15}


def test_fill_final_laps_rebuilds_a_missing_last_lap_from_the_official_time():
    laps = pd.DataFrame({
        "Driver": ["A", "A", "B", "B", "B"], "LapNumber": [1, 2, 1, 2, 3],
        "LapTimeSeconds": [90.0, 85.0, 91.0, 86.0, 84.0], "LapStartSeconds": [0.0, 90.0, 0.5, 91.5, 177.5],
        "LapEndSeconds": [90.0, 175.0, 91.5, 177.5, 261.5], "Compound": "HARD", "TyreLife": [5.0, 6.0, 1.0, 2.0, 3.0],
        "IsPitInLap": False, "IsPitOutLap": False, "PitLaneSeconds": np.nan, "Position": [1.0, 1.0, 2.0, 2.0, 2.0],
    })
    results = pd.DataFrame({"Abbreviation": ["A", "B", "C"], "Laps": [3, 3, 2],
                            "RaceTimeSeconds": [265.0, 261.5, np.nan]})
    filled = fill_final_laps(laps, results, {"A": 5})
    last = filled[filled["Driver"].eq("A") & filled["LapNumber"].eq(3)].iloc[0]
    # 265 s official - 5 s penalty - 175 s of laps 1-2
    assert last["LapTimeSeconds"] == pytest.approx(85.0)
    assert last["TyreLife"] == 7 and last["LapStartSeconds"] == 175.0 and not last["IsPitInLap"]
    # B is complete and C has no official time: unchanged
    assert len(filled) == 6 and filled["Driver"].eq("B").sum() == 3


# ---------------------------------------------------------------- real data

def test_monza_2024_real_strategies_and_a_forced_real_race():
    laps, results = load_race("monza_2024")
    strategies = real_strategies(laps)
    assert strategy_text(strategies["LEC"]) == "M15 -> H38"
    assert strategy_key(strategies["LEC"]) == "M-H_p15"
    setup = build_setup("monza", laps, results)
    official = results.set_index("Abbreviation")["Position"].astype(int)
    official = {d: int(official[d]) for d in setup.grid["Abbreviation"]}
    forced = {d: modelled_strategy(strategies[d], setup.pace_model.compound_offset) for d in official}
    races, drivers = simulate_field(setup, official, 1, 0, forced)
    assert len(races) == 1 and -1 <= races.loc[0, "spearman"] <= 1
    # every classified car ran its real pit laps and compounds; a lapped car's
    # last stint can end a lap earlier or later than in the real race
    ran = drivers.set_index("driver")["strategy"]
    assert len(ran) >= 15
    for driver, text in ran.items():
        expected = strategy_text(forced[driver]).split(" -> ")
        stints = text.split(" -> ")
        assert stints[:-1] == expected[:-1], driver
        last, real_last = re.fullmatch(r"(\w)(\d+)(.*)", stints[-1]), re.fullmatch(r"(\w)(\d+)(.*)", expected[-1])
        assert (last[1], last[3]) == (real_last[1], real_last[3]), driver
        assert abs(int(last[2]) - int(real_last[2])) <= 1, driver
    assert ran["LEC"] == "M15 -> H38"


def test_monza_2023_entry_keeps_the_monza_models():
    monza, monza_2023 = load_circuit("monza"), load_circuit("monza_2023")
    assert monza["season"] == 2024 and monza_2023["season"] == 2023
    assert monza_2023["total_laps"] == 51
    same = ["pit_loss_s", "pit_loss_in_lap_s", "pit_model_circuit", "overtake_factor", "fuel_s_per_kg"]
    assert {k: monza[k] for k in same} == {k: monza_2023[k] for k in same}
    assert RACES["monza_2023"]["circuit"] == "monza_2023"


def test_starting_grid_does_not_cache_an_empty_answer(tmp_path, monkeypatch):
    monkeypatch.setattr("src.backtest.fetch_json", lambda endpoint, params: [])
    with pytest.raises(RuntimeError):
        starting_grid(tmp_path, 1218)
    assert not (tmp_path / "starting_grid.json").exists()
    monkeypatch.setattr("src.backtest.fetch_json",
                        lambda endpoint, params: [{"driver_number": 55, "position": 1}, {"driver_number": 1, "position": 2}])
    assert starting_grid(tmp_path, 1218) == {55: 1, 1: 2}
    assert (tmp_path / "starting_grid.json").exists()


@pytest.mark.skipif(not (CACHE_DIR / "9157" / "laps.json").exists(), reason="OpenF1 Monza 2023 cache not present")
def test_monza_2023_from_the_openf1_cache():
    if not (CACHE_DIR / "9157" / "starting_grid.json").exists():
        pytest.skip("starting grid not cached")
    laps, results = load_race("monza_2023")
    assert laps["LapNumber"].max() == 51
    official = results.set_index("Abbreviation")
    assert official.loc["VER", "Position"] == 1 and official.loc["SAI", "GridPosition"] == 1
    assert official.loc["TSU", "Status"] == "Did not start"
    # every classified lead-lap car has all 51 laps (OpenF1 leaves out some last laps)
    lead_lap = official.index[official["Laps"].eq(51)]
    assert laps[laps["Driver"].isin(lead_lap)].groupby("Driver").size().eq(51).all()
    strategies = real_strategies(laps)
    assert strategy_text(strategies["VER"]) == "M20 -> H31"
    assert strategy_text(strategies["SAI"]) == "M19 -> H32"
