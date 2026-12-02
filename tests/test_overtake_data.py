import numpy as np
import pandas as pd

from src.overtake_data import add_expected_pace, add_racing_lap_index, drs_enabled, extract_battles
from src.pit_data import add_gaps


def synthetic_race(lap_times, start_offsets, season=2024, pit_in=(), status=None):
    # lap_times: driver -> lap times; lap 1 starts at start_offsets[driver]
    status = status or {}
    rows = []
    for driver, times in lap_times.items():
        start = start_offsets[driver] + np.concatenate([[0.0], np.cumsum(times)[:-1]])
        for lap, (lap_start, lap_time) in enumerate(zip(start, times), start=1):
            rows.append({"Driver": driver, "LapNumber": lap, "LapStartSeconds": lap_start,
                         "lap_time_s": lap_time})
    laps = add_gaps(pd.DataFrame(rows)).rename(columns={"Driver": "driver", "LapNumber": "lap_number"})
    end = laps["LapStartSeconds"] + laps["lap_time_s"]
    laps["position"] = end.groupby(laps["lap_number"]).rank(method="first")
    total = int(laps["lap_number"].max())
    laps = laps.assign(
        season=season, round=1, event="Test", circuit="Testring", total_laps=total,
        race_fraction=laps["lap_number"] / total, team=laps["driver"].str[0] + "-team",
        compound="MEDIUM", tyre_life=laps["lap_number"].astype(float),
        pit_in_raw=[(d, lap) in pit_in for d, lap in zip(laps["driver"], laps["lap_number"])],
        pit_out_lap=False, wet_lap=False,
        track_status=laps["lap_number"].map(lambda lap: status.get(lap, "green")),
        expected_lap_s=90.0,
    )
    laps["time_lost_s"] = laps["lap_time_s"] - laps["expected_lap_s"]
    return laps


def battle(battles, driver, lap):
    rows = battles[(battles["driver"] == driver) & (battles["lap_number"] == lap)]
    return rows.iloc[0] if len(rows) else None


def two_car_race(**kwargs):
    # BBB starts 0.6 s behind AAA and is 1 s faster on lap 4, so it passes there
    times = {"AAA": [90.0] * 8, "BBB": [90.0] * 8}
    times["BBB"][3] = 89.0
    return synthetic_race(times, {"AAA": 0.0, "BBB": 0.6}, **kwargs)


def test_pass_is_labelled_on_the_lap_the_order_changes():
    battles = extract_battles(two_car_race())

    assert not battle(battles, "BBB", 3)["passed"]
    passed = battle(battles, "BBB", 4)
    assert passed["passed"] and passed["opponent"] == "AAA"
    assert np.isclose(passed["gap_s"], 0.6) and np.isclose(passed["gap_end_s"], -0.4)
    # from lap 5 AAA is the follower, 0.4 s behind
    assert battle(battles, "AAA", 5)["opponent"] == "BBB"
    assert battle(battles, "BBB", 5) is None


def test_lap_one_pit_laps_and_neutralised_laps_are_excluded():
    laps = two_car_race(pit_in={("BBB", 6)}, status={7: "sc"})
    battles = extract_battles(laps)

    assert battle(battles, "BBB", 1) is None
    # the defender's in-lap and the follower's in-lap both drop out
    assert battle(battles, "AAA", 6) is None
    assert battle(battles, "AAA", 7) is None
    # lap 8 is the restart lap
    assert battle(battles, "AAA", 8) is None
    assert battle(battles, "AAA", 5) is not None


def test_drs_flag_follows_gap_and_lockout():
    battles_2024 = extract_battles(two_car_race())
    battles_2023 = extract_battles(two_car_race(season=2023))

    # 2024: DRS from the second racing lap, 2023: from the third
    assert battle(battles_2024, "BBB", 2)["drs_available"]
    assert not battle(battles_2023, "BBB", 2)["drs_available"]
    assert battle(battles_2023, "BBB", 3)["drs_available"]


def test_far_cars_are_not_battles_and_slow_car_has_no_drs():
    times = {"AAA": [90.0] * 5, "BBB": [90.0] * 5}
    battles = extract_battles(synthetic_race(times, {"AAA": 0.0, "BBB": 1.5}))
    assert not battles["drs_available"].any() and len(battles) == 4

    battles = extract_battles(synthetic_race(times, {"AAA": 0.0, "BBB": 6.0}))
    assert battles.empty


def test_defender_with_drs_from_its_own_car_ahead_is_a_drs_train():
    # CCC 0.6 s behind BBB, which is 0.8 s behind AAA: CCC's defender has DRS
    times = {"AAA": [90.0] * 5, "BBB": [90.0] * 5, "CCC": [90.0] * 5}
    battles = extract_battles(synthetic_race(times, {"AAA": 0.0, "BBB": 0.8, "CCC": 1.4}))

    ccc, bbb = battle(battles, "CCC", 3), battle(battles, "BBB", 3)
    assert np.isclose(ccc["opponent_gap_s"], 0.8) and ccc["defender_drs_available"]
    assert np.isnan(bbb["opponent_gap_s"]) and not bbb["defender_drs_available"]


def test_racing_lap_index_restarts_after_safety_car():
    laps = add_racing_lap_index(two_car_race(status={4: "sc", 5: "vsc"}))
    index = laps[laps["driver"] == "AAA"].set_index("lap_number")["racing_lap_index"]
    assert index.tolist() == [1, 2, 3, 0, 0, 1, 2, 3]
    assert drs_enabled(2024, index.to_numpy()).tolist() == [False, True, True, False, False, False, True, True]


def test_expected_pace_recovers_driver_gap_from_clean_air():
    # two cars 20 s apart, BBB 0.5 s/lap slower, both degrading 0.05 s/lap
    laps_n = 30
    times = {
        "AAA": [90.0 + 0.05 * lap for lap in range(laps_n)],
        "BBB": [90.5 + 0.05 * lap for lap in range(laps_n)],
    }
    laps = synthetic_race(times, {"AAA": 0.0, "BBB": 20.0}).drop(columns=["expected_lap_s", "time_lost_s"])
    laps = add_expected_pace(laps)
    racing = laps[laps["lap_number"] > 1]

    assert np.allclose(racing["time_lost_s"], 0.0, atol=1e-6)
    lap_10 = racing[racing["lap_number"] == 10].set_index("driver")["expected_lap_s"]
    assert np.isclose(lap_10["BBB"] - lap_10["AAA"], 0.5)
