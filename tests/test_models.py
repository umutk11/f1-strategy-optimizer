import math

import pandas as pd
import pytest

from src.models import (
    RETIRED,
    SNAPSHOT_COLUMNS,
    CarState,
    RaceState,
    complete_lap,
    create_cars,
    format_gap,
    is_pit_in_lap,
    replay_race,
    timing_snapshot,
    update_timing,
)


def race_with(*cars):
    return RaceState(circuit_name="Test", total_laps=10, cars=list(cars))


def car_after_laps(driver, lap_times):
    car = CarState(driver=driver, team="Team", compound="MEDIUM")
    for lap_time in lap_times:
        complete_lap(car, lap_time)
    return car


def test_create_cars_follows_grid_and_puts_pit_lane_start_last():
    results = pd.DataFrame({
        "Abbreviation": ["AAA", "BBB", "CCC"],
        "TeamName": ["T1", "T2", "T3"],
        "GridPosition": [2.0, 0.0, 1.0],
    })
    compounds = {"AAA": "MEDIUM", "BBB": "HARD", "CCC": "SOFT"}

    cars = create_cars(results, compounds)

    assert [car.driver for car in cars] == ["CCC", "AAA", "BBB"]
    assert [car.position for car in cars] == [1, 2, 3]
    assert cars[2].compound == "HARD"


def test_complete_lap_updates_time_distance_and_tyre_age():
    car = car_after_laps("AAA", [90.0, 89.5])

    assert car.lap == 2
    assert car.distance_completed == 2.0
    assert car.total_time == pytest.approx(179.5)
    assert car.tyre_age == 2


def test_cars_are_ordered_by_distance_then_total_time():
    slow = car_after_laps("SLOW", [92.0, 92.0])
    fast = car_after_laps("FAST", [90.0, 90.0])
    behind = car_after_laps("BEHIND", [80.0])
    race = race_with(behind, slow, fast)

    update_timing(race)

    assert [car.driver for car in race.cars] == ["FAST", "SLOW", "BEHIND"]
    assert [car.position for car in race.cars] == [1, 2, 3]


def test_gap_and_interval_are_measured_against_the_right_car():
    race = race_with(
        car_after_laps("P3", [91.0, 91.0]),
        car_after_laps("P1", [90.0, 90.0]),
        car_after_laps("P2", [90.5, 90.5]),
    )

    update_timing(race)
    p1, p2, p3 = race.cars

    assert p1.gap_to_leader == 0.0
    assert p2.gap_to_leader == pytest.approx(1.0)
    assert p3.gap_to_leader == pytest.approx(2.0)
    assert p3.interval_to_ahead == pytest.approx(1.0)
    assert all(car.gap_to_leader >= 0 for car in race.cars)


def test_lapped_car_is_shown_one_lap_down():
    leader = car_after_laps("LEAD", [90.0, 90.0, 90.0])
    lapped = car_after_laps("SLOW", [140.0, 140.0])
    race = race_with(lapped, leader)

    update_timing(race)

    assert race.cars[1].driver == "SLOW"
    # SLOW crosses the lap-2 line 100 s after LEAD, more than one lap
    assert race.cars[1].gap_to_leader == pytest.approx(100.0)
    assert race.cars[1].laps_down == 1
    assert format_gap(100.0, 1) == "+1 LAP"


def test_retired_car_is_last_and_has_no_gap():
    retired = car_after_laps("DNF", [85.0, 85.0, 85.0])
    retired.status = RETIRED
    running = car_after_laps("RUN", [90.0, 90.0])
    race = race_with(retired, running)

    update_timing(race)

    assert [car.driver for car in race.cars] == ["RUN", "DNF"]
    assert math.isnan(race.cars[1].gap_to_leader)
    assert format_gap(race.cars[1].gap_to_leader, 0, RETIRED) == "DNF"


def test_snapshot_has_one_row_per_car_with_schema_columns():
    race = race_with(car_after_laps("AAA", [90.0]), car_after_laps("BBB", [91.0]))
    race.current_lap = 1
    update_timing(race)

    snapshot = pd.DataFrame(timing_snapshot(race, scenario_id=7))

    assert list(snapshot.columns) == SNAPSHOT_COLUMNS
    assert snapshot["position"].tolist() == [1, 2]
    assert (snapshot["scenario_id"] == 7).all()


def test_replay_race_writes_one_snapshot_per_lap():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA", "BBB", "BBB"],
        "LapNumber": [1, 2, 1, 2],
        "LapTimeSeconds": [90.0, 90.0, 89.0, 92.0],
        "Compound": ["MEDIUM"] * 4,
        "TyreLife": [1, 2, 1, 2],
        "StintNumber": [1, 1, 1, 1],
        "IsSafetyCarLap": [False] * 4,
    })
    results = pd.DataFrame({
        "Abbreviation": ["AAA", "BBB"],
        "TeamName": ["T1", "T2"],
        "GridPosition": [1.0, 2.0],
        "Status": ["Finished", "Finished"],
    })

    race, snapshots = replay_race(laps, results, "Test", total_laps=2)

    assert len(snapshots) == 4
    lap_one = snapshots[snapshots["lap"] == 1]
    assert lap_one["driver"].tolist() == ["BBB", "AAA"]
    assert [car.driver for car in race.cars] == ["AAA", "BBB"]
    assert race.cars[1].gap_to_leader == pytest.approx(1.0)


def test_pit_in_flag_is_set_only_on_planned_pit_in_laps():
    car = CarState(driver="AAA", team="Team", compound="MEDIUM", pit_laps=[2, 4])
    flags = []
    for _ in range(5):
        complete_lap(car, 90.0)
        flags.append(car.pit_in)

    assert flags == [False, True, False, True, False]
    assert is_pit_in_lap(car, 2) and not is_pit_in_lap(car, 3)


def test_car_without_planned_stops_never_gets_pit_in_flag():
    car = CarState(driver="AAA", team="Team", compound="MEDIUM")
    for _ in range(5):
        complete_lap(car, 90.0)
        assert car.pit_in is False


def test_snapshot_shows_pit_in_column():
    stopping = CarState(driver="AAA", team="Team", compound="MEDIUM", pit_laps=[1])
    complete_lap(stopping, 90.0)
    race = race_with(stopping, car_after_laps("BBB", [91.0]))
    race.current_lap = 1
    update_timing(race)

    snapshot = pd.DataFrame(timing_snapshot(race, scenario_id=1))

    assert SNAPSHOT_COLUMNS[-1] == "pit_in"
    assert snapshot.set_index("driver")["pit_in"].to_dict() == {"AAA": True, "BBB": False}


def test_replay_race_marks_real_pit_in_laps():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA", "BBB", "BBB", "CCC"],
        "LapNumber": [1, 2, 1, 2, 1],
        "LapTimeSeconds": [90.0, 90.0, 89.0, 92.0, 95.0],
        "Compound": ["MEDIUM"] * 5,
        "TyreLife": [1, 2, 1, 2, 1],
        "StintNumber": [1] * 5,
        "IsSafetyCarLap": [False] * 5,
        "IsPitInLap": [False, False, True, False, True],
    })
    results = pd.DataFrame({
        "Abbreviation": ["AAA", "BBB", "CCC"],
        "TeamName": ["T1", "T2", "T3"],
        "GridPosition": [1.0, 2.0, 3.0],
        "Status": ["Finished", "Finished", "Retired"],
    })

    _, snapshots = replay_race(laps, results, "Test", total_laps=2)

    # CCC retires in the pits on lap 1; the flag must not carry over to lap 2
    pit_in_rows = snapshots[snapshots["pit_in"]].sort_values("driver")
    assert list(zip(pit_in_rows["driver"], pit_in_rows["lap"])) == [("BBB", 1), ("CCC", 1)]
