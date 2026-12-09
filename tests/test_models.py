import math

import pandas as pd
import pytest

from src.models import (
    FINISHED,
    REFERENCE_DIR,
    RESULTS_PATH,
    RETIRED,
    SNAPSHOT_COLUMNS,
    CarState,
    RaceState,
    apply_pit_stop,
    complete_lap,
    create_cars,
    exit_if_missing,
    first_existing,
    format_gap,
    is_pit_in_lap,
    record_rejoins,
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


def test_interval_of_a_lapped_car_is_to_the_car_directly_ahead():
    # MID is on the lead lap; LAP1 and LAP2 are a lap down. Each interval is
    # measured on the line of the lap the car last finished, to the car
    # classified directly ahead, even when that car is itself lapped.
    race = race_with(
        car_after_laps("LAP2", [150.0, 150.0]),
        car_after_laps("MID", [95.0, 95.0, 95.0]),
        car_after_laps("LAP1", [140.0, 140.0]),
        car_after_laps("LEAD", [90.0, 90.0, 90.0]),
    )

    update_timing(race)
    lead, mid, lap1, lap2 = race.cars

    assert [car.driver for car in race.cars] == ["LEAD", "MID", "LAP1", "LAP2"]
    assert mid.interval_to_ahead == pytest.approx(285.0 - 270.0)
    # LAP1 vs MID on the lap-2 line (MID 190 s), not vs the leader (180 s)
    assert lap1.interval_to_ahead == pytest.approx(280.0 - 190.0)
    assert lap1.gap_to_leader == pytest.approx(280.0 - 180.0)
    # LAP2 vs the lapped LAP1, not vs MID (110 s)
    assert lap2.interval_to_ahead == pytest.approx(300.0 - 280.0)
    assert lap2.gap_to_leader == pytest.approx(300.0 - 180.0)
    assert (lap1.laps_down, lap2.laps_down) == (1, 1)


def test_car_taking_the_flag_a_lap_early_is_one_lap_down():
    # LEAD takes the flag after 3 laps (270 s); SLOW crosses its lap-2 line
    # after that, 190 s behind LEAD on that line because of a slow last lap
    # (a pit stop). That is two leader laps of time, but only one lap down.
    leader = car_after_laps("LEAD", [90.0, 90.0, 90.0])
    lapped = car_after_laps("SLOW", [95.0, 275.0])
    leader.status = lapped.status = FINISHED
    race = race_with(lapped, leader)

    update_timing(race)

    assert race.cars[1].gap_to_leader == pytest.approx(190.0)
    assert race.cars[1].laps_down == 1


def test_car_finishing_every_lap_is_on_the_lead_lap():
    # a stop on the last lap leaves SLOW more than a leader lap behind, but
    # it still completed every lap
    leader = car_after_laps("LEAD", [90.0, 90.0, 90.0])
    late_stop = car_after_laps("SLOW", [91.0, 91.0, 190.0])
    leader.status = late_stop.status = FINISHED
    race = race_with(late_stop, leader)

    update_timing(race)

    assert race.cars[1].gap_to_leader == pytest.approx(102.0)
    assert race.cars[1].laps_down == 0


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

    assert "pit_in" in SNAPSHOT_COLUMNS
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


def run_laps(race, lap_times, laps, stop=None):
    # lap_times: driver -> constant lap time; stop: (driver, lap, in_loss, out_loss)
    for _ in range(laps):
        race.current_lap += 1
        for car in race.cars:
            complete_lap(car, lap_times[car.driver])
            if stop and (car.driver, car.lap) == stop[:2]:
                apply_pit_stop(car, "HARD", stop[2], stop[3])
        update_timing(race)
        record_rejoins(race)


def three_car_race():
    return race_with(
        CarState(driver="PIT", team="T", compound="MEDIUM"),
        CarState(driver="NEAR", team="T", compound="MEDIUM"),
        CarState(driver="FAR", team="T", compound="MEDIUM"),
    )


LAP_TIMES = {"PIT": 90.0, "NEAR": 90.4, "FAR": 93.0}


def test_pit_stop_adds_time_to_in_and_out_lap_without_extra_distance():
    car = car_after_laps("AAA", [90.0, 90.0])

    apply_pit_stop(car, "HARD", in_lap_loss=5.0, out_lap_loss=20.0)

    assert car.distance_completed == 2.0
    assert car.total_time == pytest.approx(185.0)
    assert car.lap_end_times == pytest.approx([90.0, 185.0])
    assert car.pit_in and not car.pit_out

    complete_lap(car, 90.0)

    assert car.distance_completed == 3.0
    assert car.lap_end_times[-1] - car.lap_end_times[-2] == pytest.approx(110.0)
    assert car.pit_out
    complete_lap(car, 90.0)
    assert not car.pit_out
    assert car.total_time == pytest.approx(385.0)


def test_pit_stop_fits_new_tyres_and_counts_the_stop():
    car = car_after_laps("AAA", [90.0] * 15)

    apply_pit_stop(car, "HARD", 5.0, 20.0)

    assert car.compound == "HARD"
    assert car.pit_stops == 1
    assert car.tyre_age == 0
    complete_lap(car, 90.0)
    # FastF1 convention: TyreLife is 1 on the out-lap of a new set
    assert car.tyre_age == 1


def test_pitting_car_drops_behind_close_car_but_stays_ahead_of_far_car():
    race = three_car_race()

    run_laps(race, LAP_TIMES, 9)
    assert [car.driver for car in race.cars] == ["PIT", "NEAR", "FAR"]

    run_laps(race, LAP_TIMES, 1, stop=("PIT", 10, 5.0, 20.0))
    # in-lap: PIT 905.0 vs NEAR 904.0
    assert [car.driver for car in race.cars] == ["NEAR", "PIT", "FAR"]
    assert race.cars[1].interval_to_ahead == pytest.approx(1.0)

    run_laps(race, LAP_TIMES, 1, stop=("PIT", 10, 5.0, 20.0))
    assert [car.driver for car in race.cars] == ["NEAR", "PIT", "FAR"]
    assert race.cars[1].interval_to_ahead == pytest.approx(20.6)
    assert race.cars[2].interval_to_ahead == pytest.approx(8.0)


def test_rejoin_log_names_the_cars_around_the_pitting_car():
    race = three_car_race()

    run_laps(race, LAP_TIMES, 11, stop=("PIT", 10, 5.0, 20.0))

    assert len(race.pit_log) == 1
    entry = race.pit_log[0]
    assert entry["lap"] == 10 and entry["driver"] == "PIT"
    assert (entry["old_compound"], entry["new_compound"]) == ("MEDIUM", "HARD")
    assert entry["pit_loss"] == pytest.approx(25.0)
    assert (entry["position_before"], entry["position_after"]) == (1, 2)
    assert (entry["rejoin_ahead"], entry["rejoin_behind"]) == ("NEAR", "FAR")
    assert entry["gap_ahead"] == pytest.approx(20.6)
    assert entry["gap_behind"] == pytest.approx(8.0)
    assert race.cars[1].pending_stop is None


def test_rejoin_log_can_name_a_lapped_car():
    race = race_with(
        CarState(driver="LEAD", team="T", compound="MEDIUM"),
        CarState(driver="PIT", team="T", compound="MEDIUM"),
        CarState(driver="BACK", team="T", compound="MEDIUM"),
    )

    run_laps(race, {"LEAD": 85.0, "PIT": 90.0, "BACK": 120.0}, 5, stop=("PIT", 4, 5.0, 20.0))

    # PIT ends its out-lap at 475 s, between LEAD (lap 5 at 425 s) and lapped BACK (lap 4 at 480 s)
    entry = race.pit_log[0]
    assert (entry["rejoin_ahead"], entry["gap_ahead"]) == ("LEAD", pytest.approx(50.0))
    assert (entry["rejoin_behind"], entry["gap_behind"]) == ("BACK", pytest.approx(5.0))


def test_race_results_are_read_from_the_tracked_copy():
    # data/raw is not in git; the simulator reads the copy in data/reference
    assert RESULTS_PATH == REFERENCE_DIR / "monza_2024_race_results.csv"
    assert RESULTS_PATH.exists()


def test_first_existing_falls_back_and_else_names_the_first(tmp_path):
    present = tmp_path / "present.csv"
    present.write_text("x\n")
    assert first_existing(tmp_path / "missing.csv", present) == present
    assert first_existing(tmp_path / "a.csv", tmp_path / "b.csv") == tmp_path / "a.csv"


def test_exit_if_missing_names_the_path_and_the_fix(tmp_path):
    exit_if_missing([tmp_path], "unused")
    with pytest.raises(SystemExit, match="Missing input data: .*nope.csv\nrun the pipeline"):
        exit_if_missing([tmp_path / "nope.csv"], "run the pipeline")
