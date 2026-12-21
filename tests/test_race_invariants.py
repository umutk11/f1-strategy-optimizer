"""Physical consistency of full simulated Monza races, SC/VSC periods sampled.

Every seeded race must keep a valid classification on every lap, conserve
time, age the tyres one lap per lap and keep lap times within what a car
can do. Bounds come from the real Monza 2024 laps (data/processed).
"""

import numpy as np
import pandas as pd
import pytest

from src.race_simulator import PROCESSED_LAPS_PATH, build_setup, simulate_race

SEEDS = range(12)
# below the real race's fastest lap (81.43 s) by more than any lap noise
LAP_FLOOR_S = 79.0
# real green laps stay under 100 s apart from the start, pit and SC laps
GREEN_LAP_CEILING_S = 100.0


@pytest.fixture(scope="module")
def races():
    setup = build_setup("monza")
    return [(seed, simulate_race(setup, np.random.default_rng(seed), scenario_id=f"sim_{seed}")) for seed in SEEDS]


@pytest.fixture(scope="module")
def laps(races):
    frames = []
    for _, result in races:
        s = result.snapshots.sort_values(["driver", "lap"]).copy()
        s["lap_time"] = s.groupby("driver")["total_time"].diff().fillna(s["total_time"])
        s["age_step"] = s.groupby("driver")["tyre_age"].diff()
        s["was_pit_in"] = s.groupby("driver")["pit_in"].shift(1, fill_value=False).astype(bool)
        frames.append(s)
    table = pd.concat(frames, ignore_index=True)
    return table[table["status"].eq("RUNNING")]


def test_real_bounds_hold_for_the_real_race():
    real = pd.read_csv(PROCESSED_LAPS_PATH)
    green = real[~real["IsPitRelatedLap"].astype(bool) & real["LapNumber"].gt(1)]["LapTimeSeconds"].dropna()
    assert LAP_FLOOR_S < green.min() and green.max() < GREEN_LAP_CEILING_S


def test_positions_are_a_permutation_on_every_lap(races):
    for seed, result in races:
        for lap, group in result.snapshots.groupby("lap"):
            assert sorted(group["position"]) == list(range(1, len(group) + 1)), (seed, lap)


def test_running_order_follows_laps_and_time(races):
    for seed, result in races:
        for lap, group in result.snapshots[result.snapshots["status"].eq("RUNNING")].groupby("lap"):
            ordered = group.sort_values("position")
            key = list(zip(ordered["laps_down"], ordered["total_time"]))
            assert key == sorted(key), (seed, lap)


def test_classification_is_by_laps_then_time(races):
    for seed, result in races:
        finished = [car for car in result.race.cars if car.status == "FINISHED"]
        assert [car.position for car in finished] == sorted(car.position for car in finished)
        key = [(car.laps_down, car.total_time) for car in finished]
        assert key == sorted(key), seed
        assert finished[0].laps_down == 0 and finished[0].lap == result.race.total_laps


def test_race_time_only_moves_forward(laps):
    assert (laps["lap_time"] > 0).all()


def test_green_laps_stay_within_what_a_car_can_do(laps):
    racing = laps[laps["track_status"].eq("GREEN") & laps["lap"].gt(1) & ~laps["pit_in"] & ~laps["pit_out"]]
    assert racing["lap_time"].min() > LAP_FLOOR_S
    assert racing["lap_time"].max() < GREEN_LAP_CEILING_S


def test_neutralised_laps_are_slower_than_green_ones(laps):
    clean = laps[~laps["pit_in"] & ~laps["pit_out"] & laps["lap"].gt(1)]
    green = clean.loc[clean["track_status"].eq("GREEN"), "lap_time"].median()
    for kind in ("SC", "VSC"):
        neutral = clean.loc[clean["track_status"].eq(kind), "lap_time"]
        assert len(neutral) and neutral.median() > green + 5, kind


def test_tyres_age_one_lap_per_lap_between_stops(laps):
    steady = laps[laps["lap"].gt(1) & ~laps["pit_in"] & ~laps["was_pit_in"]]
    assert steady["age_step"].eq(1).all()


def test_pit_stops_cost_time_and_fit_another_set(races):
    for seed, result in races:
        log = result.pit_log
        assert len(log), seed
        assert (log["pit_loss"] > 10).all() and (log["pit_loss"] < 60).all(), seed
        green = log[log["track_status"].eq("green")]
        assert green["pit_loss"].median() > 20, seed
        assert (log["old_compound"] != log["new_compound"]).any(), seed


def test_every_finisher_uses_two_dry_compounds(races):
    for seed, result in races:
        for driver, strategy in result.strategies.items():
            assert len({stint.compound for stint in strategy}) >= 2, (seed, driver)
