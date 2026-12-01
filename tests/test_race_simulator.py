import numpy as np
import pandas as pd
import pytest

from src.models import FINISHED, RETIRED
from src.pace_model import NoiseModel, PaceModel
from src.pit_data import DRY_COMPOUNDS
from src.pit_decision import load_model, with_max_stint_limits
from src.race_simulator import (
    RaceSetup,
    StartModel,
    build_setup,
    pace_drop,
    restrict_compound_choice,
    simulate_race,
)
from src.strategy import Stint, validate_strategy


TOTAL_LAPS = 6
# no noise, no tyre or fuel effects: lap time is the base pace, so every gap is known
BASE_PACE = {"AAA": 80.0, "BBB": 82.0, "CCC": 90.0}


def synthetic_setup(start_tyre_age=None):
    pace_model = PaceModel(
        driver_base_pace=BASE_PACE,
        compound_offset={"MEDIUM": 0.0, "HARD": 0.0},
        degradation_rate={"MEDIUM": 0.0, "HARD": 0.0},
        fuel_s_per_kg=0.0,
        start_fuel_kg=0.0,
        total_laps=TOTAL_LAPS,
    )
    circuit = {
        "circuit_name": "Test", "total_laps": TOTAL_LAPS, "pit_loss_s": 25.0,
        "pit_loss_in_lap_s": 5.0, "pit_model_circuit": "Monza",
    }
    pit_model = with_max_stint_limits(load_model(), "Monza")
    return RaceSetup(
        circuit=circuit,
        pace_model=pace_model,
        noise_model=NoiseModel(driver_std={}, default_std=0.0, autocorrelation=0.0),
        start_model=StartModel(loss_s=0.0, grid_slot_s=0.0, noise_std=0.0),
        pit_model=restrict_compound_choice(pit_model, pace_model.compound_offset),
        grid=pd.DataFrame({
            "Abbreviation": list(BASE_PACE), "TeamName": ["T1", "T2", "T3"], "GridPosition": [1.0, 2.0, 3.0],
        }),
        start_compounds={driver: "MEDIUM" for driver in BASE_PACE},
        start_tyre_age=start_tyre_age or {driver: 0 for driver in BASE_PACE},
    )


ONE_STOP = [Stint("MEDIUM", 4), Stint("HARD", 2)]
NO_STOP = [Stint("MEDIUM", TOTAL_LAPS)]


def run(setup, seed=0, aaa=ONE_STOP, **kwargs):
    strategies = {"AAA": aaa, "BBB": NO_STOP, "CCC": NO_STOP}
    return simulate_race(setup, np.random.default_rng(seed), forced_strategies=strategies, **kwargs)


def car(result, driver):
    return next(c for c in result.race.cars if c.driver == driver)


@pytest.fixture(scope="module")
def monza_setup():
    return build_setup("monza")


def test_every_car_completes_the_race():
    result = run(synthetic_setup())

    assert all(c.lap == TOTAL_LAPS and c.status == FINISHED for c in result.race.cars)
    assert set(result.snapshots["lap"]) == set(range(1, TOTAL_LAPS + 1))


def test_stop_costs_the_sampled_pit_loss():
    with_stop = run(synthetic_setup(), seed=3)
    without_stop = run(synthetic_setup(), seed=3, aaa=NO_STOP)

    loss = with_stop.pit_log.loc[with_stop.pit_log["driver"] == "AAA", "pit_loss"].item()
    assert 24.0 < loss < 45.0
    assert car(without_stop, "AAA").total_time == pytest.approx(TOTAL_LAPS * 80.0)
    assert car(with_stop, "AAA").total_time - car(without_stop, "AAA").total_time == pytest.approx(loss)


def test_stop_fits_new_compound_and_resets_tyre_age():
    result = run(synthetic_setup())
    aaa = result.snapshots[result.snapshots["driver"] == "AAA"].set_index("lap")

    assert aaa.loc[4, "pit_in"] and aaa.loc[4, "compound"] == "HARD"
    assert aaa.loc[5, "pit_out"] and aaa.loc[5, "tyre_age"] == 1
    assert aaa.loc[TOTAL_LAPS, "tyre_age"] == 2
    assert car(result, "AAA").pit_stops == 1
    assert result.strategies["AAA"] == ONE_STOP


@pytest.mark.parametrize("seed", range(5))
def test_car_rejoins_between_the_right_cars(seed):
    # AAA crosses the lap-5 line at 400 s + its 24-42 s stop, between BBB
    # (410 s) and CCC (450 s) whatever the sampled stop
    result = run(synthetic_setup(), seed=seed)
    stop = result.pit_log.iloc[0]

    assert (stop["lap"], stop["position_before"], stop["position_after"]) == (4, 1, 2)
    assert (stop["rejoin_ahead"], stop["rejoin_behind"]) == ("BBB", "CCC")
    assert [c.driver for c in result.race.cars] == ["BBB", "AAA", "CCC"]


@pytest.mark.parametrize("seed", range(5))
def test_model_driven_car_is_forced_to_stop_at_max_stint(seed):
    # 24 laps on the Mediums at the start; Monza's Medium limit is 26 and no
    # stop is allowed on lap 1, so the latest stop is at the end of lap 2
    setup = synthetic_setup(start_tyre_age={"AAA": 24, "BBB": 0, "CCC": 0})
    result = simulate_race(
        setup, np.random.default_rng(seed), forced_strategies={"BBB": NO_STOP, "CCC": NO_STOP}
    )

    first = result.strategies["AAA"][0]
    assert first == Stint("MEDIUM", 2, 24)
    assert "AAA" not in result.invalid


def test_retired_car_stops_running():
    result = run(synthetic_setup(), retirements={"CCC": 3})

    assert car(result, "CCC").status == RETIRED
    assert car(result, "CCC").lap == 3
    assert result.race.cars[-1].driver == "CCC"
    assert "CCC" not in result.strategies


def test_pace_drop_matches_rolling_mean_definition():
    assert np.isnan(pace_drop([80.0, 80.0]))
    # rolling means 80, 80.333, 81 -> latest minus best so far
    assert pace_drop([80.0, 80.0, 80.0, 81.0, 82.0]) == pytest.approx(1.0)


def test_seeded_race_is_reproducible(monza_setup):
    first = simulate_race(monza_setup, np.random.default_rng(7))
    second = simulate_race(monza_setup, np.random.default_rng(7))
    other = simulate_race(monza_setup, np.random.default_rng(8))

    pd.testing.assert_frame_equal(first.snapshots, second.snapshots)
    pd.testing.assert_frame_equal(first.pit_log, second.pit_log)
    assert not first.snapshots.equals(other.snapshots)


@pytest.mark.parametrize("seed", range(5))
def test_monza_strategies_are_valid_and_use_two_compounds(monza_setup, seed):
    result = simulate_race(monza_setup, np.random.default_rng(seed))
    total = monza_setup.circuit["total_laps"]
    max_stint = monza_setup.pit_model["constraints"]["max_stint_laps"]

    assert result.invalid == {}
    for c in result.race.cars:
        assert c.status == FINISHED
        # lapped cars take the flag one lap early
        assert c.lap == total - c.laps_down
        strategy = result.strategies[c.driver]
        assert validate_strategy(strategy, c.lap, max_stint) == []
        assert len({s.compound for s in strategy} & set(DRY_COMPOUNDS)) >= 2
        assert sum(s.laps for s in strategy) == c.lap
        assert len(strategy) - 1 == c.pit_stops
