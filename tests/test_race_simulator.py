import numpy as np
import pandas as pd
import pytest

from src.models import FINISHED, RETIRED, CarState, RaceState, apply_pit_stop
from src.overtake_model import (
    FOLLOW_GAP_QUANTILES_S,
    MAX_ATTACK_GAP_S,
    PASS_GAP_QUANTILES_S,
    circuit_follow_params,
    circuit_overtake_factor,
    follow_loss,
    load_overtake_model,
)
from src.pace_model import PaceModel, load_circuit
from src.pace_variability import PaceDeviation, sample_pace_deviation
from src.pit_data import DRY_COMPOUNDS
from src.pit_decision import load_model, with_max_stint_limits
from src.race_simulator import (
    RaceSetup,
    StartModel,
    battle_probability,
    build_setup,
    pace_drop,
    centred_deviation,
    raw_lap_time,
    resolve_traffic,
    restrict_compound_choice,
    simulate_race,
)
from src.strategy import Stint, validate_strategy


TOTAL_LAPS = 6
# no noise, no tyre or fuel effects: lap time is the base pace, so every gap is known
BASE_PACE = {"AAA": 80.0, "BBB": 82.0, "CCC": 90.0}


def synthetic_setup(start_tyre_age=None, base_pace=BASE_PACE, total_laps=TOTAL_LAPS,
                    overtake_factor=1.0, grid_slot_s=0.0, pace_components=None, driver_scale=None):
    pace_model = PaceModel(
        driver_base_pace=base_pace,
        compound_offset={"MEDIUM": 0.0, "HARD": 0.0},
        degradation_rate={"MEDIUM": 0.0, "HARD": 0.0},
        fuel_s_per_kg=0.0,
        start_fuel_kg=0.0,
        total_laps=total_laps,
    )
    circuit = {
        "circuit_name": "Test", "total_laps": total_laps, "pit_loss_s": 25.0,
        "pit_loss_in_lap_s": 5.0, "pit_model_circuit": "Monza", "overtake_factor": overtake_factor,
    }
    pit_model = with_max_stint_limits(load_model(), "Monza")
    return RaceSetup(
        circuit=circuit,
        pace_model=pace_model,
        pace_components=pace_components or {},
        mean_tyre_life=10.0,
        start_model=StartModel(loss_s=0.0, grid_slot_s=grid_slot_s, noise_std=0.0),
        pit_model=restrict_compound_choice(pit_model, pace_model.compound_offset),
        grid=pd.DataFrame({
            "Abbreviation": list(base_pace),
            "TeamName": [f"T{i}" for i in range(len(base_pace))],
            "GridPosition": [float(i + 1) for i in range(len(base_pace))],
        }),
        start_compounds={driver: "MEDIUM" for driver in base_pace},
        start_tyre_age=start_tyre_age or {driver: 0 for driver in base_pace},
        driver_scale=driver_scale or {},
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


@pytest.mark.parametrize("seed", range(10))
def test_lapped_car_at_max_stint_on_its_expected_last_lap_stays_valid(seed):
    # Regression (M11 -> H42): CCC is one lap down at the end of lap 52 with
    # the Hards at the 41-lap limit, so lap 52 looked like its last; the
    # leader's stop on lap 52 un-laps it and it runs lap 53. The worn-out set
    # must be changed on lap 52 (or the car takes the flag in the pit lane).
    setup = synthetic_setup(base_pace={"AAA": 80.0, "CCC": 81.25}, total_laps=53)
    limits = {"SOFT": 26, "MEDIUM": 11, "HARD": 41}
    setup.pit_model = {**setup.pit_model, "intercept": -50.0,
                       "constraints": {**setup.pit_model["constraints"], "max_stint_laps": limits}}
    result = simulate_race(setup, np.random.default_rng(seed),
                           forced_strategies={"AAA": [Stint("MEDIUM", 52), Stint("HARD", 1)]})
    ccc = car(result, "CCC")
    strategy = result.strategies["CCC"]

    assert result.snapshots.query("driver == 'CCC' and lap == 52")["laps_down"].item() == 1
    assert strategy[:2] == [Stint("MEDIUM", 11), Stint("HARD", 41)]
    assert validate_strategy(strategy, ccc.lap, limits) == []
    assert len(strategy) - 1 == ccc.pit_stops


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


DEVIATION = {"lap_std": 0.5, "lap_autocorrelation": 0.5, "driver_slope_std": 0.05}


def test_clean_air_lap_adds_the_deviation_at_the_tyre_life_in_use():
    setup = synthetic_setup()
    deviation = PaceDeviation(noise=np.arange(10) * 0.1, degradation_slope=0.02)
    aaa = CarState(driver="AAA", team="T0", lap=4, total_time=320.0, compound="MEDIUM", tyre_age=7)
    rng = np.random.default_rng(0)

    # lap 1 is the start model alone
    assert raw_lap_time(setup, aaa, 1, deviation, 0, rng) == pytest.approx(80.0)
    assert raw_lap_time(setup, aaa, 5, deviation, 0, rng) == pytest.approx(80.0 + 0.4 + 0.02 * 8)
    # out-lap: the old set, one lap older, not the new one
    aaa.lap_end_times.append(aaa.total_time)
    apply_pit_stop(aaa, "HARD", 0.0, 20.0)
    assert raw_lap_time(setup, aaa, 5, deviation, 0, rng) == pytest.approx(80.0 + 0.4 + 0.02 * 8)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_race_laps_follow_the_drawn_deviation_and_nothing_else(scale):
    # one car, no stop: every lap after the start is the base pace plus the
    # process drawn first from the race rng, centred on its race mean (no
    # race-constant offset on top)
    setup = synthetic_setup(base_pace={"AAA": 80.0}, pace_components=DEVIATION, driver_scale={"AAA": scale})
    result = simulate_race(setup, np.random.default_rng(5), forced_strategies={"AAA": NO_STOP})

    drawn = centred_deviation(sample_pace_deviation(DEVIATION, TOTAL_LAPS, np.random.default_rng(5), scale),
                              setup.mean_tyre_life)
    lap_times = np.diff([0.0, *car(result, "AAA").lap_end_times])
    # tyre life = lap number on a new starting set
    assert lap_times[1:] == pytest.approx([80.0 + drawn.at(lap, lap) for lap in range(2, TOTAL_LAPS + 1)])


def test_centred_deviation_has_no_race_mean_at_the_mean_tyre_life():
    deviation = PaceDeviation(noise=np.array([0.2, -0.4, 0.5]), degradation_slope=0.01)

    centred = centred_deviation(deviation, 15.0)

    assert centred.degradation_slope == deviation.degradation_slope
    assert centred.noise.mean() + 15.0 * centred.degradation_slope == pytest.approx(0.0)
    assert centred.at(2, 15.0) - deviation.at(2, 15.0) == pytest.approx(-(0.1 + 0.15))


def test_seeded_race_is_reproducible(monza_setup):
    first = simulate_race(monza_setup, np.random.default_rng(7))
    second = simulate_race(monza_setup, np.random.default_rng(7))
    other = simulate_race(monza_setup, np.random.default_rng(8))

    pd.testing.assert_frame_equal(first.snapshots, second.snapshots)
    pd.testing.assert_frame_equal(first.pit_log, second.pit_log)
    pd.testing.assert_frame_equal(first.overtake_log, second.overtake_log)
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


# ---------------------------------------------------------------- traffic

PAIR_PACE = {"SLO": 82.0, "FAS": 80.0}
# odds multipliers that make a pass (almost) impossible or certain
NO_PASS, SURE_PASS = 1e-9, 1e9


def lap_start(setup, gaps, lap=5, laps_done=None):
    # cars in road order at the start of `lap`, each `gaps` behind the car ahead
    cars, total_time = [], 400.0
    for index, (driver, gap) in enumerate(zip(setup.pace_model.driver_base_pace, [0.0] + gaps)):
        total_time += gap
        cars.append(CarState(driver=driver, team=f"T{index}", lap=(laps_done or {}).get(driver, lap - 1),
                             total_time=total_time, compound="MEDIUM", tyre_age=lap - 1))
    return RaceState(circuit_name="Test", total_laps=10, cars=cars, current_lap=lap)


def race_car(race, driver):
    return next(c for c in race.cars if c.driver == driver)


def resolve(setup, race, seed=0):
    # clean-air laps are the base pace (no noise, fuel or tyre effects);
    # returns each car's line-crossing time
    lap_times = {c.driver: setup.pace_model.driver_base_pace[c.driver] for c in race.cars}
    final = resolve_traffic(setup, race, lap_times, np.random.default_rng(seed))
    return {d: race_car(race, d).total_time + t for d, t in final.items()}


def circuit_follow(setup):
    # the follow parameters resolve_traffic uses at the setup's circuit
    return circuit_follow_params(setup.overtake_model["follow"], setup.circuit["pit_model_circuit"],
                                 setup.circuit.get("season", 2024), setup.circuit_features)


def test_fast_car_close_behind_is_held_up_and_the_penalty_is_recorded():
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7])

    end = resolve(setup, race)

    # FAS is 2 s/lap faster in clean air but stays behind
    assert end["FAS"] >= end["SLO"] + FOLLOW_GAP_QUANTILES_S[0]
    fas = race_car(race, "FAS")
    assert fas.traffic_penalty == pytest.approx(end["FAS"] - (400.7 + 80.0))
    assert fas.traffic_penalty > 0
    assert race_car(race, "SLO").traffic_penalty == 0.0
    battle = race.overtake_log[0]
    assert (battle["attacker"], battle["defender"], battle["success"]) == ("FAS", "SLO", False)
    assert battle["pace_advantage"] == pytest.approx(2.0)
    assert battle["drs"]


def test_successful_pass_puts_the_attacker_ahead():
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=SURE_PASS)
    race = lap_start(setup, [0.7])

    end = resolve(setup, race)

    assert race.overtake_log[0]["success"]
    assert sorted(end, key=end.get) == ["FAS", "SLO"]
    assert end["SLO"] >= end["FAS"] + PASS_GAP_QUANTILES_S[0]


def test_slower_car_close_behind_is_towed_not_held_up():
    setup = synthetic_setup(base_pace={"FAS": 80.0, "SLO": 82.0}, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.5])

    resolve(setup, race)

    # dirty air minus the measured tow; the car ahead had a normal lap
    follow = circuit_follow(setup)
    assert race_car(race, "SLO").traffic_penalty == pytest.approx(follow_loss(0.5, -2.0, 0.0, follow))
    assert race_car(race, "SLO").traffic_penalty < 0


def test_following_cost_depends_on_the_circuit():
    # an equal car 1.5 s back is towed on a high-speed circuit and loses a
    # little on a slow one; an unknown circuit gets the average circuit (0 at 1.5 s)
    def penalty(circuit):
        setup = synthetic_setup(base_pace={"AAA": 80.0, "BBB": 80.0}, overtake_factor=NO_PASS)
        setup.circuit["pit_model_circuit"] = circuit
        race = lap_start(setup, [1.5])
        resolve(setup, race)
        return race_car(race, "BBB").traffic_penalty

    assert penalty("Las Vegas") < 0 < penalty("Monte Carlo")
    assert penalty("Nowhere") == 0.0


def test_a_train_passes_the_leaders_delay_back():
    # FA1 is held up behind SLO; FA2, as fast as FA1 and close behind it,
    # takes on part of FA1's lost time (train effect)
    setup = synthetic_setup(base_pace={"SLO": 82.0, "FA1": 80.0, "FA2": 80.0}, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7, 0.8])

    end = resolve(setup, race)

    follow = circuit_follow(setup)
    fa1 = race_car(race, "FA1").traffic_penalty
    assert fa1 > 1.0
    assert race_car(race, "FA2").traffic_penalty == pytest.approx(follow_loss(0.8, 0.0, fa1, follow))
    assert sorted(end, key=end.get) == ["SLO", "FA1", "FA2"]


def test_drs_train_lowers_the_pass_probability():
    setup = synthetic_setup(base_pace=PAIR_PACE)
    defender, attacker = lap_start(setup, [0.6]).cars

    alone, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5)
    in_train, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5, defender_gap=0.7)
    far_ahead, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5, defender_gap=3.0)

    assert in_train < alone == far_ahead


def test_penalty_resets_to_zero_in_clean_air():
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7])
    resolve(setup, race)
    assert race_car(race, "FAS").traffic_penalty > 0

    # next lap, with the car ahead out of reach
    race_car(race, "FAS").total_time = race_car(race, "SLO").total_time + 5.0
    resolve(setup, race)

    assert race_car(race, "FAS").traffic_penalty == 0.0


def test_drs_range_raises_the_pass_probability():
    setup = synthetic_setup(base_pace=PAIR_PACE)
    defender, attacker = lap_start(setup, [0.8]).cars

    in_drs, drs = battle_probability(setup, attacker, defender, 0.8, 2.0, lap_number=5)
    locked, locked_drs = battle_probability(setup, attacker, defender, 0.8, 2.0, lap_number=1)
    outside, outside_drs = battle_probability(setup, attacker, defender, 1.5, 2.0, lap_number=5)

    assert drs and not locked_drs and not outside_drs
    assert in_drs > locked
    assert in_drs > outside


def test_monaco_like_circuit_makes_passing_harder():
    monza = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=load_circuit("monza")["overtake_factor"])
    monaco = synthetic_setup(base_pace=PAIR_PACE,
                             overtake_factor=circuit_overtake_factor(load_overtake_model(), "Monte Carlo"))
    defender, attacker = lap_start(monza, [0.5]).cars

    def passes(setup):
        count = 0
        for seed in range(400):
            race = lap_start(setup, [0.5])
            resolve(setup, race, seed)
            count += race.overtake_log[0]["success"]
        return count

    assert (battle_probability(monaco, attacker, defender, 0.5, 2.0, 5)[0]
            < battle_probability(monza, attacker, defender, 0.5, 2.0, 5)[0])
    assert passes(monaco) < passes(monza) / 3


def test_lapped_car_neither_defends_nor_holds_up_the_leader():
    # FAS is a lap ahead, so the lapped SLO just ahead of it on the road is
    # not on the same lap (blue flags)
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7], laps_done={"SLO": 3, "FAS": 4})

    resolve(setup, race)

    assert race.overtake_log == []
    assert all(c.traffic_penalty == 0.0 for c in race.cars)


def test_car_on_its_out_lap_does_not_fight():
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7])
    fas = race_car(race, "FAS")
    fas.lap_end_times.append(fas.total_time)
    apply_pit_stop(fas, "HARD", 0.0, 20.0)

    resolve(setup, race)

    assert race.overtake_log == []
    assert fas.traffic_penalty == 0.0


TRAIN_PACE = {"AAA": 80.0, "TR1": 81.0, "TR2": 81.0, "TR3": 81.0, "TR4": 81.0}
TRAIN_LAPS = 30


@pytest.mark.parametrize("seed", range(5))
def test_rejoining_into_a_train_costs_race_time(seed):
    # Checkpoint: AAA (1 s/lap faster) stops at the end of lap 21, when the
    # four-car train is about one pit loss behind, so it rejoins in the
    # train. The same seed with the train retired on lap 2 is the clean-air run.
    setup = synthetic_setup(base_pace=TRAIN_PACE, total_laps=TRAIN_LAPS, grid_slot_s=0.6)
    strategies = {"AAA": [Stint("MEDIUM", 21), Stint("HARD", 9)],
                  **{d: [Stint("MEDIUM", TRAIN_LAPS)] for d in TRAIN_PACE if d != "AAA"}}
    train = simulate_race(setup, np.random.default_rng(seed), forced_strategies=strategies)
    clean = simulate_race(setup, np.random.default_rng(seed), forced_strategies=strategies,
                          retirements={d: 2 for d in TRAIN_PACE if d != "AAA"})

    stop = train.pit_log.iloc[0]
    assert stop["pit_loss"] == clean.pit_log.iloc[0]["pit_loss"]
    assert stop["gap_ahead"] < MAX_ATTACK_GAP_S
    cost = car(train, "AAA").total_time - car(clean, "AAA").total_time
    assert cost > 0
    assert cost == pytest.approx(train.snapshots.query("driver == 'AAA'")["traffic_penalty"].sum(), abs=0.01)
    assert clean.snapshots.query("driver == 'AAA'")["traffic_penalty"].sum() == 0.0
