from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.models import FINISHED, RETIRED, CarState, RaceState, apply_pit_stop
from src.overtake_model import (
    FOLLOW_GAP_QUANTILES_S,
    MAX_ATTACK_GAP_S,
    PASS_GAP_QUANTILES_S,
    REJOIN_FOLLOW_LAPS,
    battle_overtake_probability,
    circuit_follow_params,
    circuit_overtake_factor,
    follow_loss,
    load_overtake_model,
    measured_pace_advantage,
    true_pace_logit_shift,
)
from src.pace_model import PaceModel, load_circuit
from src.pace_variability import PaceDeviation, sample_pace_deviation
from src.pit_data import DRY_COMPOUNDS
from src.pit_decision import load_model, with_max_stint_limits
from src.race_simulator import (
    RESTART_PASS_MULTIPLIER,
    RaceSetup,
    StartModel,
    StintTimes,
    battle_probability,
    build_setup,
    drs_laps,
    pace_drop,
    centred_deviation,
    race_periods,
    racing_battles,
    raw_lap_time,
    resolve_traffic,
    restrict_compound_choice,
    simulate_race,
    matched_sc_share,
)
from src.safety_car import (
    RESTART_GAP_MAX_S,
    Neutralisation,
    circuit_sc_params,
    drs_delay_laps,
    lap_time_factor,
    load_safety_car_model,
    pit_loss_factor,
    queue_gaps,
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


def test_pace_drop_of_stint_times_equals_the_convolution_bit_for_bit():
    rng = np.random.default_rng(3)
    for scale in (0.05, 1.0, 5.0):
        times = StintTimes()
        for k, lap in enumerate(80 + rng.normal(0, scale, 30)):
            times.append(float(lap))
            if k % 7 == 3:
                times = times.copy()
            expected = pace_drop(list(times))
            assert np.isnan(expected) if len(times) < 3 else pace_drop(times) == expected
    # a NaN window mean stays the best, as recent.min()
    times = StintTimes([80.0, float("nan"), 80.0, 81.0, 82.0, 83.0])
    assert np.isnan(pace_drop(times)) and np.isnan(pace_drop(list(times)))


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


@pytest.mark.parametrize("seed", range(8))
def test_gap_and_interval_are_never_negative_in_a_simulated_race(monza_setup, seed):
    # whole Monza races with sampled SC/VSC periods, pit stops, passes and
    # lapped cars; one car retires so a NaN gap row is in the table too
    result = simulate_race(monza_setup, np.random.default_rng(seed), retirements={"OCO": 20})
    snapshots = result.snapshots
    running = snapshots[snapshots["status"] != RETIRED]
    retired = snapshots[snapshots["status"] == RETIRED]

    assert (running["gap_to_leader"] >= 0).all()
    assert (running["interval_to_ahead"] >= 0).all()
    assert running.loc[running["position"] == 1, "gap_to_leader"].eq(0).all()
    assert not retired.empty and retired["gap_to_leader"].isna().all()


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


def held_up_end(setup, race, lap_times, mistakes=None, pace=None):
    # FAS's line crossing (and the held-up penalty) behind SLO on these laps
    for c in race.cars:
        c.traffic_penalty = 0.0
    final = resolve_traffic(setup, race, lap_times, np.random.default_rng(0), pace=pace, mistakes=mistakes)
    return race_car(race, "FAS").total_time + final["FAS"]


def test_a_held_up_driver_loses_the_whole_of_its_mistake():
    # regression: the mistake was taken for lap noise and scaled by the
    # follow model's sqrt(1 - w^2) (a 6 s mistake cost ALO about 3.5 s)
    setup = synthetic_setup(base_pace={"SLO": 80.0, "FAS": 80.0}, overtake_factor=NO_PASS)
    race = lap_start(setup, [0.7])
    lap_times = dict(setup.pace_model.driver_base_pace)
    clean = held_up_end(setup, race, lap_times)
    assert race_car(race, "FAS").traffic_penalty != 0  # held up (follows SLO)
    with_mistake = held_up_end(setup, race, {**lap_times, "FAS": lap_times["FAS"] + 6.0}, {"FAS": 6.0})
    assert with_mistake - clean == pytest.approx(6.0)


def test_a_held_up_driver_keeps_the_whole_of_its_degradation_trait():
    # the trait is pace (expected_lap_time), not lap noise the follow model
    # scales: held up, FAS crosses the line where a FAS whose base pace is
    # slower by the trait's seconds would
    import dataclasses
    from src.driver_traits import NEUTRAL
    from src.race_simulator import degradation_trait_s, expected_lap_time

    base = synthetic_setup(base_pace={"SLO": 80.0, "FAS": 80.0}, overtake_factor=NO_PASS)
    pace_model = dataclasses.replace(base.pace_model, degradation_rate={"MEDIUM": 0.05, "HARD": 0.03})
    traits = {"drivers": {"FAS": {**NEUTRAL, "degradation_multiplier": 1.08}}, "held_up_gap_s": 0.0,
              "errors": {"base_per_lap": 0.0, "loss_quantiles_s": (5.0, 6.0), "field_cost_s": 0.0}}
    setup = dataclasses.replace(base, pace_model=pace_model, driver_traits=traits)
    race = lap_start(setup, [0.7], lap=30)
    fas = race_car(race, "FAS")
    term = degradation_trait_s(setup, "FAS", "MEDIUM", fas.tyre_age + 1, 30)
    assert term > 0.05
    lap_times = {c.driver: expected_lap_time(setup, c, 30) for c in race.cars}
    slower = dataclasses.replace(pace_model, driver_base_pace={"SLO": 80.0, "FAS": 80.0 + term})
    plain = dataclasses.replace(setup, pace_model=slower, driver_traits=None)
    assert held_up_end(setup, race, lap_times) == pytest.approx(held_up_end(plain, race, lap_times))
    assert fas.traffic_penalty != 0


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
    # an equal car 1.5 s back loses less on a high-speed circuit (tow) than on
    # a slow one; an unknown circuit gets the average circuit, which loses the
    # pooled slipstream level there (V8)
    def penalty(circuit):
        setup = synthetic_setup(base_pace={"AAA": 80.0, "BBB": 80.0}, overtake_factor=NO_PASS)
        setup.circuit["pit_model_circuit"] = circuit
        race = lap_start(setup, [1.5])
        resolve(setup, race)
        return race_car(race, "BBB").traffic_penalty

    assert penalty("Las Vegas") < penalty("Nowhere") < penalty("Monte Carlo")
    base = synthetic_setup(base_pace={"AAA": 80.0, "BBB": 80.0}).overtake_model["follow"]["slipstream_base_s"]
    assert penalty("Nowhere") == pytest.approx(base * (1 - 1.5 / 2.5))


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


def test_a_faster_car_just_out_of_the_pits_loses_less_behind_a_slower_one():
    # FAS stopped at the end of lap `pit_lap`, so lap pit_lap + 1 was its
    # out-lap; in the next REJOIN_FOLLOW_LAPS laps the rejoin term applies
    # (1 s/lap faster, so the order floor does not bind)
    def penalty(pit_lap):
        setup = synthetic_setup(base_pace={"SLO": 81.0, "FAS": 80.0}, overtake_factor=NO_PASS)
        setup.overtake_model = {**setup.overtake_model,
                                "follow": {**setup.overtake_model["follow"], "rejoin_pace_share": -0.2}}
        race = lap_start(setup, [0.7], lap=10)
        if pit_lap is not None:
            race_car(race, "FAS").pit_laps = [pit_lap]
        resolve(setup, race)
        return race_car(race, "FAS").traffic_penalty, circuit_follow(setup)

    clean, follow = penalty(None)
    assert clean == pytest.approx(follow_loss(0.7, 1.0, 0.0, follow))
    assert penalty(8)[0] == pytest.approx(follow_loss(0.7, 1.0, 0.0, follow, rejoining=True))
    assert penalty(8)[0] < clean
    assert penalty(10 - REJOIN_FOLLOW_LAPS - 1)[0] < clean
    assert penalty(10 - REJOIN_FOLLOW_LAPS - 2)[0] == clean
    # a planned stop later in the race does not count
    assert penalty(12)[0] == clean


def test_drs_train_lowers_the_pass_probability():
    setup = synthetic_setup(base_pace=PAIR_PACE)
    defender, attacker = lap_start(setup, [0.6]).cars

    alone, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5)
    in_train, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5, defender_gap=0.7)
    far_ahead, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5, defender_gap=3.0)

    assert in_train < alone == far_ahead


def test_drs_laps_count_the_laps_within_drs_range_of_the_same_car():
    setup = synthetic_setup(base_pace=PAIR_PACE)
    defender, attacker = lap_start(setup, [0.6]).cars
    # overtake_model.add_drs_laps on the simulated laps
    assert [drs_laps(attacker, defender, 0.6, lap) for lap in (3, 4, 5)] == [0, 1, 2]
    assert drs_laps(attacker, defender, 0.6, 7) == 0  # a lap missed
    assert drs_laps(attacker, defender, 1.2, 8) == 0 and attacker.drs_pair is None
    assert drs_laps(attacker, defender, 0.6, 9) == 0

    fresh, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5)
    later, _ = battle_probability(setup, attacker, defender, 0.6, 1.0, 5, drs_laps=3)
    assert later < fresh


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


# ---------------------------------------------------------------- Safety Car / VSC (Phase 7b)

SC_MODEL = circuit_sc_params(load_safety_car_model(), "Monza")


def sc_race(base_pace, total_laps, periods, strategies=None, seed=0, overtake_factor=1.0, season=None,
            grid_slot_s=0.0):
    # every car on one set for the whole race unless told otherwise
    setup = synthetic_setup(base_pace=base_pace, total_laps=total_laps, overtake_factor=overtake_factor,
                            grid_slot_s=grid_slot_s)
    if season is not None:
        setup.circuit["season"] = season
    strategies = strategies or {d: [Stint("MEDIUM", total_laps)] for d in base_pace}
    return simulate_race(setup, np.random.default_rng(seed), forced_strategies=strategies,
                         neutralisations=periods)


def lap_rows(result, lap):
    return result.snapshots[result.snapshots["lap"] == lap].set_index("driver")


def test_checkpoint_same_strategy_gives_a_different_result_with_a_safety_car(monza_setup):
    # Checkpoint (Phase 7): the same forced strategy and seed, green vs an SC on laps 30-33
    strategy = {"LEC": [Stint("MEDIUM", 15), Stint("HARD", 38)]}
    green = simulate_race(monza_setup, np.random.default_rng(3), forced_strategies=strategy, neutralisations=[])
    sc = simulate_race(monza_setup, np.random.default_rng(3), forced_strategies=strategy,
                       neutralisations=[Neutralisation("sc", 30, 4)])

    assert set(green.snapshots["track_status"]) == {"GREEN"}
    assert (sc.snapshots.query("30 <= lap <= 33")["track_status"] == "SC").all()
    assert car(sc, "LEC").total_time - car(green, "LEC").total_time > 60.0
    # the field is bunched, so the classification is closer
    assert (lap_rows(sc, 53)["gap_to_leader"].max() < lap_rows(green, 53)["gap_to_leader"].max())
    assert green.strategies["LEC"] == sc.strategies["LEC"] == strategy["LEC"]


def test_green_race_is_unchanged_by_the_safety_car_model():
    # a sampled race without periods makes exactly the draws of a forced green race
    setup = synthetic_setup()
    setup.safety_car = SC_MODEL
    seeds = [s for s in range(40) if not race_periods(setup, TOTAL_LAPS, None,
                                                      np.random.default_rng(s).spawn(1)[0])[0]]
    sampled = run(setup, seed=seeds[0])
    forced_green = run(setup, seed=seeds[0], neutralisations=[])
    no_model = run(synthetic_setup(), seed=seeds[0])

    pd.testing.assert_frame_equal(sampled.snapshots, forced_green.snapshots)
    pd.testing.assert_frame_equal(sampled.snapshots, no_model.snapshots)


def test_sampled_periods_are_reproducible_with_the_seed():
    setup = synthetic_setup(total_laps=60)
    setup.safety_car = SC_MODEL
    draws = [race_periods(setup, 60, None, np.random.default_rng(s).spawn(1)[0])[0] for s in range(200)]
    again = [race_periods(setup, 60, None, np.random.default_rng(s).spawn(1)[0])[0] for s in range(200)]

    assert draws == again
    assert 0.3 < np.mean([any(p.kind == "sc" for p in d) for d in draws]) < 0.7


def test_no_position_changes_on_neutralised_laps():
    # FAS is 2 s/lap faster, 1 s behind after lap 1 and passes for sure when
    # racing; under the SC (laps 2-5) it cannot
    result = sc_race(PAIR_PACE, 10, [Neutralisation("sc", 2, 4)], overtake_factor=SURE_PASS, grid_slot_s=3.0)
    log = result.overtake_log

    assert log.query("lap <= 5").empty
    for lap in range(1, 6):
        rows = lap_rows(result, lap)
        assert rows.loc["SLO", "position"] == 1
        assert rows.loc["FAS", "interval_to_ahead"] >= FOLLOW_GAP_QUANTILES_S[0] - 1e-6
        assert (rows["traffic_penalty"] == 0).all()
    # racing resumes at the restart
    assert log.query("lap == 6")["success"].all()
    assert lap_rows(result, 6).loc["FAS", "position"] == 1


def test_the_field_closes_up_lap_by_lap_and_restarts_on_the_sampled_gaps():
    # SC on laps 3-6: the call lap keeps the gaps, laps 4-5 close the queue
    # up (queue_gaps), the in-lap ends at the restart gaps
    pace = {"AAA": 80.0, "BBB": 83.0, "CCC": 86.0}
    result = sc_race(pace, 10, [Neutralisation("sc", 3, 4)])
    pools = SC_MODEL["restart_gaps_s"]["groups"]
    middle = lap_time_factor(SC_MODEL, "sc", "middle")
    interval = {lap: lap_rows(result, lap).loc["BBB", "interval_to_ahead"] for lap in (2, 3, 4, 5)}

    assert interval[3] == pytest.approx(interval[2] + 3.0 * lap_time_factor(SC_MODEL, "sc", "first"), abs=2e-3)
    for lap in (4, 5):
        assert interval[lap] == pytest.approx(queue_gaps(interval[lap - 1] + 3.0 * middle, SC_MODEL), abs=2e-3)
    assert interval[3] > interval[4] > interval[5] > RESTART_GAP_MAX_S
    restart = lap_rows(result, 6)
    assert restart.loc["BBB", "interval_to_ahead"] in pools["P2"]
    assert restart.loc["CCC", "interval_to_ahead"] in pools["P3-P5"]

    # cut at the flag: the race ends under SC with the queue it has, no reset
    green = lap_rows(sc_race(pace, 10, []), 10)
    ended = sc_race(pace, 10, [Neutralisation("sc", 8, 3)])
    last = lap_rows(ended, 10)
    assert (last["track_status"] == "SC").all() and (last["status"] == FINISHED).all()
    assert RESTART_GAP_MAX_S < last.loc["CCC", "interval_to_ahead"]
    assert last.loc["CCC", "gap_to_leader"] < 0.5 * green.loc["CCC", "gap_to_leader"]


def test_car_stopping_under_sc_rejoins_behind_the_queue_and_closes_up():
    # AAA leads by 1.5 s per car and stops at the end of the call lap (lap 4)
    pace = {"AAA": 80.0, "BBB": 80.5, "CCC": 81.0, "DDD": 81.5}
    strategies = {"AAA": [Stint("MEDIUM", 4), Stint("HARD", 6)],
                  **{d: [Stint("MEDIUM", 10)] for d in ("BBB", "CCC", "DDD")}}
    result = sc_race(pace, 10, [Neutralisation("sc", 4, 4)], strategies)
    stop = result.pit_log.set_index("driver").loc["AAA"]
    out_lap = lap_rows(result, 5)

    # the cheap SC stop still costs more than the queue gaps: AAA rejoins last
    assert stop["pit_loss"] == pytest.approx(pit_loss_factor(SC_MODEL, "sc") * 25.0, rel=0.2)
    assert stop["position_after"] == 4 and out_lap.loc["AAA", "position"] == 4
    # then the queue takes most of its deficit away before the restart
    assert out_lap.loc["AAA", "interval_to_ahead"] < 0.5 * (stop["pit_loss"] - 4.5)
    assert lap_rows(result, 7).loc["AAA", "interval_to_ahead"] < RESTART_GAP_MAX_S


def test_lapped_car_unlaps_at_the_sc_restart():
    # CCC loses 10 s/lap and is a lap down from lap 8
    pace = {"AAA": 80.0, "BBB": 81.0, "CCC": 90.0}
    green = sc_race(pace, 14, [])
    sc = sc_race(pace, 14, [Neutralisation("sc", 9, 3)])

    assert lap_rows(sc, 8).loc["CCC", "laps_down"] == 1
    # behind the queue it keeps its interval until the restart
    assert lap_rows(sc, 10).loc["CCC", "interval_to_ahead"] == pytest.approx(
        lap_rows(sc, 9).loc["CCC", "interval_to_ahead"] + 9.0 * lap_time_factor(SC_MODEL, "sc", "middle"), abs=2e-3)
    restart = lap_rows(sc, 11)
    assert restart.loc["CCC", "laps_down"] == 0 and restart.loc["CCC", "position"] == 3
    assert restart.loc["CCC", "interval_to_ahead"] < RESTART_GAP_MAX_S
    assert car(green, "CCC").lap == 13 and car(sc, "CCC").lap == 14


def test_vsc_keeps_the_gaps():
    # gaps > 4 s, so no traffic: across the VSC each gap only grows by the
    # VSC factor times the pace difference
    pace = {"AAA": 80.0, "BBB": 85.0, "CCC": 92.0}
    result = sc_race(pace, 8, [Neutralisation("vsc", 3, 2)])
    factors = [lap_time_factor(SC_MODEL, "vsc", "first"), lap_time_factor(SC_MODEL, "vsc", "last")]

    assert lap_rows(result, 2).loc["BBB", "gap_to_leader"] == pytest.approx(10.0)
    assert lap_rows(result, 4).loc["BBB", "gap_to_leader"] == pytest.approx(10.0 + 5.0 * sum(factors), abs=1e-3)
    assert list(lap_rows(result, 3)["track_status"]) == ["VSC"] * 3
    assert lap_rows(result, 4)["neutral_lap_count"].eq(2).all()
    assert lap_rows(result, 5)["track_status"].eq("GREEN").all()


def test_pit_loss_is_reduced_under_sc_and_vsc():
    pace = {"AAA": 80.0, "BBB": 83.0, "CCC": 90.0}
    strategies = {"AAA": [Stint("MEDIUM", 5), Stint("HARD", 5)], "BBB": [Stint("MEDIUM", 10)],
                  "CCC": [Stint("MEDIUM", 10)]}

    def loss(periods):
        result = sc_race(pace, 10, periods, strategies, seed=4)
        return result.pit_log.loc[result.pit_log["driver"] == "AAA", "pit_loss"].item()

    green = loss([])
    assert loss([Neutralisation("sc", 4, 4)]) == pytest.approx(pit_loss_factor(SC_MODEL, "sc") * green)
    # an SC's last lap counts as under SC
    assert loss([Neutralisation("sc", 3, 3)]) == pytest.approx(pit_loss_factor(SC_MODEL, "sc") * green)
    assert loss([Neutralisation("vsc", 5, 2)]) == pytest.approx(pit_loss_factor(SC_MODEL, "vsc") * green)
    # the stop is across the edge of the period: a green stop
    assert loss([Neutralisation("vsc", 4, 2)]) == pytest.approx(green)
    assert loss([Neutralisation("sc", 6, 3)]) == pytest.approx(green)


@pytest.mark.parametrize("season", [2023, 2024])
def test_drs_is_off_until_the_restart_delay_has_passed(season):
    # FAS is held up behind SLO all race; SC on laps 3-6, restart lap 7
    result = sc_race(PAIR_PACE, 12, [Neutralisation("sc", 3, 4)], overtake_factor=NO_PASS, season=season,
                     grid_slot_s=3.0)
    log = result.overtake_log.set_index("lap")
    delay = drs_delay_laps(SC_MODEL, season)
    in_range = log["gap"] < 1.0

    assert in_range.loc[7:7 + delay].all()
    assert not log.loc[7:7 + delay - 1, "drs"].any()
    assert log.loc[7 + delay:, "drs"].equals(in_range.loc[7 + delay:])
    # after a VSC, DRS is back on the next lap
    vsc = sc_race(PAIR_PACE, 12, [Neutralisation("vsc", 3, 2)], overtake_factor=NO_PASS, season=season,
                  grid_slot_s=3.0)
    vsc_log = vsc.overtake_log.set_index("lap").loc[5:]
    assert vsc_log["gap"].lt(1.0).iloc[0] and vsc_log["drs"].equals(vsc_log["gap"] < 1.0)


def test_restart_lap_passes_get_the_measured_multiplier():
    setup = synthetic_setup(base_pace=PAIR_PACE, overtake_factor=0.2)

    def pass_chance(racing_start_lap):
        # outside DRS range, so the restart's DRS lockout does not matter
        race = lap_start(setup, [1.5], lap=12)
        race.racing_start_lap = racing_start_lap
        resolve(setup, race)
        return race.overtake_log[0]["probability"]

    green = pass_chance(1)
    assert pass_chance(12) == pytest.approx(green * RESTART_PASS_MULTIPLIER[0], rel=1e-2)
    assert pass_chance(11) == pytest.approx(green * RESTART_PASS_MULTIPLIER[1], rel=1e-2)
    assert pass_chance(10) == pytest.approx(green)


# ---------------------------------------------------------------- stop gain (V2 reactions, Task 4)

STOP_GAIN_KEYS = ["undercut_margin_ahead_s", "undercut_threat_behind_s", "overcut_value_s",
                  "neutralised_gain_s", "rejoin_cost_s", "threat_behind_lag1_s"]


def record_features(monkeypatch):
    # {lap: (deciding drivers, features)} of every pit decision of a race
    import src.race_simulator as simulator

    calls = {}
    real_pit_features = simulator.pit_features

    def recording(setup, race, cars, *args, **kwargs):
        # every feature, as without the lean path (the decisions are the same)
        features = real_pit_features(setup, race, cars, *args, **{**kwargs, "lean": False})
        calls[race.current_lap] = ([c.driver for c in cars], features)
        return features

    monkeypatch.setattr(simulator, "pit_features", recording)
    return calls


def test_pit_features_include_stop_gain_without_nan(monkeypatch):
    # CCC is 50 s/lap slower, so it is lapped from lap 3: BBB's car behind on
    # the road is then a lapped car, and AAA leads (nobody ahead)
    calls = record_features(monkeypatch)
    setup = synthetic_setup(base_pace={"AAA": 80.0, "BBB": 81.0, "CCC": 130.0}, total_laps=10)
    simulate_race(setup, np.random.default_rng(0), neutralisations=[])

    assert set(calls) == set(range(1, 10))
    lapped_laps = 0
    for lap, (drivers, features) in calls.items():
        for key in STOP_GAIN_KEYS:
            values = np.asarray(features[key], dtype=float)
            assert values.shape == (len(drivers),) and np.isfinite(values).all(), (lap, key)
        leader = drivers[list(features["position"]).index(1)]
        assert features["undercut_margin_ahead_s"][drivers.index(leader)] == 0.0
        assert features["overcut_value_s"][drivers.index(leader)] == 0.0
        if lap >= 3:
            # CCC is a lap down: no threat from it, no opportunity on BBB for it
            i = drivers.index("BBB")
            assert not features["behind_same_lap"][i]
            assert features["undercut_threat_behind_s"][i] == 0.0
            assert features["undercut_margin_ahead_s"][drivers.index("CCC")] == 0.0
            lapped_laps += 1
    assert lapped_laps > 0


def test_sc_lap_stop_gain_uses_the_reduced_pit_loss(monkeypatch, monza_setup):
    from src.stop_gain_data import stop_gain_features

    from src.race_simulator import model_pit_lane_s

    calls = record_features(monkeypatch)
    simulate_race(monza_setup, np.random.default_rng(1), neutralisations=[Neutralisation("sc", 20, 4)])
    # the deciding cars' green loss is the pit model's pit-lane time (V4 Task 3)
    green_loss = model_pit_lane_s(monza_setup.circuit)
    sc_loss = pit_loss_factor(monza_setup.safety_car, "sc") * green_loss

    _, call_lap = calls[20]
    assert np.allclose(call_lap["stop_pit_loss_s"], sc_loss)
    assert np.allclose(call_lap["green_pit_loss_s"], green_loss)
    _, green_lap = calls[19]
    assert np.allclose(green_lap["stop_pit_loss_s"], green_loss)

    # the neutralised gain is the green stop next lap against the SC stop now
    own = {key: call_lap[key] for key in (
        "compound", "tyre_life", "laps_remaining", "gap_ahead", "gap_behind", "ahead_compound",
        "ahead_tyre_life", "ahead_same_lap", "ahead_dry_compounds_used", "behind_compound",
        "behind_tyre_life", "behind_same_lap", "behind_dry_compounds_used", "pace_diff_ahead",
        "pace_diff_behind", "rejoin_gap_s", "dry_compounds_used")}
    context = {"pace": {"compound": monza_setup.pace_model.compound_offset,
                        "degradation": monza_setup.pace_model.degradation_rate},
               "follow": circuit_follow_params(monza_setup.overtake_model["follow"], "Monza",
                                               monza_setup.circuit.get("season", 2024),
                                               monza_setup.circuit_features)}
    at_sc = stop_gain_features({**own, "green_pit_loss_s": green_loss, "stop_pit_loss_s": sc_loss},
                               monza_setup.pit_model, context, monza_setup.fresh_tyre)
    at_green = stop_gain_features({**own, "green_pit_loss_s": green_loss, "stop_pit_loss_s": green_loss},
                                  monza_setup.pit_model, context, monza_setup.fresh_tyre)
    np.testing.assert_allclose(call_lap["neutralised_gain_s"], at_sc["neutralised_gain_s"])
    # a stop under the SC saves (1 - factor) x the pit loss, unless the flag is too close
    saving = call_lap["neutralised_gain_s"] - at_green["neutralised_gain_s"]
    np.testing.assert_allclose(saving[call_lap["laps_remaining"] > 3], green_loss - sc_loss)


def test_threat_lag_is_the_previous_laps_threat(monkeypatch, monza_setup):
    calls = record_features(monkeypatch)
    simulate_race(monza_setup, np.random.default_rng(2), neutralisations=[])
    for lap in range(3, 40):
        drivers, features = calls[lap]
        previous_drivers, previous = calls[lap - 1]
        threat = dict(zip(previous_drivers, previous["undercut_threat_behind_s"]))
        assert list(features["threat_behind_lag1_s"]) == [threat.get(d, 0.0) for d in drivers]


def test_lean_decisions_match_the_full_features(monkeypatch, monza_setup):
    # the lean deciding-car features (stop gain skipped off call laps, the
    # rejoin terms refined only where a pit draw needs them) decide as the
    # full ones do, green and under SC/VSC
    import src.race_simulator as simulator

    periods = [Neutralisation("sc", 18, 4), Neutralisation("vsc", 33, 2)]
    lean = [simulate_race(monza_setup, np.random.default_rng(seed), neutralisations=n)
            for seed, n in ((3, None), (4, periods))]
    real_pit_features = simulator.pit_features
    monkeypatch.setattr(simulator, "pit_features",
                        lambda *args, **kwargs: real_pit_features(*args, **{**kwargs, "lean": False}))
    full = [simulate_race(monza_setup, np.random.default_rng(seed), neutralisations=n)
            for seed, n in ((3, None), (4, periods))]
    for a, b in zip(lean, full):
        assert len(a.pit_log) > 0
        pd.testing.assert_frame_equal(a.snapshots, b.snapshots)
        pd.testing.assert_frame_equal(a.pit_log, b.pit_log)


def race_seconds(setup, seed):
    import time

    started = time.perf_counter()
    simulate_race(setup, np.random.default_rng(seed))
    return time.perf_counter() - started


def test_lazy_features_compute_the_pending_terms_once_on_first_use():
    from src.race_simulator import LazyFeatures

    calls = []

    def pending():
        calls.append(1)
        return {"projected": 2.0}

    features = LazyFeatures({"eager": 1.0}, pending)
    assert features["eager"] == 1.0 and features.get("eager") == 1.0 and "eager" in features and not calls
    assert features["projected"] == 2.0 and features["projected"] == 2.0 and len(calls) == 1
    with pytest.raises(KeyError):
        features["unknown"]
    complete = {"eager": 1.0, "projected": 2.0}
    assert dict(LazyFeatures({"eager": 1.0}, pending).complete()) == complete
    # every other read sees the pending terms too
    assert LazyFeatures({"eager": 1.0}, pending).get("projected") == 2.0
    assert "projected" in LazyFeatures({"eager": 1.0}, pending)
    assert LazyFeatures({"eager": 1.0}, pending).get("unknown", 3.0) == 3.0
    for read in (dict, lambda f: {**f}, lambda f: f.copy(), lambda f: dict(f.items()),
                 lambda f: dict(zip(f.keys(), f.values())), lambda f: {key: f[key] for key in f}):
        assert read(LazyFeatures({"eager": 1.0}, pending)) == complete
    assert len(LazyFeatures({"eager": 1.0}, pending)) == 2
    # a term written before the first read is kept
    written = LazyFeatures({"eager": 1.0}, pending)
    written["projected"] = 5.0
    assert written.complete() == {"eager": 1.0, "projected": 5.0}


# Budget of the stop-gain features: on / off time of the same races. It was
# 2x until V4; the V4 runtime work made the race code both modes share
# (traffic, timing) ~1.9x faster but the stop-gain path only ~1.3x (its cost
# fell from ~52 to ~42 ms a race, measured on/off 1.83 -> ~2.2 on the same
# machine), so the smaller stop-gain cost is a larger multiple of the faster
# baseline.
STOP_GAIN_RUNTIME_BUDGET = 2.5


def test_runtime_budget(monza_setup):
    # Off and on alternate per seed after a warm-up, and each takes the best
    # of 3 runs, so CPU frequency changes hit both modes alike.
    from dataclasses import replace

    modes = {"off": replace(monza_setup, use_stop_gain=False), "on": monza_setup}
    for setup in modes.values():
        simulate_race(setup, np.random.default_rng(99))
    totals = {"off": 0.0, "on": 0.0}
    for seed in range(20):
        best = {mode: np.inf for mode in modes}
        for _ in range(3):
            for mode, setup in modes.items():
                best[mode] = min(best[mode], race_seconds(setup, seed))
        for mode in modes:
            totals[mode] += best[mode]
    assert totals["on"] <= STOP_GAIN_RUNTIME_BUDGET * totals["off"], totals


def test_disabled_stop_gain_feeds_zeros(monkeypatch, monza_setup):
    from dataclasses import replace

    calls = record_features(monkeypatch)
    simulate_race(replace(monza_setup, use_stop_gain=False), np.random.default_rng(0))
    for _, features in calls.values():
        for key in STOP_GAIN_KEYS:
            assert not np.any(features[key])


def test_sc_call_lap_stop_share_with_sampled_safety_cars(monza_setup):
    # Regression (V2 Task 4): fed 0 for neutralised_gain_s, the refitted pit
    # model made 40.7% of SC stops on the call lap (real: 74%). The SC hazard
    # is raised so that most seeded races have an SC.
    from dataclasses import replace

    sc = monza_setup.safety_car
    hazard = {kind: {bucket: min(4 * p, 0.5) for bucket, p in h.items()} for kind, h in sc["hazard"].items()}
    setup = replace(monza_setup, safety_car={**sc, "hazard": hazard})
    call_lap, sc_stops = 0, 0
    for seed in range(40):
        log = simulate_race(setup, np.random.default_rng(1000 + seed)).pit_log
        if len(log):
            under_sc = log[log["track_status"].eq("sc")]
            sc_stops += len(under_sc)
            call_lap += int(under_sc["neutral_lap_count"].eq(1).sum())
    assert sc_stops > 100
    assert 100 * call_lap / sc_stops >= 58.0


def test_back_to_back_periods_call_the_second_one(monza_setup):
    # A one-lap VSC on lap 3 and an SC called on its restart lap 4: lap 4 is
    # the SC's call lap, not a green restart. It used to be run as green, and
    # the SC's next lap raised UnboundLocalError (no call lap had been seen).
    result = simulate_race(monza_setup, np.random.default_rng(0),
                           neutralisations=[Neutralisation("vsc", 3, 1), Neutralisation("sc", 4, 3)])
    status = result.snapshots.groupby("lap")["track_status"].first()
    assert list(status.loc[2:7]) == ["GREEN", "VSC", "SC", "SC", "SC", "GREEN"]
    assert lap_rows(result, 4)["neutral_lap_count"].eq(1).all()


def test_fresh_tyre_not_adopted_leaves_lap_times_unchanged(monza_setup):
    from dataclasses import replace

    from src.fresh_tyre import load_fresh_tyre

    params = load_fresh_tyre()
    assert params["adopted"] is False
    with_params = simulate_race(replace(monza_setup, fresh_tyre=params), np.random.default_rng(5))
    without = simulate_race(replace(monza_setup, fresh_tyre=None), np.random.default_rng(5))
    pd.testing.assert_frame_equal(with_params.snapshots, without.snapshots)


def test_adopted_fresh_tyre_delta_is_on_the_laps_after_the_out_lap():
    setup = synthetic_setup(total_laps=8)
    strategies = {"AAA": [Stint("MEDIUM", 4), Stint("HARD", 4)], "BBB": [Stint("MEDIUM", 8)],
                  "CCC": [Stint("MEDIUM", 8)]}
    fresh = {"adopted": True, "delta_s": {"HARD": [-9.0, -1.0, -0.5, 0.0, 0.0], "MEDIUM": [0.0] * 5}}

    def lap_times(params):
        setup.fresh_tyre = params
        result = simulate_race(setup, np.random.default_rng(0), forced_strategies=strategies,
                               neutralisations=[])
        times = result.snapshots[result.snapshots["driver"] == "AAA"].set_index("lap")["total_time"]
        return times.diff()

    difference = lap_times(fresh) - lap_times(None)
    # lap 5 is the out-lap (its delta sits in the pit loss), laps 6-7 are laps 2-3 on the set
    assert difference.loc[6] == pytest.approx(-1.0)
    assert difference.loc[7] == pytest.approx(-0.5)
    assert difference.loc[[2, 3, 4, 5, 8]].abs().max() == pytest.approx(0.0)


def test_rejoin_terms_are_fed_and_draw_nothing(monkeypatch, monza_setup):
    # a pit model with the rejoin terms at weight 0 races exactly as the model
    # without them (the projection draws nothing), and is fed finite values
    from dataclasses import replace

    from src.pit_decision import REJOIN_TERMS

    model = monza_setup.pit_model
    without = {**model, "coefficients": {t: w for t, w in model["coefficients"].items() if t not in REJOIN_TERMS}}
    zero = {**model, "coefficients": {**without["coefficients"], **{t: 0.0 for t in REJOIN_TERMS}}}
    base = simulate_race(replace(monza_setup, pit_model=without), np.random.default_rng(3))
    calls = record_features(monkeypatch)
    with_terms = simulate_race(replace(monza_setup, pit_model=zero), np.random.default_rng(3))

    pd.testing.assert_frame_equal(base.snapshots, with_terms.snapshots)
    pd.testing.assert_frame_equal(base.pit_log, with_terms.pit_log)
    fed = 0
    for lap, (drivers, features) in calls.items():
        for term in REJOIN_TERMS:
            values = np.asarray(features[term], dtype=float)
            assert values.shape == (len(drivers),) and np.isfinite(values).all(), (lap, term)
        fed += lap > 1 and np.any(features["rejoin_positions_lost"] > 0)
    assert fed > 0


# ---------------------------------------------------------------- pit-loss consistency (V4 Task 3)

def with_pit_lanes(setup, model_s=None, physical_s=25.0):
    # the setup with the circuit's physical pit loss and the pit model's
    # pit-lane time (model_s None: no pit_model_pit_lane_s, the fallback)
    from dataclasses import replace

    circuit = {key: value for key, value in setup.circuit.items() if key != "pit_model_pit_lane_s"}
    circuit["pit_loss_s"] = physical_s
    if model_s is not None:
        circuit["pit_model_pit_lane_s"] = model_s
    return replace(setup, circuit=circuit)


def test_model_pit_lane_time_falls_back_to_the_pit_loss():
    from src.race_simulator import model_pit_lane_s

    assert model_pit_lane_s({"pit_loss_s": 25.0, "pit_model_pit_lane_s": 24.6}) == 24.6
    assert model_pit_lane_s({"pit_loss_s": 25.0}) == 25.0


@pytest.mark.parametrize("model_s, expected", [(20.0, 20.0), (None, 25.0)])
def test_pit_model_inputs_use_the_model_pit_lane_time(monkeypatch, monza_setup, model_s, expected):
    # the deciding cars' features, the stop-gain losses and the rejoin
    # projection's loss read the pit-lane time the pit model was fitted on
    import src.race_simulator as simulator

    setup = with_pit_lanes(monza_setup, model_s)
    calls = record_features(monkeypatch)
    projected = []
    real_project = simulator.project_rejoin

    def spy(**kwargs):
        projected.append(np.asarray(kwargs["pit_loss_s"], dtype=float))
        return real_project(**kwargs)

    monkeypatch.setattr(simulator, "project_rejoin", spy)
    simulate_race(setup, np.random.default_rng(1), neutralisations=[Neutralisation("sc", 20, 4)])
    sc_loss = pit_loss_factor(setup.safety_car, "sc") * expected

    _, green_lap = calls[19]
    assert np.all(np.asarray(green_lap["pit_loss_s"]) == expected)
    assert np.allclose(green_lap["green_pit_loss_s"], expected)
    assert np.allclose(green_lap["stop_pit_loss_s"], expected)
    _, call_lap = calls[20]
    assert np.allclose(call_lap["green_pit_loss_s"], expected)
    assert np.allclose(call_lap["stop_pit_loss_s"], sc_loss)
    losses = np.concatenate(projected)
    assert len(losses) and np.all(np.isclose(losses, expected) | np.isclose(losses, sc_loss))


def test_model_pit_lane_time_leaves_the_race_time_cost_of_a_stop_unchanged():
    # every car runs a fixed plan, so no decision reads the pit model's
    # inputs: a stop still costs pit_loss_s plus the stationary draw
    base = run(with_pit_lanes(synthetic_setup()), seed=3)
    other = run(with_pit_lanes(synthetic_setup(), model_s=10.0), seed=3)

    pd.testing.assert_frame_equal(base.pit_log, other.pit_log)
    pd.testing.assert_frame_equal(base.snapshots, other.snapshots)
    assert car(base, "AAA").total_time == car(other, "AAA").total_time


def test_matched_sc_share_removes_the_difference_in_sc_frequency():
    # every race has 20 stops, 8 of them under each SC
    def share(counts, mix):
        counts = np.array(counts)
        return matched_sc_share(counts, 8 * counts, np.full(len(counts), 20), mix)

    mix = (0.5, 0.25, 0.25)
    assert share([0, 0, 1, 2], mix) == pytest.approx(100 * 24 / 80)
    # many more SC races, the same stops per SC: the matched share is the same
    assert share([0, 1, 1, 1, 2, 2], mix) == pytest.approx(100 * 24 / 80)
    assert np.isnan(share([0, 0], mix))


def test_racing_battles_drop_the_laps_where_either_car_is_on_its_in_lap():
    # like the real battle rows: a car on its in-lap is in the pit lane at the line
    log = pd.DataFrame({"lap": [10, 10, 10, 11], "attacker": ["A", "C", "E", "A"],
                        "defender": ["B", "D", "F", "B"], "success": [True, True, True, True]})
    pit_log = pd.DataFrame({"driver": ["A", "D"], "lap": [10, 10]})
    kept = racing_battles(log, pit_log)
    assert kept[["lap", "attacker"]].values.tolist() == [[10, "E"], [11, "A"]]
    assert racing_battles(log, pd.DataFrame()).equals(log)


def test_battle_probability_reads_the_true_pace_advantage_on_the_measured_scale():
    setup = synthetic_setup(base_pace=PAIR_PACE)
    defender, attacker = lap_start(setup, [0.6]).cars
    model = setup.overtake_model
    calibrated, _ = battle_probability(setup, attacker, defender, 0.6, 0.5, 5)
    assert calibrated == battle_overtake_probability(
        model, 0.6, measured_pace_advantage(model, 0.5), defender.tyre_age - attacker.tyre_age, True, False,
        1.0, true_pace_logit_shift(model))
    plain = replace(setup, overtake_model={k: v for k, v in model.items() if k != "true_pace"})
    # a measured 0.5 s/lap overstates the true advantage, so a true 0.5 passes more
    assert calibrated > battle_probability(plain, attacker, defender, 0.6, 0.5, 5)[0]
