import numpy as np
import pytest

from src.pace_model import fit_pace_model, predict_lap_time
from src.pit_model import (
    SLOW_STOP_EXTRA_S,
    SLOW_STOP_PROB,
    STATIONARY_MEDIAN_S,
    STATIONARY_MIN_S,
    measure_pit_losses,
    sample_pit_loss,
    sample_stationary_time,
    split_pit_loss,
)
from tests.test_pace_model import CIRCUIT, synthetic_laps


PIT_LOSS = 24.0


def laps_with_stop(in_lap=20, loss=PIT_LOSS):
    # synthetic race where AAA stops at the end of in_lap and loses `loss` s
    laps = synthetic_laps()
    laps["IsPitInLap"] = False
    laps["IsPitOutLap"] = False
    laps["PitInTime"] = None
    laps["PitOutTime"] = None
    model = fit_pace_model(laps, CIRCUIT)

    driver = laps["Driver"] == "AAA"
    in_row = laps.index[driver & (laps["LapNumber"] == in_lap)][0]
    out_row = laps.index[driver & (laps["LapNumber"] == in_lap + 1)][0]
    compound, tyre_life = laps.loc[in_row, ["Compound", "TyreLife"]]
    laps.loc[in_row, "LapTimeSeconds"] = predict_lap_time(model, "AAA", compound, tyre_life, in_lap) + 2.0
    laps.loc[out_row, "LapTimeSeconds"] = (
        predict_lap_time(model, "AAA", compound, tyre_life + 1, in_lap + 1) + loss - 2.0
    )
    laps.loc[in_row, ["IsPitInLap", "PitInTime"]] = [True, "01:00:00.000"]
    laps.loc[out_row, ["IsPitOutLap", "PitOutTime"]] = [True, "01:00:24.500"]
    return laps, model


def test_measure_pit_losses_returns_known_loss():
    laps, model = laps_with_stop()

    losses = measure_pit_losses(laps, model)

    assert len(losses) == 1
    assert losses.loc[0, "Driver"] == "AAA"
    assert losses.loc[0, "LapNumber"] == 20
    assert losses.loc[0, "PitLossSeconds"] == pytest.approx(PIT_LOSS)
    assert losses.loc[0, "PitLaneSeconds"] == pytest.approx(24.5)


def test_measure_pit_losses_skips_retired_and_safety_car_stops():
    laps, model = laps_with_stop()
    retired = laps.copy()
    retired.loc[retired["Driver"] == "AAA", "IncludeInSimulation"] = False
    safety_car = laps.copy()
    safety_car.loc[safety_car["IsPitOutLap"], "IsSafetyCarLap"] = True

    assert measure_pit_losses(retired, model).empty
    assert measure_pit_losses(safety_car, model).empty


def test_pit_in_without_out_lap_is_ignored():
    laps, model = laps_with_stop()
    laps = laps[~laps["IsPitOutLap"]]

    assert measure_pit_losses(laps, model).empty


def test_sample_pit_loss_is_reproducible_with_seed():
    circuit = {"pit_loss_s": 25.0}
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)

    assert [sample_pit_loss(circuit, rng_a) for _ in range(50)] == [
        sample_pit_loss(circuit, rng_b) for _ in range(50)
    ]


def test_stationary_time_never_below_minimum():
    rng = np.random.default_rng(1)
    stationary = [sample_stationary_time(rng) for _ in range(20_000)]

    assert min(stationary) >= STATIONARY_MIN_S


def test_sampled_pit_loss_median_matches_config():
    rng = np.random.default_rng(2)
    losses = np.array([sample_pit_loss({"pit_loss_s": 25.0}, rng) for _ in range(20_000)])

    assert np.median(losses) == pytest.approx(25.0, abs=0.1)
    # slow stops only add time, so the mean sits above the median
    assert losses.mean() > np.median(losses)


def test_slow_stops_occur_at_configured_rate():
    rng = np.random.default_rng(3)
    stationary = np.array([sample_stationary_time(rng) for _ in range(20_000)])
    # a normal stop is never within reach of the smallest slow-stop delay
    slow = stationary > STATIONARY_MEDIAN_S + SLOW_STOP_EXTRA_S[0] / 2

    assert slow.mean() == pytest.approx(SLOW_STOP_PROB, abs=0.01)


def test_split_pit_loss_puts_the_random_part_on_the_out_lap():
    circuit = {"pit_loss_s": 25.0, "pit_loss_in_lap_s": 5.0}

    assert split_pit_loss(circuit, 25.0) == pytest.approx((5.0, 20.0))
    assert split_pit_loss(circuit, 33.0) == pytest.approx((5.0, 28.0))
