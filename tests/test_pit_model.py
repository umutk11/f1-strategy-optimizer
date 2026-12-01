import pytest

from src.pace_model import fit_pace_model, predict_lap_time
from src.pit_model import measure_pit_losses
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
