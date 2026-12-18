import numpy as np
import pytest

from src.pace_model import fit_pace_model
from src.robust_pace import fit_robust_pace_model, huber_coefficients
from tests.test_pace_prior import CIRCUIT, make_race


def test_huber_is_least_squares_on_clean_data():
    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(200), np.arange(200.0)])
    np.testing.assert_allclose(huber_coefficients(design, design @ [2.0, 0.5]), [2.0, 0.5], atol=1e-8)
    target = design @ [2.0, 0.5] + rng.normal(0, 0.1, 200)
    np.testing.assert_allclose(huber_coefficients(design, target, k=1e6),
                               np.linalg.lstsq(design, target, rcond=None)[0])


def test_slow_laps_move_the_rates_less_than_in_least_squares():
    race = make_race(np.random.default_rng(1))
    laps = race.laps.copy()
    # old Hard laps stuck in traffic
    stuck = laps["Compound"].eq("HARD") & laps["TyreLife"].gt(22)
    laps.loc[stuck & laps["Driver"].isin(["A", "B"]), "LapTimeSeconds"] += 3.0
    plain, robust = fit_pace_model(laps, CIRCUIT), fit_robust_pace_model(laps, CIRCUIT)
    assert abs(robust.degradation_rate["HARD"] - 0.05) < 0.5 * abs(plain.degradation_rate["HARD"] - 0.05)


def test_driver_levels_keep_the_mean_lap_time():
    from src.pace_model import predict_lap_times

    laps = make_race(np.random.default_rng(2), noise=0.3).laps
    errors = predict_lap_times(fit_robust_pace_model(laps, CIRCUIT), laps)
    assert errors.groupby("Driver")["PredictionError"].mean().abs().max() == pytest.approx(0.0, abs=1e-9)
