from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.pace_model import (
    NoiseModel,
    add_gap_ahead,
    estimate_pace_offset_std,
    fit_noise_model,
    fit_pace_model,
    fuel_penalty,
    mean_absolute_error,
    predict_lap_time,
    predict_lap_times,
    sample_lap_noise,
    select_clean_laps,
    sum_std,
    total_time_std,
)


CIRCUIT = {"fuel_s_per_kg": 0.03, "start_fuel_kg": 110, "total_laps": 50}
BASE_PACE = {"AAA": 80.0, "BBB": 80.5, "CCC": 81.0}
OFFSET = {"HARD": 0.0, "MEDIUM": -0.4}
RATE = {"HARD": 0.03, "MEDIUM": 0.06}


def synthetic_laps():
    rows = []
    for driver, base in BASE_PACE.items():
        for lap in range(2, 51):
            compound = "MEDIUM" if lap <= 20 else "HARD"
            tyre_life = lap if lap <= 20 else lap - 20
            lap_time = (
                base
                + OFFSET[compound]
                + RATE[compound] * tyre_life
                + fuel_penalty(lap, **CIRCUIT)
            )
            rows.append({
                "Driver": driver,
                "LapNumber": lap,
                "Compound": compound,
                "TyreLife": tyre_life,
                "LapTimeSeconds": lap_time,
                "IsPitRelatedLap": False,
                "IsSafetyCarLap": False,
                "IsAccurate": True,
                "IncludeInSimulation": True,
            })
    return pd.DataFrame(rows)


def test_fit_recovers_known_parameters():
    model = fit_pace_model(synthetic_laps(), CIRCUIT)

    for driver, pace in BASE_PACE.items():
        assert model.driver_base_pace[driver] == pytest.approx(pace)
    assert model.compound_offset["MEDIUM"] == pytest.approx(OFFSET["MEDIUM"])
    assert model.degradation_rate["HARD"] == pytest.approx(RATE["HARD"])
    assert model.degradation_rate["MEDIUM"] == pytest.approx(RATE["MEDIUM"])


def test_prediction_error_is_zero_on_exact_data():
    laps = synthetic_laps()
    model = fit_pace_model(laps, CIRCUIT)

    assert mean_absolute_error(predict_lap_times(model, laps)) == pytest.approx(0)


def test_select_clean_laps_removes_unusable_laps():
    laps = synthetic_laps()
    laps.loc[0, "LapNumber"] = 1
    laps.loc[1, "IsPitRelatedLap"] = True
    laps.loc[2, "IsSafetyCarLap"] = True
    laps.loc[3, "IsAccurate"] = False
    laps.loc[4, "IncludeInSimulation"] = False
    laps.loc[5, "LapTimeSeconds"] = 120.0

    clean = select_clean_laps(laps)

    assert not clean.index.isin(range(6)).any()
    assert len(clean) == len(laps) - 6


def test_select_clean_laps_drops_rare_compound():
    laps = synthetic_laps()
    laps.loc[10, "Compound"] = "SOFT"

    assert "SOFT" not in select_clean_laps(laps)["Compound"].values


def test_unknown_compound_raises():
    model = fit_pace_model(synthetic_laps(), CIRCUIT)

    with pytest.raises(ValueError):
        predict_lap_time(model, "AAA", "SOFT", 5, 10)


def test_fuel_penalty_falls_during_race():
    first = fuel_penalty(1, **CIRCUIT)
    last = fuel_penalty(50, **CIRCUIT)

    assert first == pytest.approx(0.03 * 110)
    assert last < first


def test_add_gap_ahead_measures_gap_to_car_in_front():
    laps = pd.DataFrame({
        "Driver": ["AAA", "BBB", "CCC", "AAA", "BBB", "CCC"],
        "LapNumber": [2, 2, 2, 3, 3, 3],
        "LapStartTime": [
            "00:10:00.000", "00:10:00.600", "00:10:03.000",
            "00:11:30.000", "00:11:31.500", "00:11:31.900",
        ],
    })

    gaps = add_gap_ahead(laps)["GapAhead"]

    assert pd.isna(gaps[0]) and pd.isna(gaps[3])
    assert gaps[1] == pytest.approx(0.6)
    assert gaps[2] == pytest.approx(2.4)
    assert gaps[5] == pytest.approx(0.4)


def test_fit_recovers_dirty_air_penalty():
    laps = synthetic_laps()
    laps["GapAhead"] = [0.5 if i % 4 == 0 else 3.0 for i in range(len(laps))]
    laps.loc[laps["GapAhead"] < 1.0, "LapTimeSeconds"] += 0.25

    model = fit_pace_model(laps, CIRCUIT)

    assert model.dirty_air_penalty == pytest.approx(0.25)
    assert mean_absolute_error(predict_lap_times(model, laps)) == pytest.approx(0)


def test_dirty_air_penalty_only_applies_close_behind():
    model = replace(fit_pace_model(synthetic_laps(), CIRCUIT), dirty_air_penalty=0.3)
    clean_air = predict_lap_time(model, "AAA", "HARD", 5, 30)

    assert predict_lap_time(model, "AAA", "HARD", 5, 30, gap_ahead=0.4) == pytest.approx(clean_air + 0.3)
    assert predict_lap_time(model, "AAA", "HARD", 5, 30, gap_ahead=2.0) == pytest.approx(clean_air)


def ar1_residual_laps(std, phi, n_laps=4000, seed=1):
    rng = np.random.default_rng(seed)
    noise = NoiseModel(driver_std={"AAA": std}, default_std=std, autocorrelation=phi)
    residuals = sample_lap_noise(noise, "AAA", n_laps, rng)
    return pd.DataFrame({
        "Driver": "AAA",
        "StintNumber": 1,
        "LapNumber": np.arange(1, n_laps + 1),
        "PredictionError": -residuals,
    })


def test_fit_noise_model_recovers_std_and_autocorrelation():
    noise = fit_noise_model(ar1_residual_laps(std=0.5, phi=0.3))

    assert noise.driver_std["AAA"] == pytest.approx(0.5, rel=0.05)
    assert noise.autocorrelation == pytest.approx(0.3, abs=0.05)


def test_sample_lap_noise_is_reproducible_with_seed():
    noise = NoiseModel(driver_std={"AAA": 0.5}, default_std=0.5, autocorrelation=0.3, pace_offset_std=0.2)

    first = sample_lap_noise(noise, "AAA", 10, np.random.default_rng(7))
    second = sample_lap_noise(noise, "AAA", 10, np.random.default_rng(7))

    assert np.array_equal(first, second)


def test_total_time_std_matches_simulated_totals():
    noise = NoiseModel(driver_std={"AAA": 0.5}, default_std=0.5, autocorrelation=0.3, pace_offset_std=0.2)
    rng = np.random.default_rng(3)

    totals = [sample_lap_noise(noise, "AAA", 10, rng).sum() for _ in range(20000)]

    assert np.std(totals) == pytest.approx(total_time_std(noise, "AAA", 10), rel=0.03)


def test_sum_std_without_autocorrelation_is_sqrt_n():
    assert sum_std(0.5, 9, 0.0) == pytest.approx(1.5)


def test_pace_offset_is_zero_when_future_laps_follow_the_model():
    assert estimate_pace_offset_std(synthetic_laps(), CIRCUIT) == pytest.approx(0, abs=1e-6)
