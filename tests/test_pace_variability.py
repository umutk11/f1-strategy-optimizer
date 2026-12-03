import numpy as np
import pytest

from src.pace_variability import (
    CHOSEN_PROCESS,
    batches,
    circuit_params,
    driver_scale,
    fit_process,
    forecast_windows,
    load_params,
    process_components,
    reml_loglik,
    sample_pace_deviation,
    save_params,
    total_std,
)


# the chosen process, close to the pooled fit
PLANTED = {"lap_std": 0.48, "lap_autocorrelation": 0.53, "driver_slope_std": 0.014}
# every sampled component at once
PLANTED_OU = {
    "lap_std": 0.3, "lap_autocorrelation": 0.15, "ou_std": 0.4,
    "ou_time_scale_laps": 5.0, "driver_slope_std": 0.015,
}
# two stints of 25 laps on new sets
TYRE_LIFE = np.r_[np.arange(1, 26), np.arange(1, 26)].astype(float)


def synthetic_series(params=PLANTED, n_series=200, seed=1):
    rng = np.random.default_rng(seed)
    series = []
    for _ in range(n_series):
        deviation = sample_pace_deviation(params, len(TYRE_LIFE), rng)
        # a large unknown driver pace: the REML fit must not depend on it
        residual = deviation.noise + deviation.degradation_slope * TYRE_LIFE + rng.normal(0, 2.0)
        series.append({
            "lap": np.arange(2, 2 + len(TYRE_LIFE), dtype=float),
            "stint": np.r_[np.ones(25), 2 * np.ones(25)],
            "age": TYRE_LIFE,
            "residual": residual,
        })
    return series


def test_fit_recovers_planted_chosen_process():
    # a steeper slope than the pooled fit, so 100 series identify it
    planted = {**PLANTED, "driver_slope_std": 0.03}
    fit = fit_process(synthetic_series(planted, n_series=100), CHOSEN_PROCESS)
    assert fit["lap_std"] == pytest.approx(planted["lap_std"], rel=0.1)
    assert fit["lap_autocorrelation"] == pytest.approx(planted["lap_autocorrelation"], abs=0.05)
    assert fit["driver_slope_std"] == pytest.approx(planted["driver_slope_std"], rel=0.25)


def test_fit_recovers_planted_drift_and_slope():
    # started at the planted values to keep it fast: the REML optimum must
    # stay close to them; the search from the default start is tested above
    fit = fit_process(synthetic_series(PLANTED_OU, n_series=60), "ou_driver_slope", start=PLANTED_OU)
    assert fit["lap_std"] == pytest.approx(PLANTED_OU["lap_std"], rel=0.15)
    assert fit["ou_std"] == pytest.approx(PLANTED_OU["ou_std"], rel=0.15)
    assert fit["ou_time_scale_laps"] == pytest.approx(PLANTED_OU["ou_time_scale_laps"], rel=0.3)
    assert fit["driver_slope_std"] == pytest.approx(PLANTED_OU["driver_slope_std"], rel=0.2)
    assert fit["lap_autocorrelation"] == pytest.approx(PLANTED_OU["lap_autocorrelation"], abs=0.1)


def test_reml_ignores_a_constant_per_series():
    series = synthetic_series(PLANTED_OU, n_series=20)
    shifted = [{**s, "residual": s["residual"] + 5.0} for s in series]
    assert reml_loglik(PLANTED_OU, batches(series)) == pytest.approx(reml_loglik(PLANTED_OU, batches(shifted)))


def test_forecast_error_cancels_a_constant():
    series = synthetic_series(n_series=3)
    shifted = [{**s, "residual": s["residual"] + 5.0} for s in series]
    errors = [w["error"] for w in forecast_windows(series)]
    assert errors == pytest.approx([w["error"] for w in forecast_windows(shifted)])
    assert {w["horizon"] for w in forecast_windows(series)} == {"5", "8", "15", "25", "rest"}


def test_sampling_is_reproducible():
    a = sample_pace_deviation(PLANTED, 50, np.random.default_rng(7))
    b = sample_pace_deviation(PLANTED, 50, np.random.default_rng(7))
    assert np.array_equal(a.noise, b.noise)
    assert a.degradation_slope == b.degradation_slope
    assert a.at(3, 10) == pytest.approx(a.noise[2] + 10 * a.degradation_slope)


@pytest.mark.parametrize("params", [PLANTED, PLANTED_OU])
@pytest.mark.parametrize("n_laps", [1, 5, 15, 40])
def test_sampled_totals_match_total_std(params, n_laps):
    rng = np.random.default_rng(3)
    life = TYRE_LIFE[:n_laps]
    totals = [
        (d.noise + d.degradation_slope * life).sum()
        for d in (sample_pace_deviation(params, n_laps, rng) for _ in range(4000))
    ]
    assert np.std(totals) == pytest.approx(total_std(params, n_laps, life), rel=0.05)


def test_total_std_scale_and_no_slow_part():
    lap_only = {"lap_std": 0.5, "lap_autocorrelation": 0.0}
    assert total_std(lap_only, 9) == pytest.approx(0.5 * 3)
    assert total_std(PLANTED_OU, 10, scale=2.0) == pytest.approx(2 * total_std(PLANTED_OU, 10))


def test_params_json_round_trip(tmp_path):
    params = {
        "process": CHOSEN_PROCESS,
        "components": dict(PLANTED),
        "circuit_scale": {"Monza": {"scale": 0.9, "raw_scale": 0.85, "laps": 600}},
        "driver_scale": {"VER": {"scale": 0.8, "raw_scale": 0.75, "laps": 1600}},
    }
    path = tmp_path / "pace_variability.json"
    save_params(params, path)
    loaded = load_params(path)
    assert loaded == params
    assert circuit_params(loaded, "Monza")["lap_std"] == pytest.approx(0.9 * PLANTED["lap_std"])
    assert circuit_params(loaded, "Monza")["lap_autocorrelation"] == PLANTED["lap_autocorrelation"]
    assert circuit_params(loaded, "Nowhere") == process_components(PLANTED)
    assert driver_scale(loaded, "VER") == 0.8
    assert driver_scale(loaded, "NEW") == 1.0
