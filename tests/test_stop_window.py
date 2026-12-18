import numpy as np
import pandas as pd
import pytest

from src.degradation_shape import LINEAR, one_stop_curve
from src.pace_model import PaceModel
from src.stop_window import bootstrap_curves, one_stop_times, resample_stints, window_summary

CIRCUIT = {"fuel_s_per_kg": 0.03, "start_fuel_kg": 110, "total_laps": 40}


def clean_laps(noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, driver in enumerate("ABCDEFGH"):
        stop = 12 + 2 * i
        for lap in range(2, 41):
            medium = lap <= stop
            life = lap if medium else lap - stop
            tyre = 0.2 + 0.06 * life if medium else 0.06 * life
            rows.append((driver, 1 if medium else 2, "MEDIUM" if medium else "HARD", float(life), float(lap),
                         80 + tyre + 0.03 * 110 * (41 - lap) / 40 + rng.normal(0, noise)))
    return pd.DataFrame(rows, columns=["Driver", "Stint", "Compound", "TyreLife", "LapNumber", "LapTimeSeconds"])


@pytest.mark.parametrize("start_age", [0, 3])
def test_closed_form_matches_the_lap_by_lap_curve(start_age):
    model = PaceModel({"A": 80.0}, {"HARD": 0.0, "MEDIUM": 0.29}, {"HARD": 0.052, "MEDIUM": 0.045}, 0.03, 110, 53)
    stops = range(8, 46)
    expected = one_stop_curve(model, LINEAR, "A", 53, 25.0, stops, start_age=start_age).to_numpy()
    actual = one_stop_times(model, stops, start_age=start_age)
    np.testing.assert_allclose(actual - actual.min(), expected - expected.min(), atol=1e-9)


def test_resampling_keeps_stints_whole_and_every_driver():
    laps = clean_laps()
    sample = resample_stints(laps, np.random.default_rng(1))
    assert set(sample["Driver"]) == set(laps["Driver"])
    sizes = laps.groupby(["Driver", "Stint"]).size()
    for key, n in sample.groupby(["Driver", "Stint"]).size().items():
        assert n % sizes[key] == 0


def test_bootstrap_is_seeded_and_narrows_with_less_noise():
    stops = range(8, 33)
    wide = bootstrap_curves(clean_laps(noise=0.5), CIRCUIT, stops, n=40)
    pd.testing.assert_frame_equal(wide, bootstrap_curves(clean_laps(noise=0.5), CIRCUIT, stops, n=40))
    narrow = bootstrap_curves(clean_laps(noise=0.01), CIRCUIT, stops, n=40)
    assert narrow.idxmin(axis=1).std() < wide.idxmin(axis=1).std()


def test_window_summary():
    curve = pd.Series({10: 3.0, 11: 0.5, 12: 0.0, 13: 2.0})
    curves = pd.DataFrame([[3.0, 0.5, 0.0, 2.0], [0.0, 1.0, 2.0, 3.0]], columns=[10, 11, 12, 13])
    summary = window_summary(curve, curves, 10)
    assert (summary["best_lap"], summary["near_first"], summary["near_last"]) == (12, 11, 12)
    assert summary["real_cost_s"] == 3.0
    assert summary["p_best_at_or_before_real"] == 0.5
