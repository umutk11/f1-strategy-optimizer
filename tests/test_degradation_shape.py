import numpy as np
import pandas as pd
import pytest

from src.degradation_shape import (
    LINEAR,
    adopted,
    fit_shape,
    one_stop_curve,
    race_shape_errors,
    shape_tyre_life,
)
from src.overtake_data import clean_air_laps, fit_race_pace, predict_race_pace
from src.pace_model import PaceModel, fuel_penalty, load_circuit, predict_lap_time


def planted_g(compound, t, kind, value, knot=None):
    if kind == "quadratic":
        return t + value[compound] * t**2
    if kind == "cliff":
        return t + value[compound] * np.maximum(0.0, t - knot)
    return t


def synthetic_laps(kind="linear", value=None, knot=None, n_races=6, n_drivers=14, total_laps=50,
                   noise=0.02, seed=0):
    # one-stop M -> H races; each driver stops on a different lap, so tyre life
    # and lap number are not collinear, and each race has its own rates
    rng = np.random.default_rng(seed)
    rows = []
    for race in range(n_races):
        rates = {"MEDIUM": 0.04 + 0.01 * race, "HARD": 0.03 + 0.008 * race}
        for d in range(n_drivers):
            stop = 12 + 2 * d
            for lap in range(1, total_laps + 1):
                second = lap > stop
                compound = "HARD" if second else "MEDIUM"
                t = float(lap - stop if second else lap)
                g = planted_g(compound, t, kind, value, knot) if value else t
                pace = 90.0 + 0.1 * d + (0.3 if compound == "MEDIUM" else 0.0) + rates[compound] * g - 0.06 * lap
                rows.append({
                    "season": 2023 + race % 2, "round": race + 1, "driver": f"D{d:02d}",
                    "lap_number": lap, "compound": compound, "tyre_life": t,
                    "stint_number": 2.0 if second else 1.0, "track_status": "green",
                    "pit_in_raw": lap == stop, "pit_out_lap": lap == stop + 1, "wet_lap": False,
                    "gap_ahead": np.nan, "lap_time_s": pace + rng.normal(0.0, noise),
                })
    return pd.DataFrame(rows)


def test_linear_shape_is_the_identity():
    t = np.array([1.0, 5.0, 30.0])
    assert np.array_equal(shape_tyre_life(LINEAR, pd.Series(["HARD"] * 3), t), t)


def test_linear_shape_reproduces_the_per_race_fit_exactly():
    laps = synthetic_laps("quadratic", {"MEDIUM": 0.01, "HARD": 0.01}, noise=0.2)
    clean = clean_air_laps(laps)
    expected = []
    for _, race in clean.groupby(["season", "round"]):
        expected.append((predict_race_pace(fit_race_pace(race), race) - race["lap_time_s"]).abs().dropna())
    expected = pd.concat(expected)

    errors = race_shape_errors(laps, LINEAR)

    pd.testing.assert_series_equal(errors.sort_index(), expected.sort_index(), check_names=False)


def test_fit_recovers_a_planted_quadratic():
    laps = synthetic_laps("quadratic", {"MEDIUM": 0.02, "HARD": 0.02})

    params = fit_shape(clean_air_laps(laps), "quadratic")

    assert params["theta"]["*"] == pytest.approx(0.02, rel=0.1)
    assert race_shape_errors(laps, params).mean() < 0.5 * race_shape_errors(laps, LINEAR).mean()


def test_fit_recovers_a_planted_cliff_with_the_knot_chosen_by_cv():
    laps = synthetic_laps("cliff", {"MEDIUM": 3.0, "HARD": 3.0}, knot=20)

    params = fit_shape(clean_air_laps(laps), "cliff", knots=(12, 16, 20, 24, 28))

    assert params["knot"] == 20
    assert params["theta"]["*"] == pytest.approx(3.0, rel=0.1)


def test_per_compound_fit_recovers_different_curvatures():
    laps = synthetic_laps("quadratic", {"MEDIUM": 0.03, "HARD": 0.005})

    params = fit_shape(clean_air_laps(laps), "quadratic_per_compound")

    assert params["theta"]["MEDIUM"] == pytest.approx(0.03, rel=0.15)
    assert params["theta"]["HARD"] == pytest.approx(0.005, abs=0.002)


def test_fit_on_linear_laps_stays_close_to_linear():
    laps = synthetic_laps()
    clean = clean_air_laps(laps)

    quadratic = fit_shape(clean, "quadratic")
    log = fit_shape(clean, "log")

    assert abs(quadratic["theta"]["*"]) < 1e-3
    # a long log scale is a straight line over 40 laps
    assert log["theta"]["*"] > 200


def test_adoption_needs_every_check_to_improve():
    better = {"mae_linear_s": 0.40, "mae_shape_s": 0.39}
    worse = {"mae_linear_s": 0.40, "mae_shape_s": 0.41}
    checks = {"five_fold": better, "cross_season_2023_to_2024": better,
              "cross_season_2024_to_2023": better, "rolling_origin_monza_2024": better}

    assert adopted(checks)
    for name in checks:
        assert not adopted({**checks, name: worse})


def test_one_stop_curve_sums_the_predicted_laps():
    model = PaceModel(driver_base_pace={"LEC": 80.0}, compound_offset={"HARD": 0.0, "MEDIUM": 0.3},
                      degradation_rate={"HARD": 0.05, "MEDIUM": 0.08}, fuel_s_per_kg=0.03,
                      start_fuel_kg=110, total_laps=20)

    curve = one_stop_curve(model, LINEAR, "LEC", total_laps=20, pit_loss_s=25.0, stop_laps=[5, 10])

    # stop at the end of lap 5: the out-lap (lap 6) is the old set one lap
    # older, as in race_simulator.lap_tyre; the new set is 2 laps old on lap 7
    manual = 25.0 + sum(predict_lap_time(model, "LEC", "MEDIUM", lap, lap) for lap in range(1, 7))
    manual += sum(predict_lap_time(model, "LEC", "HARD", lap - 5, lap) for lap in range(7, 21))
    assert curve.loc[5] == pytest.approx(manual)
    assert curve.index.tolist() == [5, 10]
    assert fuel_penalty(1, 0.03, 110, 20) > 0


def test_linear_rolling_origin_is_the_pace_validation_check():
    from src.degradation_shape import monza_rolling_origin
    from src.pace_validation import lap_mae, monza_clean_laps

    result = monza_rolling_origin(LINEAR)

    assert result["mae_s"] == pytest.approx(lap_mae(monza_clean_laps(), load_circuit("monza")), abs=1e-12)
    assert 0 < result["old_laps"] < result["laps"]
