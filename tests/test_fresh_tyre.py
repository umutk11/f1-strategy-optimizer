import numpy as np
import pandas as pd
import pytest

from src.fresh_tyre import (
    FRESH_LAPS,
    add_laps_on_set,
    fresh_tyre_delta,
    load_fresh_tyre,
    measure_fresh_tyre_effect,
)
from src.pace_model import (
    PROCESSED_LAPS_PATH,
    add_gap_ahead,
    fit_pace_model,
    fuel_penalty,
    load_circuit,
    predict_lap_time,
    select_clean_laps,
)


PLANTED = {2: -0.4, 3: -0.2}


def synthetic_race(n_drivers=12, total_laps=40, stop_lap=15, seed=0):
    # every car stops at the end of stop_lap onto a new set; laps 2 and 3 on
    # that set are faster than the expected pace by the planted amounts
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_drivers):
        for lap in range(1, total_laps + 1):
            second_stint = lap > stop_lap
            laps_on_set = lap - stop_lap if second_stint else lap
            expected = 90.0 + 0.05 * laps_on_set - 0.06 * lap + 0.1 * d
            effect = PLANTED.get(laps_on_set, 0.0) if second_stint else 0.0
            rows.append({
                "season": 2024, "round": 1, "driver": f"D{d:02d}", "lap_number": lap,
                "stint_number": 2.0 if second_stint else 1.0, "compound": "HARD" if second_stint else "MEDIUM",
                "tyre_life": float(laps_on_set), "track_status": "green",
                "pit_in_raw": lap == stop_lap, "pit_out_lap": lap == stop_lap + 1, "wet_lap": False,
                "gap_ahead": np.nan, "expected_lap_s": expected,
                "lap_time_s": expected + effect + rng.normal(0.0, 0.02),
            })
    return pd.DataFrame(rows)


def test_measure_recovers_a_planted_fresh_tyre_effect():
    profile = measure_fresh_tyre_effect(synthetic_race())

    assert list(profile.columns) == ["compound", "laps_on_set", "mean_residual_s", "se_s", "n"]
    hard = profile[profile["compound"].eq("HARD")].set_index("laps_on_set")
    assert hard.loc[2, "mean_residual_s"] == pytest.approx(-0.4, abs=0.05)
    assert hard.loc[3, "mean_residual_s"] == pytest.approx(-0.2, abs=0.05)
    for later in range(4, 11):
        assert hard.loc[later, "mean_residual_s"] == pytest.approx(0.0, abs=0.05)
    # the out-lap sits in the pit loss and the first stint is not a stop
    assert 1 not in hard.index
    assert not profile["compound"].eq("MEDIUM").any()


def test_used_sets_get_no_laps_on_set():
    laps = synthetic_race(n_drivers=1)
    laps.loc[laps["stint_number"].eq(2.0), "tyre_life"] += 3.0

    marked = add_laps_on_set(laps)

    assert marked["laps_on_set"].isna().all()


def test_delta_is_zero_when_not_adopted_or_unknown():
    delta = {"MEDIUM": [0.0, -0.3, -0.2, -0.1, -0.05]}
    assert len(delta["MEDIUM"]) == FRESH_LAPS
    adopted = {"adopted": True, "delta_s": delta}

    assert fresh_tyre_delta(adopted, "MEDIUM", 2) == pytest.approx(-0.3)
    assert fresh_tyre_delta({"adopted": False, "delta_s": delta}, "MEDIUM", 2) == 0.0
    assert fresh_tyre_delta(adopted, "SOFT", 2) == 0.0
    assert fresh_tyre_delta(adopted, "MEDIUM", FRESH_LAPS + 1) == 0.0
    assert fresh_tyre_delta(adopted, "MEDIUM", None) == 0.0
    assert fresh_tyre_delta(adopted, "MEDIUM", 0) == 0.0
    assert fresh_tyre_delta(None, "MEDIUM", 2) == 0.0


def test_saved_parameters_load():
    params = load_fresh_tyre()

    assert isinstance(params["adopted"], bool)
    for values in params["delta_s"].values():
        assert len(values) == FRESH_LAPS
        assert values[0] == 0.0
        assert all(np.isfinite(values))


@pytest.fixture(scope="module")
def monza_model():
    circuit = load_circuit("monza")
    clean = select_clean_laps(add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH)))
    return fit_pace_model(clean, circuit)


INPUTS = [("LEC", "HARD", 12, 30, None), ("VER", "MEDIUM", 3, 8, 0.6), ("NOR", "HARD", 1, 50, 2.5)]


def test_predict_lap_time_unchanged_without_fresh_tyre(monza_model):
    model = monza_model
    for driver, compound, tyre_life, lap, gap in INPUTS:
        old_formula = (
            model.driver_base_pace[driver]
            + model.compound_offset[compound]
            + model.degradation_rate[compound] * tyre_life
            + fuel_penalty(lap, model.fuel_s_per_kg, model.start_fuel_kg, model.total_laps)
            + (model.dirty_air_penalty if gap is not None and gap < 1.0 else 0.0)
        )
        assert predict_lap_time(model, driver, compound, tyre_life, lap, gap) == old_formula
        assert predict_lap_time(model, driver, compound, tyre_life, lap, gap, fresh_tyre=None) == old_formula
        assert predict_lap_time(model, driver, compound, tyre_life, lap, gap, fresh_tyre=None, laps_on_set=2) == old_formula


def test_predict_lap_time_adds_the_adopted_delta(monza_model):
    params = {"adopted": True, "delta_s": {"HARD": [0.0, -0.3, -0.2, -0.1, -0.05]}}
    base = predict_lap_time(monza_model, "LEC", "HARD", 2, 30)

    assert predict_lap_time(monza_model, "LEC", "HARD", 2, 30, fresh_tyre=params, laps_on_set=2) == pytest.approx(base - 0.3)
    assert predict_lap_time(monza_model, "LEC", "HARD", 2, 30, fresh_tyre=params) == base
    assert predict_lap_time(monza_model, "LEC", "HARD", 2, 30,
                            fresh_tyre={**params, "adopted": False}, laps_on_set=2) == base
