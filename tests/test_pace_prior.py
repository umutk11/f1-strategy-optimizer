import numpy as np
import pandas as pd
import pytest

from src.pace_model import fit_pace_model
from src.pace_prior import (
    RaceLaps,
    adopted,
    check_summary,
    fit_prior,
    prior_weights,
    rolling_errors,
)

CIRCUIT = {"fuel_s_per_kg": 0.03, "start_fuel_kg": 110, "total_laps": 50}


def make_race(rng, rate_hard=0.05, rate_medium=0.08, offset=-0.3, noise=0.05, key=(2023, 1)):
    rows = []
    for i, driver in enumerate("ABCDEF"):
        stop = 15 + 3 * i
        for lap in range(2, 51):
            medium = lap <= stop
            life = lap if medium else lap - stop
            tyre = offset + rate_medium * life if medium else rate_hard * life
            fuel = 0.03 * 110 * (50 - lap + 1) / 50
            rows.append((driver, "MEDIUM" if medium else "HARD", float(life), float(lap),
                         80 + 0.1 * i + tyre + fuel + rng.normal(0, noise)))
    laps = pd.DataFrame(rows, columns=["Driver", "Compound", "TyreLife", "LapNumber", "LapTimeSeconds"])
    return RaceLaps(key, laps, CIRCUIT)


def test_empty_or_zero_prior_is_the_plain_fit():
    race = make_race(np.random.default_rng(0))
    plain = fit_pace_model(race.laps, CIRCUIT)
    assert fit_pace_model(race.laps, CIRCUIT, {}) == plain
    assert fit_pace_model(race.laps, CIRCUIT, {("rate", "HARD"): (9.0, 0.0)}) == plain


def test_strong_prior_pulls_only_the_named_term_to_its_mean():
    race = make_race(np.random.default_rng(0))
    model = fit_pace_model(race.laps, CIRCUIT, {("rate", "HARD"): (0.2, 1e9)})
    assert model.degradation_rate["HARD"] == pytest.approx(0.2, abs=1e-4)
    assert model.degradation_rate["MEDIUM"] != pytest.approx(0.2, abs=0.05)


def test_prior_recovers_the_mean_and_spread_of_the_races():
    rng = np.random.default_rng(1)
    rates = rng.normal(0.06, 0.02, 60)
    prior = fit_prior([make_race(rng, rate_hard=r) for r in rates])
    mean, spread = prior["terms"][("rate", "HARD")]
    assert mean == pytest.approx(0.06, abs=0.01)
    assert np.sqrt(spread) == pytest.approx(0.02, abs=0.008)
    assert np.sqrt(prior["noise"]) == pytest.approx(0.05, abs=0.01)


def test_strength_zero_means_no_prior_and_weight_scales_with_strength():
    params = {"terms": {("rate", "HARD"): (0.05, 0.01)}, "noise": 0.2}
    assert prior_weights(params, 0) is None
    assert prior_weights(params, 3)[("rate", "HARD")] == (0.05, pytest.approx(60.0))


def test_rolling_errors_do_not_use_later_laps():
    race = make_race(np.random.default_rng(2))
    changed = race.laps.copy()
    # laps after the last window (split 40 + 8) must not matter
    changed.loc[changed["LapNumber"] > 48, "LapTimeSeconds"] += 5
    np.testing.assert_array_equal(rolling_errors(race, None),
                                  rolling_errors(RaceLaps(race.key, changed, CIRCUIT), None))


def test_check_summary_and_adoption_rule():
    rows = pd.DataFrame({"laps": [100, 100, 100], "abs_base": [50.0, 52.0, 54.0], "abs_pooled": [40.0, 42.0, 43.0]})
    good = check_summary(rows)
    assert good["mae_without_s"] == pytest.approx(0.52)
    assert good["gain_s"] == pytest.approx(31 / 300)
    others = {"a": {"gain_s": 0.1}, "b": {"gain_s": 0.1}}
    assert adopted({"five_fold": good, **others})
    assert not adopted({"five_fold": good, **others, "c": {"gain_s": -0.001}})
    assert not adopted({"five_fold": {**good, "gain_se_s": 0.06}, **others})
