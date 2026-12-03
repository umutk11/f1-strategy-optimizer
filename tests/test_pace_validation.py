import numpy as np
import pytest

from src.pace_validation import interval_coverage, rolling_splits
from tests.test_pace_model import CIRCUIT, synthetic_laps


def test_rolling_splits_never_train_on_test_laps():
    laps = synthetic_laps()

    for train, test in rolling_splits(laps, split_laps=(25, 35), window=5):
        assert not test.empty
        assert train["LapNumber"].max() < test["LapNumber"].min()
        assert test["LapNumber"].max() - train["LapNumber"].max() <= 5


def test_rolling_splits_drop_compounds_unseen_in_training():
    laps = synthetic_laps()

    # laps 2-20 are all on Medium, so Hard laps after lap 20 cannot be predicted
    (train, test), = rolling_splits(laps, split_laps=(15,), window=10)

    assert set(train["Compound"]) == {"MEDIUM"}
    assert set(test["Compound"]) <= {"MEDIUM"}


def test_driver_slope_coverage_uses_the_process_and_the_driver_scale():
    # AAA is 0.6 s/lap slower from lap 31: its first 8-lap error (4.8 s) is
    # outside the process's 80% range (about 2.9 s) unless its scale is 3
    laps = synthetic_laps()
    laps["LapTimeSeconds"] += np.random.default_rng(0).normal(0.0, 0.02, len(laps))
    laps.loc[laps["Driver"].eq("AAA") & laps["LapNumber"].gt(30), "LapTimeSeconds"] += 0.6
    circuit = {**CIRCUIT, "pit_model_circuit": "Monza"}

    def coverage(aaa_scale):
        variability = {
            "components": {"lap_std": 0.48, "lap_autocorrelation": 0.53, "driver_slope_std": 0.014},
            "driver_scale": {"AAA": {"scale": aaa_scale}},
        }
        return interval_coverage(laps, circuit, variability)

    narrow, wide = coverage(1.0), coverage(3.0)
    assert set(narrow) == {"lap", "independent", "ar1", "ar1_offset", "driver_slope"}
    assert narrow["driver_slope"] < wide["driver_slope"] == 1.0
