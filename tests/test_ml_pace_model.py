import pytest

from src.ml_pace_model import (
    FEATURES,
    build_features,
    compare_models,
    time_based_split,
)
from tests.test_pace_model import CIRCUIT, synthetic_laps


def laps_with_context():
    laps = synthetic_laps()
    laps["TeamName"] = laps["Driver"].map({"AAA": "T1", "BBB": "T1", "CCC": "T2"})
    laps["Circuit"] = "test"
    return laps


def test_time_based_split_has_no_future_laps_in_train():
    train, test, split_lap = time_based_split(laps_with_context(), total_laps=50)

    assert split_lap == 40
    assert train["LapNumber"].max() <= split_lap
    assert test["LapNumber"].min() > split_lap
    assert len(train) + len(test) == len(laps_with_context())


def test_build_features_uses_shared_categories():
    laps = laps_with_context()
    categories = {
        "Driver": ["AAA", "BBB", "CCC"],
        "TeamName": ["T1", "T2"],
        "Compound": ["HARD", "MEDIUM", "SOFT"],
        "Circuit": ["test"],
    }

    only_hard = build_features(laps[laps["Compound"] == "HARD"], categories)

    assert list(only_hard.columns) == FEATURES
    assert list(only_hard["Compound"].cat.categories) == ["HARD", "MEDIUM", "SOFT"]


def test_compare_models_reports_both_maes():
    result = compare_models(laps_with_context(), CIRCUIT)

    # synthetic laps follow the baseline formula exactly
    assert result["baseline_test_mae"] == pytest.approx(0, abs=1e-9)
    assert result["ml_test_mae"] >= 0
    assert result["test_laps"] > 0
