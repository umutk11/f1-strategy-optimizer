from src.pace_validation import rolling_splits
from tests.test_pace_model import synthetic_laps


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
