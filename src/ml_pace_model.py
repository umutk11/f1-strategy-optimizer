import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.pace_model import (
    OUTPUTS_DIR,
    PROCESSED_LAPS_PATH,
    add_gap_ahead,
    fit_pace_model,
    load_circuit,
    mean_absolute_error,
    predict_lap_times,
    select_clean_laps,
)


CATEGORICAL_FEATURES = ["Driver", "TeamName", "Compound", "Circuit"]
NUMERIC_FEATURES = ["TyreLife", "LapNumber"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TRAIN_FRACTION = 0.8
RANDOM_STATE = 42
MODEL_PATH = OUTPUTS_DIR / "ml_pace_model.joblib"


def time_based_split(laps, total_laps, train_fraction=TRAIN_FRACTION):
    # train on the early part of the race, test on the laps that come after it
    split_lap = int(total_laps * train_fraction)
    train = laps[laps["LapNumber"] <= split_lap].copy()
    test = laps[laps["LapNumber"] > split_lap].copy()
    return train, test, split_lap


def build_features(laps, categories):
    features = laps[NUMERIC_FEATURES].astype(float)
    for column in CATEGORICAL_FEATURES:
        # same category list for train and test, so codes always match
        features[column] = pd.Categorical(laps[column], categories=categories[column])
    return features[FEATURES]


def fit_ml_model(train_laps, categories):
    model = HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        random_state=RANDOM_STATE,
    )
    model.fit(build_features(train_laps, categories), train_laps["LapTimeSeconds"])
    return model


def ml_mae(model, laps, categories):
    predicted = model.predict(build_features(laps, categories))
    return (predicted - laps["LapTimeSeconds"]).abs().mean()


def compare_models(clean_laps, circuit):
    train, test, split_lap = time_based_split(clean_laps, circuit["total_laps"])
    categories = {c: sorted(clean_laps[c].unique()) for c in CATEGORICAL_FEATURES}

    baseline = fit_pace_model(train, circuit)
    ml_model = fit_ml_model(train, categories)

    return {
        "split_lap": split_lap,
        "train_laps": len(train),
        "test_laps": len(test),
        "baseline_train_mae": mean_absolute_error(predict_lap_times(baseline, train)),
        "baseline_test_mae": mean_absolute_error(predict_lap_times(baseline, test)),
        "ml_train_mae": ml_mae(ml_model, train, categories),
        "ml_test_mae": ml_mae(ml_model, test, categories),
        "ml_model": ml_model,
        "categories": categories,
    }


def main():
    circuit = load_circuit("monza")
    laps = add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH))
    clean_laps = select_clean_laps(laps)
    clean_laps["Circuit"] = "monza"

    result = compare_models(clean_laps, circuit)

    print(f"Train: laps 2-{result['split_lap']} ({result['train_laps']} laps)")
    print(f"Test:  laps {result['split_lap'] + 1}-{circuit['total_laps']} ({result['test_laps']} laps)")
    print(f"\n{'Model':<10}{'Train MAE':>12}{'Test MAE':>12}")
    print(f"{'Baseline':<10}{result['baseline_train_mae']:>12.3f}{result['baseline_test_mae']:>12.3f}")
    print(f"{'HGB':<10}{result['ml_train_mae']:>12.3f}{result['ml_test_mae']:>12.3f}")

    if result["ml_test_mae"] < result["baseline_test_mae"]:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": result["ml_model"], "categories": result["categories"]},
            MODEL_PATH,
        )
        print(f"\nML model is better. Saved to {MODEL_PATH}")
    else:
        print("\nBaseline is better on the test laps. Keeping the baseline.")


if __name__ == "__main__":
    main()
