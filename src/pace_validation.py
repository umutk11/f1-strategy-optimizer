"""Out-of-sample checks for the pace and noise models.

Every check trains on the laps up to a split lap and tests on the laps after it,
so the model never sees the future it is asked to predict.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.pace_model import (
    PROCESSED_LAPS_PATH,
    add_gap_ahead,
    estimate_pace_offset_std,
    fit_noise_model,
    fit_pace_model,
    load_circuit,
    predict_lap_times,
    select_clean_laps,
    total_time_std,
)
from src.fresh_tyre import add_laps_on_set, lap_deltas, params_without_race, prepare_laps
from src.pace_variability import circuit_params, driver_scale, load_params, total_std
from src.pit_data import LAPS_PATH


SPLIT_LAPS = (30, 35, 40, 45)
TEST_WINDOW_LAPS = 8
# z value of a central 80% normal interval
Z_80 = 1.2816


def rolling_splits(clean_laps, split_laps=SPLIT_LAPS, window=TEST_WINDOW_LAPS):
    for split in split_laps:
        train = clean_laps[clean_laps["LapNumber"] <= split]
        test = clean_laps[
            (clean_laps["LapNumber"] > split)
            & (clean_laps["LapNumber"] <= split + window)
        ]
        # a driver or compound unseen in training cannot be predicted
        test = test[
            test["Driver"].isin(train["Driver"])
            & test["Compound"].isin(train["Compound"])
        ]
        yield train, test


def lap_mae(clean_laps, circuit, use_dirty_air=True, fresh_tyre=None):
    # with fresh_tyre (src.fresh_tyre parameters, laps need LapsOnSet) the
    # delta is removed from the training laps before the fit and added to
    # the prediction
    errors = []
    for train, test in rolling_splits(clean_laps):
        if fresh_tyre is not None:
            offset = lap_deltas(fresh_tyre, train["Compound"], train["LapsOnSet"])
            train = train.assign(LapTimeSeconds=train["LapTimeSeconds"] - offset)
        model = fit_pace_model(train, circuit)
        if not use_dirty_air:
            model = replace(model, dirty_air_penalty=0.0)
        errors.append(predict_lap_times(model, test, fresh_tyre)["PredictionError"].abs())
    return pd.concat(errors).mean()


def monza_clean_laps():
    laps = add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH))
    # stint starts are pit-out laps, so mark laps on a set before filtering
    laps = add_laps_on_set(laps, ["Driver", "Stint"], "TyreLife", "LapNumber", "Stint", out="LapsOnSet")
    return select_clean_laps(laps)


def monza_rolling_origin_mae(fresh_tyre):
    # lap MAE on the Monza 2024 rolling-origin splits without and with the
    # fresh-tyre delta (measured without this race, see fresh_tyre)
    circuit = load_circuit("monza")
    clean_laps = monza_clean_laps()
    return {
        "mae_without_s": float(lap_mae(clean_laps, circuit)),
        "mae_with_s": float(lap_mae(clean_laps, circuit, fresh_tyre=fresh_tyre)),
    }


def interval_coverage(clean_laps, circuit, variability=None):
    # share of real outcomes inside the model's 80% interval: three noise
    # models fitted on the race's own earlier laps, and the multi-race
    # process the simulator uses (pace_variability, fitted on 45 races)
    variability = load_params() if variability is None else variability
    components = circuit_params(variability, circuit["pit_model_circuit"])
    lap_covered = []
    total_covered = {"independent": [], "ar1": [], "ar1_offset": [], "driver_slope": []}

    for train, test in rolling_splits(clean_laps):
        model = fit_pace_model(train, circuit)
        full = fit_noise_model(
            predict_lap_times(model, train), estimate_pace_offset_std(train, circuit)
        )
        variants = {
            "independent": replace(full, autocorrelation=0.0, pace_offset_std=0.0),
            "ar1": replace(full, pace_offset_std=0.0),
            "ar1_offset": full,
        }
        predicted = predict_lap_times(model, test)

        std = predicted["Driver"].map(full.driver_std).fillna(full.default_std)
        lap_covered.append(predicted["PredictionError"].abs() <= Z_80 * std)

        # a strategy cares about total time over many laps, not single laps
        for driver, group in predicted.groupby("Driver"):
            total_error = abs(group["PredictionError"].sum())
            for name, noise in variants.items():
                limit = Z_80 * total_time_std(noise, driver, len(group))
                total_covered[name].append(total_error <= limit)
            limit = Z_80 * total_std(components, len(group), group.sort_values("LapNumber")["TyreLife"],
                                     driver_scale(variability, driver))
            total_covered["driver_slope"].append(total_error <= limit)

    result = {"lap": pd.concat(lap_covered).mean()}
    result.update({name: np.mean(values) for name, values in total_covered.items()})
    return result


def main():
    circuit = load_circuit("monza")
    clean_laps = monza_clean_laps()
    # the fresh-tyre delta is measured on the 2023-2024 races except this one
    fresh_tyre = params_without_race(prepare_laps(pd.read_csv(LAPS_PATH)), 2024, "Monza")

    print(f"Rolling-origin splits after laps {SPLIT_LAPS}, testing {TEST_WINDOW_LAPS} laps each\n")
    print("Lap MAE")
    print(f"  without dirty-air term: {lap_mae(clean_laps, circuit, use_dirty_air=False):.3f} s")
    print(f"  with dirty-air term:    {lap_mae(clean_laps, circuit, use_dirty_air=True):.3f} s")
    print(f"  + fresh-tyre delta:     {lap_mae(clean_laps, circuit, fresh_tyre=fresh_tyre):.3f} s")

    coverage = interval_coverage(clean_laps, circuit)
    print("\n80% interval coverage (target 80%)")
    print(f"  single laps:                           {coverage['lap']:.1%}")
    print(f"  window total, independent laps:        {coverage['independent']:.1%}")
    print(f"  window total, AR(1) laps:              {coverage['ar1']:.1%}")
    print(f"  window total, AR(1) + pace offset:     {coverage['ar1_offset']:.1%}")
    print(f"  window total, AR(1) + driver slope:    {coverage['driver_slope']:.1%}  (simulator, 45-race fit)")


if __name__ == "__main__":
    main()
