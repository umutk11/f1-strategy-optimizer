"""Lap-time effect of a new set in the first laps after a pit stop.

The pace models are linear in tyre life, so a new-tyre peak (or a slow
warm-up) in the first laps of a stint shows as a residual against the
per-race expected pace. This module measures that residual on the 2023-2024
laps, turns it into a per-compound delta and checks whether the delta
predicts held-out laps better (see docs/fresh_tyre_analysis.md).
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.overtake_data import RACE_KEYS, add_expected_pace, clean_air_laps, fit_race_pace, predict_race_pace
from src.pit_data import LAPS_PATH, PROJECT_ROOT


PARAMS_PATH = PROJECT_ROOT / "config" / "fresh_tyre.json"
# laps on a new set covered by the delta; lap 1 is the out-lap, whose time
# sits in the measured pit loss, so its delta is always 0
FRESH_LAPS = 5
# the per-race fit absorbs a stint-average shift, so the profile is taken
# relative to these laps of the same stint
REFERENCE_LAPS = (6, 10)
# a (compound, lap on set) cell with fewer laps gets no delta
MIN_CELL_LAPS = 20
CV_FOLDS = 5
STINT_KEYS = RACE_KEYS + ["driver", "stint_number"]


def add_laps_on_set(laps, stint_keys=STINT_KEYS, tyre_column="tyre_life", lap_column="lap_number",
                    stint_column="stint_number", out="laps_on_set"):
    # laps driven on a new set fitted at a stop (out-lap = 1); NaN on the
    # first stint (the start is not a stop) and on used sets
    laps = laps.copy()
    ordered = laps.sort_values(stint_keys + [lap_column])
    start = ordered.groupby(stint_keys)[tyre_column].transform("first")
    new_set_after_stop = start.le(1) & ordered[stint_column].gt(1)
    laps[out] = (ordered[tyre_column] - start + 1).where(new_set_after_stop)
    return laps


def measure_fresh_tyre_effect(laps):
    # mean residual (lap time - expected clean-air lap) by compound and lap on
    # the set, relative to the same stints' reference laps
    if "expected_lap_s" not in laps:
        laps = add_expected_pace(laps)
    laps = add_laps_on_set(laps)
    clean = clean_air_laps(laps)
    clean = clean[clean["laps_on_set"].notna() & clean["expected_lap_s"].notna()].copy()
    clean["residual_s"] = clean["lap_time_s"] - clean["expected_lap_s"]

    first, last = REFERENCE_LAPS
    reference = (
        clean[clean["laps_on_set"].between(first, last)]
        .groupby(STINT_KEYS)["residual_s"].mean().rename("reference_s")
    )
    clean = clean.join(reference, on=STINT_KEYS, how="inner")
    clean = clean[clean["laps_on_set"].between(2, last)]
    relative = clean["residual_s"] - clean["reference_s"]
    profile = relative.groupby([clean["compound"], clean["laps_on_set"].astype(int)]).agg(
        mean_residual_s="mean", se_s="sem", n="size")
    profile = profile.reset_index()
    profile.columns = ["compound", "laps_on_set", "mean_residual_s", "se_s", "n"]
    return profile


def delta_from_profile(profile):
    delta = {}
    for compound, rows in profile.groupby("compound"):
        cells = rows.set_index("laps_on_set")
        values = [0.0]
        for lap in range(2, FRESH_LAPS + 1):
            enough = lap in cells.index and cells.loc[lap, "n"] >= MIN_CELL_LAPS
            values.append(round(float(cells.loc[lap, "mean_residual_s"]), 4) if enough else 0.0)
        delta[compound] = values
    return delta


def fresh_tyre_delta(params, compound, laps_on_set):
    # seconds added to the pace model's lap on lap `laps_on_set` of a new set
    if not params or not params.get("adopted") or laps_on_set is None or pd.isna(laps_on_set):
        return 0.0
    lap = int(laps_on_set)
    values = params["delta_s"].get(compound)
    if values is None or not 1 <= lap <= FRESH_LAPS:
        return 0.0
    return float(values[lap - 1])


def lap_deltas(params, compounds, laps_on_set):
    return np.array([fresh_tyre_delta(params, c, n) for c, n in zip(compounds, laps_on_set)])


def race_pace_errors(laps, params=None):
    # absolute error of the per-race clean-air pace fit on its own clean-air
    # laps; with params, the delta is removed before the fit and added back to
    # the prediction. Both variants score the same laps.
    clean = clean_air_laps(laps)
    errors = []
    for _, race in clean.groupby(RACE_KEYS):
        offset = lap_deltas(params, race["compound"], race["laps_on_set"])
        fit = fit_race_pace(race.assign(lap_time_s=race["lap_time_s"] - offset))
        predicted = predict_race_pace(fit, race) + offset
        errors.append((predicted - race["lap_time_s"]).abs().dropna())
    return pd.concat(errors)


def held_out_mae(laps, splits):
    # splits: (train races mask, test races mask) over laps; the delta is
    # measured on the train races only
    without, with_delta = [], []
    for train, test in splits:
        params = {"adopted": True, "delta_s": delta_from_profile(measure_fresh_tyre_effect(laps[train]))}
        without.append(race_pace_errors(laps[test]))
        with_delta.append(race_pace_errors(laps[test], params))
    without, with_delta = pd.concat(without), pd.concat(with_delta)
    affected = laps.loc[without.index, "laps_on_set"].between(2, FRESH_LAPS)
    return {
        "mae_without_s": float(without.mean()),
        "mae_with_s": float(with_delta.mean()),
        "fresh_mae_without_s": float(without[affected].mean()),
        "fresh_mae_with_s": float(with_delta[affected].mean()),
        "laps": int(len(without)),
        "fresh_laps": int(affected.sum()),
    }


def race_fold_splits(laps, folds=CV_FOLDS):
    race_id = laps["season"].astype(str) + "-" + laps["round"].astype(str)
    splits = []
    for train, test in GroupKFold(n_splits=folds).split(laps, groups=race_id):
        train_mask = np.zeros(len(laps), dtype=bool)
        train_mask[train] = True
        splits.append((train_mask, ~train_mask))
    return splits


def season_splits(laps):
    return [(laps["season"].eq(a).to_numpy(), laps["season"].eq(b).to_numpy()) for a, b in ((2023, 2024), (2024, 2023))]


def prepare_laps(laps):
    return add_laps_on_set(add_expected_pace(laps)).reset_index(drop=True)


def params_without_race(laps, season, circuit):
    # delta measured on every race except one, for a check on that race
    other = laps[~(laps["season"].eq(season) & laps["circuit"].eq(circuit))]
    return {"adopted": True, "delta_s": delta_from_profile(measure_fresh_tyre_effect(other))}


def fit_fresh_tyre(laps):
    # measured delta, the held-out checks, and the adoption decision: adopted
    # only if the race-grouped 5-fold lap MAE and the rolling-origin lap MAE
    # (Monza 2024, pace_validation) both improve
    from src.pace_validation import monza_rolling_origin_mae

    laps = prepare_laps(laps)
    profile = measure_fresh_tyre_effect(laps)
    five_fold = held_out_mae(laps, race_fold_splits(laps))
    cross_season = held_out_mae(laps, season_splits(laps))
    rolling_origin = monza_rolling_origin_mae(params_without_race(laps, 2024, "Monza"))
    adopted = (
        five_fold["mae_with_s"] < five_fold["mae_without_s"]
        and rolling_origin["mae_with_s"] < rolling_origin["mae_without_s"]
    )
    return {
        "delta_s": delta_from_profile(profile),
        "adopted": bool(adopted),
        "checks": {"five_fold": five_fold, "cross_season": cross_season, "rolling_origin_monza_2024": rolling_origin},
        "profile": profile,
    }


def load_fresh_tyre(path=PARAMS_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_fresh_tyre(params, path=PARAMS_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)
        file.write("\n")


def main():
    result = fit_fresh_tyre(pd.read_csv(LAPS_PATH))
    profile = result.pop("profile")
    print("Residual vs expected pace, relative to laps "
          f"{REFERENCE_LAPS[0]}-{REFERENCE_LAPS[1]} of the same stint (s)")
    print(profile.round(3).to_string(index=False))
    print("\nDelta (s) by lap on set 1..%d:" % FRESH_LAPS, result["delta_s"])
    for name, check in result["checks"].items():
        print(f"\n{name}: " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                      for k, v in check.items()))
    print(f"\nAdopted: {result['adopted']}")
    result["checks"] = {name: {k: round(v, 4) if isinstance(v, float) else v for k, v in check.items()}
                        for name, check in result["checks"].items()}
    save_fresh_tyre(result)
    print(f"Saved {PARAMS_PATH}")


if __name__ == "__main__":
    main()
