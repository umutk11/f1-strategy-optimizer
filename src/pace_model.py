import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.fresh_tyre import fresh_tyre_delta


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_LAPS_PATH = PROJECT_ROOT / "data" / "processed" / "monza_2024_laps.csv"
CIRCUITS_PATH = PROJECT_ROOT / "config" / "circuits.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

REFERENCE_COMPOUND = "HARD"
MIN_COMPOUND_LAPS = 20
MIN_COMPOUND_DRIVERS = 3
SLOW_LAP_RATIO = 1.07
# a lap started closer than this to the car ahead is run in dirty air
DIRTY_AIR_GAP_S = 1.0
# drivers with few laps borrow strength from the grid-wide noise level
NOISE_SHRINKAGE_LAPS = 10


@dataclass
class PaceModel:
    driver_base_pace: dict
    compound_offset: dict
    degradation_rate: dict
    fuel_s_per_kg: float
    start_fuel_kg: float
    total_laps: int
    dirty_air_penalty: float = 0.0


@dataclass
class NoiseModel:
    # lap time noise: e[t] = autocorrelation * e[t-1] + innovation
    driver_std: dict
    default_std: float
    autocorrelation: float
    # legacy (Phase 6b and earlier): a per-lap offset held over the coming
    # laps, from estimate_pace_offset_std. Kept for the pace_validation
    # comparison; the simulator uses src.pace_variability instead.
    pace_offset_std: float = 0.0


def load_circuit(name, path=CIRCUITS_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)[name]


def add_gap_ahead(laps):
    # gap to the car directly ahead on the road when the lap starts;
    # the car leading that lap has no car ahead, so its gap is NaN
    laps = laps.copy()
    laps["LapStartSeconds"] = pd.to_timedelta(laps["LapStartTime"]).dt.total_seconds()
    ordered = laps.sort_values(["LapNumber", "LapStartSeconds"])
    # diff keeps the original index, so it aligns back onto laps
    laps["GapAhead"] = ordered.groupby("LapNumber")["LapStartSeconds"].diff()
    return laps


def in_dirty_air(laps):
    if "GapAhead" not in laps:
        return pd.Series(False, index=laps.index)
    return laps["GapAhead"].lt(DIRTY_AIR_GAP_S)


def select_clean_laps(laps):
    # keep only green-flag racing laps with reliable timing
    clean = laps[
        ~laps["IsPitRelatedLap"]
        & ~laps["IsSafetyCarLap"]
        & (laps["LapNumber"] > 1)
        & laps["IsAccurate"]
        & laps["IncludeInSimulation"]
        & laps["LapTimeSeconds"].notna()
    ].copy()

    # drop compounds with too little data for a reliable estimate
    compound_stats = clean.groupby("Compound").agg(
        laps=("LapTimeSeconds", "size"),
        drivers=("Driver", "nunique"),
    )
    reliable = compound_stats[
        (compound_stats["laps"] >= MIN_COMPOUND_LAPS)
        & (compound_stats["drivers"] >= MIN_COMPOUND_DRIVERS)
    ].index
    clean = clean[clean["Compound"].isin(reliable)]

    # drop laps far slower than the driver's usual pace (traffic, mistakes)
    driver_median = clean.groupby("Driver")["LapTimeSeconds"].transform("median")
    return clean[clean["LapTimeSeconds"] <= driver_median * SLOW_LAP_RATIO].copy()


def fuel_penalty(lap_number, fuel_s_per_kg, start_fuel_kg, total_laps):
    # fuel burns linearly, so the car is heaviest on lap 1
    fuel_kg = start_fuel_kg * (total_laps - lap_number + 1) / total_laps
    return fuel_s_per_kg * fuel_kg


def pace_design(clean_laps, circuit):
    # design matrix, fuel-corrected target and column names of the pace fit
    drivers = sorted(clean_laps["Driver"].unique())
    compounds = sorted(clean_laps["Compound"].unique())
    offset_compounds = [c for c in compounds if c != REFERENCE_COMPOUND]

    # remove the fuel effect first, then fit everything else at once
    target = clean_laps["LapTimeSeconds"] - fuel_penalty(
        clean_laps["LapNumber"],
        circuit["fuel_s_per_kg"],
        circuit["start_fuel_kg"],
        circuit["total_laps"],
    )

    names = [("driver", d) for d in drivers]
    columns = [(clean_laps["Driver"] == d).astype(float) for d in drivers]
    names += [("offset", c) for c in offset_compounds]
    columns += [(clean_laps["Compound"] == c).astype(float) for c in offset_compounds]
    names += [("rate", c) for c in compounds]
    columns += [
        (clean_laps["Compound"] == c) * clean_laps["TyreLife"] for c in compounds
    ]
    dirty_air = in_dirty_air(clean_laps)
    if dirty_air.any():
        names.append(("dirty_air", None))
        columns.append(dirty_air.astype(float))
    return np.column_stack(columns), target.to_numpy(), names


def fit_pace_model(clean_laps, circuit, prior=None):
    # prior: {(term, compound): (mean, weight)} from src.pace_prior; each entry
    # adds a penalty weight x (coefficient - mean)^2. None is plain least squares.
    design, target, names = pace_design(clean_laps, circuit)
    if prior:
        rows, values = [], []
        for i, name in enumerate(names):
            mean, weight = prior.get(name, (0.0, 0.0))
            if weight > 0:
                row = np.zeros(len(names))
                row[i] = np.sqrt(weight)
                rows.append(row)
                values.append(np.sqrt(weight) * mean)
        if rows:
            design = np.vstack([design, rows])
            target = np.concatenate([target, values])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    fitted = dict(zip(names, coefficients.tolist()))
    compounds = [c for term, c in names if term == "rate"]

    return PaceModel(
        driver_base_pace={d: fitted[term, d] for term, d in names if term == "driver"},
        compound_offset={c: fitted.get(("offset", c), 0.0) for c in compounds},
        degradation_rate={c: fitted["rate", c] for c in compounds},
        fuel_s_per_kg=circuit["fuel_s_per_kg"],
        start_fuel_kg=circuit["start_fuel_kg"],
        total_laps=circuit["total_laps"],
        dirty_air_penalty=fitted.get(("dirty_air", None), 0.0),
    )


def predict_lap_time(model, driver, compound, tyre_life, lap_number, gap_ahead=None,
                     fresh_tyre=None, laps_on_set=None):
    # gap_ahead=None means clean air. fresh_tyre is the src.fresh_tyre
    # parameter dict and laps_on_set the lap on a new set fitted at a stop
    # (out-lap = 1, None otherwise); fresh_tyre=None leaves the lap unchanged.
    if driver not in model.driver_base_pace:
        raise ValueError(f"No pace data for driver {driver}.")
    if compound not in model.compound_offset:
        raise ValueError(f"No pace data for compound {compound}.")

    dirty_air = gap_ahead is not None and gap_ahead < DIRTY_AIR_GAP_S
    lap_time = (
        model.driver_base_pace[driver]
        + model.compound_offset[compound]
        + model.degradation_rate[compound] * tyre_life
        + fuel_penalty(
            lap_number,
            model.fuel_s_per_kg,
            model.start_fuel_kg,
            model.total_laps,
        )
        + (model.dirty_air_penalty if dirty_air else 0.0)
    )
    if fresh_tyre is not None:
        lap_time += fresh_tyre_delta(fresh_tyre, compound, laps_on_set)
    return lap_time


def predict_lap_times(model, laps, fresh_tyre=None):
    # with fresh_tyre, the laps need a LapsOnSet column (fresh_tyre.add_laps_on_set)
    laps = laps.copy()
    gaps = laps["GapAhead"] if "GapAhead" in laps else pd.Series(np.nan, index=laps.index)
    laps_on_set = laps["LapsOnSet"] if fresh_tyre is not None else pd.Series(np.nan, index=laps.index)
    laps["PredictedLapTimeSeconds"] = [
        predict_lap_time(
            model, driver, compound, tyre_life, lap_number,
            None if pd.isna(gap) else gap,
            fresh_tyre, None if pd.isna(on_set) else on_set,
        )
        for driver, compound, tyre_life, lap_number, gap, on_set in zip(
            laps["Driver"], laps["Compound"], laps["TyreLife"], laps["LapNumber"], gaps, laps_on_set
        )
    ]
    laps["PredictionError"] = (
        laps["PredictedLapTimeSeconds"] - laps["LapTimeSeconds"]
    )
    return laps


def fit_noise_model(predicted_laps, pace_offset_std=0.0):
    residuals = predicted_laps.sort_values(["Driver", "LapNumber"]).copy()
    residuals["Residual"] = -residuals["PredictionError"]
    default_std = residuals["Residual"].std()

    # shrink each driver's spread toward the grid-wide spread
    stats = residuals.groupby("Driver")["Residual"].agg(["var", "count"])
    k = NOISE_SHRINKAGE_LAPS
    shrunk_var = (stats["count"] * stats["var"].fillna(0) + k * default_std**2) / (stats["count"] + k)

    # lap-to-lap correlation inside a stint, only for consecutive laps
    stint_column = "StintNumber" if "StintNumber" in residuals else "Compound"
    group = residuals.groupby(["Driver", stint_column])
    previous = group["Residual"].shift()
    consecutive = group["LapNumber"].diff().eq(1)
    pairs = residuals.loc[consecutive, "Residual"]
    autocorrelation = float(np.corrcoef(pairs, previous[consecutive])[0, 1]) if len(pairs) > 2 else 0.0
    autocorrelation = max(0.0, autocorrelation)

    return NoiseModel(
        driver_std=np.sqrt(shrunk_var).to_dict(),
        default_std=float(default_std),
        autocorrelation=autocorrelation,
        pace_offset_std=pace_offset_std,
    )


def estimate_pace_offset_std(clean_laps, circuit, window=8, n_splits=3, min_train_laps=15):
    # Legacy: over 45 races this offset is ~0 once the error of the estimated
    # pace is counted (docs/pace_variability_analysis.md); kept for comparison.
    # In-sample residuals cannot show this drift: the driver term absorbs it.
    # So refit on earlier laps, predict the next `window` laps, and measure how
    # far each driver's mean error is beyond what lap noise alone explains.
    last_lap = int(clean_laps["LapNumber"].max())
    excess_variances = []
    for i in range(1, n_splits + 1):
        split = last_lap - i * window
        if split < min_train_laps:
            break
        train = clean_laps[clean_laps["LapNumber"] <= split]
        test = clean_laps[
            (clean_laps["LapNumber"] > split)
            & (clean_laps["LapNumber"] <= split + window)
            & clean_laps["Driver"].isin(train["Driver"])
            & clean_laps["Compound"].isin(train["Compound"])
        ]
        model = fit_pace_model(train, circuit)
        noise = fit_noise_model(predict_lap_times(model, train))
        for driver, group in predict_lap_times(model, test).groupby("Driver"):
            n = len(group)
            mean_error = group["PredictionError"].mean()
            lap_noise_std = sum_std(noise.driver_std[driver], n, noise.autocorrelation) / n
            excess_variances.append(mean_error**2 - lap_noise_std**2)

    if not excess_variances:
        return 0.0
    return float(np.sqrt(max(0.0, np.mean(excess_variances))))


def total_time_std(noise_model, driver, n_laps):
    # std of a driver's summed time over the next n laps
    std = noise_model.driver_std.get(driver, noise_model.default_std)
    lap_part = sum_std(std, n_laps, noise_model.autocorrelation)
    return float(np.sqrt(lap_part**2 + (n_laps * noise_model.pace_offset_std) ** 2))


def sum_std(std, n_laps, autocorrelation):
    # std of the sum of n AR(1) laps
    phi = autocorrelation
    lags = np.arange(1, n_laps)
    variance = n_laps + 2 * np.sum((n_laps - lags) * phi**lags)
    return std * np.sqrt(variance)


def mean_absolute_error(predicted_laps):
    return predicted_laps["PredictionError"].abs().mean()


def worst_predictions(predicted_laps, n=10):
    order = predicted_laps["PredictionError"].abs().sort_values(ascending=False)
    return predicted_laps.loc[order.index[:n]]


def estimate_fuel_effect_from_data(clean_laps):
    # free fit of a per-lap trend, only used to compare with the config value
    drivers = sorted(clean_laps["Driver"].unique())
    compounds = sorted(clean_laps["Compound"].unique())
    columns = [(clean_laps["Driver"] == d).astype(float) for d in drivers]
    columns += [
        (clean_laps["Compound"] == c).astype(float)
        for c in compounds
        if c != REFERENCE_COMPOUND
    ]
    columns += [
        (clean_laps["Compound"] == c) * clean_laps["TyreLife"] for c in compounds
    ]
    columns.append(clean_laps["LapNumber"].astype(float))
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(
        design, clean_laps["LapTimeSeconds"].to_numpy(), rcond=None
    )
    return -coefficients[-1]


def main():
    circuit = load_circuit("monza")
    # gaps need every car on the lap, so add them before filtering
    laps = add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH))
    clean_laps = select_clean_laps(laps)
    model = fit_pace_model(clean_laps, circuit)
    predicted = predict_lap_times(model, clean_laps)
    noise = fit_noise_model(predicted, estimate_pace_offset_std(clean_laps, circuit))

    config_fuel_per_lap = (
        circuit["fuel_s_per_kg"] * circuit["start_fuel_kg"] / circuit["total_laps"]
    )

    print(f"Clean laps used: {len(clean_laps)} of {len(laps)}")
    print("\nDriver base pace (s):")
    for driver, pace in sorted(model.driver_base_pace.items(), key=lambda x: x[1]):
        print(f"  {driver}: {pace:.3f}")
    print("\nCompound offset (s):", {k: round(v, 3) for k, v in model.compound_offset.items()})
    print("Degradation rate (s/lap):", {k: round(v, 4) for k, v in model.degradation_rate.items()})
    print(f"\nFuel effect from config: {config_fuel_per_lap:.4f} s/lap")
    print(f"Fuel effect from data:   {estimate_fuel_effect_from_data(clean_laps):.4f} s/lap")
    print(f"Dirty-air penalty (gap < {DIRTY_AIR_GAP_S} s): {model.dirty_air_penalty:.3f} s")
    print(f"\nNoise: grid std {noise.default_std:.3f} s, lap-to-lap autocorrelation {noise.autocorrelation:.3f}")
    print(f"Pace offset std for future laps (legacy, not simulated): {noise.pace_offset_std:.3f} s/lap")
    print("Driver noise std (s):", {k: round(v, 2) for k, v in sorted(noise.driver_std.items(), key=lambda x: x[1])})
    print(f"\nMAE: {mean_absolute_error(predicted):.3f} s")
    print("\nWorst 10 predictions:")
    print(
        worst_predictions(predicted)[
            [
                "Driver",
                "LapNumber",
                "Compound",
                "TyreLife",
                "LapTimeSeconds",
                "PredictedLapTimeSeconds",
                "PredictionError",
            ]
        ].round(3).to_string(index=False)
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    predicted.to_csv(OUTPUTS_DIR / "pace_predictions.csv", index=False)


if __name__ == "__main__":
    main()
