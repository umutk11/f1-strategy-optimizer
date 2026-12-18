"""How well one race fixes the best one-stop lap (V5, reporting only).

The pace fit's tyre terms decide the lap of a one-stop plan. This module
resamples the race's driver stints (laps inside a stint are correlated, so
they stay together), refits the pace model and recomputes the noise-free
one-stop curve of degradation_shape.one_stop_curve. No traffic, rivals or
Safety Car: it is the uncertainty of the tyre term alone.
"""
import numpy as np
import pandas as pd

from src.pace_model import fit_pace_model, load_circuit, select_clean_laps

N_BOOTSTRAP = 2000
SEED = 0
NEAR_OPTIMUM_S = 1.0
# the fuel effect is assumed, not fitted, and trades against the tyre rates
FUEL_S_PER_KG = (0.02, 0.03, 0.04)


def one_stop_times(model, stop_laps, first="MEDIUM", second="HARD", start_age=0):
    # Race time of each stop lap up to a constant: the driver, fuel and pit
    # loss terms are the same for every stop lap. Same tyre ages as
    # degradation_shape.one_stop_curve (the out-lap is on the old set).
    stop = np.asarray(stop_laps, dtype=float)
    old_laps = np.minimum(stop + 1, model.total_laps)
    old_ages = old_laps * start_age + old_laps * (old_laps + 1) / 2
    # the new set is 2 laps old on the lap after the out-lap
    last_age = model.total_laps - stop
    new_laps = np.maximum(last_age - 1, 0)
    new_ages = np.maximum(last_age * (last_age + 1) / 2 - 1, 0)
    return (model.compound_offset[first] * old_laps + model.degradation_rate[first] * old_ages
            + model.compound_offset[second] * new_laps + model.degradation_rate[second] * new_ages)


def resample_stints(clean_laps, rng):
    # stints drawn with replacement within each driver, so every driver keeps
    # a base pace and about its number of stints
    groups = clean_laps.groupby(["Driver", "Stint"]).indices
    by_driver = {}
    for (driver, _), rows in groups.items():
        by_driver.setdefault(driver, []).append(rows)
    chosen = [stints[i] for stints in by_driver.values() for i in rng.integers(len(stints), size=len(stints))]
    return clean_laps.iloc[np.concatenate(chosen)]


def bootstrap_curves(clean_laps, circuit, stop_laps, n=N_BOOTSTRAP, seed=SEED, first="MEDIUM", second="HARD",
                     start_age=0):
    # one row per resample, one column per stop lap
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n):
        sample = resample_stints(clean_laps, rng)
        if not {first, second} <= set(sample["Compound"]):
            continue
        curves.append(one_stop_times(fit_pace_model(sample, circuit), stop_laps, first, second, start_age))
    return pd.DataFrame(curves, columns=list(stop_laps))


def window_summary(curve, curves, real_stop):
    # curve: the point fit's times; curves: bootstrap_curves
    best = curves.idxmin(axis=1)
    cost = curves[real_stop] - curves.min(axis=1)
    near = curve.index[curve - curve.min() <= NEAR_OPTIMUM_S]
    return {
        "best_lap": int(curve.idxmin()),
        "best_lap_p10": float(best.quantile(0.1)), "best_lap_p50": float(best.median()),
        "best_lap_p90": float(best.quantile(0.9)),
        "near_first": int(near.min()), "near_last": int(near.max()),
        "real_stop": real_stop,
        "real_cost_s": float(curve[real_stop] - curve.min()),
        "real_cost_p10_s": float(cost.quantile(0.1)), "real_cost_p90_s": float(cost.quantile(0.9)),
        "p_best_at_or_before_real": float((best <= real_stop).mean()),
    }


def fuel_sensitivity(clean_laps, circuit, stop_laps, real_stop, start_age=0, values=FUEL_S_PER_KG):
    # best stop lap and the real stop's cost for other fuel effects
    out = {}
    for fuel in values:
        model = fit_pace_model(clean_laps, {**circuit, "fuel_s_per_kg": fuel})
        curve = pd.Series(one_stop_times(model, stop_laps, start_age=start_age), index=list(stop_laps))
        out[f"fuel {fuel}: best lap"] = int(curve.idxmin())
        out[f"fuel {fuel}: real cost s"] = float(curve[real_stop] - curve.min())
    return out


def race_window(name, driver, real_stop, n=N_BOOTSTRAP, seed=SEED):
    from src.backtest import load_race
    from src.pace_model import add_gap_ahead

    laps, _ = load_race(name)
    clean = select_clean_laps(add_gap_ahead(laps))
    circuit = load_circuit("monza" if name == "monza_2024" else name)
    first_lap = laps[laps["Driver"].eq(driver) & laps["LapNumber"].eq(1)].iloc[0]
    start_age = int(first_lap["TyreLife"]) - 1
    stops = list(range(8, circuit["total_laps"] - 7))
    curve = pd.Series(one_stop_times(fit_pace_model(clean, circuit), stops, start_age=start_age), index=stops)
    curves = bootstrap_curves(clean, circuit, stops, n, seed, start_age=start_age)
    return {**window_summary(curve, curves, real_stop),
            **fuel_sensitivity(clean, circuit, stops, real_stop, start_age)}


def main():
    # the backtest's targets with their real one-stop (Medium to Hard) laps
    targets = [("monza_2024", "LEC", 15), ("monza_2023", "VER", 20), ("monza_2023", "SAI", 19)]
    rows = {f"{name} {driver}": race_window(name, driver, stop) for name, driver, stop in targets}
    print(f"One-stop M -> H, {N_BOOTSTRAP} stint resamples\n")
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()
