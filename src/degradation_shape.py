"""Measurement only: does a non-linear tyre degradation shape predict held-out laps better?

The pace models are linear in tyre life. Here tyre life t is replaced by a
shaped tyre life g(t), and every per-race fit (overtake_data.fit_race_pace,
pace_model.fit_pace_model) is left as it is: it still fits its own rate per
compound, now on g(t). The shape parameters are pooled over the training
races; the rates, offsets and driver terms stay per race. Nothing here is used
by the simulator (see docs/degradation_shape_analysis.md).

    linear     g = t
    quadratic  g = t + c t^2
    cliff      g = t + r max(0, t - knot)       knot chosen by race-grouped CV
    log        g = tau log(1 + t / tau)         linear as tau grows
    *_per_compound: the same with c, r or tau per compound (one shared knot)
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.fresh_tyre import race_fold_splits, season_splits
from src.overtake_data import (
    MIN_COMPOUND_CLEAN_LAPS,
    MIN_DRIVER_CLEAN_LAPS,
    RACE_KEYS,
    clean_air_laps,
    fit_race_pace,
    predict_race_pace,
)
from src.pace_model import fit_pace_model, load_circuit, predict_lap_time, predict_lap_times


SHAPES = {
    "linear": ("linear", False),
    "quadratic": ("quadratic", False),
    "cliff": ("cliff", False),
    "log": ("log", False),
    "quadratic_per_compound": ("quadratic", True),
    "cliff_per_compound": ("cliff", True),
    "log_per_compound": ("log", True),
}
LINEAR = {"shape": "linear", "kind": "linear", "theta": {}, "knot": None}
# search bounds; quadratic keeps g rising up to t = 60, log is searched on log(tau)
BOUNDS = {"quadratic": (-0.008, 0.3), "cliff": (-0.9, 30.0), "log": (np.log(0.5), np.log(5000.0))}
NEUTRAL = {"quadratic": 0.0, "cliff": 0.0, "log": 5000.0}
KNOTS = tuple(range(8, 41, 4))
KNOT_FOLDS = 5
PER_COMPOUND_ROUNDS = 2
# old-tyre laps, where a cliff would show
OLD_TYRE_LIFE = 20
CURVE_STOP_LAPS = range(8, 46)


# ---------------------------------------------------------------- shape

def shape_tyre_life(params, compound, tyre_life):
    t = np.asarray(tyre_life, dtype=float)
    kind = params["kind"]
    if kind == "linear":
        return t
    compound = np.asarray(compound)
    theta = params["theta"]
    value = np.full(t.shape, theta.get("*", NEUTRAL[kind]), dtype=float)
    for c, v in theta.items():
        if c != "*":
            value[compound == c] = v
    if kind == "quadratic":
        return t + value * t**2
    if kind == "cliff":
        return t + value * np.maximum(0.0, t - params["knot"])
    return value * np.log1p(t / value)


def make_params(shape, theta, knot=None):
    return {"shape": shape, "kind": SHAPES[shape][0], "theta": dict(theta), "knot": knot}


# ---------------------------------------------------------------- fast per-race fit (for the search)

def race_arrays(clean):
    # the design of fit_race_pace without its tyre columns, one entry per race
    races = []
    for _, race in clean.groupby(RACE_KEYS):
        drivers = race["driver"].value_counts()
        drivers = sorted(drivers[drivers >= MIN_DRIVER_CLEAN_LAPS].index)
        compounds = race["compound"].value_counts()
        compounds = sorted(compounds[compounds >= MIN_COMPOUND_CLEAN_LAPS].index)
        race = race[race["driver"].isin(drivers) & race["compound"].isin(compounds)]
        if race.empty:
            continue
        columns = [race["driver"].eq(d) for d in drivers]
        columns += [race["compound"].eq(c) for c in compounds[1:]]
        columns.append(race["lap_number"])
        races.append({
            "base": np.column_stack(columns).astype(float),
            "compound": race["compound"].to_numpy(),
            "compounds": compounds,
            "t": race["tyre_life"].to_numpy(dtype=float),
            "y": race["lap_time_s"].to_numpy(dtype=float),
        })
    return races


def race_residuals(race, params):
    g = shape_tyre_life(params, race["compound"], race["t"])
    tyre = [(race["compound"] == c) * g for c in race["compounds"]]
    design = np.column_stack([race["base"], *tyre])
    coefficients, *_ = np.linalg.lstsq(design, race["y"], rcond=None)
    return design @ coefficients - race["y"]


def pooled_sse(races, params):
    return float(sum(np.sum(race_residuals(race, params) ** 2) for race in races))


def fit_theta(races, shape, knot=None):
    # pooled shape parameters: least squares over all training races, each
    # race with its own rates, offsets and driver terms
    kind, per_compound = SHAPES[shape]
    low, high = BOUNDS[kind]
    to_value = np.exp if kind == "log" else (lambda v: v)

    def best(theta, key, subset):
        def loss(v):
            return pooled_sse(subset, make_params(shape, {**theta, key: float(to_value(v))}, knot))
        return float(to_value(minimize_scalar(loss, bounds=(low, high), method="bounded",
                                              options={"xatol": 1e-6}).x))

    if not per_compound:
        return {"*": best({}, "*", races)}
    compounds = sorted({c for race in races for c in race["compounds"]})
    theta = {c: NEUTRAL[kind] for c in compounds}
    for _ in range(PER_COMPOUND_ROUNDS):
        for c in compounds:
            theta[c] = best(theta, c, [race for race in races if c in race["compounds"]])
    return theta


def choose_knot(races, shape, knots=KNOTS, folds=KNOT_FOLDS):
    # race-grouped CV inside the training races: lap MAE of the per-race fit
    # on held-out races, with the cliff steepness fitted on the other races
    folds = min(folds, len(races))
    scores = {}
    for knot in knots:
        errors = []
        for fold in range(folds):
            test = races[fold::folds]
            train = [race for i, race in enumerate(races) if i % folds != fold]
            params = make_params(shape, fit_theta(train, shape, knot), knot)
            errors.extend(np.abs(race_residuals(race, params)) for race in test)
        scores[knot] = float(np.mean(np.concatenate(errors)))
    return min(scores, key=lambda k: (scores[k], k))


def fit_shape(clean, shape, knots=KNOTS):
    # clean: clean-air laps (overtake_data.clean_air_laps) of the training races
    kind, _ = SHAPES[shape]
    if kind == "linear":
        return LINEAR
    races = race_arrays(clean)
    knot = choose_knot(races, shape, knots) if kind == "cliff" else None
    return make_params(shape, fit_theta(races, shape, knot), knot)


# ---------------------------------------------------------------- held-out checks

def race_shape_errors(laps, params):
    # absolute error of the per-race clean-air fit (fit_race_pace, unchanged)
    # on shaped tyre life; for LINEAR this is exactly the current fit
    errors = []
    for _, race in clean_air_laps(laps).groupby(RACE_KEYS):
        shaped = race.assign(tyre_life=shape_tyre_life(params, race["compound"], race["tyre_life"]))
        errors.append((predict_race_pace(fit_race_pace(shaped), shaped) - race["lap_time_s"]).abs().dropna())
    return pd.concat(errors)


def summarise(errors, tyre_life):
    old = tyre_life >= OLD_TYRE_LIFE
    return {"mae_s": float(errors.mean()), "old_mae_s": float(errors[old].mean()),
            "laps": int(len(errors)), "old_laps": int(old.sum())}


def held_out(laps, splits, shapes=SHAPES):
    # shape fitted on the training races, scored on the test races; every
    # shape is scored on the same laps
    errors = {shape: [] for shape in shapes}
    for train, test in splits:
        train_clean = clean_air_laps(laps[train])
        for shape in shapes:
            errors[shape].append(race_shape_errors(laps[test], fit_shape(train_clean, shape)))
    result = {}
    for shape, parts in errors.items():
        e = pd.concat(parts)
        result[shape] = summarise(e, laps.loc[e.index, "tyre_life"].to_numpy())
    return result


def monza_rolling_origin(params):
    # pace_validation's rolling-origin check (Monza 2024, fit_pace_model on the
    # laps up to each split) on shaped tyre life
    from src.pace_validation import monza_clean_laps, rolling_splits

    circuit = load_circuit("monza")
    clean = monza_clean_laps()
    shaped = clean.assign(TyreLife=shape_tyre_life(params, clean["Compound"], clean["TyreLife"]))
    errors = [predict_lap_times(fit_pace_model(train, circuit), test)["PredictionError"].abs()
              for train, test in rolling_splits(shaped)]
    errors = pd.concat(errors)
    return summarise(errors.reset_index(drop=True), clean.loc[errors.index, "TyreLife"].to_numpy())


def without_monza_2024(laps):
    return laps[~(laps["season"].eq(2024) & laps["circuit"].eq("Monza"))]


def adopted(checks):
    # better only if the shape improves every check
    return all(check["mae_shape_s"] < check["mae_linear_s"] for check in checks.values())


# ---------------------------------------------------------------- one-stop curve

def one_stop_curve(model, params, driver, total_laps, pit_loss_s, stop_laps,
                   first="MEDIUM", second="HARD", start_age=0):
    # noise-free clean-air race time of a one-stop plan by the lap the stop is
    # made at the end of. As in race_simulator.lap_tyre, the out-lap is the
    # old set one lap older (the pit loss is relative to staying out), and the
    # new set is 2 laps old on the lap after it.
    times = {}
    for stop in stop_laps:
        total = pit_loss_s
        for lap in range(1, total_laps + 1):
            compound, life = (first, start_age + lap) if lap <= stop + 1 else (second, lap - stop)
            g = float(shape_tyre_life(params, [compound], [life])[0])
            total += predict_lap_time(model, driver, compound, g, lap)
        times[stop] = total
    return pd.Series(times)


def monza_curve(params, driver="LEC"):
    from src.pace_validation import monza_clean_laps

    circuit = load_circuit("monza")
    clean = monza_clean_laps()
    shaped = clean.assign(TyreLife=shape_tyre_life(params, clean["Compound"], clean["TyreLife"]))
    model = fit_pace_model(shaped, circuit)
    curve = one_stop_curve(model, params, driver, circuit["total_laps"], circuit["pit_loss_s"], CURVE_STOP_LAPS)
    return curve, model


# ---------------------------------------------------------------- report

def run(laps):
    laps = laps.reset_index(drop=True)
    checks = {
        "five_fold": held_out(laps, race_fold_splits(laps)),
    }
    for (train, test), name in zip(season_splits(laps), ("cross_season_2023_to_2024", "cross_season_2024_to_2023")):
        checks[name] = held_out(laps, [(train, test)])
    monza_train = clean_air_laps(without_monza_2024(laps))
    monza_params = {shape: fit_shape(monza_train, shape) for shape in SHAPES}
    checks["rolling_origin_monza_2024"] = {shape: monza_rolling_origin(p) for shape, p in monza_params.items()}
    all_params = {shape: fit_shape(clean_air_laps(laps), shape) for shape in SHAPES}
    return checks, monza_params, all_params


def comparison(checks, shape):
    return {name: {"mae_linear_s": result["linear"]["mae_s"], "mae_shape_s": result[shape]["mae_s"]}
            for name, result in checks.items()}


def describe(params):
    if params["kind"] == "linear":
        return "-"
    theta = ", ".join(f"{c} {v:.4g}" for c, v in params["theta"].items())
    return theta + (f"; knot {params['knot']}" if params["knot"] is not None else "")


def main():
    from src.pit_data import LAPS_PATH

    checks, monza_params, all_params = run(pd.read_csv(LAPS_PATH))

    print("| Shape | " + " | ".join(checks) + " | Adopt |")
    print("|---" * (len(checks) + 2) + "|")
    for shape in SHAPES:
        cells = [f"{checks[n][shape]['mae_s']:.4f} / {checks[n][shape]['old_mae_s']:.4f}" for n in checks]
        decision = "-" if shape == "linear" else ("yes" if adopted(comparison(checks, shape)) else "no")
        print(f"| {shape} | " + " | ".join(cells) + f" | {decision} |")
    for name, result in checks.items():
        print(f"{name}: laps {result['linear']['laps']}, old laps {result['linear']['old_laps']}")

    print("\nShape parameters (all 46 races | without Monza 2024):")
    for shape in SHAPES:
        print(f"  {shape}: {describe(all_params[shape])} | {describe(monza_params[shape])}")

    best = min((s for s in SHAPES if s != "linear"), key=lambda s: checks["five_fold"][s]["mae_s"])
    print(f"\nBest non-linear shape by 5-fold MAE: {best}")
    # every shape's curve for information; only an adopted shape would count
    for shape in SHAPES:
        curve, model = monza_curve(monza_params[shape])
        print(f"\n{shape}: rates {({c: round(v, 4) for c, v in model.degradation_rate.items()})}, "
              f"offsets {({c: round(v, 3) for c, v in model.compound_offset.items()})}")
        relative = curve - curve.min()
        print(f"  argmin lap {int(curve.idxmin())}, time {curve.min():.2f} s")
        print(f"  lap 15 - lap 25: {curve[15] - curve[25]:+.2f} s; lap 20 - lap 25: {curve[20] - curve[25]:+.2f} s")
        within = relative[relative <= 1.0].index
        print(f"  laps within 1 s of the minimum: {within.min()}-{within.max()}")
        print("  " + ", ".join(f"{lap}: {relative[lap]:.2f}" for lap in range(10, 41, 2)))


if __name__ == "__main__":
    main()
