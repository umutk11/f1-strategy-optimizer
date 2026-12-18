"""Partial pooling of the tyre terms of the pace fit (V5, measurement).

One race fixes each compound's degradation rate and offset only loosely. Here
the other 2023-2024 races give every term a Gaussian prior (mean and
between-race spread), which pace_model.fit_pace_model takes as penalty rows.
The prior is adopted only if held-out laps improve on every check; see
docs/pace_prior_analysis.md.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.fresh_tyre import race_fold_splits, season_splits
from src.overtake_data import MIN_COMPOUND_CLEAN_LAPS, MIN_DRIVER_CLEAN_LAPS, RACE_KEYS, clean_air_laps
from src.pace_model import fit_pace_model, load_circuit, pace_design, predict_lap_times
from src.pit_data import LAPS_PATH


# share of the race distance the fit may see, and the laps it must predict
SPLIT_FRACTIONS = (0.5, 0.6, 0.7, 0.8)
TEST_WINDOW_LAPS = 8
MIN_TRAIN_LAPS = 60
# multipliers of the empirical-Bayes weight; 0 is the fit without a prior.
# Above 1 makes up for correlated laps, which carry less information than
# their number says.
STRENGTHS = (0.0, 0.3, 1.0, 3.0, 10.0, 30.0)
MIN_PRIOR_RACES = 5
MIN_SPREAD = 1e-4
ADOPTION_SE = 2.0


@dataclass
class RaceLaps:
    key: tuple
    laps: pd.DataFrame
    circuit: dict


def to_pace_laps(clean):
    return pd.DataFrame({
        "Driver": clean["driver"],
        "Compound": clean["compound"],
        "TyreLife": clean["tyre_life"].astype(float),
        "LapNumber": clean["lap_number"].astype(float),
        "LapTimeSeconds": clean["lap_time_s"].astype(float),
    })


def enough_laps(laps):
    # drivers and compounds with too few laps are left out, as in fit_race_pace
    drivers = laps.groupby("Driver")["LapNumber"].transform("size") >= MIN_DRIVER_CLEAN_LAPS
    compounds = laps.groupby("Compound")["LapNumber"].transform("size") >= MIN_COMPOUND_CLEAN_LAPS
    return laps[drivers & compounds]


def race_list(laps):
    # the clean-air laps of every race in the column layout of pace_model,
    # with the simulator's fuel constants
    fuel = load_circuit("monza")
    races = []
    for key, race in clean_air_laps(laps).groupby(RACE_KEYS):
        circuit = {"fuel_s_per_kg": fuel["fuel_s_per_kg"], "start_fuel_kg": fuel["start_fuel_kg"],
                   "total_laps": int(race["total_laps"].iloc[0])}
        races.append(RaceLaps(key, to_pace_laps(race), circuit))
    return races


def tyre_estimates(race):
    # least-squares tyre terms of one race with their sampling variance, and
    # the residual variance
    laps = enough_laps(race.laps)
    if len(laps) < MIN_TRAIN_LAPS:
        return None
    design, target, names = pace_design(laps, race.circuit)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None  # e.g. no Hard laps: the offsets have no reference
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    variance = float(residual @ residual) / (len(target) - len(names))
    sampling = variance * np.diag(np.linalg.inv(design.T @ design))
    terms = {name: (coefficients[i], sampling[i]) for i, name in enumerate(names) if name[0] in ("offset", "rate")}
    return terms, variance


def fit_prior(races):
    # {"terms": {(term, compound): (mean, between-race variance)}, "noise": residual variance}
    # method of moments: the spread of the estimates less their sampling variance
    estimates = [e for e in (tyre_estimates(race) for race in races) if e is not None]
    terms = {}
    for name in sorted({name for tyre, _ in estimates for name in tyre}):
        values, sampling = np.array([tyre[name] for tyre, _ in estimates if name in tyre]).T
        if len(values) < MIN_PRIOR_RACES:
            continue
        # medians, so one odd race does not set the prior
        mean = float(np.median(values))
        spread = (1.4826 * np.median(np.abs(values - mean))) ** 2 - np.median(sampling)
        terms[name] = (mean, float(max(spread, MIN_SPREAD**2)))
    return {"terms": terms, "noise": float(np.median([variance for _, variance in estimates]))}


def prior_weights(params, strength):
    # the prior argument of fit_pace_model
    if strength == 0:
        return None
    return {name: (mean, strength * params["noise"] / spread) for name, (mean, spread) in params["terms"].items()}


def rolling_errors(race, prior, fit=fit_pace_model):
    # absolute errors on the laps after each split, from the laps before it
    errors = []
    total = race.circuit["total_laps"]
    for fraction in SPLIT_FRACTIONS:
        split = int(fraction * total)
        train = enough_laps(race.laps[race.laps["LapNumber"] <= split])
        if len(train) < MIN_TRAIN_LAPS:
            continue
        later = race.laps["LapNumber"].gt(split) & race.laps["LapNumber"].le(split + TEST_WINDOW_LAPS)
        test = race.laps[later & race.laps["Driver"].isin(train["Driver"])
                         & race.laps["Compound"].isin(train["Compound"])]
        if test.empty:
            continue
        model = fit(train, race.circuit, prior)
        errors.append(predict_lap_times(model, test)["PredictionError"].abs().to_numpy())
    return np.concatenate(errors) if errors else np.array([])


def choose_strength(races, params, strengths=STRENGTHS):
    # training races only. Each of them is also one of the races behind the
    # prior, which is a weak leak (one race in ~37) inside the training set.
    scores = {s: np.mean(np.concatenate([rolling_errors(race, prior_weights(params, s)) for race in races]))
              for s in strengths}
    return min(scores, key=lambda s: (scores[s], s))


def fit_pooling(races):
    params = fit_prior(races)
    params["strength"] = choose_strength(races, params)
    return params


def held_out(train, test):
    # one row per test race: lap MAE without and with the prior
    params = fit_pooling(train)
    prior = prior_weights(params, params["strength"])
    rows = []
    for race in test:
        base, pooled = rolling_errors(race, None), rolling_errors(race, prior)
        if len(base):
            rows.append({"season": race.key[0], "round": race.key[1], "laps": len(base),
                         "abs_base": base.sum(), "abs_pooled": pooled.sum(), "strength": params["strength"]})
    return pd.DataFrame(rows)


def check_summary(rows):
    # lap MAE over all laps; the standard error is over races, paired
    laps = rows["laps"].sum()
    gain = (rows["abs_base"] - rows["abs_pooled"])
    mean_gain = gain.sum() / laps
    influence = (gain - mean_gain * rows["laps"]) / laps
    n = len(rows)
    return {
        "mae_without_s": float(rows["abs_base"].sum() / laps),
        "mae_with_s": float(rows["abs_pooled"].sum() / laps),
        "gain_s": float(mean_gain),
        "gain_se_s": float(np.sqrt(n / (n - 1) * np.sum(influence**2))) if n > 1 else float("nan"),
        "races": n, "laps": int(laps),
    }


def split_races(races, laps, mask):
    keys = set(laps.loc[mask, RACE_KEYS].itertuples(index=False, name=None))
    return [race for race in races if race.key in keys]


def monza_check(races):
    # the pace_validation rolling-origin check; the prior has not seen the race
    from src.pace_validation import monza_clean_laps, rolling_splits

    monza = monza_race_key()
    params = fit_pooling([race for race in races if race.key != monza])
    prior = prior_weights(params, params["strength"])
    circuit, clean = load_circuit("monza"), monza_clean_laps()
    maes = {}
    for name, p in (("mae_without_s", None), ("mae_with_s", prior)):
        maes[name] = float(pd.concat([
            predict_lap_times(fit_pace_model(train, circuit, p), test)["PredictionError"].abs()
            for train, test in rolling_splits(clean)]).mean())
    return {**maes, "gain_s": maes["mae_without_s"] - maes["mae_with_s"]}, params


def monza_race_key():
    laps = pd.read_csv(LAPS_PATH, usecols=RACE_KEYS + ["circuit"])
    row = laps[laps["season"].eq(2024) & laps["circuit"].eq("Monza")].iloc[0]
    return int(row["season"]), int(row["round"])


def run_checks(laps):
    races = race_list(laps)
    folds = [held_out(split_races(races, laps, train), split_races(races, laps, test))
             for train, test in race_fold_splits(laps)]
    checks = {"five_fold": check_summary(pd.concat(folds))}
    for (train, test), name in zip(season_splits(laps), ("cross_season_2023_to_2024", "cross_season_2024_to_2023")):
        checks[name] = check_summary(held_out(split_races(races, laps, train), split_races(races, laps, test)))
    checks["rolling_origin_monza_2024"], params = monza_check(races)
    return checks, params


def adopted(checks):
    five_fold = checks["five_fold"]
    return (all(check["gain_s"] > 0 for check in checks.values())
            and five_fold["gain_s"] > ADOPTION_SE * five_fold["gain_se_s"])


def main():
    from src.pace_validation import monza_clean_laps

    checks, params = run_checks(pd.read_csv(LAPS_PATH).reset_index(drop=True))
    print(pd.DataFrame(checks).T.round(4).to_string())
    print(f"\nAdopted: {adopted(checks)}")
    print(f"\nPrior without Monza 2024 (strength {params['strength']}, noise std {np.sqrt(params['noise']):.3f} s):")
    for (term, compound), (mean, spread) in params["terms"].items():
        print(f"  {term:<6} {compound:<6} mean {mean:+.4f}, between-race std {np.sqrt(spread):.4f}")
    circuit, clean = load_circuit("monza"), monza_clean_laps()
    for name, prior in (("without", None), ("with", prior_weights(params, params["strength"]))):
        model = fit_pace_model(clean, circuit, prior)
        print(f"Monza 2024 {name} prior: rates { {c: round(v, 4) for c, v in model.degradation_rate.items()} }, "
              f"offsets { {c: round(v, 3) for c, v in model.compound_offset.items()} }")


if __name__ == "__main__":
    main()
