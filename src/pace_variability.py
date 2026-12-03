"""Time structure of a driver's deviation from the clean-air pace model.

The deviation of a clean-air lap from the per-race pace fit is modelled as a
Gaussian process with a few components (see `covariance`). Each candidate is
fitted by restricted likelihood (REML): the driver's race mean is integrated
out of every driver-race series, so the fit never relies on the quantity the
in-sample driver term absorbs. Candidates are then compared on lap windows
after a rolling origin, in the season they were not fitted on.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from src.overtake_data import CLEAN_AIR_GAP_S, RACE_KEYS, clean_air_laps, fit_race_pace, predict_race_pace
from src.pit_data import LAPS_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "config" / "pace_variability.json"

# isolated mistakes, yellows and lifts are not the slow component, and a few
# of them would set a Gaussian likelihood (1.2% of clean-air laps)
OUTLIER_S = 2.0
MIN_SERIES_LAPS = 5
HORIZONS = (5, 8, 15, 25)
ORIGIN_STEP_LAPS = 5
MIN_TRAIN_LAPS = 8
MIN_REST_LAPS = 10
Z_80 = 1.2816
SHRINKAGE_GRID_LAPS = (0, 100, 250, 500, 1000, 2000, 4000, np.inf)
VARIOGRAM_LAGS = (1, 2, 3, 5, 8, 13, 20, 30)

COMPONENTS = (
    "lap_std", "lap_autocorrelation", "stint_std", "ou_std", "ou_time_scale_laps",
    "random_walk_std", "driver_slope_std", "stint_slope_std",
)
STD_COMPONENTS = ("lap_std", "stint_std", "ou_std", "random_walk_std", "driver_slope_std", "stint_slope_std")
# free components of each candidate; the AR(1) lap part is in all of them
PROCESSES = {
    "lap_only": (),
    "stint": ("stint_std",),
    "ou": ("ou_std", "ou_time_scale_laps"),
    "random_walk": ("random_walk_std",),
    "driver_slope": ("driver_slope_std",),
    "stint_slope": ("stint_slope_std",),
    "ou_stint_slope": ("ou_std", "ou_time_scale_laps", "stint_slope_std"),
    "ou_driver_slope": ("ou_std", "ou_time_scale_laps", "driver_slope_std"),
}
# chosen on the out-of-sample forecast windows, not on the REML likelihood
# (which prefers "ou", see docs/pace_variability_analysis.md)
CHOSEN_PROCESS = "driver_slope"
START_VALUES = {
    "lap_std": 0.4, "lap_autocorrelation": 0.2, "stint_std": 0.15, "ou_std": 0.2,
    "ou_time_scale_laps": 8.0, "random_walk_std": 0.03, "driver_slope_std": 0.01,
    "stint_slope_std": 0.01,
}


# ---------------------------------------------------------------- data

def racing_laps(laps):
    # clean_air_laps without the gap rule: laps run close behind a car stay in
    kept = clean_air_laps(laps.assign(gap_ahead=np.nan))
    return kept.assign(gap_ahead=laps.loc[kept.index, "gap_ahead"])


def race_residuals(laps, clean_air=True):
    # Lap minus the per-race fit (driver + compound + compound degradation x
    # tyre life + lap slope, as overtake_data.add_expected_pace). The fit has
    # a driver term, so each driver's residuals average zero over the race:
    # only the time structure inside the race is left.
    laps = clean_air_laps(laps) if clean_air else racing_laps(laps)
    parts = []
    for _, race in laps.groupby(RACE_KEYS):
        residual = race["lap_time_s"] - predict_race_pace(fit_race_pace(race), race)
        parts.append(race.assign(residual=residual))
    residuals = pd.concat(parts).dropna(subset=["residual"])
    residuals = residuals[residuals["residual"].abs() <= OUTLIER_S].copy()
    # the outlier cut moves the driver means a little; re-centre them
    residuals["residual"] -= residuals.groupby(RACE_KEYS + ["driver"])["residual"].transform("mean")
    columns = RACE_KEYS + ["circuit", "driver", "team", "lap_number", "stint_number",
                           "compound", "tyre_life", "gap_ahead", "residual"]
    return residuals[columns].sort_values(RACE_KEYS + ["driver", "lap_number"]).reset_index(drop=True)


def driver_series(residuals, min_laps=MIN_SERIES_LAPS):
    # one dict of arrays per driver-race
    series = []
    for (season, rnd, driver), group in residuals.groupby(RACE_KEYS + ["driver"]):
        if len(group) < min_laps:
            continue
        series.append({
            "season": int(season), "round": int(rnd), "driver": driver,
            "circuit": group["circuit"].iloc[0], "team": group["team"].iloc[0],
            "lap": group["lap_number"].to_numpy(float),
            "stint": group["stint_number"].to_numpy(float),
            "age": group["tyre_life"].to_numpy(float),
            "residual": group["residual"].to_numpy(float),
        })
    return series


# ---------------------------------------------------------------- process

def covariance(params, lap, stint, age):
    # Covariance of the deviations on laps `lap` (also batched with leading
    # axes): AR(1) lap noise + stint offset + Ornstein-Uhlenbeck drift +
    # random walk from lap 0 + random degradation slope on tyre life, held
    # for the whole race (driver) or redrawn per stint. Missing = zero.
    p = {name: params.get(name, 0.0) for name in COMPONENTS}
    lag = np.abs(lap[..., :, None] - lap[..., None, :])
    same_stint = stint[..., :, None] == stint[..., None, :]
    ages = age[..., :, None] * age[..., None, :]
    c = p["lap_std"] ** 2 * p["lap_autocorrelation"] ** lag
    c = c + p["stint_std"] ** 2 * same_stint
    if p["ou_std"] > 0:
        c = c + p["ou_std"] ** 2 * np.exp(-lag / p["ou_time_scale_laps"])
    c = c + p["random_walk_std"] ** 2 * np.minimum(lap[..., :, None], lap[..., None, :])
    c = c + p["driver_slope_std"] ** 2 * ages
    c = c + p["stint_slope_std"] ** 2 * ages * same_stint
    return c


def pad_series(series):
    # one length for a batched Cholesky; padded laps are masked to unit
    # variance, zero residual and no weight in the mean
    n = max(len(s["lap"]) for s in series)
    batch = {key: np.zeros((len(series), n)) for key in ("lap", "stint", "age", "residual", "mask")}
    for i, s in enumerate(series):
        k = len(s["lap"])
        for key in ("lap", "stint", "age", "residual"):
            batch[key][i, :k] = s[key]
        batch["mask"][i, :k] = 1.0
    return batch


def batches(series, size=40):
    # similar lengths together keep the padding small
    ordered = sorted(series, key=lambda s: len(s["lap"]))
    return [pad_series(ordered[i:i + size]) for i in range(0, len(ordered), size)]


def reml_loglik(params, padded):
    # Restricted log-likelihood: each series' unknown mean (the driver's race
    # pace) is integrated out, so a race-constant offset is not identifiable
    # and nothing in the fit can hide in it.
    total = 0.0
    for b in padded:
        mask = b["mask"]
        c = covariance(params, b["lap"], b["stint"], b["age"]) * (mask[:, :, None] * mask[:, None, :])
        c = c + (1.0 - mask)[:, :, None] * np.eye(c.shape[-1])
        chol = np.linalg.cholesky(c)
        solved = np.linalg.solve(chol, np.stack([b["residual"], mask], axis=-1))
        x, w = solved[..., 0], solved[..., 1]
        xx, ww, wx = (x * x).sum(-1), (w * w).sum(-1), (w * x).sum(-1)
        logdet = 2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
        n = mask.sum(-1)
        total += float(np.sum(-0.5 * (logdet + np.log(ww) + xx - wx**2 / ww + (n - 1) * np.log(2 * np.pi))))
    return total


def to_free(params, names):
    # positive values on a log scale, the autocorrelation on a logit scale
    return np.array([
        np.log(params[n] / (1 - params[n])) if n == "lap_autocorrelation" else np.log(params[n])
        for n in names
    ])


def from_free(values, names):
    return {
        n: float(1 / (1 + np.exp(-v))) if n == "lap_autocorrelation" else float(np.exp(v))
        for n, v in zip(names, values)
    }


def fit_process(series, process, start=None):
    names = ["lap_std", "lap_autocorrelation", *PROCESSES[process]]
    padded = batches(series)
    result = minimize(
        lambda values: -reml_loglik(from_free(values, names), padded),
        to_free({**START_VALUES, **(start or {})}, names),
        method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 3000},
    )
    return {"process": process, **from_free(result.x, names), "loglik": -float(result.fun)}


def process_components(params):
    return {name: params[name] for name in COMPONENTS if name in params}


def scaled(params, scale):
    # every std times `scale`: same time structure, different level
    return {n: (v * scale if n in STD_COMPONENTS else v) for n, v in process_components(params).items()}


# ---------------------------------------------------------------- forecast check

def forecast_windows(series, horizons=HORIZONS, step=ORIGIN_STEP_LAPS, min_train=MIN_TRAIN_LAPS):
    # Rolling origin: the driver's pace is estimated as the mean of its laps
    # up to the origin, then the summed error over the next `h` clean laps
    # (or the rest of the race) is the forecast error. With weights
    # a = 1[window] - n_window / n_train x 1[train], the error is a @ residual
    # and its variance under a process is a @ C @ a, which counts the error
    # of the estimated pace too. A race-constant offset cancels in a.
    windows = []
    for index, s in enumerate(series):
        lap = s["lap"]
        for origin in range(2 * step, int(lap.max()), step):
            train = lap <= origin
            if train.sum() < min_train:
                continue
            for horizon in (*horizons, "rest"):
                if horizon == "rest":
                    window, needed = lap > origin, MIN_REST_LAPS
                else:
                    window, needed = (lap > origin) & (lap <= origin + horizon), max(3, int(np.ceil(horizon / 2)))
                n = int(window.sum())
                if n < needed:
                    continue
                weights = window - n / train.sum() * train
                windows.append({
                    "series": index, "origin": origin, "horizon": str(horizon), "laps": n,
                    "weights": weights, "error": float(weights @ s["residual"]),
                    # what the in-sample residuals would say: the window sum
                    # around the whole-race mean, which already holds the window
                    "in_sample_error": float(s["residual"][window].sum()),
                })
    return windows


def window_variances(params, series, windows):
    cache = {}
    variances = np.empty(len(windows))
    for k, w in enumerate(windows):
        i = w["series"]
        if i not in cache:
            s = series[i]
            cache[i] = covariance(params, s["lap"], s["stint"], s["age"])
        variances[k] = w["weights"] @ cache[i] @ w["weights"]
    return variances


def constant_offset_std(params, series, windows, horizon="8"):
    # the current pace_model approach: the 8-lap error beyond lap noise,
    # read as a constant per-lap offset (estimate_pace_offset_std)
    chosen = [w for w in windows if w["horizon"] == horizon]
    lap_part = window_variances(params, series, chosen)
    excess = [(w["error"] ** 2 - v) / w["laps"] ** 2 for w, v in zip(chosen, lap_part)]
    return float(np.sqrt(max(0.0, np.mean(excess))))


def window_frame(windows, variances, **labels):
    frame = pd.DataFrame({
        "horizon": [w["horizon"] for w in windows],
        "laps": [w["laps"] for w in windows],
        "error": [w["error"] for w in windows],
        "in_sample_error": [w["in_sample_error"] for w in windows],
        "variance": variances,
    })
    return frame.assign(**labels)


def score(frame, by=("process", "horizon")):
    z2 = frame["error"] ** 2 / frame["variance"]
    frame = frame.assign(
        loglik=-0.5 * (np.log(2 * np.pi * frame["variance"]) + z2),
        covered=z2 <= Z_80**2, z2=z2,
    )
    out = frame.groupby(list(by)).agg(
        windows=("error", "size"), loglik=("loglik", "mean"), coverage=("covered", "mean"),
        z_rms=("z2", "mean"), error_rms=("error", lambda e: np.sqrt(np.mean(e**2))),
        predicted_rms=("variance", lambda v: np.sqrt(np.mean(v))),
    )
    out["z_rms"] = np.sqrt(out["z_rms"])
    return out


def season_folds(residuals):
    for season in sorted(residuals["season"].unique()):
        yield (season, driver_series(residuals[residuals["season"] != season]),
               driver_series(residuals[residuals["season"] == season]))


def compare_processes(residuals, processes=tuple(PROCESSES)):
    # Fit on one season, score the other season's forecast windows. The
    # "constant" row is the current model: AR(1) lap noise plus a per-lap
    # offset held for the whole window, its size read from 8-lap windows.
    frames, fits = [], {}
    for season, train, test in season_folds(residuals):
        windows = forecast_windows(test)
        for process in processes:
            params = fit_process(train, process)
            fits[(process, season)] = params
            variances = window_variances(params, test, windows)
            frames.append(window_frame(windows, variances, process=process, test_season=season))
            if process == "lap_only":
                offset = constant_offset_std(params, train, forecast_windows(train))
                fits[("constant", season)] = {**params, "pace_offset_std": offset}
                laps = np.array([w["laps"] for w in windows])
                frames.append(window_frame(windows, variances + (laps * offset) ** 2,
                                           process="constant", test_season=season))
    return pd.concat(frames, ignore_index=True), fits


def extra_offset_std(frame, grid=np.arange(0.0, 0.205, 0.005)):
    # a race-constant offset (s/lap) on top of a process, chosen by the
    # windows' likelihood; 0 means the process needs no constant
    laps = frame["laps"].to_numpy()
    error, variance = frame["error"].to_numpy(), frame["variance"].to_numpy()
    logliks = [np.sum(-0.5 * (np.log(variance + (laps * k) ** 2) + error**2 / (variance + (laps * k) ** 2)))
               for k in grid]
    return float(grid[int(np.argmax(logliks))])


# ---------------------------------------------------------------- structure

def cross_driver_correlation(residuals, lags=(0, 1, 3), block_laps=5):
    # mean product of two drivers' residuals on the same race lap (or `lag`
    # laps apart) over the mean square: teammates against everyone else
    keys = RACE_KEYS + ["lap_number"]
    base = residuals[RACE_KEYS + ["driver", "team", "lap_number", "residual"]]
    rows = {}
    for lag in lags:
        pairs = base.merge(base.assign(lap_number=base["lap_number"] - lag), on=keys, suffixes=("", "_other"))
        rows[f"lap, lag {lag}"] = pair_correlation(pairs, "residual", (base["residual"] ** 2).mean())
    blocks = base.assign(block=base["lap_number"] // block_laps).groupby(
        RACE_KEYS + ["driver", "team", "block"])["residual"].agg(["mean", "size"]).reset_index()
    blocks = blocks[blocks["size"] >= 3]
    pairs = blocks.merge(blocks, on=RACE_KEYS + ["block"], suffixes=("", "_other"))
    rows[f"{block_laps}-lap block mean"] = pair_correlation(pairs, "mean", (blocks["mean"] ** 2).mean())
    return pd.DataFrame(rows).T


def pair_correlation(pairs, column, mean_square):
    pairs = pairs[pairs["driver"] != pairs["driver_other"]]
    product = pairs[column] * pairs[f"{column}_other"]
    mates = pairs["team"].eq(pairs["team_other"])
    return {"teammates": product[mates].mean() / mean_square, "other drivers": product[~mates].mean() / mean_square}


def stint_slopes(residuals, min_laps=8):
    # least-squares slope of the residual on tyre life inside each stint:
    # how far this set degraded from its compound's pooled rate
    rows = []
    for (season, rnd, driver, stint), g in residuals.groupby(RACE_KEYS + ["driver", "stint_number"]):
        age = g["tyre_life"] - g["tyre_life"].mean()
        if len(g) < min_laps or (age**2).sum() == 0:
            continue
        rows.append({"season": season, "round": rnd, "driver": driver, "team": g["team"].iloc[0],
                     "stint": stint, "compound": g["compound"].iloc[0], "laps": len(g),
                     "slope": float((age * g["residual"]).sum() / (age**2).sum())})
    return pd.DataFrame(rows)


def slope_persistence(slopes):
    # correlation of the slope deviations of two stints: same driver (other
    # stint), teammate (same compound) and other drivers (same compound)
    pairs = slopes.merge(slopes, on=RACE_KEYS, suffixes=("", "_other"))
    pairs = pairs[(pairs["driver"] != pairs["driver_other"]) | (pairs["stint"] != pairs["stint_other"])]
    groups = {
        "same driver, other stint": pairs["driver"].eq(pairs["driver_other"]),
        "teammate, same compound": pairs["team"].eq(pairs["team_other"]) & pairs["driver"].ne(pairs["driver_other"])
        & pairs["compound"].eq(pairs["compound_other"]),
        "other driver, same compound": pairs["team"].ne(pairs["team_other"])
        & pairs["compound"].eq(pairs["compound_other"]),
    }
    return pd.Series({
        name: float(np.corrcoef(pairs.loc[mask, "slope"], pairs.loc[mask, "slope_other"])[0, 1])
        for name, mask in groups.items()
    })


def semivariogram(series, models, lags=VARIOGRAM_LAGS):
    # half the mean squared difference of two laps `lag` apart in the same
    # driver-race series, measured and implied by each model; a driver
    # constant drops out of it, so it needs no out-of-sample split
    rows = {lag: {"pairs": 0, "measured": 0.0, **{m: 0.0 for m in models}} for lag in lags}
    for s in series:
        lag = np.abs(s["lap"][:, None] - s["lap"][None, :])
        upper = np.triu(np.ones_like(lag, dtype=bool), 1)
        measured = 0.5 * (s["residual"][:, None] - s["residual"][None, :]) ** 2
        implied = {}
        for name, params in models.items():
            c = covariance(params, s["lap"], s["stint"], s["age"])
            implied[name] = 0.5 * (np.diag(c)[:, None] + np.diag(c)[None, :]) - c
        for k in lags:
            pick = upper & (lag == k)
            rows[k]["pairs"] += int(pick.sum())
            rows[k]["measured"] += measured[pick].sum()
            for name in models:
                rows[k][name] += implied[name][pick].sum()
    table = pd.DataFrame(rows).T
    for column in ["measured", *models]:
        table[column] /= table["pairs"]
    return table


# ---------------------------------------------------------------- per circuit

def fit_scale(params, series):
    # REML factor on every std, time structure held at the pooled fit
    padded = batches(series)
    result = minimize_scalar(lambda s: -reml_loglik(scaled(params, np.exp(s)), padded),
                             bounds=(-1.5, 1.5), method="bounded")
    return float(np.exp(result.x))


def shrink(scale, laps, shrinkage_laps):
    # log scale pulled toward the pooled value (1) with weight laps / (laps + k)
    weight = laps / (laps + shrinkage_laps) if np.isfinite(shrinkage_laps) else 0.0
    return float(np.exp(weight * np.log(scale)))


def choose_shrinkage(residuals, params, grid=SHRINKAGE_GRID_LAPS, by="circuit"):
    # Circuits (or drivers) seen in both seasons: a scale from one season,
    # shrunk by k, scored by the REML likelihood of the other season's laps
    scores = {k: 0.0 for k in grid}
    for _, group in residuals.groupby(by):
        seasons = sorted(group["season"].unique())
        if len(seasons) < 2:
            continue
        for fit_season, test_season in ((seasons[0], seasons[1]), (seasons[1], seasons[0])):
            fit_part = group[group["season"] == fit_season]
            raw = fit_scale(params, driver_series(fit_part))
            padded = batches(driver_series(group[group["season"] == test_season]))
            for k in grid:
                scores[k] += reml_loglik(scaled(params, shrink(raw, len(fit_part), k)), padded)
    return min(grid, key=lambda k: -scores[k]), scores


def group_scales(residuals, params, shrinkage_laps, by="circuit"):
    rows = {}
    for name, group in residuals.groupby(by):
        raw = fit_scale(params, driver_series(group))
        rows[name] = {"scale": round(shrink(raw, len(group), shrinkage_laps), 3),
                         "raw_scale": round(raw, 3), "laps": int(len(group))}
    return rows


# ---------------------------------------------------------------- simulator API

@dataclass
class PaceDeviation:
    # One driver's deviation from the clean-air pace for one race:
    # noise[lap - 1] (AR(1) lap noise + OU drift) plus
    # degradation_slope x tyre life (the driver's own degradation error).
    noise: np.ndarray
    degradation_slope: float

    def at(self, lap_number, tyre_life):
        return float(self.noise[lap_number - 1] + self.degradation_slope * tyre_life)


def load_params(path=PARAMS_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_params(params, path=PARAMS_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)


def circuit_params(params, circuit=None):
    # pooled components times the circuit's shrunk scale (1 if unknown);
    # `circuit` is the OpenF1 circuit name, e.g. "Monza"
    scale = params.get("circuit_scale", {}).get(circuit, {}).get("scale", 1.0)
    return scaled(params["components"], scale)


def driver_scale(params, driver):
    # the driver's shrunk factor on every std (1 if unknown), passed to
    # sample_pace_deviation(..., scale=...)
    return params.get("driver_scale", {}).get(driver, {}).get("scale", 1.0)


def sample_pace_deviation(components, n_laps, rng, scale=1.0):
    # components: process_components / circuit_params output. scale lets a
    # driver keep a wider or narrower spread (all stds times scale).
    p = {name: components.get(name, 0.0) * (scale if name in STD_COMPONENTS else 1.0) for name in COMPONENTS}
    noise = ar1_path(p["lap_std"], p["lap_autocorrelation"], n_laps, rng)
    if p["ou_std"] > 0:
        noise = noise + ar1_path(p["ou_std"], np.exp(-1.0 / p["ou_time_scale_laps"]), n_laps, rng)
    return PaceDeviation(noise=noise, degradation_slope=float(rng.normal(0.0, p["driver_slope_std"])))


def ar1_path(std, autocorrelation, n_laps, rng):
    # stationary AR(1) with marginal std `std`, started in its stationary law
    innovations = rng.normal(0.0, std * np.sqrt(1 - autocorrelation**2), n_laps)
    path = np.empty(n_laps)
    previous = rng.normal(0.0, std)
    for i in range(n_laps):
        previous = autocorrelation * previous + innovations[i]
        path[i] = previous
    return path


def total_std(components, n_laps, tyre_life=None, scale=1.0):
    # std of the summed deviation over n consecutive laps, the analogue of
    # pace_model.total_time_std; tyre_life holds each lap's tyre life
    # (default 1..n, one stint)
    lap = np.arange(1, n_laps + 1, dtype=float)
    age = lap if tyre_life is None else np.asarray(tyre_life, dtype=float)
    stint = np.cumsum(np.r_[0, np.diff(age) < 0]).astype(float)
    c = covariance(scaled(components, scale), lap, stint, age)
    return float(np.sqrt(c.sum()))


def mean_std(components, laps, tyre_life):
    # std of a driver's mean deviation over the given laps
    laps = np.asarray(laps, dtype=float)
    age = np.asarray(tyre_life, dtype=float)
    stint = np.cumsum(np.r_[0, np.diff(age) < 0]).astype(float)
    return float(np.sqrt(covariance(components, laps, stint, age).sum()) / len(laps))


# ---------------------------------------------------------------- report

def round_dict(values, digits=4):
    return {k: (round(v, digits) if isinstance(v, float) else v) for k, v in values.items()}


def current_monza_spread(laps_range):
    # the current simulator noise (pace_model NoiseModel at Monza 2024): std of
    # a driver's mean deviation over laps_range
    from src.pace_model import (PROCESSED_LAPS_PATH, add_gap_ahead, estimate_pace_offset_std, fit_noise_model,
                                fit_pace_model, load_circuit, predict_lap_times, select_clean_laps, sum_std)
    circuit = load_circuit("monza")
    clean = select_clean_laps(add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH)))
    model = fit_pace_model(clean, circuit)
    noise = fit_noise_model(predict_lap_times(model, clean), estimate_pace_offset_std(clean, circuit))
    n = len(laps_range)
    lap_part = sum_std(noise.default_std, n, noise.autocorrelation) / n
    return float(np.hypot(lap_part, noise.pace_offset_std)), noise


def main():
    laps = pd.read_csv(LAPS_PATH)
    residuals = race_residuals(laps)
    series = driver_series(residuals)
    print(f"Clean-air laps (gap > {CLEAN_AIR_GAP_S} s, |residual| <= {OUTLIER_S} s): {len(residuals)}, "
          f"races: {residuals.groupby(RACE_KEYS).ngroups}, driver-race series: {len(series)}")

    print("\n1. REML fit of each process on all races (driver race mean integrated out)")
    fits = {process: fit_process(series, process) for process in PROCESSES}
    table = pd.DataFrame({p: round_dict(f) for p, f in fits.items()}).T.drop(columns="process")
    table["n_params"] = [2 + len(PROCESSES[p]) for p in table.index]
    table["aic"] = 2 * table["n_params"] - 2 * table["loglik"]
    print(table.round(4).to_string())
    chosen = process_components(fits[CHOSEN_PROCESS])
    print("\n   Semivariogram (s^2) by lap distance, measured and implied")
    print(semivariogram(series, {p: process_components(fits[p]) for p in ("lap_only", "ou", CHOSEN_PROCESS)})
          .round(3).to_string())

    print("\n2. Forecast windows, fitted on one season and scored on the other")
    frame, fold_fits = compare_processes(residuals)
    scores = score(frame)
    print(scores.round(3).to_string())
    for (process, season), f in fold_fits.items():
        if process in ("constant", CHOSEN_PROCESS):
            print(f"  fit without {season}: {process} {round_dict(process_components(f) | {'pace_offset_std': f.get('pace_offset_std', 0.0)}, 3)}")
    chosen_frame = frame[frame["process"] == CHOSEN_PROCESS]
    extra = extra_offset_std(chosen_frame)
    print(f"  extra race-constant offset that maximises the {CHOSEN_PROCESS} window likelihood: {extra:.3f} s/lap")
    honest = frame[frame["process"] == "lap_only"].groupby("horizon")
    print("  in-sample trap, rms window error (s): honest vs in-sample residual sums")
    print(pd.DataFrame({"honest": honest["error"].apply(lambda e: np.sqrt(np.mean(e**2))),
                        "in_sample": honest["in_sample_error"].apply(lambda e: np.sqrt(np.mean(e**2)))}).round(3).to_string())

    print("\n3. Variance of the chosen process per lap (s^2)")
    decomposition = {
        "AR(1) lap noise": chosen["lap_std"] ** 2,
        "driver degradation slope at tyre life 10": (10 * chosen["driver_slope_std"]) ** 2,
        "driver degradation slope at tyre life 25": (25 * chosen["driver_slope_std"]) ** 2,
    }
    for name, value in decomposition.items():
        print(f"  {name}: {value:.4f} (std {np.sqrt(value):.3f} s)")

    print("\n4. Correlation of two drivers' residuals in the same race")
    print(cross_driver_correlation(residuals).round(3).to_string())
    slopes = stint_slopes(residuals)
    print(f"\n   Stint slope deviations (s/lap per lap), {len(slopes)} stints of >= 8 clean laps")
    print("   std by compound:", slopes.groupby("compound")["slope"].std().round(4).to_dict())
    print("   correlation between stints:", slope_persistence(slopes).round(3).to_dict())

    print("\n5. Traffic: the chosen process fitted with laps behind cars kept in")
    traffic_residuals = race_residuals(laps, clean_air=False)
    traffic_fit = fit_process(driver_series(traffic_residuals), CHOSEN_PROCESS)
    print(f"  all racing laps ({len(traffic_residuals)}): {round_dict(process_components(traffic_fit), 4)}")
    print(f"  clean-air laps  ({len(residuals)}): {round_dict(chosen, 4)}")

    print("\n6. Per-circuit scale on every std (time structure pooled)")
    shrinkage_laps, shrinkage_scores = choose_shrinkage(residuals, chosen)
    print("  cross-season REML log-lik by shrinkage k (laps):",
          {str(k): round(v, 1) for k, v in shrinkage_scores.items()}, "-> k =", shrinkage_laps)
    scales = group_scales(residuals, chosen, shrinkage_laps)
    print(pd.DataFrame(scales).T.sort_values("scale").to_string())
    monza = residuals[residuals["circuit"] == "Monza"]
    for season in (2023, 2024):
        part = monza[monza["season"] == season]
        print(f"  Monza {season}: raw scale {fit_scale(chosen, driver_series(part)):.3f} on {len(part)} laps")
    monza_fit = fit_process(driver_series(monza), CHOSEN_PROCESS)
    print(f"  Monza 2023+2024, own REML fit: {round_dict(process_components(monza_fit), 4)}")

    print("\n6b. Per-driver scale on every std, the same method by driver")
    driver_shrinkage, driver_scores = choose_shrinkage(residuals, chosen, by="driver")
    print("  cross-season REML log-lik by shrinkage k (laps):",
          {str(k): round(v, 1) for k, v in driver_scores.items()}, "-> k =", driver_shrinkage)
    drivers = group_scales(residuals, chosen, driver_shrinkage, by="driver")
    print(pd.DataFrame(drivers).T.sort_values("scale").to_string())

    print("\n7. What it means for the Monza simulation: std of a car's mean deviation (s/lap)")
    monza_components = scaled(chosen, scales["Monza"]["scale"])
    for name, laps_range, ages in (("laps 2-19", range(2, 20), range(2, 20)),
                                   ("laps 2-53, stop after lap 20", range(2, 54),
                                    [*range(2, 21), *range(1, 34)])):
        current, _ = current_monza_spread(laps_range)
        new = mean_std(monza_components, list(laps_range), list(ages))
        print(f"  {name}: current {current:.3f}, new {new:.3f}; "
              f"difference between two cars current {current * np.sqrt(2):.3f}, new {new * np.sqrt(2):.3f}")

    validation = {
        process: {h: {"coverage_80": round(float(row["coverage"]), 3), "loglik": round(float(row["loglik"]), 3),
                      "z_rms": round(float(row["z_rms"]), 3)}
                  for h, row in scores.loc[process].iterrows()}
        for process in (CHOSEN_PROCESS, "constant", "ou")
    }
    save_params({
        "process": CHOSEN_PROCESS,
        "description": "lap deviation = AR(1) lap noise + degradation_slope x tyre_life; slope ~ Normal(0,"
                       " driver_slope_std) drawn once per driver and race; no race-constant offset",
        "components": round_dict(chosen, 5),
        "circuit_scale": scales,
        "shrinkage_laps": shrinkage_laps if np.isfinite(shrinkage_laps) else None,
        "driver_scale": drivers,
        "driver_shrinkage_laps": driver_shrinkage if np.isfinite(driver_shrinkage) else None,
        "extra_constant_offset_std": extra,
        "all_racing_laps_components": round_dict(process_components(traffic_fit), 5),
        "data": {"source": "data/processed/pit_laps_2023_2024.csv.gz", "seasons": [2023, 2024],
                 "races": int(residuals.groupby(RACE_KEYS).ngroups), "laps": int(len(residuals)),
                 "series": len(series), "clean_air_gap_s": CLEAN_AIR_GAP_S, "outlier_s": OUTLIER_S},
        "validation": {"method": "fit on one season, rolling origin every 5 laps on the other; "
                                 "driver pace = mean of laps before the origin",
                       "horizons": validation},
    })
    print(f"\nSaved {PARAMS_PATH}")


if __name__ == "__main__":
    main()
