import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from src.overtake_data import BATTLES_PATH, DRS_GAP_S, drs_enabled
from src.pace_model import CIRCUITS_PATH
from src.pit_data import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "config" / "overtake_model.json"

# Thresholds measured by main() on the battle dataset; the same values are
# stored under "traffic" in the model JSON (a test keeps them in sync).
# A car no faster than the one ahead only loses time below this gap
DIRTY_AIR_GAP_S = 1.0
# a faster car starts to lose time behind another car from this gap on
TRAFFIC_GAP_S = 2.75
# a held-up car crosses the line about this far behind (lower quartile)
MIN_FOLLOW_GAP_S = 0.42
TRAFFIC_PARAMS = {
    "dirty_air_gap_s": DIRTY_AIR_GAP_S,
    "gap_s": TRAFFIC_GAP_S,
    "dirty_air_s": 0.605,
    "held_up_share": 1.012,
    "min_follow_gap_s": MIN_FOLLOW_GAP_S,
}
# Lap of a car that does not pass the car ahead (follow_loss), measured by
# fit_follow_model on held-up laps; the same values are stored under "follow"
# in the model JSON. Within follow_gap_s the car's lap is pulled toward the
# defender's actual lap (follow_share nose to tail), a slower car is towed
# along (tow_share), and dirty air costs dirty_air_s nose to tail.
FOLLOW_PARAMS = {
    "follow_gap_s": 4.0,
    "follow_share": 0.956,
    "tow_share": 0.486,
    "dirty_air_s": 0.237,
}
FOLLOW_GAP_GRID_S = np.arange(2.5, 8.01, 0.25)
# lap losses are clipped to this for the follow fit, so a few spins and
# lock-ups do not set the slopes
CLIP_LOSS_S = 2.0
# no pass from further back within one lap (0.1% of laps at 2-2.5 s)
MAX_ATTACK_GAP_S = 2.5
# Gap at the line after a lap stuck behind (held_up_gaps) and after a pass
# (passed_gaps, attacker ahead by), at GAP_LEVELS; measured by main()
GAP_LEVELS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
FOLLOW_GAP_QUANTILES_S = (0.2, 0.34, 0.42, 0.47, 0.53, 0.59, 0.65, 0.73, 0.85, 1.18)
PASS_GAP_QUANTILES_S = (0.3, 0.63, 0.81, 0.96, 1.16, 1.35, 1.59, 1.88, 2.23, 2.87)
# DRS_GAP_S (1.0 s) is the sporting rule, imported from overtake_data

CIRCUIT_PRIOR_SDS = (0.25, 0.5, 1.0, 2.0)
# the smallest prior sd whose CV log-loss is within this of the best one
PRIOR_SD_TOLERANCE = 1e-4
REGULARISATION_C = 1.0
CV_FOLDS = 5
CLIP_PACE_S = 3.0
CLIP_TYRE_AGE_LAPS = 30
# battles this far back are the clean-air reference for the time lost
FAR_GAP_S = 4.0
TRAFFIC_BINS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]
# "measurable": a car 0.5 s/lap faster loses at least 0.1 s more than in clean air
TYPICAL_PACE_ADVANTAGE_S = 0.5
MEASURABLE_LOSS_S = 0.1


# ---------------------------------------------------------------- features
# A battle is one attacker (the follower) starting a lap behind one defender
# (the car directly ahead). Inputs:
#   gap_s             start-of-lap gap to the defender
#   pace_advantage_s  defender's expected clean-air lap minus the attacker's (> 0 = attacker faster)
#   tyre_age_diff     defender's tyre life minus the attacker's (> 0 = attacker on fresher tyres)
#   drs_available     gap < 1 s and DRS enabled (see drs_available())
#   defender_drs_available  the defender has DRS from the car ahead of it
#                     (optional, default False)
# Optional logit offsets:
#   circuit_overtake_factor  odds multiplier, 1 = average circuit (config/circuits.json)
#   attacker_rating, defender_rating  logit units, default 0: the seam for driver profiles

def value(s, key):
    return np.asarray(s[key], dtype=float)


def optional_value(s, key, default=0.0):
    return value(s, key) if key in s else default


TERMS = {
    "gap": ("gap_s", lambda s: value(s, "gap_s")),
    "gap_over_1": ("max(gap_s - 1, 0)", lambda s: np.maximum(value(s, "gap_s") - 1, 0)),
    # The gap curve is learned on laps with DRS (nearly every battle under
    # 1 s), so DRS is part of it. This term is the measured loss when a car
    # is within 1 s but DRS is still disabled after the start or a restart.
    "drs_lockout": ("gap_s < 1 and DRS disabled",
                    lambda s: (value(s, "gap_s") < DRS_GAP_S) & (value(s, "drs_available") == 0)),
    # A DRS train: the defender also has DRS from the car ahead of it, so
    # the attacker's DRS gain is cancelled.
    "drs_train": ("drs_available and defender_drs_available",
                  lambda s: value(s, "drs_available") * optional_value(s, "defender_drs_available")),
    "pace": (f"pace_advantage_s clipped to +-{CLIP_PACE_S}",
             lambda s: np.clip(value(s, "pace_advantage_s"), -CLIP_PACE_S, CLIP_PACE_S)),
    "tyre_age_diff": (f"tyre_age_diff / 10, clipped to +-{CLIP_TYRE_AGE_LAPS} laps",
                      lambda s: np.clip(value(s, "tyre_age_diff"), -CLIP_TYRE_AGE_LAPS, CLIP_TYRE_AGE_LAPS) / 10),
    "compound_step": ("compound_step (+ = attacker on the softer compound)", lambda s: value(s, "compound_step")),
}

FEATURE_GROUPS = {
    "gap": ["gap", "gap_over_1"],
    "drs": ["drs_lockout"],
    "drs train": ["drs_train"],
    "pace advantage": ["pace"],
    "tyre age": ["tyre_age_diff"],
}
FEATURES = [term for terms in FEATURE_GROUPS.values() for term in terms]


def design_matrix(state, terms=FEATURES):
    columns = [np.asarray(TERMS[term][1](state), dtype=float) for term in terms]
    return np.column_stack(np.broadcast_arrays(*columns))


def logit_offset(state):
    return (np.log(optional_value(state, "circuit_overtake_factor", 1.0))
            + optional_value(state, "attacker_rating") - optional_value(state, "defender_rating"))


# ---------------------------------------------------------------- fit

def model_battles(battles):
    return battles[battles["gap_s"] <= MAX_ATTACK_GAP_S].reset_index(drop=True)


def fit_overtake_model(battles, terms=FEATURES, prior_sd=1.0, c=REGULARISATION_C):
    # Logistic regression with one log-odds shift per circuit. The circuit
    # columns are scaled so that the ridge penalty acts as a Normal(0,
    # prior_sd) prior on each shift: circuits with few battles stay near average.
    battles = model_battles(battles)
    circuits = sorted(battles["circuit"].unique())
    scale = prior_sd / np.sqrt(c)
    dummies = np.column_stack([battles["circuit"].eq(name) for name in circuits]).astype(float)
    design = np.hstack([design_matrix(battles, terms), dummies * scale])
    regression = LogisticRegression(C=c, max_iter=5000)
    regression.fit(design, battles["passed"].to_numpy())
    weights = regression.coef_[0]
    shifts = weights[len(terms):] * scale
    counts = battles["circuit"].value_counts()
    return {
        "intercept": round(float(regression.intercept_[0]), 4),
        "coefficients": {t: round(float(w), 4) for t, w in zip(terms, weights)},
        "terms": {t: TERMS[t][0] for t in terms},
        "circuit_prior_sd": prior_sd,
        "circuit_overtake_factors": {
            name: {"factor": round(float(np.exp(shift)), 3), "battles": int(counts[name])}
            for name, shift in zip(circuits, shifts)
        },
    }


def circuit_overtake_factor(model, circuit):
    # an unseen circuit counts as average
    return model["circuit_overtake_factors"].get(circuit, {}).get("factor", 1.0)


def standard_errors(battles, model):
    # Wald standard errors of the main terms, with the circuit shifts held at
    # their fitted values (inverse Fisher information, no penalty)
    battles = model_battles(battles)
    terms = list(model["coefficients"])
    design = np.column_stack([np.ones(len(battles)), design_matrix(battles, terms)])
    p = predict_battles(battles, model)
    information = design.T @ (design * (p * (1 - p))[:, None])
    errors = np.sqrt(np.diag(np.linalg.inv(information)))
    return dict(zip(["intercept"] + terms, errors))


# ---------------------------------------------------------------- prediction

def overtake_probability(features, model):
    # Chance the attacker is ahead at the line at the end of the lap; zero
    # beyond MAX_ATTACK_GAP_S. Takes one battle (scalars) or many (arrays).
    terms = list(model["coefficients"])
    weights = np.array([model["coefficients"][t] for t in terms])
    logit = model["intercept"] + design_matrix(features, terms) @ weights + logit_offset(features)
    probability = np.where(value(features, "gap_s") <= MAX_ATTACK_GAP_S, 1 / (1 + np.exp(-logit)), 0.0)
    return float(probability.ravel()[0]) if np.ndim(features["gap_s"]) == 0 else probability


def predict_battles(battles, model):
    factors = battles["circuit"].map(lambda name: circuit_overtake_factor(model, name))
    return overtake_probability({**{k: battles[k] for k in battles}, "circuit_overtake_factor": factors}, model)


def drs_available(gap_s, racing_lap_index, season=2024):
    # racing_lap_index: racing laps since the start or the last SC/VSC lap,
    # counting that lap as 1; DRS opens after 1 such lap (2 until 2023)
    return (np.asarray(gap_s) < DRS_GAP_S) & drs_enabled(season, racing_lap_index)


def save_model(model, path=MODEL_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(model, file, indent=2)
        file.write("\n")


def load_overtake_model(path=MODEL_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------- traffic

def ramp(gap_s, width_s):
    # 1 nose to tail, falling linearly to 0 at width_s
    return np.clip(1 - np.asarray(gap_s, dtype=float) / width_s, 0, 1)


def traffic_penalty(gap_s, pace_advantage_s, params=TRAFFIC_PARAMS):
    # Seconds lost on a lap started gap_s behind a car that is not passed:
    # dirty air within 1 s, plus a share of the pace advantage that fades out
    # at TRAFFIC_GAP_S. Nose to tail a faster car loses all of its pace advantage.
    faster = np.maximum(np.asarray(pace_advantage_s, dtype=float), 0)
    penalty = (params["dirty_air_s"] * ramp(gap_s, params["dirty_air_gap_s"])
               + params["held_up_share"] * faster * ramp(gap_s, params["gap_s"]))
    return float(penalty) if np.ndim(penalty) == 0 else penalty


def follow_weight(gap_s, params=FOLLOW_PARAMS):
    # share of the defender's lap that a car not passing it takes on
    return params["follow_share"] * ramp(gap_s, params["follow_gap_s"])


def follow_loss(gap_s, pace_advantage_s, defender_loss_s, params=FOLLOW_PARAMS):
    # Mean time lost against the expected clean-air lap on a lap that starts
    # gap_s behind a car that is not passed, given the defender's own loss on
    # that lap (its actual lap minus its expected lap). A faster car is pulled
    # toward the defender's actual lap, a slower one is partly towed along.
    reach = ramp(gap_s, params["follow_gap_s"])
    pace = np.asarray(pace_advantage_s, dtype=float)
    loss = (params["dirty_air_s"] * ramp(gap_s, DIRTY_AIR_GAP_S)
            + params["follow_share"] * reach * (np.asarray(defender_loss_s, dtype=float) + np.maximum(pace, 0))
            + params["tow_share"] * reach * np.minimum(pace, 0))
    return float(loss) if np.ndim(loss) == 0 else loss


def defender_loss(battles):
    return battles["opponent_lap_time_s"] - battles["opponent_expected_lap_s"]


def follow_design(battles, follow_gap_s):
    # columns: reference (bias of the pace estimate, not used), dirty air,
    # pull toward the defender's lap, tow
    gap = battles["gap_s"].to_numpy()
    pace = battles["pace_advantage_s"].to_numpy()
    defender = defender_loss(battles).clip(-CLIP_LOSS_S, CLIP_LOSS_S).to_numpy()
    reach = ramp(gap, follow_gap_s)
    return np.column_stack([np.ones(len(gap)), ramp(gap, DIRTY_AIR_GAP_S),
                            reach * (defender + np.maximum(pace, 0)), reach * np.minimum(pace, 0)])


def clipped_loss(battles):
    return battles["time_lost_s"].clip(-CLIP_LOSS_S, CLIP_LOSS_S).to_numpy()


def follow_least_squares(held, gaps=FOLLOW_GAP_GRID_S):
    # (reach, coefficients) on held-up laps; the reach is the grid value
    # with the smallest squared error
    lost = clipped_loss(held)
    fits = []
    for gap in gaps:
        design = follow_design(held, gap)
        coefficients, *_ = np.linalg.lstsq(design, lost, rcond=None)
        fits.append((((lost - design @ coefficients) ** 2).sum(), float(gap), coefficients))
    _, gap, coefficients = min(fits, key=lambda fit: fit[0])
    return gap, coefficients


def fit_follow_model(battles, gaps=FOLLOW_GAP_GRID_S):
    gap, (_, dirty_air, share, tow) = follow_least_squares(held_up_battles(battles), gaps)
    return {"follow_gap_s": gap, "follow_share": round(float(share), 3),
            "tow_share": round(float(tow), 3), "dirty_air_s": round(float(dirty_air), 3)}


def follow_cv(battles, folds=CV_FOLDS):
    # race-grouped CV error of the time lost on held-up laps: traffic_penalty
    # (no knowledge of the defender's lap) against follow_loss
    held = held_up_battles(battles).reset_index(drop=True)
    lost = clipped_loss(held)
    predicted = {"traffic_penalty": np.zeros(len(held)), "follow_loss": np.zeros(len(held))}
    for train, test in GroupKFold(n_splits=folds).split(held, groups=held["race_id"]):
        train_held, test_held = held.iloc[train], held.iloc[test]
        traffic, _, _ = fit_traffic_penalty(battles[battles["race_id"].isin(train_held["race_id"])])
        far = train_held[train_held["gap_s"] > FAR_GAP_S]
        reference, *_ = np.linalg.lstsq(loss_columns(far), far["time_lost_s"], rcond=None)
        predicted["traffic_penalty"][test] = loss_columns(test_held) @ reference + traffic_penalty(
            test_held["gap_s"], test_held["pace_advantage_s"], traffic)
        gap, coefficients = follow_least_squares(train_held)
        predicted["follow_loss"][test] = follow_design(test_held, gap) @ coefficients
    return pd.DataFrame({name: {"rmse_s": np.sqrt(np.mean((lost - p) ** 2)), "mae_s": np.mean(np.abs(lost - p))}
                         for name, p in predicted.items()}).T


def held_up_battles(battles):
    # laps without a pass and with a believable pace estimate
    return battles[~battles["passed"] & battles["pace_advantage_s"].abs().le(CLIP_PACE_S)]


def loss_columns(battles):
    return np.column_stack([np.ones(len(battles)), np.maximum(battles["pace_advantage_s"], 0)])


def traffic_bins(battles):
    # per gap bin: time lost = base + share x max(pace advantage, 0), minus
    # the same fit on battles beyond FAR_GAP_S (bias of the pace estimate)
    held = held_up_battles(battles)
    far = held[held["gap_s"] > FAR_GAP_S]
    reference, *_ = np.linalg.lstsq(loss_columns(far), far["time_lost_s"], rcond=None)
    rows = {}
    for gap_bin, group in held.groupby(pd.cut(held["gap_s"], TRAFFIC_BINS, include_lowest=True), observed=True):
        (base, share), *_ = np.linalg.lstsq(loss_columns(group), group["time_lost_s"], rcond=None)
        rows[gap_bin] = {"laps": len(group), "base_s": base - reference[0], "share": share - reference[1]}
    table = pd.DataFrame(rows).T
    table["loss_at_0.5s_faster"] = table["base_s"] + TYPICAL_PACE_ADVANTAGE_S * table["share"]
    return table, reference


def fit_traffic_penalty(battles):
    # TRAFFIC_GAP_S: upper edge of the last bin, counting out from 0, where a
    # 0.5 s faster car loses a measurable amount. Then the two ramp heights
    # by least squares on all held-up laps, relative to the clean-air reference.
    table, reference = traffic_bins(battles)
    measurable = (table["loss_at_0.5s_faster"] >= MEASURABLE_LOSS_S).to_numpy()
    leading = len(measurable) if measurable.all() else int(np.argmin(measurable))
    gap = TRAFFIC_BINS[leading]
    held = held_up_battles(battles)
    lost = held["time_lost_s"].to_numpy() - loss_columns(held) @ reference
    faster = np.maximum(held["pace_advantage_s"].to_numpy(), 0)
    design = np.column_stack([ramp(held["gap_s"], DIRTY_AIR_GAP_S), faster * ramp(held["gap_s"], gap)])
    (dirty_air, share), *_ = np.linalg.lstsq(design, lost, rcond=None)
    gaps = held_up_gaps(battles)
    return {
        "dirty_air_gap_s": DIRTY_AIR_GAP_S, "gap_s": float(gap),
        "dirty_air_s": round(float(dirty_air), 3), "held_up_share": round(float(share), 3),
        "min_follow_gap_s": round(float(gaps[0.25]), 2),
    }, table, gaps


def held_up_gaps(battles, levels=(0.05, 0.1, 0.25, 0.5, 0.75)):
    # gap at the line after a lap stuck behind: attacker clearly faster
    # (> 0.5 s), started within 0.8 s, no pass
    held = held_up_battles(battles)
    held = held[held["pace_advantage_s"].gt(0.5) & held["gap_s"].lt(0.8)]
    return held["gap_end_s"].quantile(levels)


def passed_gaps(battles, levels=GAP_LEVELS):
    # how far ahead the attacker crosses the line after a pass
    passed = model_battles(battles)
    passed = passed[passed["passed"]]
    return (-passed["gap_end_s"]).quantile(levels)


def sample_gap(quantiles, rng):
    # one draw from a distribution given by its quantiles at GAP_LEVELS
    return float(np.interp(rng.random(), GAP_LEVELS, quantiles))


# ---------------------------------------------------------------- tables

GAP_BINS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def gap_table(battles):
    # pass rate and time lost on laps without a pass, by start-of-lap gap;
    # an attacker that is not faster shows the dirty-air loss alone
    table = battles.assign(gap_bin=pd.cut(battles["gap_s"], GAP_BINS, include_lowest=True))
    by_gap = table.groupby("gap_bin", observed=True)
    held = table[~table["passed"]]
    slower = held[held["pace_advantage_s"] <= 0].groupby("gap_bin", observed=True)["time_lost_s"]
    faster = held[held["pace_advantage_s"] > 0].groupby("gap_bin", observed=True)["time_lost_s"]
    return pd.DataFrame({
        "battles": by_gap.size(), "pass_%": 100 * by_gap["passed"].mean(),
        "lost_s_not_faster": slower.mean(), "lost_s_faster": faster.mean(),
    })


def drs_table(battles):
    # pass rate either side of the 1 s line, with and without DRS enabled
    near = battles[battles["gap_s"].le(1.5)]
    gap_bin = pd.cut(near["gap_s"], [0, 0.5, 0.75, 1.0, 1.25, 1.5], include_lowest=True)
    return near.pivot_table(index=gap_bin, columns="drs_enabled", values="passed",
                            aggfunc=["size", "mean"], observed=True)


def circuit_table(battles, model):
    in_drs = battles[battles["drs_available"]]
    table = pd.DataFrame(model["circuit_overtake_factors"]).T
    table["pass_%_in_drs"] = 100 * in_drs.groupby("circuit")["passed"].mean()
    table["passes_per_race"] = battles.groupby("circuit")["passed"].sum() / battles.groupby("circuit")["race_id"].nunique()
    return table.sort_values("factor")


# ---------------------------------------------------------------- validation

def cross_validated_predictions(battles, terms=FEATURES, prior_sd=1.0, folds=CV_FOLDS, use_circuit=True):
    # whole races go to either train or test
    battles = model_battles(battles)
    predictions = np.zeros(len(battles))
    fold_of = np.zeros(len(battles), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=folds).split(battles, groups=battles["race_id"])):
        model = fit_overtake_model(battles.iloc[train], terms, prior_sd)
        if not use_circuit:
            model["circuit_overtake_factors"] = {}
        predictions[test] = predict_battles(battles.iloc[test], model)
        fold_of[test] = fold
    return predictions, fold_of


def scores(y, p):
    return {"log_loss": log_loss(y, p, labels=[False, True]), "brier": brier_score_loss(y, p)}


def constant_rate_predictions(battles, fold_of):
    y = battles["passed"].to_numpy()
    predictions = np.zeros(len(battles))
    for fold in np.unique(fold_of):
        predictions[fold_of == fold] = y[fold_of != fold].mean()
    return predictions


def calibration_table(y, p, bins=10):
    table = pd.DataFrame({"y": y, "p": p})
    table["decile"] = pd.qcut(table["p"].rank(method="first"), bins, labels=range(1, bins + 1))
    table = table.groupby("decile", observed=True).agg(battles=("y", "size"), predicted=("p", "mean"),
                                                       observed=("y", "mean"))
    table[["predicted", "observed"]] *= 100
    return table.rename(columns={"predicted": "predicted_%", "observed": "observed_%"})


def group_ablation(battles, prior_sd, full):
    # CV log-loss when each group is dropped (positive increase = group helps)
    y = battles["passed"]
    rows = {}
    for group, group_terms in FEATURE_GROUPS.items():
        terms = [t for t in FEATURES if t not in group_terms]
        dropped = scores(y, cross_validated_predictions(battles, terms, prior_sd)[0])["log_loss"]
        rows[group] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    dropped = scores(y, cross_validated_predictions(battles, prior_sd=prior_sd, use_circuit=False)[0])["log_loss"]
    rows["circuit factor"] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    dropped = scores(y, cross_validated_predictions(battles, FEATURES + ["compound_step"], prior_sd)[0])["log_loss"]
    rows["+ compound step (not used)"] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    return pd.DataFrame(rows).T


def update_circuit_config(model, path=CIRCUITS_PATH):
    with open(path, encoding="utf-8") as file:
        circuits = json.load(file)
    for circuit in circuits.values():
        circuit["overtake_factor"] = circuit_overtake_factor(model, circuit["pit_model_circuit"])
    with open(path, "w", encoding="utf-8") as file:
        json.dump(circuits, file, indent=2)
        file.write("\n")


# ---------------------------------------------------------------- report

def show(title, table, digits=3):
    print(f"\n### {title}\n")
    print(table.round(digits).to_string())


def main():
    battles = pd.read_csv(BATTLES_PATH)
    print(f"Battles (gap <= 5 s): {len(battles)}, races: {battles['race_id'].nunique()}")
    show("Pass rate and time lost (laps without a pass) by start-of-lap gap", gap_table(battles))
    show("Pass rate by gap, DRS enabled or not (columns)", drs_table(battles))
    traffic, bins, _ = fit_traffic_penalty(battles)
    show(f"Time lost vs clean air by gap (> {FAR_GAP_S} s reference), laps without a pass", bins)
    show("Gap at the line after a held-up lap (faster by > 0.5 s, started < 0.8 s) and after a pass (ahead by)",
         pd.DataFrame({"held_up": held_up_gaps(battles, GAP_LEVELS), "passed": passed_gaps(battles)}), 2)
    print(f"\nTraffic penalty: {traffic}")
    follow = fit_follow_model(battles)
    print(f"Follow model (held-up laps, losses clipped to +-{CLIP_LOSS_S} s): {follow}")
    show(f"Time lost on held-up laps, grouped {CV_FOLDS}-fold CV by race", follow_cv(battles))

    data = model_battles(battles)
    y = data["passed"].to_numpy()
    print(f"\nModel rows (gap <= {MAX_ATTACK_GAP_S} s): {len(data)} battles, {int(y.sum())} passes, "
          f"{data['race_id'].nunique()} races")
    prior_scores = {sd: scores(y, cross_validated_predictions(data, prior_sd=sd)[0]) for sd in CIRCUIT_PRIOR_SDS}
    show("Circuit prior sd (grouped CV)", pd.DataFrame(prior_scores).T, 5)
    best = min(score["log_loss"] for score in prior_scores.values())
    prior_sd = min(sd for sd, score in prior_scores.items() if score["log_loss"] <= best + PRIOR_SD_TOLERANCE)

    model = fit_overtake_model(data, prior_sd=prior_sd)
    model["traffic"] = traffic
    model["follow"] = follow
    model["thresholds"] = {"traffic_gap_s": traffic["gap_s"], "dirty_air_gap_s": DIRTY_AIR_GAP_S,
                           "drs_gap_s": DRS_GAP_S, "min_follow_gap_s": traffic["min_follow_gap_s"],
                           "max_attack_gap_s": MAX_ATTACK_GAP_S}
    model["data"] = {"battles": len(data), "passes": int(y.sum()), "races": int(data["race_id"].nunique())}
    save_model(model)
    update_circuit_config(model)
    errors = standard_errors(data, model)
    show("Coefficients (log-odds; odds ratio = exp)", pd.DataFrame({
        "coefficient": {"intercept": model["intercept"], **model["coefficients"]},
        "std_error": errors,
        "odds_ratio": {t: np.exp(w) for t, w in model["coefficients"].items()},
    }))
    show(f"Circuit overtake factors (odds multiplier vs average, prior sd {prior_sd})",
         circuit_table(data, model))

    p_full, fold_of = cross_validated_predictions(data, prior_sd=prior_sd)
    p_gap_drs, _ = cross_validated_predictions(data, FEATURE_GROUPS["gap"] + FEATURE_GROUPS["drs"],
                                               prior_sd, use_circuit=False)
    show(f"Grouped {CV_FOLDS}-fold CV by race", pd.DataFrame({
        "constant rate": scores(y, constant_rate_predictions(data, fold_of)),
        "gap + DRS": scores(y, p_gap_drs),
        "full model": scores(y, p_full),
    }).T, 5)
    show("Calibration (CV predictions, deciles)", calibration_table(y, p_full), 2)
    full = scores(y, p_full)["log_loss"]
    show("Feature group ablation (CV log-loss without the group)", group_ablation(data, prior_sd, full), 4)


if __name__ == "__main__":
    main()
