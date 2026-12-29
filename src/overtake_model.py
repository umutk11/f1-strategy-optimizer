import json
import math
from bisect import bisect_right
from functools import lru_cache
from itertools import repeat

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from src.overtake_data import BATTLES_PATH, DRS_GAP_S, drs_enabled
from src.circuit_features import load_circuit_features
from src.pace_model import CIRCUITS_PATH
from src.pit_data import LAPS_PATH, PROJECT_ROOT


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
# Lap of a car that does not pass the car ahead (follow_loss) at the average
# circuit, measured on held-up laps; the same values are stored under "follow"
# in the model JSON with the circuit terms (circuit_follow_params). Within
# follow_gap_s the car's lap is pulled toward the defender's actual lap
# (follow_share nose to tail), a slower car is towed along (tow_share), and
# dirty air costs dirty_air_s nose to tail. From V8 the circuit-aware model
# also has a pooled slipstream level (slipstream_base_s, a loss at 1-2.5 s at
# the average circuit), fitted in place of the dropped reference.
FOLLOW_PARAMS = {
    "follow_gap_s": 4.25,
    "follow_share": 0.941,
    "tow_share": 0.491,
    "dirty_air_s": 0.12,
}
FOLLOW_GAP_GRID_S = np.arange(2.5, 8.01, 0.25)
# laps after the out-lap on which a car rejoining the race follows with its
# own share of the pace advantage (V3 traffic calibration)
REJOIN_FOLLOW_LAPS = 5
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
# drs_laps saturates here: laps in a row already started within DRS_GAP_S
# of the same defender (realism_gaps V10 §5, V13 §1)
DRS_LAPS_CAP = 5
# The pooled fit gives drs_laps -0.244 on top of the simulator's own
# selection (the lap-rank pass draw already makes long pairs pass less), so
# the saved model takes the coefficient and intercept shift at which the
# simulated pass rate by laps within 1 s comes closest to the real one with
# the passes per race and the early passes held near main's (indirect
# inference under constraints, realism_gaps V13 §1; the shift is -0.15 of
# V13 §1 plus +0.05 of V13 §2)
DRS_LAPS_COEFFICIENT = -0.1
INTERCEPT_SHIFT = -0.1
# pace_gap: the pace advantage matters more the further back the attacker
# starts beyond this gap, so a car of equal pace passes less from 0.5-1 s
# than the pace and gap terms alone say (pooled fit, realism_gaps V13 §2)
PACE_GAP_KNEE_S = 0.5
# pace_low: how far the attacker's pace advantage is below this knee. Not
# fitted: the pooled fit gives -0.38, but the simulator's lap-rank pass draw
# already passes 1.4x the model's probability for cars of equal or lower
# pace (the pair is close because the attacker is on quick laps), so the
# coefficient is set by indirect inference (realism_gaps V13 §2)
PACE_LOW_KNEE_S = 0.3
PACE_LOW_COEFFICIENT = -0.7
# pace_high: how far the attacker's pace advantage is above this knee. The
# pass rate saturates with the pace advantage: a pooled fit with this hinge
# has a steeper slope below the knee and a flatter one above it, and it is
# better out of sample by race and across seasons (realism_gaps V14 §2)
PACE_HIGH_KNEE_S = 1.0
CALIBRATED_TERMS = ("pace_low",)
# The simulator's pass draw reads its true pace advantage on the measured
# scale the model is fitted on (measured_pace_advantage). The points are the
# mean true advantage at given measured ones on the simulated battle rows
# (gap <= MAX_ATTACK_GAP_S, overtake_data's clean-air fit on the simulated
# laps), symmetrised, with the shrinkage (measured - true) scaled by 1.5:
# a split-half check puts the real measurement error at 1.3-2.2 times the
# simulated one in variance. The scale and the logit shift (the early
# passes held at V13's) are set by indirect inference against
# the real pass rate by pace band and by laps within 1 s (realism_gaps V14 §1).
_TRUE_PACE_MEASURED_S = (0.075, 0.224, 0.395, 0.591, 0.834, 1.216, 1.721, 2.332)
_TRUE_PACE_TRUE_S = (0.044, 0.144, 0.246, 0.362, 0.6, 1.04, 1.644, 2.128)
TRUE_PACE_CALIBRATION = {
    "true_s": [-t for t in reversed(_TRUE_PACE_TRUE_S)] + [0.0, *_TRUE_PACE_TRUE_S],
    "measured_s": [-m for m in reversed(_TRUE_PACE_MEASURED_S)] + [0.0, *_TRUE_PACE_MEASURED_S],
    "logit_shift": -0.05,
    # the simulator's rejoin projection reads its pass rule the same way
    # (rejoin.scalar_rules; realism_gaps V14 §2)
    "rejoin_projection": True,
}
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
#   drs_laps          laps in a row the attacker already started within
#                     DRS_GAP_S of this defender (optional, default 0 = its
#                     first lap under 1 s or a gap >= 1 s; add_drs_laps)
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
             lambda s: np.minimum(np.maximum(value(s, "pace_advantage_s"), -CLIP_PACE_S), CLIP_PACE_S)),
    "tyre_age_diff": (f"tyre_age_diff / 10, clipped to +-{CLIP_TYRE_AGE_LAPS} laps",
                      lambda s: np.minimum(np.maximum(value(s, "tyre_age_diff"), -CLIP_TYRE_AGE_LAPS),
                                           CLIP_TYRE_AGE_LAPS) / 10),
    "compound_step": ("compound_step (+ = attacker on the softer compound)", lambda s: value(s, "compound_step")),
    # The pass rate falls with the laps a pair has already spent within DRS
    # range: the first DRS laps after closing in pass most (V10 §5, V13 §1).
    "drs_laps": (f"min(drs_laps, {DRS_LAPS_CAP})",
                 lambda s: np.minimum(optional_value(s, "drs_laps"), DRS_LAPS_CAP)),
    "pace_gap": (f"pace term x max(gap_s - {PACE_GAP_KNEE_S}, 0)",
                 lambda s: np.minimum(np.maximum(value(s, "pace_advantage_s"), -CLIP_PACE_S), CLIP_PACE_S)
                 * np.maximum(value(s, "gap_s") - PACE_GAP_KNEE_S, 0)),
    "pace_low": (f"max({PACE_LOW_KNEE_S} - pace term, 0)",
                 lambda s: np.maximum(PACE_LOW_KNEE_S - np.minimum(np.maximum(value(s, "pace_advantage_s"), -CLIP_PACE_S),
                                                                   CLIP_PACE_S), 0)),
    "pace_high": (f"max(pace term - {PACE_HIGH_KNEE_S}, 0)",
                  lambda s: np.maximum(np.minimum(np.maximum(value(s, "pace_advantage_s"), -CLIP_PACE_S), CLIP_PACE_S)
                                       - PACE_HIGH_KNEE_S, 0)),
}

FEATURE_GROUPS = {
    "gap": ["gap", "gap_over_1"],
    "drs": ["drs_lockout"],
    "drs train": ["drs_train"],
    "pace advantage": ["pace"],
    "tyre age": ["tyre_age_diff"],
    "drs laps": ["drs_laps"],
    "pace x gap": ["pace_gap"],
    "low pace": ["pace_low"],
    "high pace": ["pace_high"],
}
FEATURES = [term for terms in FEATURE_GROUPS.values() for term in terms]
# the terms the pooled fit estimates (the rest are set by calibration)
FITTED_FEATURES = [term for term in FEATURES if term not in CALIBRATED_TERMS]


def design_matrix(state, terms=FEATURES):
    columns = [np.asarray(TERMS[term][1](state), dtype=float) for term in terms]
    if any(column.ndim > 1 for column in columns):
        return np.column_stack(np.broadcast_arrays(*columns))
    # one row per battle (a scalar battle is one row), filled column by
    # column (the assignment broadcasts the scalar terms)
    matrix = np.empty((max((len(column) for column in columns if column.ndim == 1), default=1), len(columns)))
    for j, column in enumerate(columns):
        matrix[:, j] = column
    return matrix


def logit_offset(state):
    return (np.log(optional_value(state, "circuit_overtake_factor", 1.0))
            + optional_value(state, "attacker_rating") - optional_value(state, "defender_rating"))


# ---------------------------------------------------------------- fit

def add_drs_laps(battles):
    # drs_laps: rows in a row before this one with the same attacker behind
    # the same defender on consecutive laps, this one and each of them
    # started within DRS_GAP_S; 0 on a row started at 1 s or more
    battles = battles.sort_values(["race_id", "driver", "lap_number"])
    close = battles["gap_s"] < DRS_GAP_S
    previous = battles.groupby(["race_id", "driver"])[["lap_number", "opponent"]].shift()
    previous_close = close.groupby([battles["race_id"], battles["driver"]]).shift(fill_value=False)
    continued = (close & previous_close.astype(bool) & (previous["lap_number"] == battles["lap_number"] - 1)
                 & (previous["opponent"] == battles["opponent"]))
    run = (~continued).cumsum()
    laps = continued.astype(int).groupby(run).cumsum()
    return battles.assign(drs_laps=laps).sort_index()


def model_battles(battles):
    # drs_laps needs the rows beyond the attack range, so it is counted
    # before they are dropped (battles without the pair columns keep the
    # term's default, 0)
    if "drs_laps" not in battles and {"driver", "lap_number", "opponent"} <= set(battles):
        battles = add_drs_laps(battles)
    return battles[battles["gap_s"] <= MAX_ATTACK_GAP_S].reset_index(drop=True)


def fit_overtake_model(battles, terms=FITTED_FEATURES, prior_sd=1.0, c=REGULARISATION_C):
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

# TERMS on one battle of plain scalars, with the same float operations (the
# simulator's per-battle call; numpy's per-call overhead was ~1/6 of a race)
SCALAR_TERMS = {
    "gap": lambda s: float(s["gap_s"]),
    "gap_over_1": lambda s: max(float(s["gap_s"]) - 1, 0.0),
    "drs_lockout": lambda s: float(float(s["gap_s"]) < DRS_GAP_S and float(s["drs_available"]) == 0),
    "drs_train": lambda s: float(s["drs_available"]) * float(s.get("defender_drs_available", 0.0)),
    "pace": lambda s: min(max(float(s["pace_advantage_s"]), -CLIP_PACE_S), CLIP_PACE_S),
    "tyre_age_diff": lambda s: min(max(float(s["tyre_age_diff"]), -CLIP_TYRE_AGE_LAPS), CLIP_TYRE_AGE_LAPS) / 10,
    "compound_step": lambda s: float(s["compound_step"]),
    "drs_laps": lambda s: float(min(s.get("drs_laps", 0), DRS_LAPS_CAP)),
    "pace_gap": lambda s: (min(max(float(s["pace_advantage_s"]), -CLIP_PACE_S), CLIP_PACE_S)
                           * max(float(s["gap_s"]) - PACE_GAP_KNEE_S, 0.0)),
    "pace_low": lambda s: max(PACE_LOW_KNEE_S - min(max(float(s["pace_advantage_s"]), -CLIP_PACE_S), CLIP_PACE_S), 0.0),
    "pace_high": lambda s: max(min(max(float(s["pace_advantage_s"]), -CLIP_PACE_S), CLIP_PACE_S) - PACE_HIGH_KNEE_S, 0.0),
}
SCALAR_TYPES = (int, float, np.bool_)
# id(coefficients) -> (coefficients, copy, terms, weights, scalar terms cover them)
_WEIGHTS = {}


def model_weights(coefficients):
    # the terms, their weights and whether SCALAR_TERMS covers them, built
    # once per coefficients dict (rebuilt if it was changed in place)
    entry = _WEIGHTS.get(id(coefficients))
    if entry is None or entry[0] is not coefficients or entry[1] != coefficients:
        if len(_WEIGHTS) > 64:
            _WEIGHTS.clear()
        terms = list(coefficients)
        entry = (coefficients, dict(coefficients), terms, np.array([coefficients[t] for t in terms]),
                 SCALAR_TERMS.keys() >= set(terms))
        _WEIGHTS[id(coefficients)] = entry
    return entry[2], entry[3], entry[4]


def overtake_probability(features, model):
    # Chance the attacker is ahead at the line at the end of the lap; zero
    # beyond MAX_ATTACK_GAP_S. Takes one battle (scalars) or many (arrays).
    terms, weights, scalar_terms = model_weights(model["coefficients"])
    if scalar_terms and all(map(isinstance, features.values(), repeat(SCALAR_TYPES))):
        # one battle: the design row and the logit as below, without the array plumbing
        row = np.array([[SCALAR_TERMS[t](features) for t in terms]])
        offset = (np.log(float(features.get("circuit_overtake_factor", 1.0)))
                  + float(features.get("attacker_rating", 0.0)) - float(features.get("defender_rating", 0.0)))
        probability = 1 / (1 + np.exp(-(model["intercept"] + row @ weights + offset)))
        return float(probability[0]) if float(features["gap_s"]) <= MAX_ATTACK_GAP_S else 0.0
    logit = model["intercept"] + design_matrix(features, terms) @ weights + logit_offset(features)
    probability = np.where(value(features, "gap_s") <= MAX_ATTACK_GAP_S, 1 / (1 + np.exp(-logit)), 0.0)
    return float(probability.ravel()[0]) if np.ndim(features["gap_s"]) == 0 else probability


# id(coefficients) -> (coefficients, copy, weights in FEATURES order or None)
_BATTLE_WEIGHTS = {}


def battle_weights(coefficients):
    # the weights as Python floats when the model's terms are FEATURES in
    # that order (battle_overtake_probability's inline row), else None
    entry = _BATTLE_WEIGHTS.get(id(coefficients))
    if entry is None or entry[0] is not coefficients or entry[1] != coefficients:
        if len(_BATTLE_WEIGHTS) > 64:
            _BATTLE_WEIGHTS.clear()
        weights = [float(coefficients[t]) for t in FEATURES] if list(coefficients) == FEATURES else None
        entry = (coefficients, dict(coefficients), weights)
        _BATTLE_WEIGHTS[id(coefficients)] = entry
    return entry[2]


@lru_cache(maxsize=64)
def log_factor(factor):
    # np.log of the circuit's odds factor, as overtake_probability takes it
    return float(np.log(float(factor)))


def battle_overtake_probability(model, gap_s, pace_advantage_s, tyre_age_diff, drs_available,
                                defender_drs_available=False, circuit_overtake_factor=1.0, attacker_rating=0.0,
                                defender_rating=0.0, drs_laps=0):
    """overtake_probability of one battle of plain scalars, with the same float operations.

    The design row is built inline and its product with the weights summed
    term by term from 0.0, as numpy's one-row product does; math.exp gives
    np.exp's value on a float (both checked on 300,000 random battles).
    A model whose terms are not FEATURES in order goes through
    overtake_probability.
    """
    weights = battle_weights(model["coefficients"])
    if weights is None:
        return overtake_probability({
            "gap_s": gap_s, "pace_advantage_s": pace_advantage_s, "tyre_age_diff": tyre_age_diff,
            "drs_available": drs_available, "defender_drs_available": defender_drs_available,
            "circuit_overtake_factor": circuit_overtake_factor, "attacker_rating": attacker_rating,
            "defender_rating": defender_rating, "drs_laps": drs_laps}, model)
    return battle_logistic(weights, model["intercept"], gap_s, pace_advantage_s, tyre_age_diff, drs_available,
                           defender_drs_available, circuit_overtake_factor, attacker_rating, defender_rating, drs_laps)


def battle_logistic(weights, intercept, gap_s, pace_advantage_s, tyre_age_diff, drs_available,
                    defender_drs_available, circuit_overtake_factor, attacker_rating, defender_rating, drs_laps):
    # battle_overtake_probability with the model's battle_weights (not None)
    gap, drs = float(gap_s), float(drs_available)
    if gap > MAX_ATTACK_GAP_S:
        return 0.0
    w_gap, w_over, w_lockout, w_train, w_pace, w_tyre, w_drs_laps, w_pace_gap, w_pace_low, w_pace_high = weights
    pace = min(max(float(pace_advantage_s), -CLIP_PACE_S), CLIP_PACE_S)
    dot = 0.0
    dot += gap * w_gap
    dot += max(gap - 1, 0.0) * w_over
    dot += float(gap < DRS_GAP_S and drs == 0) * w_lockout
    dot += drs * float(defender_drs_available) * w_train
    dot += pace * w_pace
    dot += min(max(float(tyre_age_diff), -CLIP_TYRE_AGE_LAPS), CLIP_TYRE_AGE_LAPS) / 10 * w_tyre
    dot += float(min(drs_laps, DRS_LAPS_CAP)) * w_drs_laps
    dot += pace * max(gap - PACE_GAP_KNEE_S, 0.0) * w_pace_gap
    dot += max(PACE_LOW_KNEE_S - pace, 0.0) * w_pace_low
    dot += max(pace - PACE_HIGH_KNEE_S, 0.0) * w_pace_high
    offset = log_factor(circuit_overtake_factor) + float(attacker_rating) - float(defender_rating)
    try:
        return 1 / (1 + math.exp(-(intercept + dot + offset)))
    except OverflowError:
        return 0.0


def measured_pace_advantage(model, pace_advantage_s):
    # The model is fitted on the measured pace advantage (overtake_data's
    # per-race clean-air fit), the simulator knows the true one, and a
    # measured advantage overstates the true one on average (regression to
    # the mean). Regression calibration: "true_pace" holds the mean true
    # advantage at given measured ones (true_s, measured_s, increasing), and
    # a true advantage enters the model as the measured one it is the mean
    # of, linear between the points and shifted like the end points beyond
    # them (realism_gaps V14 §1). Without "true_pace" the value is returned as is.
    calibration = model.get("true_pace")
    if calibration is None:
        return pace_advantage_s
    true, measured = calibration["true_s"], calibration["measured_s"]
    x = float(pace_advantage_s)
    if x <= true[0]:
        return x + measured[0] - true[0]
    if x >= true[-1]:
        return x + measured[-1] - true[-1]
    k = bisect_right(true, x)
    return measured[k - 1] + (x - true[k - 1]) * (measured[k] - measured[k - 1]) / (true[k] - true[k - 1])


def true_pace_logit_shift(model):
    # the simulator's pass draw on the true pace advantage: a logit shift set
    # by indirect inference with "true_pace" (realism_gaps V14 §1), 0 without it
    return model.get("true_pace", {}).get("logit_shift", 0.0)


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
    if isinstance(gap_s, (int, float)):
        return min(max(1 - float(gap_s) / width_s, 0.0), 1.0)
    return np.minimum(np.maximum(1 - np.asarray(gap_s, dtype=float) / width_s, 0.0), 1.0)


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


def follow_loss(gap_s, pace_advantage_s, defender_loss_s, params=FOLLOW_PARAMS, rejoining=False):
    # Mean time lost against the expected clean-air lap on a lap that starts
    # gap_s behind a car that is not passed, given the defender's own loss on
    # that lap (its actual lap minus its expected lap). A faster car is pulled
    # toward the defender's actual lap, a slower one is partly towed along.
    # With circuit_follow_params, a circuit's slipstream (< 0 = a gain)
    # fades out at slipstream_gap_s. rejoining (bool or array): the follower
    # is in the REJOIN_FOLLOW_LAPS laps after its out-lap, where it takes on
    # rejoin_pace_share less of its pace advantage (0 in older models).
    number = (int, float)
    if (isinstance(gap_s, number) and isinstance(pace_advantage_s, number) and isinstance(defender_loss_s, number)
            and isinstance(rejoining, number)):
        # one battle: the same float operations on plain scalars (ramp inlined)
        gap, pace = float(gap_s), float(pace_advantage_s)
        reach = min(max(1 - gap / params["follow_gap_s"], 0.0), 1.0)
        return (params["dirty_air_s"] * min(max(1 - gap / DIRTY_AIR_GAP_S, 0.0), 1.0)
                + params["follow_share"] * reach * (float(defender_loss_s) + max(pace, 0.0))
                + params["tow_share"] * reach * min(pace, 0.0)
                + params.get("slipstream_s", 0.0)
                * min(max(1 - gap / params.get("slipstream_gap_s", SLIPSTREAM_GAP_S), 0.0), 1.0)
                + params.get("rejoin_pace_share", 0.0) * float(rejoining) * reach * max(pace, 0.0))
    reach = ramp(gap_s, params["follow_gap_s"])
    pace = np.asarray(pace_advantage_s, dtype=float)
    loss = (params["dirty_air_s"] * ramp(gap_s, DIRTY_AIR_GAP_S)
            + params["follow_share"] * reach * (np.asarray(defender_loss_s, dtype=float) + np.maximum(pace, 0))
            + params["tow_share"] * reach * np.minimum(pace, 0)
            + params.get("slipstream_s", 0.0) * ramp(gap_s, params.get("slipstream_gap_s", SLIPSTREAM_GAP_S))
            + params.get("rejoin_pace_share", 0.0) * np.asarray(rejoining, dtype=float) * reach * np.maximum(pace, 0))
    return float(loss) if np.ndim(loss) == 0 else loss


def defender_loss(battles):
    return battles["opponent_lap_time_s"] - battles["opponent_expected_lap_s"]


def follow_design(battles, follow_gap_s, shoulder=False):
    # columns: reference (bias of the pace estimate, not used by the
    # simulator), dirty air, pull toward the defender's lap, tow. With
    # shoulder the first column is the pooled slipstream ramp instead and
    # there is no reference: the expected pace is fitted on this race's
    # clean-air laps, so it has no bias to remove (V8, docs/realism_gaps.md).
    gap = battles["gap_s"].to_numpy()
    pace = battles["pace_advantage_s"].to_numpy()
    defender = defender_loss(battles).clip(-CLIP_LOSS_S, CLIP_LOSS_S).to_numpy()
    reach = ramp(gap, follow_gap_s)
    first = ramp(gap, SLIPSTREAM_GAP_S) if shoulder else np.ones(len(gap))
    return np.column_stack([first, ramp(gap, DIRTY_AIR_GAP_S),
                            reach * (defender + np.maximum(pace, 0)), reach * np.minimum(pace, 0)])


def rejoining(battles):
    # the follower is in the REJOIN_FOLLOW_LAPS laps after its out-lap
    # (laps_since_out_lap, add_laps_since_out_lap); False without the column
    if "laps_since_out_lap" not in battles:
        return pd.Series(False, index=battles.index)
    return battles["laps_since_out_lap"].between(1, REJOIN_FOLLOW_LAPS)


def rejoin_design(battles, follow_gap_s):
    # the rejoin term's column: the pull toward a positive pace advantage on rejoin laps
    reach = ramp(battles["gap_s"].to_numpy(), follow_gap_s)
    return (rejoining(battles).to_numpy() * reach * np.maximum(battles["pace_advantage_s"].to_numpy(), 0))[:, None]


def add_laps_since_out_lap(battles, laps):
    # laps (pit_data's lap dataset): laps since the follower's last out-lap,
    # NaN in its first stint; the out-lap is stint_lap 1 of a later stint
    stints = laps[["season", "round", "driver", "lap_number", "stint_number", "stint_lap"]]
    merged = battles.merge(stints, on=["season", "round", "driver", "lap_number"], how="left")
    since = (merged["stint_lap"] - 1).where(merged["stint_number"].gt(1))
    return battles.assign(laps_since_out_lap=since.to_numpy())


def clipped_loss(battles):
    return battles["time_lost_s"].clip(-CLIP_LOSS_S, CLIP_LOSS_S).to_numpy()


def follow_least_squares(held, gaps=FOLLOW_GAP_GRID_S, z=None, circuit_prior_sd=None, rejoin=False,
                         shoulder=False):
    # (reach, coefficients) on held-up laps; the reach is the grid value
    # with the smallest squared error. With z (circuit covariate per lap) the
    # design gains the covariate terms, with rejoin the rejoin term
    # (rejoin_design), with circuit_prior_sd a shrunk slipstream residual
    # per circuit (circuit_design), and with shoulder the pooled slipstream
    # level in place of the reference (follow_design).
    lost = clipped_loss(held)
    fits = []
    for gap in gaps:
        design = follow_design(held, gap, shoulder)
        if z is not None:
            design = np.hstack([design, covariate_design(held, z)])
        if rejoin:
            design = np.hstack([design, rejoin_design(held, gap)])
        coefficients = least_squares(design, lost)
        if circuit_prior_sd is not None:
            coefficients = shrunk_least_squares(design, circuit_design(held), lost, coefficients, circuit_prior_sd)
            design = np.hstack([design, circuit_design(held).to_numpy()])
        fits.append((((lost - design @ coefficients) ** 2).sum(), float(gap), coefficients))
    _, gap, coefficients = min(fits, key=lambda fit: fit[0])
    return gap, coefficients


def least_squares(design, target):
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients


def shrunk_least_squares(design, circuits, target, pooled, prior_sd):
    # one slipstream offset per circuit with a Normal(0, prior_sd) prior:
    # ridge rows weighted by the residual variance of the fit without them
    sigma2 = np.mean((target - design @ pooled) ** 2)
    penalty = np.sqrt(sigma2) / prior_sd
    n = circuits.shape[1]
    full = np.vstack([np.hstack([design, circuits.to_numpy()]),
                      np.hstack([np.zeros((n, design.shape[1])), penalty * np.eye(n)])])
    return least_squares(full, np.concatenate([target, np.zeros(n)]))


def fit_follow_model(battles, gaps=FOLLOW_GAP_GRID_S):
    gap, (_, dirty_air, share, tow) = follow_least_squares(held_up_battles(battles), gaps)
    return {"follow_gap_s": gap, "follow_share": round(float(share), 3),
            "tow_share": round(float(tow), 3), "dirty_air_s": round(float(dirty_air), 3)}


# ---------------------------------------------------------------- circuit-aware following (Phase 6d)
# The pooled follow model plus two terms that scale with a circuit covariate
# z (standardised over the circuit-seasons): a change in the dirty-air cost
# within 1 s and a slipstream term that fades out at SLIPSTREAM_GAP_S.
# Optionally each circuit gets its own offset on both terms (shrunk to 0).

SLIPSTREAM_GAP_S = 2.5
FOLLOW_COVARIATES = ("full_throttle_share", "qualifying_full_throttle_share", "drs_share", "drs_zones",
                     "top_speed_kph", "average_speed_kph")
FOLLOW_CIRCUIT_PRIOR_SDS = (0.025, 0.05, 0.1, 0.2)


CIRCUIT_TERMS = ("dirty_air_s", "slipstream_s")


def circuit_term_columns(gap_s):
    # the two shapes that vary by circuit, in CIRCUIT_TERMS order
    return ramp(gap_s, DIRTY_AIR_GAP_S), ramp(gap_s, SLIPSTREAM_GAP_S)


def covariate_design(battles, z):
    return np.column_stack([z * column for column in circuit_term_columns(battles["gap_s"].to_numpy())])


def circuit_design(battles, circuits=None):
    # both shapes per circuit: columns (circuit, term)
    circuits = sorted(battles["circuit"].unique()) if circuits is None else circuits
    columns = circuit_term_columns(battles["gap_s"].to_numpy())
    return pd.DataFrame({(name, term): battles["circuit"].eq(name).to_numpy() * column
                         for name in circuits for term, column in zip(CIRCUIT_TERMS, columns)})


def covariate_scale(features, name):
    # mean and sd over the circuit-seasons that have the covariate
    values = [season[name] for circuit in features["circuits"].values() for season in circuit.values()
              if season.get(name) is not None]
    return float(np.mean(values)), float(np.std(values))


def circuit_covariate(features, circuit, season, name):
    # the circuit-season's value, else the circuit's mean over its seasons,
    # else None (unknown circuit)
    seasons = features["circuits"].get(circuit, {})
    value = seasons.get(str(season), {}).get(name)
    if value is None:
        known = [s[name] for s in seasons.values() if s.get(name) is not None]
        value = float(np.mean(known)) if known else None
    return value


def standardised_covariate(battles, features, name):
    # z per battle; 0 (the average circuit) where the covariate is unknown
    mean, sd = covariate_scale(features, name)
    pairs = battles[["circuit", "season"]].drop_duplicates()
    z = {(c, s): ((v - mean) / sd if (v := circuit_covariate(features, c, s, name)) is not None else 0.0)
         for c, s in zip(pairs["circuit"], pairs["season"])}
    return np.array([z[key] for key in zip(battles["circuit"], battles["season"])])


def fit_circuit_follow_model(battles, features, covariate, circuit_prior_sd=None, gaps=FOLLOW_GAP_GRID_S,
                             rejoin=False, shoulder=False):
    held = held_up_battles(battles)
    z = standardised_covariate(held, features, covariate)
    gap, coefficients = follow_least_squares(held, gaps, z, circuit_prior_sd, rejoin, shoulder)
    mean, sd = covariate_scale(features, covariate)
    first, dirty_air, share, tow, dirty_air_slope, slipstream = coefficients[:6]
    model = {"follow_gap_s": gap, "follow_share": round(float(share), 3),
             "tow_share": round(float(tow), 3), "dirty_air_s": round(float(dirty_air), 3),
             "covariate": covariate, "covariate_mean": round(mean, 4), "covariate_sd": round(sd, 4),
             "dirty_air_per_sd_s": round(float(dirty_air_slope), 3),
             "slipstream_per_sd_s": round(float(slipstream), 3),
             "slipstream_gap_s": SLIPSTREAM_GAP_S, "circuit_prior_sd": circuit_prior_sd,
             "circuit_residuals": {}}
    if shoulder:
        model["slipstream_base_s"] = round(float(first), 3)
    residuals = coefficients[6:]
    if rejoin:
        model["rejoin_pace_share"] = round(float(coefficients[6]), 3)
        model["rejoin_laps"] = REJOIN_FOLLOW_LAPS
        residuals = coefficients[7:]
    if circuit_prior_sd is not None:
        for (name, term), value in zip(circuit_design(held).columns, residuals):
            model["circuit_residuals"].setdefault(name, {})[term] = round(float(value), 3)
    return model


def circuit_follow_params(follow, circuit, season, features):
    # the follow parameters at one circuit: the covariate terms and the
    # circuit residual folded into dirty_air_s and slipstream_s. An unknown
    # circuit (or a pooled model) gets the average circuit.
    params = {key: follow[key] for key in FOLLOW_PARAMS}
    if "covariate" not in follow:
        return params
    value = circuit_covariate(features, circuit, season, follow["covariate"])
    z = 0.0 if value is None else (value - follow["covariate_mean"]) / follow["covariate_sd"]
    residual = follow["circuit_residuals"].get(circuit, {})
    params["dirty_air_s"] = follow["dirty_air_s"] + follow["dirty_air_per_sd_s"] * z + residual.get("dirty_air_s", 0.0)
    params["slipstream_s"] = (follow.get("slipstream_base_s", 0.0) + follow["slipstream_per_sd_s"] * z
                              + residual.get("slipstream_s", 0.0))
    params["slipstream_gap_s"] = follow["slipstream_gap_s"]
    if "rejoin_pace_share" in follow:
        params["rejoin_pace_share"] = follow["rejoin_pace_share"]
    return params


# ---------------------------------------------------------------- follow-model validation

def follow_predictions(train, test, features, covariate=None, circuit_prior_sd=None, rejoin=False, shoulder=False,
                       as_simulated=False):
    # predicted time lost on the test laps (held-up laps) from a fit on train;
    # as_simulated drops the reference, as follow_loss does (no effect with shoulder)
    train, test = held_up_battles(train), held_up_battles(test)
    if covariate is None:
        gap, coefficients = follow_least_squares(train)
        return follow_design(test, gap) @ coefficients
    z_train = standardised_covariate(train, features, covariate)
    gap, coefficients = follow_least_squares(train, z=z_train, circuit_prior_sd=circuit_prior_sd, rejoin=rejoin,
                                             shoulder=shoulder)
    if as_simulated and not shoulder:
        coefficients = np.concatenate([[0.0], coefficients[1:]])
    design = np.hstack([follow_design(test, gap, shoulder),
                        covariate_design(test, standardised_covariate(test, features, covariate))])
    if rejoin:
        design = np.hstack([design, rejoin_design(test, gap)])
    if circuit_prior_sd is not None:
        # a circuit not in the training races has no residual
        design = np.hstack([design, circuit_design(test, sorted(train["circuit"].unique())).to_numpy()])
    return design @ coefficients


def validation_splits(held, scheme):
    # (train index, test index) pairs: race-grouped folds, one season to
    # the other, or leave one circuit out
    if scheme == "race CV":
        return list(GroupKFold(n_splits=CV_FOLDS).split(held, groups=held["race_id"]))
    if scheme == "cross-season":
        return [(np.flatnonzero(held["season"].ne(s)), np.flatnonzero(held["season"].eq(s))) for s in (2023, 2024)]
    return list(GroupKFold(n_splits=held["circuit"].nunique()).split(held, groups=held["circuit"]))


FOLLOW_EVAL_GAP_S = 2.5


def follow_scores(battles, features, models, schemes=("race CV", "cross-season", "leave-circuit-out")):
    # out-of-sample RMSE / MAE of the time lost on held-up laps, all laps
    # within FOLLOW_EVAL_GAP_S and Monza laps; models: name -> the
    # follow_predictions arguments after features (covariate, prior sd[,
    # rejoin[, shoulder[, as_simulated]]])
    held = held_up_battles(battles).reset_index(drop=True)
    lost = clipped_loss(held)
    near = held["gap_s"].le(FOLLOW_EVAL_GAP_S).to_numpy()
    monza = near & held["circuit"].eq("Monza").to_numpy()
    rejoin_laps = near & rejoining(held).to_numpy()
    rows = []
    for scheme in schemes:
        splits = validation_splits(held, scheme)
        for name, spec in models.items():
            predicted = np.zeros(len(held))
            for train, test in splits:
                predicted[test] = follow_predictions(held.iloc[train], held.iloc[test], features, *spec)
            error = lost - predicted
            rows.append({"scheme": scheme, "model": name,
                         "rmse_s": np.sqrt(np.mean(error[near] ** 2)), "mae_s": np.mean(np.abs(error[near])),
                         "rejoin_rmse_s": np.sqrt(np.mean(error[rejoin_laps] ** 2)) if rejoin_laps.any() else np.nan,
                         "rejoin_bias_s": np.mean(-error[rejoin_laps]) if rejoin_laps.any() else np.nan,
                         "monza_rmse_s": np.sqrt(np.mean(error[monza] ** 2)),
                         "monza_mae_s": np.mean(np.abs(error[monza])),
                         "monza_bias_s": np.mean(-error[monza])})
    return pd.DataFrame(rows).set_index(["scheme", "model"])


def choose_follow_model(battles, features):
    # Covariate: the candidate with the lowest race-CV RMSE, kept only if it
    # beats the pooled model in every scheme. Circuit residual: the prior sd
    # with the lowest race-CV RMSE, kept only if it beats the covariate model
    # in race CV and cross-season (a held-out circuit has no residual).
    models = {"pooled": (None, None), **{covariate: (covariate, None) for covariate in FOLLOW_COVARIATES}}
    table = follow_scores(battles, features, models)
    rmse = table["rmse_s"].unstack("model")
    best = rmse.loc["race CV", list(FOLLOW_COVARIATES)].idxmin()
    if not (rmse[best] < rmse["pooled"]).all():
        return fit_follow_model(battles), table
    residuals = {f"{best} + circuit (sd {sd})": (best, sd) for sd in FOLLOW_CIRCUIT_PRIOR_SDS}
    residual_table = follow_scores(battles, features, residuals, schemes=("race CV", "cross-season"))
    table = pd.concat([table, residual_table]).sort_index()
    residual_rmse = residual_table["rmse_s"].unstack("model")
    name = residual_rmse.loc["race CV"].idxmin()
    prior_sd = residuals[name][1] if (residual_rmse[name] < rmse.loc[residual_rmse.index, best]).all() else None
    return fit_circuit_follow_model(battles, features, best, prior_sd), table


def choose_rejoin_term(battles, features, follow):
    # The rejoin term (V3), rule set before the run: kept only if the chosen
    # follow model with it beats the model without it in race CV,
    # cross-season and leave-circuit-out. battles need laps_since_out_lap.
    covariate, prior_sd = follow.get("covariate"), follow.get("circuit_prior_sd")
    if covariate is None:
        return follow, None
    table = follow_scores(battles, features, {"chosen": (covariate, prior_sd),
                                              "chosen + rejoin": (covariate, prior_sd, True)})
    rmse = table["rmse_s"].unstack("model")
    if (rmse["chosen + rejoin"] < rmse["chosen"]).all():
        follow = fit_circuit_follow_model(battles, features, covariate, prior_sd, rejoin=True)
    return follow, table


def choose_shoulder_term(battles, features, follow):
    # The pooled slipstream level (V8), rule set before the run as for the
    # rejoin term: the chosen model with it, without a reference, is kept only
    # if it beats the chosen model as the simulator uses it (reference
    # dropped) in race CV, cross-season and leave-circuit-out. Its reference
    # (+0.037 s) is not a bias of the pace estimate: held-out laps 2.5-5 s
    # back have none, laps 1-2.5 s back lose 0.05-0.10 s more than predicted.
    covariate, prior_sd = follow.get("covariate"), follow.get("circuit_prior_sd")
    if covariate is None:
        return follow, None
    rejoin = "rejoin_pace_share" in follow
    table = follow_scores(battles, features, {"chosen, as simulated": (covariate, prior_sd, rejoin, False, True),
                                              "chosen + shoulder": (covariate, prior_sd, rejoin, True)})
    rmse = table["rmse_s"].unstack("model")
    if (rmse["chosen + shoulder"] < rmse["chosen, as simulated"]).all():
        follow = fit_circuit_follow_model(battles, features, covariate, prior_sd, rejoin=rejoin, shoulder=True)
    return follow, table


def circuit_follow_table(battles, features, follow, bins=(0, 0.5, 1, 1.5, 2, 2.5)):
    # per circuit: covariate, the follow terms at 0.75 and 1.5 s for a car as
    # fast as the one ahead with a normal defender lap, and the measured mean
    # residual of the pooled model on held-up laps at 0.5-2.5 s
    held = held_up_battles(battles)
    gap, coefficients = follow_least_squares(held)
    held = held.assign(residual=clipped_loss(held) - follow_design(held, gap) @ coefficients)
    held = held[held["gap_s"].between(bins[1], bins[-1])]
    rows = {}
    for (circuit, season), laps in held.groupby(["circuit", "season"]):
        params = circuit_follow_params(follow, circuit, season, features)
        rows[(circuit, season)] = {
            follow.get("covariate", "covariate"): circuit_covariate(features, circuit, season, follow.get("covariate", "")),
            "model_0.75s": follow_loss(0.75, 0.0, 0.0, params), "model_1.5s": follow_loss(1.5, 0.0, 0.0, params),
            "pooled_residual_0.5-2.5s": laps["residual"].mean(), "laps": len(laps),
        }
    return pd.DataFrame(rows).T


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

def cross_validated_predictions(battles, terms=FITTED_FEATURES, prior_sd=1.0, folds=CV_FOLDS, use_circuit=True):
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
        if not set(group_terms) & set(FITTED_FEATURES):
            continue
        terms = [t for t in FITTED_FEATURES if t not in group_terms]
        dropped = scores(y, cross_validated_predictions(battles, terms, prior_sd)[0])["log_loss"]
        rows[group] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    dropped = scores(y, cross_validated_predictions(battles, prior_sd=prior_sd, use_circuit=False)[0])["log_loss"]
    rows["circuit factor"] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    dropped = scores(y, cross_validated_predictions(battles, FITTED_FEATURES + ["compound_step"], prior_sd)[0])["log_loss"]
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
    print(f"Pooled follow model (held-up laps, losses clipped to +-{CLIP_LOSS_S} s): {fit_follow_model(battles)}")
    show(f"Time lost on held-up laps, grouped {CV_FOLDS}-fold CV by race", follow_cv(battles))
    features = load_circuit_features()
    follow, follow_table = choose_follow_model(battles, features)
    show(f"Follow models, held-up laps within {FOLLOW_EVAL_GAP_S} s (out of sample)", follow_table, 4)
    with_rejoin_laps = add_laps_since_out_lap(battles, pd.read_csv(LAPS_PATH))
    follow, rejoin_table = choose_rejoin_term(with_rejoin_laps, features, follow)
    if rejoin_table is not None:
        show(f"Rejoin term: the {REJOIN_FOLLOW_LAPS} laps after the out-lap (out of sample)", rejoin_table, 4)
    follow, shoulder_table = choose_shoulder_term(with_rejoin_laps, features, follow)
    if shoulder_table is not None:
        show("Pooled slipstream level in place of the reference (out of sample)", shoulder_table, 4)
    print(f"\nChosen follow model: {follow}")
    show("Follow model per circuit-season (loss at 0.75 / 1.5 s, equal pace, normal defender lap)",
         circuit_follow_table(battles, features, follow))

    data = model_battles(battles)
    y = data["passed"].to_numpy()
    print(f"\nModel rows (gap <= {MAX_ATTACK_GAP_S} s): {len(data)} battles, {int(y.sum())} passes, "
          f"{data['race_id'].nunique()} races")
    prior_scores = {sd: scores(y, cross_validated_predictions(data, prior_sd=sd)[0]) for sd in CIRCUIT_PRIOR_SDS}
    show("Circuit prior sd (grouped CV)", pd.DataFrame(prior_scores).T, 5)
    best = min(score["log_loss"] for score in prior_scores.values())
    prior_sd = min(sd for sd, score in prior_scores.items() if score["log_loss"] <= best + PRIOR_SD_TOLERANCE)

    model = fit_overtake_model(data, prior_sd=prior_sd)
    print(f"\nPooled fit: intercept {model['intercept']}, drs_laps {model['coefficients']['drs_laps']}; saved "
          f"with drs_laps {DRS_LAPS_COEFFICIENT}, pace_low {PACE_LOW_COEFFICIENT} and the intercept "
          f"{INTERCEPT_SHIFT:+} (V13 §1-2)")
    model["intercept"] = round(model["intercept"] + INTERCEPT_SHIFT, 4)
    model["coefficients"]["drs_laps"] = DRS_LAPS_COEFFICIENT
    model["coefficients"]["pace_low"] = PACE_LOW_COEFFICIENT
    # in FEATURES order, which battle_overtake_probability's inline row needs
    model["coefficients"] = {t: model["coefficients"][t] for t in FEATURES}
    model["terms"] = {t: TERMS[t][0] for t in FEATURES}
    model["true_pace"] = TRUE_PACE_CALIBRATION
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
