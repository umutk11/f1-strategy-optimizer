import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from src.pit_data import DRY_COMPOUNDS, LAPS_PATH, PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "config" / "pit_decision_model.json"
RACE_KEYS = ["season", "round"]

# A circuit's median tyre life at a stop is pulled toward the all-circuit
# median as if the global value were this many extra stops.
TARGET_PRIOR_STOPS = 10
LIFE_KNOTS = (0.5, 1.0)
# tyres that would end the race this far past the target are "too old to finish"
FINISH_RATIO = 1.2
# few laps left: a new set rarely pays back the pit loss
FINAL_LAPS = 12
LATE_RACE_FRACTION = 0.9
TOP_POSITIONS = 10
# ridge penalty; features are O(1), so this only tames the rare interactions
REGULARISATION_C = 1.0
CV_FOLDS = 5
LAPS_REMAINING_BINS = [-1, 10, 20, 35, np.inf]
LAPS_REMAINING_LABELS = ["0-10", "11-20", "21-35", "36+"]
# The simulation check has no lap times, so pace_drop_s is drawn from its
# observed spread at the same tyre life (one value per pace-drop term).
LIFE_BUCKETS = [0, 0.5, 0.75, 1.0, 1.25, np.inf]
PACE_DROP_LEVELS = {"<0.5": 0.0, "0.5-1": 0.75, "1+": 1.5}
SIM_DRAWS = 100
# Allowed stint length = this quantile of set age at the end of completed
# stints, so about 1 real stint in 40 is longer (SC-stretched, low-wear races).
MAX_STINT_QUANTILE = 0.975
MAX_STINT_PRIOR_STINTS = 10
# Gauss-Hermite nodes over the race tyre life of a held-out race
RACE_LIFE_NODES = 15
SEED = 0
# caps of the SC / VSC call-lap gain (V4 spec section 3.2), fixed a priori
# around the mean VSC (4.4 s) and SC (7.7 s) call-lap gains (gain clipped at 0;
# the spec's "median" is these means), not searched
SC_GAIN_CAPS = (4.0, 6.0)


# ---------------------------------------------------------------- features
# Every term reads a "state": a dict for one car or a DataFrame for many.
# All inputs are known when the call is made at the end of the lap.

def life_ratio(s):
    return np.asarray(s["tyre_life"], dtype=float) / np.asarray(s["target_laps"], dtype=float)


def is_status(s, status, first, last=np.inf):
    count = np.asarray(s["neutral_lap_count"])
    return (np.asarray(s["track_status"]) == status) & (count >= first) & (count <= last)


def capped_life(s):
    return np.minimum(life_ratio(s), 1.5)


def stop_gain_input(s, column):
    return np.asarray(s[column], dtype=float)


def positive(column):
    return lambda s: np.maximum(stop_gain_input(s, column), 0)


def neutral_call_lap(s):
    # first lap of an SC or a VSC
    status = np.asarray(s["track_status"])
    return ((status == "sc") | (status == "vsc")) & (np.asarray(s["neutral_lap_count"]) == 1)


def call_lap_gain(s):
    # max(neutralised_gain_s, 0) on an SC / VSC call lap, else 0
    return positive("neutralised_gain_s")(s) * neutral_call_lap(s)


def free_stop(s):
    # late green lap, top 10, and the car behind is further back than a stop
    # costs (or there is nobody behind on the same lap)
    gap = np.asarray(s["gap_behind"], dtype=float)
    late = np.asarray(s["laps_remaining"]) <= (1 - LATE_RACE_FRACTION) * np.asarray(s["total_laps"])
    green = np.asarray(s["neutral_lap_count"]) == 0
    clear = np.isnan(gap) | (gap > np.asarray(s["pit_loss_s"], dtype=float))
    return late & green & clear & (np.asarray(s["position"]) <= TOP_POSITIONS)


TERMS = {
    "life": ("tyre_life / target_laps", life_ratio),
    "life_over_0.5": ("max(life - 0.5, 0)", lambda s: np.maximum(life_ratio(s) - LIFE_KNOTS[0], 0)),
    "life_over_1": ("max(life - 1, 0)", lambda s: np.maximum(life_ratio(s) - LIFE_KNOTS[1], 0)),
    "soft": ("compound is SOFT", lambda s: np.asarray(s["compound"]) == "SOFT"),
    "hard": ("compound is HARD", lambda s: np.asarray(s["compound"]) == "HARD"),
    "can_finish": (f"(tyre_life + laps_remaining) / target_laps <= {FINISH_RATIO}",
                   lambda s: (np.asarray(s["tyre_life"]) + np.asarray(s["laps_remaining"]))
                   / np.asarray(s["target_laps"]) <= FINISH_RATIO),
    "final_laps": (f"laps_remaining <= {FINAL_LAPS}", lambda s: np.asarray(s["laps_remaining"]) <= FINAL_LAPS),
    "sc_lap_1": ("SC call lap (neutral_lap_count 1)", lambda s: is_status(s, "sc", 1, 1)),
    "sc_lap_1_x_life": ("SC lap 1 x min(life, 1.5)", lambda s: is_status(s, "sc", 1, 1) * capped_life(s)),
    "sc_lap_2": ("SC lap 2", lambda s: is_status(s, "sc", 2, 2)),
    "sc_later": ("SC lap 3+", lambda s: is_status(s, "sc", 3)),
    "sc_lap_2+": ("SC lap 2+", lambda s: is_status(s, "sc", 2)),
    "vsc_lap_1": ("VSC call lap", lambda s: is_status(s, "vsc", 1, 1)),
    "vsc_lap_1_x_life": ("VSC lap 1 x min(life, 1.5)", lambda s: is_status(s, "vsc", 1, 1) * capped_life(s)),
    "vsc_lap_2+": ("VSC lap 2+", lambda s: is_status(s, "vsc", 2)),
    # Phase 7b terms (laps 1 and 2 pooled), kept so older model files load
    "sc_first_2_laps": ("SC lap 1 or 2", lambda s: is_status(s, "sc", 1, 2)),
    "sc_first_2_laps_x_life": ("SC lap 1-2 x min(life, 1.5)", lambda s: is_status(s, "sc", 1, 2) * capped_life(s)),
    "vsc_first_2_laps": ("VSC lap 1 or 2", lambda s: is_status(s, "vsc", 1, 2)),
    "vsc_first_2_laps_x_life": ("VSC lap 1-2 x min(life, 1.5)", lambda s: is_status(s, "vsc", 1, 2) * capped_life(s)),
    "behind_pitted_lag1": ("car behind pitted last lap", lambda s: np.asarray(s["behind_pitted_lag1"])),
    "ahead_pitted_lag1": ("car ahead pitted last lap", lambda s: np.asarray(s["ahead_pitted_lag1"])),
    "rival_pitted_lag2": ("car ahead or behind pitted 2 laps ago",
                          lambda s: np.asarray(s["ahead_pitted_lag2"]) | np.asarray(s["behind_pitted_lag2"])),
    "teammate_pitted_last_lap": ("teammate pitted last lap", lambda s: np.asarray(s["teammate_pitted_last_lap"])),
    "free_stop": ("last 10% of laps, green, top 10, gap behind > pit loss", free_stop),
    "pace_drop_0.5_1": ("pace_drop_s in [0.5, 1)",
                        lambda s: (np.asarray(s["pace_drop_s"], dtype=float) >= 0.5)
                        & (np.asarray(s["pace_drop_s"], dtype=float) < 1)),
    "pace_drop_1+": ("pace_drop_s >= 1", lambda s: np.asarray(s["pace_drop_s"], dtype=float) >= 1),
    "stops_so_far": ("stops already made", lambda s: np.asarray(s["stops_so_far"], dtype=float)),
    # stop gain (src.stop_gain, src.stop_gain_data), seconds
    "undercut_opportunity": ("max(undercut_margin_ahead_s, 0)", positive("undercut_margin_ahead_s")),
    "undercut_threat": ("max(undercut_threat_behind_s, 0)", positive("undercut_threat_behind_s")),
    "undercut_opportunity_x_life": ("undercut_opportunity x min(life, 1.5)",
                                    lambda s: positive("undercut_margin_ahead_s")(s) * capped_life(s)),
    "undercut_threat_x_life": ("undercut_threat x min(life, 1.5)",
                               lambda s: positive("undercut_threat_behind_s")(s) * capped_life(s)),
    # the car behind pitted last lap and, on that lap, its undercut threat
    # on me was positive (the lap's own threat no longer sees that stop)
    "cover_threat": ("car behind pitted last lap x (its undercut threat then > 0)",
                     lambda s: np.asarray(s["behind_pitted_lag1"], dtype=bool)
                     & (stop_gain_input(s, "threat_behind_lag1_s") > 0)),
    "undercut_open": ("undercut_margin_ahead_s > 0", lambda s: stop_gain_input(s, "undercut_margin_ahead_s") > 0),
    "threat_open": ("undercut_threat_behind_s > 0", lambda s: stop_gain_input(s, "undercut_threat_behind_s") > 0),
    "overcut": ("max(overcut_value_s, 0)", positive("overcut_value_s")),
    "sc_gain": ("max(neutralised_gain_s, 0) on an SC / VSC call lap", call_lap_gain),
    # less steep call-lap gain shapes (V4 spec section 3.2)
    "sc_gain_log": ("log1p(max(neutralised_gain_s, 0)) on an SC / VSC call lap",
                    lambda s: np.log1p(call_lap_gain(s))),
    "sc_gain_cap4": (f"min(max(neutralised_gain_s, 0), {SC_GAIN_CAPS[0]:g}) on an SC / VSC call lap",
                     lambda s: np.minimum(call_lap_gain(s), SC_GAIN_CAPS[0])),
    "sc_gain_cap6": (f"min(max(neutralised_gain_s, 0), {SC_GAIN_CAPS[1]:g}) on an SC / VSC call lap",
                     lambda s: np.minimum(call_lap_gain(s), SC_GAIN_CAPS[1])),
    "sc_gain_sq": ("max(neutralised_gain_s, 0)^2 / 10 on an SC / VSC call lap",
                   lambda s: call_lap_gain(s) ** 2 / 10),
    # rejoin projection (src.rejoin, src.rejoin_data): a stop now
    "rejoin_positions_lost": ("projected positions lost at the rejoin",
                              lambda s: stop_gain_input(s, "rejoin_positions_lost")),
    "rejoin_traffic_cost_s": ("projected traffic cost over the horizon after the rejoin (s)",
                              lambda s: stop_gain_input(s, "rejoin_traffic_cost_s")),
    "rejoin_drs_train": ("the car ahead at the rejoin is in a DRS train",
                         lambda s: np.asarray(s["rejoin_drs_train"], dtype=bool)),
    "rejoin_clear_air": ("nobody within 2.5 s ahead at the rejoin",
                         lambda s: np.asarray(s["rejoin_clear_air"], dtype=bool)),
    "undercut_projected_ahead": ("the undercut margin with the projected traffic cost is > 0",
                                 lambda s: np.asarray(s["undercut_projected_ahead"], dtype=bool)),
}
# the state key each stop-gain term reads (stop_gain_data.add_stop_gain)
STOP_GAIN_INPUTS = {
    "undercut_opportunity": "undercut_margin_ahead_s", "undercut_threat": "undercut_threat_behind_s",
    "undercut_opportunity_x_life": "undercut_margin_ahead_s", "undercut_threat_x_life": "undercut_threat_behind_s",
    "undercut_open": "undercut_margin_ahead_s", "threat_open": "undercut_threat_behind_s",
    "cover_threat": "threat_behind_lag1_s", "overcut": "overcut_value_s", "sc_gain": "neutralised_gain_s",
    "sc_gain_log": "neutralised_gain_s", "sc_gain_cap4": "neutralised_gain_s", "sc_gain_cap6": "neutralised_gain_s",
    "sc_gain_sq": "neutralised_gain_s",
}
STOP_GAIN_TERMS = ["undercut_opportunity", "undercut_threat", "undercut_opportunity_x_life",
                   "undercut_threat_x_life", "undercut_open", "threat_open", "cover_threat", "overcut", "sc_gain",
                   "sc_gain_log", "sc_gain_cap4", "sc_gain_cap6", "sc_gain_sq"]
# rejoin-projection terms (rejoin_data.REJOIN_COLUMNS): each reads the state key of its own name
REJOIN_TERMS = ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_drs_train", "rejoin_clear_air",
                "undercut_projected_ahead"]
STOP_GAIN_INPUTS.update({term: term for term in REJOIN_TERMS})

# term groups, kept or dropped together during selection
FEATURE_GROUPS = {
    "tyre life": ["life", "life_over_0.5", "life_over_1"],
    "compound": ["soft", "hard"],
    "race end": ["can_finish", "final_laps"],
    "safety car": ["sc_lap_1", "sc_lap_1_x_life", "sc_lap_2+"],
    "vsc": ["vsc_first_2_laps", "vsc_first_2_laps_x_life"],
    "rival pitted": ["behind_pitted_lag1", "ahead_pitted_lag1", "rival_pitted_lag2"],
    "teammate": ["teammate_pitted_last_lap"],
    "free stop": ["free_stop"],
    "pace drop": ["pace_drop_0.5_1", "pace_drop_1+"],
    "stops so far": ["stops_so_far"],
    # adopted by stop_gain_term_comparison (docs/stop_gain_model.md)
    "stop gain": ["sc_gain"],
    # adopted by rejoin_term_comparison (docs/rejoin_model.md)
    "rejoin": ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_clear_air"],
}
FEATURES = [term for terms in FEATURE_GROUPS.values() for term in terms]
# the Phase 7c model, the reference of the stop-gain comparison
PHASE_7C_FEATURES = [term for group, terms in FEATURE_GROUPS.items() if group not in ("stop gain", "rejoin")
                     for term in terms]
# SC / VSC term sets compared out of sample (Phase 7c); the first is Phase 7b
NEUTRAL_TERM_CANDIDATES = {
    "SC laps 1-2 pooled (7b)": ["sc_first_2_laps", "sc_first_2_laps_x_life", "sc_later",
                                "vsc_first_2_laps", "vsc_first_2_laps_x_life"],
    "SC lap 1 / 2+ (chosen)": FEATURE_GROUPS["safety car"] + FEATURE_GROUPS["vsc"],
    "SC lap 1 / 2 / 3+": ["sc_lap_1", "sc_lap_1_x_life", "sc_lap_2", "sc_later",
                          "vsc_first_2_laps", "vsc_first_2_laps_x_life"],
    "SC and VSC lap 1 / 2+": FEATURE_GROUPS["safety car"] + ["vsc_lap_1", "vsc_lap_1_x_life", "vsc_lap_2+"],
}


# Stop-gain term sets compared out of sample against the Phase 7c model
STOP_GAIN_CANDIDATES = {
    "Phase 7c (current)": PHASE_7C_FEATURES,
    "+ undercut opportunity": PHASE_7C_FEATURES + ["undercut_opportunity"],
    "+ undercut threat": PHASE_7C_FEATURES + ["undercut_threat"],
    "+ undercut opportunity, threat": PHASE_7C_FEATURES + ["undercut_opportunity", "undercut_threat"],
    "+ undercut open, threat open (> 0)": PHASE_7C_FEATURES + ["undercut_open", "threat_open"],
    "+ opportunity, threat (x life)": PHASE_7C_FEATURES + [
        "undercut_opportunity", "undercut_threat", "undercut_opportunity_x_life", "undercut_threat_x_life"],
    "cover threat for car-behind-pitted": [
        "cover_threat" if t == "behind_pitted_lag1" else t for t in PHASE_7C_FEATURES],
    "+ cover threat": PHASE_7C_FEATURES + ["cover_threat"],
    "+ overcut": PHASE_7C_FEATURES + ["overcut"],
    "+ SC / VSC call-lap gain": PHASE_7C_FEATURES + ["sc_gain"],
    "+ all stop-gain terms": PHASE_7C_FEATURES + [
        "undercut_opportunity", "undercut_threat", "cover_threat", "overcut", "sc_gain"],
}

# the V2 model (Phase 7c + sc_gain), the reference of the rejoin comparison
V2_FEATURES = PHASE_7C_FEATURES + ["sc_gain"]
# Rejoin-projection term sets compared out of sample against the V2 model
REJOIN_CANDIDATES = {
    "V2 (current)": V2_FEATURES,
    "+ positions lost": V2_FEATURES + ["rejoin_positions_lost"],
    "+ traffic cost": V2_FEATURES + ["rejoin_traffic_cost_s"],
    "+ DRS train": V2_FEATURES + ["rejoin_drs_train"],
    "+ clear air": V2_FEATURES + ["rejoin_clear_air"],
    "+ undercut projected ahead": V2_FEATURES + ["undercut_projected_ahead"],
    "+ all rejoin terms": V2_FEATURES + REJOIN_TERMS,
    # the terms that pass on their own (docs/rejoin_model.md), together
    "+ adopted (positions lost, traffic cost, clear air)": V2_FEATURES + [
        "rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_clear_air"],
}

# the V3 model (V2 + the adopted rejoin terms), the reference of the SC
# call-lap gain comparison; written out so it stays V3 whatever FEATURES is
V3_FEATURES = V2_FEATURES + ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_clear_air"]


def replacing_sc_gain(term):
    return [term if t == "sc_gain" else t for t in V3_FEATURES]


# SC / VSC call-lap gain shapes compared out of sample against the V3 model
# (V4 spec section 3.2). After the reference, in order of simplicity: the
# decision rule breaks ties toward the earlier set.
SC_GAIN_CANDIDATES = {
    "V3 (current)": V3_FEATURES,
    "log1p gain": replacing_sc_gain("sc_gain_log"),
    "gain capped at 4 s": replacing_sc_gain("sc_gain_cap4"),
    "gain capped at 6 s": replacing_sc_gain("sc_gain_cap6"),
    "+ gain squared / 10": V3_FEATURES + ["sc_gain_sq"],
}


def check_stop_gain_inputs(state, terms):
    # a model with a stop-gain term needs its input: a missing one must not
    # read as "no stop gain" (a caller that does not compute it would lose
    # the term's effect without notice)
    for term in terms:
        column = STOP_GAIN_INPUTS.get(term)
        if column is not None and column not in state:
            raise KeyError(f"model uses {term}; pass {column}")


def shared_life(s, shared):
    # life_ratio, computed once per design_matrix call
    life = shared.get("life")
    if life is None:
        life = shared["life"] = life_ratio(s)
    return life


def shared_capped_life(s, shared):
    capped = shared.get("capped")
    if capped is None:
        capped = shared["capped"] = np.minimum(shared_life(s, shared), 1.5)
    return capped


def shared_status(s, shared, status, first, last=np.inf):
    # is_status, computed once per design_matrix call
    key = (status, first, last)
    flag = shared.get(key)
    if flag is None:
        flag = shared[key] = is_status(s, status, first, last)
    return flag


# TERMS' terms that share life_ratio / is_status, with the same operations
# (design_matrix of a dict state)
SHARED_TERMS = {
    "life": shared_life,
    "life_over_0.5": lambda s, h: np.maximum(shared_life(s, h) - LIFE_KNOTS[0], 0),
    "life_over_1": lambda s, h: np.maximum(shared_life(s, h) - LIFE_KNOTS[1], 0),
    "sc_lap_1": lambda s, h: shared_status(s, h, "sc", 1, 1),
    "sc_lap_1_x_life": lambda s, h: shared_status(s, h, "sc", 1, 1) * shared_capped_life(s, h),
    "sc_lap_2": lambda s, h: shared_status(s, h, "sc", 2, 2),
    "sc_later": lambda s, h: shared_status(s, h, "sc", 3),
    "sc_lap_2+": lambda s, h: shared_status(s, h, "sc", 2),
    "vsc_lap_1": lambda s, h: shared_status(s, h, "vsc", 1, 1),
    "vsc_lap_1_x_life": lambda s, h: shared_status(s, h, "vsc", 1, 1) * shared_capped_life(s, h),
    "vsc_lap_2+": lambda s, h: shared_status(s, h, "vsc", 2),
    "sc_first_2_laps": lambda s, h: shared_status(s, h, "sc", 1, 2),
    "sc_first_2_laps_x_life": lambda s, h: shared_status(s, h, "sc", 1, 2) * shared_capped_life(s, h),
    "vsc_first_2_laps": lambda s, h: shared_status(s, h, "vsc", 1, 2),
    "vsc_first_2_laps_x_life": lambda s, h: shared_status(s, h, "vsc", 1, 2) * shared_capped_life(s, h),
}


def design_matrix(state, terms=FEATURES):
    check_stop_gain_inputs(state, terms)
    if type(state) is dict:
        # the simulator's per-lap state: shared inputs computed once; the
        # columns keep their dtype (the matrix fill below casts to float)
        shared = {}
        columns = [np.asarray(SHARED_TERMS[term](state, shared) if term in SHARED_TERMS else TERMS[term][1](state))
                   for term in terms]
    else:
        columns = [np.asarray(TERMS[term][1](state), dtype=float) for term in terms]
    shapes = {column.shape for column in columns}
    shapes.discard(())
    if not shapes:
        shape = ()
    elif len(shapes) == 1 and len(next(iter(shapes))) == 1:
        shape = next(iter(shapes))
    else:
        shape = np.broadcast_shapes(*(column.shape for column in columns))
    if len(shape) > 1:
        return np.column_stack(np.broadcast_arrays(*(np.asarray(column, dtype=float) for column in columns)))
    # one row per car (a scalar state is one row), filled column by column:
    # the matrix np.column_stack builds, without broadcasting each column
    matrix = np.empty((shape[0] if shape else 1, len(columns)))
    for j, column in enumerate(columns):
        matrix[:, j] = column
    return matrix


# ---------------------------------------------------------------- data

def model_laps(laps):
    # dry model rows plus the inputs the terms need; position is taken at the
    # start of the lap because the end-of-lap order already shows the stop
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"])
    start_position = laps.groupby(RACE_KEYS + ["driver"])["position"].shift()
    laps = laps.assign(position=start_position.fillna(laps["position"]))
    laps = laps[laps["usable_for_model"] & laps["compound"].isin(DRY_COMPOUNDS)].copy()
    laps["pit_loss_s"] = laps["circuit_pit_lane_s"]
    laps["race_id"] = laps["season"].astype(str) + "-" + laps["round"].astype(str).str.zfill(2)
    return laps.reset_index(drop=True)


def stops_of(laps):
    return laps[laps["pitted_this_lap"]]


def green_stops(laps):
    stops = stops_of(laps)
    return stops[stops["track_status"].eq("green")]


def fit_target_stint_laps(laps, prior_stops=TARGET_PRIOR_STOPS):
    # median tyre life at green-flag stops, per circuit shrunk to the global median
    stops = green_stops(laps)
    overall = stops.groupby("compound")["tyre_life"].median()
    per_circuit = stops.groupby(["circuit", "compound"])["tyre_life"].agg(["median", "size"])
    circuits = {}
    for (circuit, compound), row in per_circuit.iterrows():
        prior = overall[compound]
        shrunk = (row["size"] * row["median"] + prior_stops * prior) / (row["size"] + prior_stops)
        circuits.setdefault(circuit, {})[compound] = round(float(shrunk), 1)
    return {
        "global": {c: round(float(overall[c]), 1) for c in DRY_COMPOUNDS},
        "circuits": circuits,
    }


def target_laps(targets, circuit, compound):
    return targets["circuits"].get(circuit, {}).get(compound, targets["global"][compound])


def add_target_laps(laps, targets, race_offsets=None):
    # race_offsets: race_id -> log race life factor (see race_life_offsets)
    laps = laps.copy()
    laps["target_laps"] = [
        target_laps(targets, circuit, compound)
        for circuit, compound in zip(laps["circuit"], laps["compound"])
    ]
    if race_offsets:
        laps["target_laps"] *= np.exp(laps["race_id"].map(race_offsets).fillna(0.0))
    return laps


# Race tyre life: one factor per race moves every car's green-flag stops
# above or below the circuit target (track, weather and the teams' own
# practice running set it before the start: against a target fitted on the
# other races, the Monza 2023 Medium stops came 13 % late, the 2024 ones 31 %
# early). The hazard is fitted with each training race's factor; a simulated
# race draws its own.

def log_life_ratio(stops, targets):
    target = [target_laps(targets, circuit, compound) for circuit, compound in zip(stops["circuit"], stops["compound"])]
    return np.log(stops["tyre_life"].to_numpy(dtype=float) / np.array(target, dtype=float))


def fit_race_life(laps):
    # sd: spread of a race's mean log(stop life / target) with the target
    # fitted on the other races, less the sampling noise of the mean.
    # noise_var: spread of single stops around their race's mean.
    stops = green_stops(laps)
    rows = []
    for race_id, race in stops.groupby("race_id"):
        if len(race) > 1:
            ratio = log_life_ratio(race, fit_target_stint_laps(stops[stops["race_id"] != race_id]))
            rows.append((ratio.mean(), ratio.var(ddof=1), len(ratio)))
    if len(rows) < 2:
        return {"sd": 0.0, "noise_var": 0.0}
    means, variances, sizes = (np.array(column) for column in zip(*rows))
    race_variance = means.var(ddof=1) - (variances / sizes).mean()
    return {"sd": round(float(np.sqrt(max(race_variance, 0.0))), 3), "noise_var": round(float(variances.mean()), 4)}


def race_life_offsets(laps, targets, race_life):
    # each race's mean log ratio, shrunk toward 0 when it has few stops
    if race_life["sd"] == 0:
        return {}
    stops = green_stops(laps)
    ratio = pd.Series(log_life_ratio(stops, targets), index=stops.index).groupby(stops["race_id"]).agg(["mean", "size"])
    weight = ratio["size"] / (ratio["size"] + race_life["noise_var"] / race_life["sd"] ** 2)
    return (ratio["mean"] * weight).to_dict()


def sample_race_life_factor(model, rng, size=None):
    # multiplier on every target stint of one simulated race
    return np.exp(rng.normal(0.0, model.get("race_life", {}).get("sd", 0.0), size))


def completed_stints(laps):
    # One row per dry-race stint on a dry compound that ended with a strategy
    # stop or at the flag. Left out: stints ended by a retirement, red flag,
    # same-set stop or lap 1-2 damage stop, and stints begun on a red-flag or
    # lap 1-2 change: those sets are stretched to the flag (Monaco 2024 ran
    # 77 laps on one set after a lap-1 red flag the data marks as an early stop).
    keys = RACE_KEYS + ["driver"]
    laps = laps.sort_values(keys + ["lap_number"])
    reset = (laps["red_flag_stop"] | laps["early_stop"]).groupby([laps[k] for k in keys]).shift(fill_value=False)
    laps = laps.assign(neutral=laps["track_status"].isin(["sc", "vsc"]), after_reset=reset.astype(bool))
    laps = laps[laps["stint_number"].notna()]
    by_stint = laps.groupby(keys + ["stint_number"])
    stints = by_stint.tail(1).assign(
        laps=by_stint["lap_number"].transform("size"), neutral_laps=by_stint["neutral"].transform("sum"),
        after_reset=by_stint["after_reset"].transform("first"),
    )
    driver_last = laps.groupby(keys)["lap_number"].transform("max").loc[stints.index]
    at_flag = stints["lap_number"].eq(driver_last) & ~stints["dnf"] & ~stints["pit_in_raw"]
    keep = (
        ((stints["pitted_this_lap"] & ~stints["early_stop"]) | at_flag)
        & ~stints["after_reset"] & ~stints["wet_race"] & stints["compound"].isin(DRY_COMPOUNDS)
    )
    columns = RACE_KEYS + ["circuit", "driver", "stint_number", "compound", "laps", "tyre_life", "neutral_laps"]
    return stints.loc[keep, columns].reset_index(drop=True)


def fit_max_stint_laps(stints, quantile=MAX_STINT_QUANTILE, prior_stints=MAX_STINT_PRIOR_STINTS):
    # high quantile of the set's age at the end of a completed stint, per
    # circuit shrunk toward the all-circuit quantile like the targets above
    overall = stints.groupby("compound")["tyre_life"].quantile(quantile)
    per_circuit = stints.groupby(["circuit", "compound"])["tyre_life"].agg(
        value=lambda life: life.quantile(quantile), size="size")
    circuits = {}
    for (circuit, compound), row in per_circuit.iterrows():
        prior = overall[compound]
        shrunk = (row["size"] * row["value"] + prior_stints * prior) / (row["size"] + prior_stints)
        circuits.setdefault(circuit, {})[compound] = int(round(shrunk))
    return {
        "quantile": quantile,
        "prior_stints": prior_stints,
        "global": {c: int(round(overall[c])) for c in DRY_COMPOUNDS if c in overall},
        "circuits": circuits,
    }


def circuit_max_stint_laps(table, circuit):
    return {c: table["circuits"].get(circuit, {}).get(c, laps) for c, laps in table["global"].items()}


def with_max_stint_limits(model, circuit):
    # the model for one race, with the circuit's per-compound maxima as the
    # forced-stop limit (a stricter scalar event mandate still wins)
    limits = circuit_max_stint_laps(model["max_stint_laps"], circuit)
    mandate = model["constraints"].get("max_stint_laps")
    if isinstance(mandate, (int, float)):
        limits = {c: min(laps, mandate) for c, laps in limits.items()}
    return {**model, "constraints": {**model["constraints"], "max_stint_laps": limits}}


def laps_remaining_bucket(laps_remaining):
    # one value, binned as pd.cut(LAPS_REMAINING_BINS) (right-closed; "nan"
    # outside the bins). Called once per simulated stop: pd.cut was ~8% of a race.
    if laps_remaining > LAPS_REMAINING_BINS[0]:
        for upper, label in zip(LAPS_REMAINING_BINS[1:], LAPS_REMAINING_LABELS):
            if laps_remaining <= upper:
                return label
    return "nan"


def fit_compound_choice(laps):
    # how often each dry compound is fitted, by current compound and laps
    # remaining; one pseudo-stop per cell keeps unseen choices possible
    stops = stops_of(laps)
    stops = stops[stops["next_compound"].isin(DRY_COMPOUNDS)]
    bucket = pd.cut(stops["laps_remaining"], LAPS_REMAINING_BINS, labels=LAPS_REMAINING_LABELS)
    counts = pd.crosstab([stops["compound"], bucket], stops["next_compound"])
    table = {}
    for compound in DRY_COMPOUNDS:
        table[compound] = {}
        for label in LAPS_REMAINING_LABELS:
            row = counts.loc[(compound, label)] if (compound, label) in counts.index else None
            table[compound][label] = {
                c: int(row[c]) + 1 if row is not None and c in row else 1 for c in DRY_COMPOUNDS
            }
    return table


def life_bucket(life):
    return np.digitize(life, LIFE_BUCKETS[1:-1])


def fit_pace_drop_shares(laps):
    # share of laps in each pace-drop level, by life-ratio bucket; a missing
    # value (first clean laps of a stint) counts as no drop
    level = pd.cut(laps["pace_drop_s"].fillna(0), [-np.inf, 0.5, 1.0, np.inf], right=False,
                   labels=list(PACE_DROP_LEVELS))
    shares = pd.crosstab(life_bucket(life_ratio(laps)), level, normalize="index", dropna=False)
    shares = shares.reindex(range(len(LIFE_BUCKETS) - 1)).fillna({"<0.5": 1.0}).fillna(0.0)
    return [[round(float(v), 3) for v in row] for row in shares.to_numpy()]


def sample_pace_drop(life, model, rng):
    shares = np.array(model["pace_drop_shares"])[life_bucket(life)]
    draws = (rng.random((len(shares), 1)) > shares.cumsum(axis=1)).sum(axis=1)
    return np.array(list(PACE_DROP_LEVELS.values()))[np.minimum(draws, len(PACE_DROP_LEVELS) - 1)]


def fit_pit_model(laps, terms=FEATURES, c=REGULARISATION_C, race_life=True):
    targets = fit_target_stint_laps(laps)
    life = fit_race_life(laps) if race_life else {"sd": 0.0, "noise_var": 0.0}
    laps = add_target_laps(laps, targets, race_life_offsets(laps, targets, life))
    # Newton's method to convergence: lbfgs at its default tolerance stopped
    # early on this unscaled design, so a small change in one input moved
    # unrelated coefficients (realism_gaps V13 §1)
    regression = LogisticRegression(C=c, solver="newton-cholesky", tol=1e-10, max_iter=1000)
    regression.fit(design_matrix(laps, terms), laps["pitted_this_lap"].to_numpy())
    return {
        "intercept": round(float(regression.intercept_[0]), 4),
        "coefficients": {t: round(float(w), 4) for t, w in zip(terms, regression.coef_[0])},
        "terms": {t: TERMS[t][0] for t in terms},
        "target_stint_laps": targets,
        "race_life": life,
        "compound_choice": fit_compound_choice(laps),
        "pace_drop_shares": fit_pace_drop_shares(laps),
        "constraints": {"max_stint_laps": None, "min_stops": None},
    }


# ---------------------------------------------------------------- decisions

def pit_probability(features, model, matrix=None):
    # matrix: design_matrix(features, the model's terms) when the caller has it
    terms = list(model["coefficients"])
    weights = np.array([model["coefficients"][t] for t in terms])
    logit = model["intercept"] + (design_matrix(features, terms) if matrix is None else matrix) @ weights
    probability = 1 / (1 + np.exp(-logit))
    return float(probability[0]) if np.ndim(features["tyre_life"]) == 0 else probability


def stops_still_needed(features, model):
    rule = np.where(np.asarray(features["dry_compounds_used"]) < 2, 1, 0)
    min_stops = model["constraints"].get("min_stops")
    if min_stops is not None:
        rule = np.maximum(rule, min_stops - np.asarray(features["stops_so_far"]))
    return rule


def forced_and_blocked_rows(features, model):
    # forced_and_blocked of the simulator's per-lap state (a dict of 1-D
    # arrays, one entry per car), car by car on Python scalars with the same
    # comparisons; None for any other state
    keys = ("laps_remaining", "total_laps", "dry_compounds_used", "tyre_life", "compound")
    if type(features) is not dict or model["constraints"].get("min_stops") is not None:
        return None
    columns = [features.get(key) for key in keys]
    if not all(type(column) is np.ndarray and column.ndim == 1 for column in columns):
        return None
    n = len(columns[0])
    race_laps = features.get("race_laps_remaining")
    max_stint = model["constraints"].get("max_stint_laps")
    if (any(len(column) != n for column in columns) or (race_laps is not None and np.ndim(race_laps) != 0)
            or not (max_stint is None or isinstance(max_stint, dict))):
        return None
    remaining, total, used, life, compound = (column.tolist() for column in columns)
    race_over = (remaining if race_laps is None else [race_laps] * n)
    forced_out, blocked_out = [], []
    for k in range(n):
        lap_number = total[k] - remaining[k]
        blocked = lap_number <= 1 or remaining[k] <= 0
        forced = (1 if used[k] < 2 else 0) >= remaining[k]
        if max_stint is not None:
            worn = life[k] >= max_stint.get(compound[k], np.inf)
            forced = forced or worn
            blocked = blocked and not (worn and lap_number > 1 and not race_over[k] <= 0)
        forced_out.append(forced and not blocked)
        blocked_out.append(blocked)
    return np.array(forced_out, dtype=bool), np.array(blocked_out, dtype=bool)


def forced_and_blocked(features, model):
    rows = forced_and_blocked_rows(features, model)
    if rows is not None:
        return rows
    laps_remaining = np.asarray(features["laps_remaining"])
    lap_number = np.asarray(features["total_laps"]) - laps_remaining
    # no stop on lap 1 (damage aside) or at the flag
    blocked = (lap_number <= 1) | (laps_remaining <= 0)
    # each remaining lap before the last is one chance to stop
    forced = stops_still_needed(features, model) >= laps_remaining
    max_stint = model["constraints"].get("max_stint_laps")
    if isinstance(max_stint, dict):
        compound = np.asarray(features["compound"])
        max_stint = np.reshape([max_stint.get(c, np.inf) for c in compound.ravel()], compound.shape)
    if max_stint is not None:
        worn_out = np.asarray(features["tyre_life"]) >= max_stint
        forced |= worn_out
        # A simulated lapped car's flag lap is a forecast: a leader's late
        # stop can un-lap it, so a worn-out set is changed until the race
        # distance is done, not only until the expected flag.
        race_over = np.asarray(features.get("race_laps_remaining", laps_remaining)) <= 0
        blocked = blocked & ~(worn_out & (lap_number > 1) & ~race_over)
    return forced & ~blocked, blocked


def decide_pit(features, model, rng, uniforms=None, shift=None, probability=None, forced_blocked=None):
    # uniforms: the cars' own U(0, 1) draws for this call, instead of drawing
    # from rng; shift: the strategist's logit shift per car (src.strategist),
    # None = the baseline hazard; probability: pit_probability(features,
    # model), forced_blocked: forced_and_blocked(features, model) when the
    # caller has them
    if probability is None:
        probability = pit_probability(features, model)
    if shift is not None:
        from src.strategist import stopped_probability

        probability = stopped_probability(probability, shift)
    forced, blocked = forced_and_blocked(features, model) if forced_blocked is None else forced_blocked
    draws = rng.random(np.shape(probability)) if uniforms is None else np.reshape(uniforms, np.shape(probability))
    pit = (draws < probability) | forced
    pit &= ~blocked
    return bool(pit) if np.ndim(pit) == 0 else pit


def choose_compound(compound, laps_remaining, dry_compounds_used, model, rng):
    counts = model["compound_choice"][compound][laps_remaining_bucket(laps_remaining)]
    options = [c for c in DRY_COMPOUNDS if dry_compounds_used >= 2 or c != compound]
    weights = np.array([counts[c] for c in options], dtype=float)
    return options[rng.choice(len(options), p=weights / weights.sum())]


def expected_next_compound(compound, laps_remaining, dry_compounds_used, model):
    # the most likely choice of choose_compound, without a draw (ties: the
    # first in DRY_COMPOUNDS); a compound outside the table keeps itself
    counts = model["compound_choice"].get(compound, {}).get(laps_remaining_bucket(laps_remaining))
    if counts is None:
        return compound
    options = [c for c in DRY_COMPOUNDS if dry_compounds_used >= 2 or c != compound]
    return max(options, key=lambda c: counts[c])


def save_model(model, path=MODEL_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(model, file, indent=2)
        file.write("\n")


def load_model(path=MODEL_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------- validation

def tyre_life_only_terms():
    return FEATURE_GROUPS["tyre life"] + FEATURE_GROUPS["compound"]


def cross_validated_predictions(laps, terms=FEATURES, folds=CV_FOLDS):
    # whole races go to either train or test
    predictions = np.zeros(len(laps))
    fold_of = np.zeros(len(laps), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=folds).split(laps, groups=laps["race_id"])):
        model = fit_pit_model(laps.iloc[train], terms)
        test_laps = add_target_laps(laps.iloc[test], model["target_stint_laps"])
        predictions[test] = pit_probability(test_laps, model)
        fold_of[test] = fold
    return predictions, fold_of


def scores(y, p):
    return {"log_loss": log_loss(y, p, labels=[False, True]), "brier": brier_score_loss(y, p)}


def constant_rate_predictions(laps, fold_of):
    y = laps["pitted_this_lap"].to_numpy()
    predictions = np.zeros(len(laps))
    for fold in np.unique(fold_of):
        predictions[fold_of == fold] = y[fold_of != fold].mean()
    return predictions


def calibration_table(y, p, bins=10):
    table = pd.DataFrame({"y": y, "p": p})
    table["decile"] = pd.qcut(table["p"].rank(method="first"), bins, labels=range(1, bins + 1))
    table = table.groupby("decile", observed=True).agg(laps=("y", "size"), predicted=("p", "mean"),
                                                       observed=("y", "mean"))
    table[["predicted", "observed"]] *= 100
    return table.rename(columns={"predicted": "predicted_%", "observed": "observed_%"})


def race_log_likelihoods(laps, model):
    # per race, log P(the race's pit laps), with the race tyre life
    # integrated out over its N(0, sd) prior
    sd = model.get("race_life", {}).get("sd", 0.0)
    nodes, weights = np.polynomial.hermite_e.hermegauss(RACE_LIFE_NODES) if sd > 0 else ([0.0], [1.0])
    log_weights = np.log(np.asarray(weights) / np.sum(weights))
    totals = {}
    for race_id, race in laps.groupby("race_id"):
        race = add_target_laps(race, model["target_stint_laps"])
        y = race["pitted_this_lap"].to_numpy()
        per_node = []
        for node in nodes:
            p = pit_probability(race.assign(target_laps=race["target_laps"] * np.exp(sd * node)), model)
            p = np.clip(p, 1e-12, 1 - 1e-12)
            per_node.append(np.sum(np.where(y, np.log(p), np.log1p(-p))))
        totals[race_id] = np.logaddexp.reduce(log_weights + np.array(per_node))
    return pd.Series(totals)


def race_log_likelihood(laps, model):
    return race_log_likelihoods(laps, model).sum()


def held_out_race_log_loss(laps, fold_of, race_life=True, terms=FEATURES):
    # minus the held-out race log-likelihood per lap; without race life it
    # equals the plain CV log-loss
    total = 0.0
    for fold in np.unique(fold_of):
        model = fit_pit_model(laps[fold_of != fold], terms, race_life=race_life)
        total += race_log_likelihood(laps[fold_of == fold], model)
    return -total / len(laps)


def race_life_comparison(laps, fold_of):
    rows = {}
    for race_life in (False, True):
        row = {f"{CV_FOLDS}-fold": held_out_race_log_loss(laps, fold_of, race_life)}
        for train, test in [(2023, 2024), (2024, 2023)]:
            model = fit_pit_model(laps[laps["season"].eq(train)], race_life=race_life)
            held_out = laps[laps["season"].eq(test)]
            row[f"{train} -> {test}"] = -race_log_likelihood(held_out, model) / len(held_out)
        rows["with race tyre life" if race_life else "without race tyre life"] = row
    return pd.DataFrame(rows).T


def neutral_term_comparison(laps, fold_of, candidates=NEUTRAL_TERM_CANDIDATES):
    # Each SC / VSC term set in place of the chosen one: per-lap CV log-loss
    # (held-out race at u = 0), held-out race log-likelihood per lap (5-fold
    # and each season held out), and the 5-fold race log-likelihood gain over
    # the first set with the standard error of its race-level paired difference
    others = [t for t in FEATURES if t not in FEATURE_GROUPS["safety car"] + FEATURE_GROUPS["vsc"]]
    y = laps["pitted_this_lap"].to_numpy()
    rows, per_race = {}, {}
    for name, neutral_terms in candidates.items():
        terms = others + neutral_terms
        races = []
        for fold in np.unique(fold_of):
            model = fit_pit_model(laps[fold_of != fold], terms)
            races.append(race_log_likelihoods(laps[fold_of == fold], model))
        per_race[name] = pd.concat(races)
        row = {"cv_log_loss": scores(y, cross_validated_predictions(laps, terms)[0])["log_loss"],
               f"race_{CV_FOLDS}-fold": -per_race[name].sum() / len(laps)}
        for train, test in [(2023, 2024), (2024, 2023)]:
            held_out = laps[laps["season"].eq(test)]
            model = fit_pit_model(laps[laps["season"].eq(train)], terms)
            row[f"race_{train}->{test}"] = -race_log_likelihood(held_out, model) / len(held_out)
        gain = per_race[name] - per_race[next(iter(candidates))]
        row["race_gain"] = gain.sum()
        row["race_gain_se"] = gain.std(ddof=1) * np.sqrt(len(gain))
        rows[name] = row
    return pd.DataFrame(rows).T


def stop_gain_splits(laps, fold_of, all_laps=None, contexts=None, fresh=None):
    # [(split, train, test)]: the 5 folds ("5-fold") and each season held
    # out. With all_laps (stop_gain_data.add_stop_gain_state rows of the same
    # races) the stop gain is recomputed with the training laps' compound
    # table, since that table counts the real next compounds of its races.
    seasons = [("2023->2024", 2023, 2024), ("2024->2023", 2024, 2023)]
    masks = [(f"{CV_FOLDS}-fold", fold_of != fold, fold_of == fold) for fold in np.unique(fold_of)]
    masks += [(name, laps["season"].eq(train).to_numpy(), laps["season"].eq(test).to_numpy())
              for name, train, test in seasons]
    splits = []
    for name, train, test in masks:
        rows = laps
        if all_laps is not None:
            from src.stop_gain_data import refresh_stop_gain

            table = {"compound_choice": fit_compound_choice(laps[train])}
            rows = model_laps(refresh_stop_gain(all_laps, table, contexts, fresh))
            assert rows["race_id"].tolist() == laps["race_id"].tolist()
        splits.append((name, rows[train], rows[test]))
    return splits


def stop_gain_term_comparison(laps, fold_of, candidates=STOP_GAIN_CANDIDATES, all_laps=None,
                              draws=SIM_DRAWS, seed=SEED, replay=True, real_reference=False):
    # Each stop-gain term set against the first (the Phase 7c model): per-lap
    # CV log-loss (held-out race at u = 0), held-out race log-likelihood per
    # lap (5-fold and each season held out), the race log-likelihood gain in
    # each split with the standard error of its race-level paired difference,
    # and, with all_laps (stop_gain_data.add_stop_gain_state), the replay
    # check of the 5-fold models (one seed for every set) and the acceptance
    # rule of spec section 7. real_reference: the replay rows are judged
    # against the real data (replay_within_real_noise, V3 spec section 7)
    # instead of against the first set.
    contexts = fresh = None
    if all_laps is not None:
        from src.fresh_tyre import load_fresh_tyre
        from src.stop_gain_data import race_contexts

        contexts, fresh = race_contexts(all_laps), load_fresh_tyre()
    splits = stop_gain_splits(laps, fold_of, all_laps, contexts, fresh)
    names = list(dict.fromkeys(name for name, _, _ in splits))
    sim = simulation_laps(all_laps) if all_laps is not None and replay else None
    rows, per_race, real = {}, {}, None
    for candidate, terms in candidates.items():
        races = {name: [] for name in names}
        y, p, fold_models = [], [], []
        for name, train, test in splits:
            model = fit_pit_model(train, terms)
            races[name].append(race_log_likelihoods(test, model))
            if name == names[0]:
                y.append(test["pitted_this_lap"].to_numpy())
                p.append(pit_probability(add_target_laps(test, model["target_stint_laps"]), model))
                fold_models.append((model, set(test["race_id"])))
        per_race[candidate] = {name: pd.concat(parts) for name, parts in races.items()}
        row = {"terms": len(terms), "cv_log_loss": scores(np.concatenate(y), np.concatenate(p))["log_loss"]}
        for name in names:
            held_out = sum(len(test) for split, _, test in splits if split == name)
            row[f"race_{name}"] = -per_race[candidate][name].sum() / held_out
        reference = per_race[next(iter(candidates))]
        for name in names:
            gain = per_race[candidate][name] - reference[name]
            row[f"gain_{name}"] = gain.sum()
            row[f"gain_{name}_se"] = gain.std(ddof=1) * np.sqrt(len(gain))
        row["likelihood_improves"] = candidate != next(iter(candidates)) and all(
            row[f"gain_{name}"] > 0 for name in names)
        if sim is not None:
            rng = np.random.default_rng(seed)
            parts = [simulate_races(sim, model, held_out, rng, draws, contexts, fresh)
                     for model, held_out in fold_models]
            compared = compare_strategies(*[pd.concat(frames) for frames in zip(*parts)])
            simulated, real = compared["simulated"], compared["real"]
            for replay_row in REPLAY_SHARE_ROWS + REPLAY_FIRST_STOP_ROWS + REPLAY_NEUTRAL_ROWS + [
                    REPLAY_SC_CALL_ROW, "sc_stops_on_sc_lap_2_%", "sc_stops_on_sc_lap_3+_%", "mean_stops"]:
                row[f"replay_{replay_row}"] = simulated[replay_row]
        rows[candidate] = row
        print(f"  {candidate}: done", flush=True)
    table = pd.DataFrame(rows).T
    if sim is not None:
        replay_table = table.filter(like="replay_").rename(columns=lambda c: c.removeprefix("replay_"))
        reference_row = replay_table.iloc[0]
        if real_reference:
            table["replay_within_noise"] = [replay_within_real_noise(replay_table.loc[name], reference_row, real)
                                            for name in table.index]
            table.attrs["real"] = {key: float(value) for key, value in real.items()}
        else:
            table["replay_within_noise"] = [replay_within_noise(replay_table.loc[name], reference_row)
                                            for name in table.index]
        table["accepted"] = table["likelihood_improves"] & table["replay_within_noise"]
    return table


def rejoin_term_comparison(laps, fold_of, candidates=REJOIN_CANDIDATES, all_laps=None, draws=SIM_DRAWS, seed=SEED,
                           replay=True):
    # The V2 protocol for the rejoin-projection terms (V3 Task 3): each set
    # against the V2 model in 5-fold and both cross-season splits, and the
    # replay check judged against the real data (V3 spec section 7). all_laps:
    # stop_gain_data.add_stop_gain_state + rejoin_data.add_rejoin_state rows.
    return stop_gain_term_comparison(laps, fold_of, candidates, all_laps, draws, seed, replay, real_reference=True)


def adopted_rejoin_terms(table, candidates=REJOIN_CANDIDATES):
    return adopted_stop_gain_terms(table, candidates, base=V2_FEATURES)


def sc_gain_term_comparison(laps, fold_of, candidates=SC_GAIN_CANDIDATES, all_laps=None, draws=SIM_DRAWS, seed=SEED,
                            replay=True):
    # The V3 protocol for the SC / VSC call-lap gain shape (V4 Task 2): each
    # set against the V3 model, replay judged against the real data
    return stop_gain_term_comparison(laps, fold_of, candidates, all_laps, draws, seed, replay, real_reference=True)


def chosen_sc_gain_candidate(table, candidates=SC_GAIN_CANDIDATES):
    # V4 spec section 3.2: among the accepted sets (never the reference), the
    # largest 5-fold gain; every accepted set within one SE of it (the best
    # set's SE) ties, and a tie goes to the simplest, the earliest in
    # `candidates`. None when no set is accepted.
    if "accepted" not in table:
        return None
    reference = next(iter(candidates))
    accepted = [name for name in candidates if name != reference and name in table.index
                and bool(table.loc[name, "accepted"])]
    if not accepted:
        return None
    gain, se = f"gain_{CV_FOLDS}-fold", f"gain_{CV_FOLDS}-fold_se"
    best = max(accepted, key=lambda name: float(table.loc[name, gain]))
    floor = float(table.loc[best, gain]) - float(table.loc[best, se])
    return next(name for name in accepted if float(table.loc[name, gain]) >= floor)


def adopted_stop_gain_terms(table, candidates=STOP_GAIN_CANDIDATES, base=PHASE_7C_FEATURES):
    # Spec section 7 is read per feature: a stop-gain term is kept only if
    # the set that adds it alone to the base model (Phase 7c) passes the
    # rule. A multi-term set that passes does not carry terms that fail on
    # their own.
    if "accepted" not in table:
        return []
    kept = []
    for name, terms in candidates.items():
        added = [t for t in terms if t not in base]
        alone = len(added) == 1 and len(terms) == len(base) + 1
        if alone and name in table.index and bool(table.loc[name, "accepted"]):
            kept += added
    return kept


def group_ablation(laps):
    # CV log-loss when each feature group is dropped (positive = group helps)
    full = scores(laps["pitted_this_lap"], cross_validated_predictions(laps)[0])["log_loss"]
    rows = {}
    for group, group_terms in FEATURE_GROUPS.items():
        terms = [t for t in FEATURES if t not in group_terms]
        dropped = scores(laps["pitted_this_lap"], cross_validated_predictions(laps, terms)[0])["log_loss"]
        rows[group] = {"log_loss_without": dropped, "increase_x1000": 1000 * (dropped - full)}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- simulation check

def uses_stop_gain(model):
    return any(term in STOP_GAIN_TERMS for term in model["coefficients"])


def uses_rejoin(model):
    return any(term in REJOIN_TERMS for term in model["coefficients"])


def replay_stop_gain(lap, compound, tyre_life, used, model, context, fresh):
    # the stop gain of the replayed tyres against the real neighbours and gaps
    from src.stop_gain_data import stop_gain_features

    own = {key: getattr(lap, key) for key in (
        "laps_remaining", "gap_ahead", "gap_behind", "ahead_compound", "ahead_tyre_life", "ahead_same_lap",
        "ahead_dry_compounds_used", "behind_compound", "behind_tyre_life", "behind_same_lap",
        "behind_dry_compounds_used", "pace_diff_ahead", "pace_diff_behind", "rejoin_gap_s",
        "green_pit_loss_s", "stop_pit_loss_s")}
    own.update(compound=compound, tyre_life=tyre_life, dry_compounds_used=np.array([len(u) for u in used]))
    return stop_gain_features(own, model, context, fresh)


def simulate_driver(driver_laps, model, rng, draws=SIM_DRAWS, life_factor=1.0, context=None, fresh=None,
                    strategist=None, record=None):
    # Re-run one real driver lap by lap with model decisions. Track status,
    # gaps, position and rival/teammate stops come from the real race; tyre
    # state, stop count and compounds come from the simulation. Pace drop is
    # drawn from its observed spread at the simulated tyre life. life_factor
    # is the race tyre life of each draw (sample_race_life_factor). A model
    # with stop-gain terms gets them from the replayed tyres against the real
    # neighbours (driver_laps from stop_gain_data.add_stop_gain; context: the
    # race's entry of stop_gain_data.race_contexts; fresh: fresh-tyre params).
    # A model with rejoin terms gets them from the real field at the start of
    # the lap and the replayed tyres (rejoin_data.replay_rejoin; driver_laps
    # also from rejoin_data.add_rejoin_state).
    # strategist: the strategist layer's params (src.strategist), applied to
    # every replayed decision (driver_laps also from
    # strategist.add_stay_out_state); it draws nothing. record: a list that
    # gets (lap, base logit, signed term inputs, shift, stopped) per lap.
    first = driver_laps.iloc[0]
    compound = np.full(draws, first["compound"], dtype=object)
    tyre_life = np.full(draws, first["tyre_life"], dtype=float)
    stops = np.zeros(draws, dtype=int)
    used = [{first["compound"]} for _ in range(draws)]
    stop_gain_on = uses_stop_gain(model) or strategist is not None
    rejoin_on = uses_rejoin(model) or strategist is not None
    threat_lag = np.zeros(draws)
    records = []
    for lap in driver_laps.itertuples(index=False):
        targets = np.array([target_laps(model["target_stint_laps"], lap.circuit, c) for c in compound]) * life_factor
        state = {
            "compound": compound, "tyre_life": tyre_life, "target_laps": targets,
            "laps_remaining": lap.laps_remaining, "total_laps": lap.total_laps,
            "track_status": lap.track_status, "neutral_lap_count": lap.neutral_lap_count,
            "behind_pitted_lag1": lap.behind_pitted_lag1, "ahead_pitted_lag1": lap.ahead_pitted_lag1,
            "behind_pitted_lag2": lap.behind_pitted_lag2, "ahead_pitted_lag2": lap.ahead_pitted_lag2,
            "teammate_pitted_last_lap": lap.teammate_pitted_last_lap,
            "gap_behind": lap.gap_behind, "pit_loss_s": lap.circuit_pit_lane_s, "position": lap.position,
            "dry_compounds_used": np.array([len(u) for u in used]), "stops_so_far": stops,
            "pace_drop_s": sample_pace_drop(tyre_life / targets, model, rng),
        }
        if stop_gain_on or rejoin_on:
            gain = replay_stop_gain(lap, compound, tyre_life, used, model, context, fresh)
            state.update(gain, threat_behind_lag1_s=threat_lag)
            threat_lag = gain["undercut_threat_behind_s"]
        if rejoin_on:
            from src.rejoin_data import replay_rejoin

            state.update(replay_rejoin(lap, compound, used, gain, model, context))
        shift = None
        if strategist is not None:
            from src.strategist import in_pit_window, min_stint_of, signed_inputs, strategist_shift

            moves = {**state, "clear_air_later": getattr(lap, "clear_air_later", False)}
            moves["in_pit_window"] = in_pit_window(moves, model, min_stint_of(strategist, lap.circuit, compound))
            shift = strategist_shift(moves, strategist)
            if record is not None:
                p = np.clip(np.broadcast_to(pit_probability(state, model), (draws,)), 1e-12, 1 - 1e-12)
                x = signed_inputs(moves, strategist)
                record.append([lap.lap_number, np.log(p) - np.log1p(-p), x, shift])
        pit = decide_pit(state, model, rng, shift=shift)
        if record is not None and strategist is not None:
            record[-1].append(np.broadcast_to(pit, (draws,)).copy())
        for draw in np.flatnonzero(pit):
            records.append({"draw": draw, "lap": lap.lap_number, "race_fraction": lap.lap_number / lap.race_laps,
                            "compound": compound[draw], "tyre_life": tyre_life[draw],
                            "track_status": lap.track_status, "neutral_lap_count": lap.neutral_lap_count})
            new = choose_compound(compound[draw], lap.laps_remaining, len(used[draw]), model, rng)
            compound[draw] = new
            used[draw].add(new)
        tyre_life = np.where(pit, 1.0, tyre_life + 1)
        stops = stops + pit
    return stops, pd.DataFrame(records)


def simulation_laps(laps):
    # all laps of dry finishers in dry races without a red flag
    races = laps.groupby(RACE_KEYS)
    keep = ~races["wet_race"].transform("any") & ~races["track_status"].transform(lambda s: s.eq("red").any())
    laps = laps[keep & ~laps["dnf"] & laps["compound"].isin(DRY_COMPOUNDS)]
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"])
    by_driver = laps.groupby(RACE_KEYS + ["driver"])
    # a lapped car's race ends at its own last lap, so count laps from there
    last_lap = by_driver["lap_number"].transform("max")
    return laps.assign(
        position=by_driver["position"].shift().fillna(laps["position"]),
        race_laps=laps["total_laps"], total_laps=last_lap, laps_remaining=last_lap - laps["lap_number"],
    )


def simulate_races(all_laps, model, races, rng, draws=SIM_DRAWS, contexts=None, fresh=None):
    sim_counts, sim_stops, real_counts, real_stops = [], [], [], []
    for (season, round_), race in all_laps.groupby(RACE_KEYS):
        if f"{season}-{round_:02d}" not in races:
            continue
        # draw d of every driver shares one race tyre life
        life_factor = sample_race_life_factor(model, rng, draws)
        context = contexts.get((season, round_)) if contexts else None
        for driver, driver_laps in race.groupby("driver"):
            counts, stops = simulate_driver(driver_laps, model, rng, draws, life_factor, context, fresh)
            tag = {"race_id": f"{season}-{round_:02d}", "circuit": race["circuit"].iloc[0], "driver": driver}
            sim_counts.append(pd.DataFrame({**tag, "stops": counts}))
            sim_stops.append(stops.assign(**tag))
            real = driver_laps[driver_laps["pitted_this_lap"]]
            real_counts.append({**tag, "stops": len(real)})
            real_stops.append(pd.DataFrame({**tag, "draw": 0, "lap": real["lap_number"],
                                            "race_fraction": real["lap_number"] / real["race_laps"],
                                            "compound": real["compound"], "tyre_life": real["tyre_life"],
                                            "track_status": real["track_status"],
                                            "neutral_lap_count": real["neutral_lap_count"]}))
    return (pd.concat(sim_counts), pd.concat(sim_stops), pd.DataFrame(real_counts), pd.concat(real_stops))


def first_stop_fraction(stops):
    return stops.sort_values("lap").groupby(["race_id", "driver", "draw"])["race_fraction"].first()


def compare_strategies(sim_counts, sim_stops, real_counts, real_stops):
    rows = {}
    for label, counts, stops in [("simulated", sim_counts, sim_stops), ("real", real_counts, real_stops)]:
        share = counts["stops"].clip(upper=3).value_counts(normalize=True)
        first = first_stop_fraction(stops)
        row = {f"{n}{'+' if n == 3 else ''} stops_%": 100 * share.get(n, 0.0) for n in range(4)}
        row["mean_stops"] = counts["stops"].mean()
        row.update({"first_stop_p25": first.quantile(0.25), "first_stop_median": first.median(),
                    "first_stop_p75": first.quantile(0.75)})
        row["stops_under_sc_%"] = 100 * stops["track_status"].eq("sc").mean()
        row["stops_under_vsc_%"] = 100 * stops["track_status"].eq("vsc").mean()
        # SC stops by SC lap (1 = the call lap)
        sc_lap = stops.loc[stops["track_status"].eq("sc"), "neutral_lap_count"].clip(upper=3)
        for n, name in [(1, "1"), (2, "2"), (3, "3+")]:
            row[f"sc_stops_on_sc_lap_{name}_%"] = 100 * sc_lap.eq(n).mean()
        for compound in DRY_COMPOUNDS:
            row[f"{compound.lower()}_life_at_stop"] = stops.loc[stops["compound"].eq(compound), "tyre_life"].median()
        rows[label] = row
    return pd.DataFrame(rows)


def simulation_check(all_laps, laps, fold_of, rng, draws=SIM_DRAWS, terms=FEATURES, contexts=None, fresh=None):
    # all_laps: with stop_gain_data.add_stop_gain when `terms` has stop-gain terms
    if any(term in STOP_GAIN_TERMS + REJOIN_TERMS for term in terms):
        from src.fresh_tyre import load_fresh_tyre
        from src.stop_gain_data import race_contexts

        contexts = race_contexts(all_laps) if contexts is None else contexts
        fresh = load_fresh_tyre() if fresh is None else fresh
    sim = simulation_laps(all_laps)
    parts = []
    for fold in np.unique(fold_of):
        model = fit_pit_model(laps[fold_of != fold], terms)
        held_out = set(laps.loc[fold_of == fold, "race_id"])
        parts.append(simulate_races(sim, model, held_out, rng, draws, contexts, fresh))
    return [pd.concat(frames) for frames in zip(*parts)]


# replay-check rows of the acceptance rule (spec section 7) and their noise
REPLAY_SHARE_ROWS = ["0 stops_%", "1 stops_%", "2 stops_%", "3+ stops_%"]
REPLAY_FIRST_STOP_ROWS = ["first_stop_p25", "first_stop_median", "first_stop_p75"]
REPLAY_NEUTRAL_ROWS = ["stops_under_sc_%", "stops_under_vsc_%"]
REPLAY_SC_CALL_ROW = "sc_stops_on_sc_lap_1_%"
REPLAY_TOLERANCE = {"share": 3.0, "first_stop": 0.02, "neutral": 1.5}
MIN_SC_CALL_SHARE = 58.0


def replay_within_noise(row, reference):
    # True when the replay check is no worse than the reference model beyond
    # the noise of each row, and the SC call-lap share stays at 58% or more
    checks = [abs(row[r] - reference[r]) <= REPLAY_TOLERANCE["share"] for r in REPLAY_SHARE_ROWS]
    checks += [abs(row[r] - reference[r]) <= REPLAY_TOLERANCE["first_stop"] for r in REPLAY_FIRST_STOP_ROWS]
    checks += [abs(row[r] - reference[r]) <= REPLAY_TOLERANCE["neutral"] for r in REPLAY_NEUTRAL_ROWS]
    checks.append(row[REPLAY_SC_CALL_ROW] >= MIN_SC_CALL_SHARE)
    return bool(all(checks))


def replay_within_real_noise(row, reference, real):
    # V3 spec section 7: the real data is the reference. A row may move
    # toward the real value freely; it fails only if it ends further from the
    # real value than the reference model by more than the row's noise. The
    # SC call-lap share must stay at 58% or more.
    def no_further(rows, tolerance):
        return [abs(row[r] - real[r]) - abs(reference[r] - real[r]) <= tolerance for r in rows]

    checks = no_further(REPLAY_SHARE_ROWS, REPLAY_TOLERANCE["share"])
    checks += no_further(REPLAY_FIRST_STOP_ROWS, REPLAY_TOLERANCE["first_stop"])
    checks += no_further(REPLAY_NEUTRAL_ROWS, REPLAY_TOLERANCE["neutral"])
    checks.append(row[REPLAY_SC_CALL_ROW] >= MIN_SC_CALL_SHARE)
    return bool(all(checks))


def pit_loss_by_status(all_laps):
    # Rough pit loss per stop: in-lap + out-lap minus the field's median time
    # on the same two laps, so the field's own SC slowdown cancels out. The
    # ratio is against the same race's median green-flag loss.
    laps = all_laps[~all_laps["wet_race"]]
    racing = laps[~laps["pitted_this_lap"] & ~laps["pit_out_lap"]]
    field = racing.groupby(RACE_KEYS + ["lap_number"])["lap_time_s"].median()
    keyed = laps.set_index(RACE_KEYS + ["driver", "lap_number"])
    stops = laps[laps["pitted_this_lap"] & laps["usable_for_model"]]
    out = keyed.reindex(list(zip(stops["season"], stops["round"], stops["driver"], stops["lap_number"] + 1)))
    in_keys = list(zip(stops["season"], stops["round"], stops["lap_number"]))
    out_keys = [(season, round_, lap + 1) for season, round_, lap in in_keys]
    loss = (stops["lap_time_s"].to_numpy() + out["lap_time_s"].to_numpy()
            - field.reindex(in_keys).to_numpy() - field.reindex(out_keys).to_numpy())
    same = stops["track_status"].to_numpy() == out["track_status"].to_numpy()
    table = stops[RACE_KEYS].assign(loss=loss, status=np.where(same, stops["track_status"], "mixed")).dropna()
    green = table[table["status"].eq("green")].groupby(RACE_KEYS)["loss"].median()
    table["ratio"] = green.reindex(pd.MultiIndex.from_frame(table[RACE_KEYS])).to_numpy()
    table["ratio"] = table["loss"] / table["ratio"]
    return table.groupby("status").agg(
        stops=("loss", "size"), median_loss_s=("loss", "median"), ratio_to_green=("ratio", "median"),
        ratio_p25=("ratio", lambda r: r.quantile(0.25)), ratio_p75=("ratio", lambda r: r.quantile(0.75)),
    )


# ---------------------------------------------------------------- report

def show(title, table, digits=3):
    print(f"\n### {title}\n")
    print(table.round(digits).to_string())


def stop_gain_report(table):
    columns = {f"race_{name}": f"race {name}" for name in (f"{CV_FOLDS}-fold", "2023->2024", "2024->2023")}
    gains = table.filter(like="gain_")
    show("Stop-gain term sets: held-out race log-likelihood (minus, per lap) and gain over Phase 7c (SE)",
         table[["terms", "cv_log_loss", *columns]].astype(float).rename(columns=columns).join(gains.astype(float)), 5)
    replay = table.filter(like="replay_").drop(columns="replay_within_noise", errors="ignore")
    show("Stop-gain term sets: replay check (held-out races, 5-fold models)",
         replay.astype(float).rename(columns=lambda c: c.removeprefix("replay_")), 3)
    show("Stop-gain term sets: acceptance (spec section 7)",
         table[["likelihood_improves", "replay_within_noise", "accepted"]], 3)
    adopted = adopted_stop_gain_terms(table)
    print(f"\nStop-gain terms that pass on their own: {adopted or 'none'}")


def rejoin_report(table):
    columns = {f"race_{name}": f"race {name}" for name in (f"{CV_FOLDS}-fold", "2023->2024", "2024->2023")}
    gains = table.filter(like="gain_")
    show("Rejoin term sets: held-out race log-likelihood (minus, per lap) and gain over V2 (SE)",
         table[["terms", "cv_log_loss", *columns]].astype(float).rename(columns=columns).join(gains.astype(float)), 5)
    replay = table.filter(like="replay_").drop(columns="replay_within_noise", errors="ignore")
    replay = replay.astype(float).rename(columns=lambda c: c.removeprefix("replay_"))
    if "real" in table.attrs:
        replay.loc["Real"] = pd.Series(table.attrs["real"]).reindex(replay.columns)
    show("Rejoin term sets: replay check (held-out races, 5-fold models)", replay, 3)
    show("Rejoin term sets: acceptance (V3 spec section 7, real-data reference)",
         table[["likelihood_improves", "replay_within_noise", "accepted"]], 3)
    adopted = adopted_rejoin_terms(table)
    print(f"\nRejoin terms that pass on their own: {adopted or 'none'}")


def sc_gain_report(table):
    columns = {f"race_{name}": f"race {name}" for name in (f"{CV_FOLDS}-fold", "2023->2024", "2024->2023")}
    gains = table.filter(like="gain_")
    show("SC call-lap gain shapes: held-out race log-likelihood (minus, per lap) and gain over V3 (SE)",
         table[["terms", "cv_log_loss", *columns]].astype(float).rename(columns=columns).join(gains.astype(float)), 5)
    replay = table.filter(like="replay_").drop(columns="replay_within_noise", errors="ignore")
    replay = replay.astype(float).rename(columns=lambda c: c.removeprefix("replay_"))
    if "real" in table.attrs:
        replay.loc["Real"] = pd.Series(table.attrs["real"]).reindex(replay.columns)
    show("SC call-lap gain shapes: replay check (held-out races, 5-fold models)", replay, 3)
    show("SC call-lap gain shapes: acceptance (V3 spec section 7, real-data reference)",
         table[["likelihood_improves", "replay_within_noise", "accepted"]], 3)
    print(f"\nChosen SC call-lap gain shape: {chosen_sc_gain_candidate(table) or 'none (keep sc_gain)'}")


def comparison_laps():
    # the pit dataset with the stop-gain and rejoin state (as main() builds it)
    from src.rejoin_data import add_rejoin_state
    from src.stop_gain_data import add_stop_gain_state, race_contexts, refresh_stop_gain

    all_laps = pd.read_csv(LAPS_PATH)
    contexts = race_contexts(all_laps)
    state = add_rejoin_state(add_stop_gain_state(all_laps, contexts), contexts)
    all_laps = refresh_stop_gain(state, None, contexts)
    return all_laps, model_laps(all_laps)


def sc_gain_main():
    # only the SC call-lap gain comparison (V4 Task 2); fits nothing to disk
    all_laps, laps = comparison_laps()
    _, fold_of = cross_validated_predictions(laps, V3_FEATURES)
    print(f"Model rows: {len(laps)} laps, {int(laps['pitted_this_lap'].sum())} stops, "
          f"{laps['race_id'].nunique()} races")
    table = sc_gain_term_comparison(laps, fold_of, all_laps=all_laps)
    sc_gain_report(table)
    return table


def main():
    all_laps, laps = comparison_laps()
    y = laps["pitted_this_lap"].to_numpy()
    print(f"Model rows: {len(laps)} laps, {int(y.sum())} stops, {laps['race_id'].nunique()} races")

    model = fit_pit_model(laps)
    model["constraints"]["source"] = "max_stint_laps / min_stops are event mandates; none at Monza 2023-2024"
    model["max_stint_laps"] = fit_max_stint_laps(completed_stints(all_laps))
    save_model(model)
    show("Coefficients (log-odds; odds ratio = exp)", pd.DataFrame({
        "coefficient": model["coefficients"],
        "odds_ratio": {t: np.exp(w) for t, w in model["coefficients"].items()},
    }))
    print(f"intercept {model['intercept']:.3f}")
    monza = model["target_stint_laps"]["circuits"]["Monza"]
    print(f"Target stint laps: global {model['target_stint_laps']['global']}, Monza {monza}")

    p_full, fold_of = cross_validated_predictions(laps)
    p_life, _ = cross_validated_predictions(laps, tyre_life_only_terms())
    p_constant = constant_rate_predictions(laps, fold_of)
    show(f"Grouped {CV_FOLDS}-fold CV by race (held-out races at the circuit target)", pd.DataFrame({
        "constant rate": scores(y, p_constant),
        "tyre life + compound": scores(y, p_life),
        "full model": scores(y, p_full),
    }).T, 5)
    show("Held-out race log-likelihood, race tyre life integrated out (minus, per lap)",
         race_life_comparison(laps, fold_of), 5)
    show("SC / VSC term sets (log-loss per lap; race gain = 5-fold race log-likelihood vs the first set)",
         neutral_term_comparison(laps, fold_of), 5)
    stop_gain_report(stop_gain_term_comparison(laps, fold_of, all_laps=all_laps))
    rejoin_report(rejoin_term_comparison(laps, fold_of, all_laps=all_laps))
    show("Calibration (CV predictions, deciles)", calibration_table(y, p_full), 2)
    show("Feature group ablation (CV log-loss without the group)", group_ablation(laps), 4)

    rng = np.random.default_rng(SEED)
    sim_counts, sim_stops, real_counts, real_stops = simulation_check(all_laps, laps, fold_of, rng)
    show(f"Simulation check, held-out races ({SIM_DRAWS} draws per driver)",
         compare_strategies(sim_counts, sim_stops, real_counts, real_stops), 2)
    for race_id, name in [("2023-14", "Monza 2023"), ("2024-16", "Monza 2024")]:
        parts = [frame[frame["race_id"].eq(race_id)] for frame in (sim_counts, sim_stops, real_counts, real_stops)]
        if len(parts[2]):
            show(f"Simulation check, {name}", compare_strategies(*parts), 2)

    show("Pit loss by track status (field-relative, all dry races)", pit_loss_by_status(all_laps), 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and check the pit decision model.")
    parser.add_argument("--sc-gain", action="store_true",
                        help="run only the SC call-lap gain comparison (V4); writes no model file")
    if parser.parse_args().sc_gain:
        sc_gain_main()
    else:
        main()
