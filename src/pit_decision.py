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
SEED = 0


# ---------------------------------------------------------------- features
# Every term reads a "state": a dict for one car or a DataFrame for many.
# All inputs are known when the call is made at the end of the lap.

def life_ratio(s):
    return np.asarray(s["tyre_life"], dtype=float) / np.asarray(s["target_laps"], dtype=float)


def is_status(s, status, first, last=np.inf):
    count = np.asarray(s["neutral_lap_count"])
    return (np.asarray(s["track_status"]) == status) & (count >= first) & (count <= last)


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
    "sc_first_2_laps": ("SC lap 1 or 2", lambda s: is_status(s, "sc", 1, 2)),
    "sc_first_2_laps_x_life": ("SC lap 1-2 x min(life, 1.5)",
                               lambda s: is_status(s, "sc", 1, 2) * np.minimum(life_ratio(s), 1.5)),
    "sc_later": ("SC lap 3+", lambda s: is_status(s, "sc", 3)),
    "vsc_first_2_laps": ("VSC lap 1 or 2", lambda s: is_status(s, "vsc", 1, 2)),
    "vsc_first_2_laps_x_life": ("VSC lap 1-2 x min(life, 1.5)",
                                lambda s: is_status(s, "vsc", 1, 2) * np.minimum(life_ratio(s), 1.5)),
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
}

# term groups, kept or dropped together during selection
FEATURE_GROUPS = {
    "tyre life": ["life", "life_over_0.5", "life_over_1"],
    "compound": ["soft", "hard"],
    "race end": ["can_finish", "final_laps"],
    "safety car": ["sc_first_2_laps", "sc_first_2_laps_x_life", "sc_later"],
    "vsc": ["vsc_first_2_laps", "vsc_first_2_laps_x_life"],
    "rival pitted": ["behind_pitted_lag1", "ahead_pitted_lag1", "rival_pitted_lag2"],
    "teammate": ["teammate_pitted_last_lap"],
    "free stop": ["free_stop"],
    "pace drop": ["pace_drop_0.5_1", "pace_drop_1+"],
    "stops so far": ["stops_so_far"],
}
FEATURES = [term for terms in FEATURE_GROUPS.values() for term in terms]


def design_matrix(state, terms=FEATURES):
    columns = [np.asarray(TERMS[term][1](state), dtype=float) for term in terms]
    return np.column_stack(np.broadcast_arrays(*columns))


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


def fit_target_stint_laps(laps, prior_stops=TARGET_PRIOR_STOPS):
    # median tyre life at green-flag stops, per circuit shrunk to the global median
    stops = stops_of(laps)
    stops = stops[stops["track_status"].eq("green")]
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


def add_target_laps(laps, targets):
    laps = laps.copy()
    laps["target_laps"] = [
        target_laps(targets, circuit, compound)
        for circuit, compound in zip(laps["circuit"], laps["compound"])
    ]
    return laps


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
    return str(pd.cut([laps_remaining], LAPS_REMAINING_BINS, labels=LAPS_REMAINING_LABELS)[0])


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


def fit_pit_model(laps, terms=FEATURES, c=REGULARISATION_C):
    targets = fit_target_stint_laps(laps)
    laps = add_target_laps(laps, targets)
    regression = LogisticRegression(C=c, max_iter=2000)
    regression.fit(design_matrix(laps, terms), laps["pitted_this_lap"].to_numpy())
    return {
        "intercept": round(float(regression.intercept_[0]), 4),
        "coefficients": {t: round(float(w), 4) for t, w in zip(terms, regression.coef_[0])},
        "terms": {t: TERMS[t][0] for t in terms},
        "target_stint_laps": targets,
        "compound_choice": fit_compound_choice(laps),
        "pace_drop_shares": fit_pace_drop_shares(laps),
        "constraints": {"max_stint_laps": None, "min_stops": None},
    }


# ---------------------------------------------------------------- decisions

def pit_probability(features, model):
    terms = list(model["coefficients"])
    weights = np.array([model["coefficients"][t] for t in terms])
    logit = model["intercept"] + design_matrix(features, terms) @ weights
    probability = 1 / (1 + np.exp(-logit))
    return float(probability[0]) if np.ndim(features["tyre_life"]) == 0 else probability


def stops_still_needed(features, model):
    rule = np.where(np.asarray(features["dry_compounds_used"]) < 2, 1, 0)
    min_stops = model["constraints"].get("min_stops")
    if min_stops is not None:
        rule = np.maximum(rule, min_stops - np.asarray(features["stops_so_far"]))
    return rule


def forced_and_blocked(features, model):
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
        forced |= np.asarray(features["tyre_life"]) >= max_stint
    return forced & ~blocked, blocked


def decide_pit(features, model, rng):
    probability = pit_probability(features, model)
    forced, blocked = forced_and_blocked(features, model)
    pit = (rng.random(np.shape(probability)) < probability) | forced
    pit &= ~blocked
    return bool(pit) if np.ndim(pit) == 0 else pit


def choose_compound(compound, laps_remaining, dry_compounds_used, model, rng):
    counts = model["compound_choice"][compound][laps_remaining_bucket(laps_remaining)]
    options = [c for c in DRY_COMPOUNDS if dry_compounds_used >= 2 or c != compound]
    weights = np.array([counts[c] for c in options], dtype=float)
    return options[rng.choice(len(options), p=weights / weights.sum())]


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

def simulate_driver(driver_laps, model, rng, draws=SIM_DRAWS):
    # Re-run one real driver lap by lap with model decisions. Track status,
    # gaps, position and rival/teammate stops come from the real race; tyre
    # state, stop count and compounds come from the simulation. Pace drop is
    # drawn from its observed spread at the simulated tyre life.
    first = driver_laps.iloc[0]
    compound = np.full(draws, first["compound"], dtype=object)
    tyre_life = np.full(draws, first["tyre_life"], dtype=float)
    stops = np.zeros(draws, dtype=int)
    used = [{first["compound"]} for _ in range(draws)]
    records = []
    for lap in driver_laps.itertuples(index=False):
        targets = np.array([target_laps(model["target_stint_laps"], lap.circuit, c) for c in compound])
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
        pit = decide_pit(state, model, rng)
        for draw in np.flatnonzero(pit):
            records.append({"draw": draw, "lap": lap.lap_number, "race_fraction": lap.lap_number / lap.race_laps,
                            "compound": compound[draw], "tyre_life": tyre_life[draw],
                            "track_status": lap.track_status})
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


def simulate_races(all_laps, model, races, rng, draws=SIM_DRAWS):
    sim_counts, sim_stops, real_counts, real_stops = [], [], [], []
    for (season, round_), race in all_laps.groupby(RACE_KEYS):
        if f"{season}-{round_:02d}" not in races:
            continue
        for driver, driver_laps in race.groupby("driver"):
            counts, stops = simulate_driver(driver_laps, model, rng, draws)
            tag = {"race_id": f"{season}-{round_:02d}", "circuit": race["circuit"].iloc[0], "driver": driver}
            sim_counts.append(pd.DataFrame({**tag, "stops": counts}))
            sim_stops.append(stops.assign(**tag))
            real = driver_laps[driver_laps["pitted_this_lap"]]
            real_counts.append({**tag, "stops": len(real)})
            real_stops.append(pd.DataFrame({**tag, "draw": 0, "lap": real["lap_number"],
                                            "race_fraction": real["lap_number"] / real["race_laps"],
                                            "compound": real["compound"], "tyre_life": real["tyre_life"],
                                            "track_status": real["track_status"]}))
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
        for compound in DRY_COMPOUNDS:
            row[f"{compound.lower()}_life_at_stop"] = stops.loc[stops["compound"].eq(compound), "tyre_life"].median()
        rows[label] = row
    return pd.DataFrame(rows)


def simulation_check(all_laps, laps, fold_of, rng, draws=SIM_DRAWS):
    sim = simulation_laps(all_laps)
    parts = []
    for fold in np.unique(fold_of):
        model = fit_pit_model(laps[fold_of != fold])
        held_out = set(laps.loc[fold_of == fold, "race_id"])
        parts.append(simulate_races(sim, model, held_out, rng, draws))
    return [pd.concat(frames) for frames in zip(*parts)]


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


def main():
    all_laps = pd.read_csv(LAPS_PATH)
    laps = model_laps(all_laps)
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
    show(f"Grouped {CV_FOLDS}-fold CV by race", pd.DataFrame({
        "constant rate": scores(y, p_constant),
        "tyre life + compound": scores(y, p_life),
        "full model": scores(y, p_full),
    }).T, 5)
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
    main()
