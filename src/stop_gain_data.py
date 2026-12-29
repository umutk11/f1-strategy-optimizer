"""Stop-gain features of the pit dataset (src.stop_gain on real races).

For every lap row (the decision at the end of lap N) the state is the one at
the start of lap N:

- neighbours: the cars directly ahead / behind in the start-of-lap order of
  lap N (pit_data.add_gaps). Only same-lap cars count: a car ahead that
  started lap N at least one of my lap times earlier has lapped me, a car
  behind that far back is a lap down (ahead_/behind_same_lap = False, so
  stop_gain gives 0). The lap time used is my own previous lap, else the
  field's median on that lap;
- pace: a fit per race on its clean-air laps (overtake_data.fit_race_pace),
  as the simulator and overtake_data do. It stands in for what a team knows
  from practice; it uses the race's own laps (spec section 7), but no future
  gap, position or decision. The fit only predicts laps; its parts (driver,
  compound offset, degradation) are what the stop gain needs, so a compound
  run by one driver only is left out (its offset is that driver's), and a
  race whose design is still rank-deficient (Melbourne 2023: after the red
  flags tyre age moves with the lap number) gets no pace, i.e. no stop gain;
- pit loss: green_pit_loss_s = circuit_pit_lane_s (the value the pit model
  already uses), stop_pit_loss_s = that times the SC / VSC factor of the lap
  (pit_decision.pit_loss_by_status, stored in config/safety_car_model.json);
- new compounds: pit_decision.expected_next_compound (deterministic; the
  real next compound would be a lookahead);
- rejoin_gap_s: from the start-of-lap times and the stop's loss, the gap to
  the last car behind that I would rejoin behind (NaN = clear track).
  Lapped cars further back on the road are left out.
"""

import numpy as np
import pandas as pd

from src.circuit_features import load_circuit_features
from src.fresh_tyre import load_fresh_tyre
from src.overtake_data import (
    MIN_COMPOUND_CLEAN_LAPS,
    MIN_DRIVER_CLEAN_LAPS,
    RACE_KEYS,
    clean_air_laps,
    fit_race_pace,
)
from src.overtake_model import FOLLOW_PARAMS, circuit_follow_params, load_overtake_model
from src.pit_decision import expected_next_compound, fit_compound_choice, model_laps
from src.safety_car import load_safety_car_model
from src.stop_gain import stop_gain

STOP_GAIN_COLUMNS = ["undercut_margin_ahead_s", "undercut_threat_behind_s", "overcut_value_s",
                     "neutralised_gain_s", "rejoin_cost_s"]
# the undercut threat of the car behind one lap earlier, for the cover term
THREAT_LAG_COLUMN = "threat_behind_lag1_s"
NEIGHBOUR_COLUMNS = ["compound", "tyre_life", "dry_compounds_used"]
NO_PACE = {"pace": {"compound": {}, "degradation": {}}, "driver": {}, "follow": FOLLOW_PARAMS}


# ---------------------------------------------------------------- per race

def identified_laps(clean):
    # one race's clean laps on compounds run by two drivers or more, or None
    # when the pace parts are still not identified (same design as
    # overtake_data.fit_race_pace)
    drivers_on = clean.groupby("compound")["driver"].nunique()
    clean = clean[clean["compound"].isin(drivers_on[drivers_on >= 2].index)]
    drivers = clean["driver"].value_counts()
    drivers = sorted(drivers[drivers >= MIN_DRIVER_CLEAN_LAPS].index)
    compounds = clean["compound"].value_counts()
    compounds = sorted(compounds[compounds >= MIN_COMPOUND_CLEAN_LAPS].index)
    used = clean[clean["driver"].isin(drivers) & clean["compound"].isin(compounds)]
    if used.empty:
        return None
    columns = [used["driver"].eq(d) for d in drivers]
    columns += [used["compound"].eq(c) for c in compounds[1:]]
    columns += [used["compound"].eq(c) * used["tyre_life"] for c in compounds]
    columns.append(used["lap_number"])
    design = np.column_stack(columns).astype(float)
    return clean if np.linalg.matrix_rank(design) == design.shape[1] else None


def race_contexts(laps):
    # {(season, round): {"pace", "driver", "follow"}}: the per-race pace fit
    # on clean-air laps and the circuit's following parameters
    clean = clean_air_laps(laps)
    follow_model = load_overtake_model()["follow"]
    circuit_features = load_circuit_features()
    contexts = {}
    for (season, round_), race in laps.groupby(RACE_KEYS):
        race_clean = identified_laps(clean[clean["season"].eq(season) & clean["round"].eq(round_)])
        fit = None if race_clean is None else fit_race_pace(race_clean)
        follow = circuit_follow_params(follow_model, race["circuit"].iloc[0], season, circuit_features)
        if fit is None:
            contexts[(season, round_)] = {**NO_PACE, "follow": follow}
            continue
        contexts[(season, round_)] = {
            "pace": {"compound": fit["compound"], "degradation": fit["degradation"]},
            "driver": fit["driver"], "follow": follow,
        }
    return contexts


# ---------------------------------------------------------------- start-of-lap state

def rejoin_gaps(start_s, pit_loss_s):
    # start_s: start-of-lap times of one lap's cars, sorted; a car stopping
    # rejoins pit_loss_s later, behind the last car that started less than
    # that after it. Returns the gap to that car, NaN when none is in reach.
    start_s = np.asarray(start_s, dtype=float)
    target = start_s + np.asarray(pit_loss_s, dtype=float)
    last = np.searchsorted(start_s, target, side="left") - 1
    reach = last > np.arange(len(start_s))
    return np.where(reach, target - start_s[np.clip(last, 0, None)], np.nan)


def start_times(group):
    # each car's start-of-lap time against the first car of the lap, by
    # walking the car_behind chain from the cars with nobody ahead
    behind = dict(zip(group["driver"], group["car_behind"]))
    gap = dict(zip(group["driver"], group["gap_behind"]))
    times = {}
    for head in group.loc[group["car_ahead"].isna(), "driver"]:
        t, driver = 0.0, head
        while isinstance(driver, str) and driver not in times:
            times[driver] = t
            step = gap.get(driver)
            t += step if step is not None and np.isfinite(step) else np.inf
            driver = behind.get(driver)
    return group["driver"].map(times).fillna(np.inf).to_numpy(dtype=float)


def add_rejoin_gap(laps):
    gaps = pd.Series(np.nan, index=laps.index)
    for _, group in laps.groupby(RACE_KEYS + ["lap_number"]):
        start = start_times(group)
        order = np.argsort(start, kind="stable")
        known = np.isfinite(start[order])
        values = np.full(len(group), np.nan)
        values[known] = rejoin_gaps(start[order][known], group["stop_pit_loss_s"].to_numpy()[order][known])
        gaps.loc[group.index[order]] = values
    laps["rejoin_gap_s"] = gaps.where(laps["lap_number"].gt(1))
    return laps


def lap_reference(laps):
    # my previous lap's time, else the field's median on that lap
    by_driver = laps.groupby(RACE_KEYS + ["driver"])
    previous = by_driver["lap_time_s"].shift().where(by_driver["lap_number"].diff().eq(1))
    field = laps.groupby(RACE_KEYS + ["lap_number"])["lap_time_s"].transform("median")
    field_previous = laps.assign(field=field).groupby(RACE_KEYS + ["driver"])["field"].shift()
    return previous.fillna(field_previous).fillna(np.inf)


def add_neighbours(laps):
    indexed = laps.set_index(RACE_KEYS + ["driver", "lap_number"])[NEIGHBOUR_COLUMNS]
    reference = lap_reference(laps)
    for side in ("ahead", "behind"):
        keys = pd.MultiIndex.from_arrays([laps["season"], laps["round"], laps[f"car_{side}"], laps["lap_number"]])
        values = indexed.reindex(keys).to_numpy()
        for i, column in enumerate(NEIGHBOUR_COLUMNS):
            laps[f"{side}_{column}"] = values[:, i]
        gap = laps[f"gap_{side}"]
        laps[f"{side}_same_lap"] = laps[f"car_{side}"].notna() & gap.notna() & (gap < reference)
    for column in ("tyre_life", "dry_compounds_used"):
        for side in ("ahead", "behind"):
            laps[f"{side}_{column}"] = laps[f"{side}_{column}"].astype(float)
    return laps


def add_pit_loss(laps, loss_factors):
    factor = laps["track_status"].map(loss_factors).fillna(1.0)
    laps["green_pit_loss_s"] = laps["circuit_pit_lane_s"].astype(float)
    laps["stop_pit_loss_s"] = laps["green_pit_loss_s"] * factor
    return laps


def add_pace_diffs(laps, contexts):
    for side in ("ahead", "behind"):
        diff = pd.Series(0.0, index=laps.index)
        for key, race in laps.groupby(RACE_KEYS):
            drivers = contexts.get(key, NO_PACE)["driver"]
            mine = race["driver"].map(drivers)
            theirs = race[f"car_{side}"].map(drivers)
            diff.loc[race.index] = (theirs - mine).fillna(0.0)
        laps[f"pace_diff_{side}"] = diff
    return laps


# ---------------------------------------------------------------- stop gain

def expected_compounds(compound, laps_remaining, dry_compounds_used, model, cache=None):
    # expected_next_compound per car (cached: few distinct inputs); cache: a
    # dict kept by the caller across calls with the same model
    cache = {} if cache is None else cache
    shapes = (np.shape(compound), np.shape(laps_remaining), np.shape(dry_compounds_used))
    shape = shapes[0] if shapes[0] == shapes[1] == shapes[2] else np.broadcast_shapes(*shapes)

    def flat(values, dtype=None):
        # the values broadcast to shape as a list of Python scalars (np.broadcast_to
        # only when needed); the same keys and comparisons, without numpy's per-item cost
        values = np.asarray(values, dtype=dtype)
        return (values if values.shape == shape else np.broadcast_to(values, shape)).ravel().tolist()

    values = []
    for c, n, u in zip(flat(compound, object), flat(laps_remaining), flat(dry_compounds_used)):
        key = (c, n, u if u == u else None)
        value = cache.get(key, cache)
        if value is cache:
            value = cache[key] = expected_next_compound(c, n, u if u == u else 1, model) if isinstance(c, str) else c
        values.append(value)
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out.reshape(shape)


def stop_gain_state(own, model):
    # own: start-of-lap state (dict of arrays/scalars or a DataFrame) with
    # the stop_gain keys, pit loss as stop_pit_loss_s (pit_loss_s stays the
    # green value the pit model uses), and the dry compounds used by the car
    # and its neighbours; adds the expected new compounds
    state = {
        key: (own[key].to_numpy() if isinstance(own, pd.DataFrame) else own[key])
        for key in ("compound", "tyre_life", "laps_remaining", "gap_ahead", "gap_behind",
                    "ahead_compound", "ahead_tyre_life", "ahead_same_lap",
                    "behind_compound", "behind_tyre_life", "behind_same_lap",
                    "pace_diff_ahead", "pace_diff_behind", "rejoin_gap_s", "green_pit_loss_s")
    }
    state["pit_loss_s"] = own["stop_pit_loss_s"].to_numpy() if isinstance(own, pd.DataFrame) else own["stop_pit_loss_s"]
    laps_remaining = state["laps_remaining"]
    for side in ("", "ahead_", "behind_"):
        used = own[f"{side}dry_compounds_used"]
        used = used.to_numpy() if isinstance(used, pd.Series) else used
        state[f"{side}new_compound"] = expected_compounds(state[f"{side}compound"], laps_remaining, used, model)
    return state


def stop_gain_features(own, model, context, fresh=None):
    # the five stop_gain values for cars of one race (context: race_contexts)
    return stop_gain(stop_gain_state(own, model), context["pace"], fresh, context["follow"])


def add_threat_lag(laps):
    by_driver = laps.groupby(RACE_KEYS + ["driver"])
    previous = by_driver["undercut_threat_behind_s"].shift().where(by_driver["lap_number"].diff().eq(1))
    laps[THREAT_LAG_COLUMN] = previous.fillna(0.0)
    return laps


def add_stop_gain_state(laps, contexts, loss_factors=None):
    # the start-of-lap state the stop gain reads (no model needed)
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"]).copy()
    loss_factors = load_safety_car_model()["pit_loss_factor"] if loss_factors is None else loss_factors
    laps = add_neighbours(laps)
    laps = add_pit_loss(laps, loss_factors)
    laps = add_pace_diffs(laps, contexts)
    return add_rejoin_gap(laps)


def add_stop_gain(laps, model=None, contexts=None, fresh=None, loss_factors=None):
    """The pit dataset with the start-of-lap neighbour state and the stop gain.

    model: a dict with the compound table (compound_choice) used for the
    expected new compounds; default: fitted on the model rows of `laps`.
    contexts: race_contexts(laps) by default. fresh: fresh_tyre params
    (default config/fresh_tyre.json). loss_factors: {"sc": x, "vsc": y}
    (default: the pit_loss_by_status ratios in config/safety_car_model.json).
    """
    contexts = race_contexts(laps) if contexts is None else contexts
    return refresh_stop_gain(add_stop_gain_state(laps, contexts, loss_factors), model, contexts, fresh)


def refresh_stop_gain(laps, model=None, contexts=None, fresh=None):
    # the stop gain of laps that have the state (add_stop_gain_state), for
    # one compound table: a held-out race is scored with its training
    # folds' table, since the table counts the real next compounds
    if model is None:
        model = {"compound_choice": fit_compound_choice(model_laps(laps))}
    contexts = race_contexts(laps) if contexts is None else contexts
    fresh = load_fresh_tyre() if fresh is None else fresh
    laps = laps.copy()
    laps["new_compound"] = None
    values = {column: pd.Series(0.0, index=laps.index) for column in STOP_GAIN_COLUMNS}
    for key, race in laps.groupby(RACE_KEYS):
        state = stop_gain_state(race, model)
        laps.loc[race.index, "new_compound"] = state["new_compound"]
        result = stop_gain(state, contexts.get(key, NO_PACE)["pace"], fresh, contexts.get(key, NO_PACE)["follow"])
        for column in STOP_GAIN_COLUMNS:
            values[column].loc[race.index] = result[column]
    for column in STOP_GAIN_COLUMNS:
        laps[column] = values[column]
    laps = add_threat_lag(laps)
    # the rejoin-projection features follow the same compound table
    # (rejoin_data.add_rejoin_state rows only)
    from src.rejoin_data import COST_COLUMNS, add_rejoin_features

    if set(COST_COLUMNS.values()) <= set(laps.columns):
        laps = add_rejoin_features(laps, contexts)
    return laps
