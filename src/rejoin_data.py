"""Rejoin-projection features of the pit dataset (src.rejoin on real races).

For every lap row (the decision at the end of lap N) the projection reads
the start-of-lap state of lap N only, as the stop gain does
(src.stop_gain_data):

- the field: every car's start-of-lap time of lap N (stop_gain_data.start_times
  on the gap chain). A car is on the lead lap when it started lap N less than
  the field's median previous lap after the leader. A car on its out-lap
  (pit_out_lap) is in the pit lane. Lap 1 starts from the grid: no gaps, no
  projection (the features are 0 / False there, and a lap-1 stop is blocked);
- pace: the per-race clean-air fit of stop_gain_data.race_contexts. A car's
  expected lap over the horizon is driver + compound offset + degradation x
  (tyre_life + 3), the middle of the horizon (laps N+2 .. N+4; the out-lap
  N+1 holds the pit loss); a stopping car's is driver + new compound offset +
  degradation x 3 + its mean fresh-tyre delta on set laps 2 .. 4. A race
  without an identified fit (NO_PACE) has equal pace for every car. An
  unknown driver gets the median driver, an unknown compound the mean of the
  known ones;
- pit loss: stop_pit_loss_s (the SC / VSC factor of the lap);
- neutral laps in the horizon: on an SC / VSC lap, the expected number of
  horizon laps still neutral, from the fitted duration distribution
  (config/safety_car_model.json) given the period has lasted
  neutral_lap_count laps; 0 on a green lap;
- following and passing: the circuit's follow params (race_contexts) and its
  overtake factor (overtake_model.circuit_overtake_factor).

The new compound is the expected one of the pit model's compound table, so
it depends on the training races (pit_decision.stop_gain_splits). The
traffic cost is therefore stored per dry compound (rejoin_traffic_cost_<C>_s)
and picked by new_compound in add_rejoin_features, which also needs the stop
gain (undercut_projected_ahead).
"""

import numpy as np
import pandas as pd

from src.fresh_tyre import fresh_tyre_delta, load_fresh_tyre
from src.overtake_model import REJOIN_FOLLOW_LAPS, circuit_overtake_factor
from src.pit_data import DRY_COMPOUNDS
from src.rejoin import HORIZON_LAPS, default_overtake_model, project_rejoin
from src.safety_car import load_safety_car_model
from src.stop_gain import compound_index
from src.stop_gain_data import NO_PACE, RACE_KEYS, expected_compounds, lap_reference, start_times

REJOIN_COLUMNS = ["rejoin_positions_lost", "rejoin_traffic_cost_s", "rejoin_drs_train", "rejoin_clear_air",
                  "undercut_projected_ahead"]
COST_COLUMNS = {compound: f"rejoin_traffic_cost_{compound}_s" for compound in DRY_COMPOUNDS}
# the horizon's middle lap, counted from the start of lap N (the out-lap is N+1)
HORIZON_MIDDLE = 1 + (HORIZON_LAPS + 1) / 2


# ---------------------------------------------------------------- inputs

def expected_neutral_laps(status, count, durations, horizon=HORIZON_LAPS):
    # Expected horizon laps (N+2 .. N+1+horizon) still neutral, given the
    # period has covered `count` laps so far (count 1 = the call lap); a
    # period of D laps neutralises counts 1 .. D. Rounded to whole laps.
    status, count = np.asarray(status, dtype=object), np.asarray(count, dtype=float)
    out = np.zeros(status.shape)
    for kind in ("sc", "vsc"):
        laps = np.asarray(durations[kind]["laps"], dtype=float)
        p = np.asarray(durations[kind]["p"], dtype=float)
        p = p / p.sum()
        rows = status == kind
        for k in np.unique(count[rows]):
            alive = p[laps >= k].sum()
            expected = sum(p[laps >= k + j].sum() for j in range(2, horizon + 2)) / alive if alive > 0 else 0.0
            out[rows & (count == k)] = expected
    return np.rint(out).astype(int)


def pace_parts(context):
    pace = context.get("pace", NO_PACE["pace"])
    compounds = sorted(set(pace["compound"]) & set(pace["degradation"]))
    offset = {c: pace["compound"][c] for c in compounds}
    degradation = {c: pace["degradation"][c] for c in compounds}
    drivers = context.get("driver", {})
    base = float(np.median(list(drivers.values()))) if drivers else 0.0
    return offset, degradation, drivers, base


def compound_lap(compounds, ages, offset, degradation):
    # offset + degradation x age; an unknown compound gets the mean of the known ones
    compounds = np.asarray(compounds, dtype=object)
    ages = np.asarray(ages, dtype=float)
    if not offset:
        return np.zeros(len(compounds))
    known = np.array([c in offset for c in compounds], dtype=bool)
    mean = np.mean([[offset[c] + degradation[c] * a for c in offset] for a in ages], axis=1) if len(ages) else []
    values = [offset[c] + degradation[c] * a if k else m for c, a, k, m in zip(compounds, ages, known, mean)]
    return np.asarray(values, dtype=float)


def set_lap_delta(fresh, compound):
    # a new set's mean fresh-tyre delta over the horizon (set laps 2 .. HORIZON_LAPS + 1)
    return float(np.mean([fresh_tyre_delta(fresh, compound, n) for n in range(2, HORIZON_LAPS + 2)]))


def new_set_lap(compound, offset, degradation, fresh):
    # a new set's mean lap over the horizon; its mean age is HORIZON_MIDDLE
    return float(compound_lap([compound], [HORIZON_MIDDLE], offset, degradation)[0] + set_lap_delta(fresh, compound))


def field_rejoining(rows):
    # the field cars within REJOIN_FOLLOW_LAPS after their own out-lap on the
    # horizon's middle lap: laps since the out-lap is stint_lap - 1 in a stint
    # after the first (as in docs/traffic_calibration.md), HORIZON_MIDDLE
    # laps later. Known at the start of the lap.
    if "stint_lap" not in rows or "stint_number" not in rows:
        return np.zeros(len(rows), dtype=bool)
    since = rows["stint_lap"].to_numpy(dtype=float) - 1 + HORIZON_MIDDLE
    later_stint = rows["stint_number"].to_numpy(dtype=float) > 1
    return later_stint & (since >= 1) & (since <= REJOIN_FOLLOW_LAPS)


# ---------------------------------------------------------------- per lap

def lap_projection(group, context, durations, fresh, overtake, overtake_factor):
    """The projection of every car of one race lap stopping now.

    group: the rows of one (race, lap), with the stop-gain state columns.
    Returns a DataFrame on group.index: rejoin_positions_lost,
    rejoin_drs_train, rejoin_clear_air and one traffic cost per dry compound.
    """
    out = pd.DataFrame({"rejoin_positions_lost": 0.0, "rejoin_drs_train": False, "rejoin_clear_air": False,
                        **{column: 0.0 for column in COST_COLUMNS.values()}}, index=group.index)
    start = start_times(group)
    finite = np.isfinite(start)
    if group["lap_number"].iloc[0] <= 1 or finite.sum() == 0:
        return out
    order = np.flatnonzero(finite)[np.argsort(start[finite], kind="stable")]
    rows = group.iloc[order]
    start = start[order] - start[order].min()
    offset, degradation, drivers, base = pace_parts(context)
    driver = rows["driver"].map(drivers).fillna(base).to_numpy(dtype=float)
    expected = driver + compound_lap(rows["compound"], rows["tyre_life"].to_numpy(dtype=float) + HORIZON_MIDDLE,
                                     offset, degradation)
    # a car without a known set (missing compound or tyre life) runs at the field's median pace
    known = np.isfinite(expected)
    expected = np.where(known, expected, np.median(expected[known]) if known.any() else 0.0)
    reference = np.nanmedian(rows["lap_reference"].to_numpy(dtype=float))
    on_lead_lap = start < reference if np.isfinite(reference) else np.ones(len(rows), dtype=bool)
    in_pit = rows["pit_out_lap"].fillna(False).astype(bool).to_numpy() if "pit_out_lap" in rows else np.zeros(
        len(rows), dtype=bool)
    n = len(rows)
    rejoining = field_rejoining(rows)
    cars = np.tile(np.arange(n), len(DRY_COMPOUNDS))
    new_lap = np.concatenate([driver + new_set_lap(c, offset, degradation, fresh) for c in DRY_COMPOUNDS])
    neutral = expected_neutral_laps(rows["track_status"], rows["neutral_lap_count"], durations)
    result = project_rejoin(
        order_start_s=start, expected_lap_s=expected, on_lead_lap=on_lead_lap, in_pit=in_pit, stopping=cars,
        pit_loss_s=np.tile(rows["stop_pit_loss_s"].to_numpy(dtype=float), len(DRY_COMPOUNDS)), new_lap_s=new_lap,
        neutral_laps=np.tile(neutral, len(DRY_COMPOUNDS)), follow=context["follow"], drs_enabled=True,
        overtake=overtake, overtake_factor=overtake_factor, rejoining=rejoining)
    index = rows.index
    out.loc[index, "rejoin_positions_lost"] = result["positions_lost"][:n].astype(float)
    out.loc[index, "rejoin_drs_train"] = result["drs_train_ahead"][:n]
    out.loc[index, "rejoin_clear_air"] = result["clear_air"][:n]
    for i, compound in enumerate(DRY_COMPOUNDS):
        out.loc[index, COST_COLUMNS[compound]] = result["traffic_cost_s"][i * n:(i + 1) * n]
    return out


def add_rejoin_state(laps, contexts, durations=None, fresh=None, overtake=None):
    """The projection columns of every lap row (needs add_stop_gain_state).

    Model-free: the traffic cost is stored per dry compound; add_rejoin_features
    picks it by the expected new compound.
    """
    durations = load_safety_car_model()["duration"] if durations is None else durations
    fresh = load_fresh_tyre() if fresh is None else fresh
    overtake = default_overtake_model() if overtake is None else overtake
    laps = laps.copy()
    laps["lap_reference"] = lap_reference(laps)
    parts = []
    for key, race in laps.groupby(RACE_KEYS):
        context = {**NO_PACE, **contexts.get(key, {})}
        factor = circuit_overtake_factor(overtake, race["circuit"].iloc[0])
        for _, group in race.groupby("lap_number"):
            parts.append(lap_projection(group, context, durations, fresh, overtake, factor))
    projected = pd.concat(parts) if parts else pd.DataFrame(index=laps.index)
    for column in projected:
        laps[column] = projected[column].reindex(laps.index)
    return laps.drop(columns="lap_reference")


# ---------------------------------------------------------------- model features

def ahead_known(compound, ahead_compound, gap_ahead, ahead_same_lap, laps_remaining, pace):
    # the rows where stop_gain gives an undercut margin against the car ahead
    compounds = sorted(set(pace["compound"]) & set(pace["degradation"]))
    n = int(np.prod(np.broadcast_shapes(np.shape(compound), np.shape(ahead_compound), np.shape(gap_ahead))))
    same = np.broadcast_to(np.asarray(ahead_same_lap, dtype=object) == True, (n,))  # noqa: E712
    return ((compound_index(compound, compounds, n) >= 0) & (compound_index(ahead_compound, compounds, n) >= 0)
            & np.isfinite(np.broadcast_to(np.asarray(gap_ahead, dtype=float), (n,)))
            & np.isfinite(np.broadcast_to(np.asarray(laps_remaining, dtype=float), (n,))) & same)


def picked_cost(costs, new_compound):
    # costs: {compound: array}; the cost of each row's new compound (0 if not dry)
    new_compound = np.asarray(new_compound, dtype=object)
    out = np.zeros(new_compound.shape)
    for compound, values in costs.items():
        out = np.where(new_compound == compound, values, out)
    return out


def projected_ahead(margin_s, rejoin_cost_s, traffic_cost_s, known):
    # stop_gain's undercut margin with its one-car rejoin cost replaced by the
    # projection's traffic cost: > 0 means I come out ahead of the car ahead
    # after its stop next lap
    margin = np.asarray(margin_s, dtype=float) + np.asarray(rejoin_cost_s, dtype=float) - traffic_cost_s
    return np.asarray(known, dtype=bool) & (margin > 0)


def add_rejoin_features(laps, contexts):
    """The model columns (REJOIN_COLUMNS) from add_rejoin_state and the stop gain."""
    laps = laps.copy()
    costs = {c: laps[column].to_numpy(dtype=float) for c, column in COST_COLUMNS.items()}
    laps["rejoin_traffic_cost_s"] = picked_cost(costs, laps["new_compound"].to_numpy())
    ahead = pd.Series(False, index=laps.index)
    for key, race in laps.groupby(RACE_KEYS):
        pace = contexts.get(key, NO_PACE)["pace"]
        known = ahead_known(race["compound"].to_numpy(), race["ahead_compound"].to_numpy(),
                            race["gap_ahead"].to_numpy(), race["ahead_same_lap"].to_numpy(),
                            race["laps_remaining"].to_numpy(), pace)
        ahead.loc[race.index] = projected_ahead(race["undercut_margin_ahead_s"], race["rejoin_cost_s"],
                                                race["rejoin_traffic_cost_s"], known)
    laps["undercut_projected_ahead"] = ahead.astype(bool)
    return laps


def replay_rejoin(lap, compound, used, gain, model, context):
    # the model columns of one replayed lap: the field state is the real one,
    # the new compound and the stop gain come from the replayed tyres
    new = expected_compounds(compound, lap.laps_remaining, np.array([len(u) for u in used]), model)
    cost = picked_cost({c: getattr(lap, column) for c, column in COST_COLUMNS.items()}, new)
    known = ahead_known(compound, lap.ahead_compound, lap.gap_ahead, lap.ahead_same_lap, lap.laps_remaining,
                        (context or NO_PACE)["pace"])
    return {
        "rejoin_positions_lost": lap.rejoin_positions_lost, "rejoin_drs_train": lap.rejoin_drs_train,
        "rejoin_clear_air": lap.rejoin_clear_air, "rejoin_traffic_cost_s": cost,
        "undercut_projected_ahead": projected_ahead(gain["undercut_margin_ahead_s"], gain["rejoin_cost_s"], cost,
                                                    known),
    }
