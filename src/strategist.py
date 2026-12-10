"""Strategist layer for every deciding car (V3 track position, Task 4; approach B).

On top of the baseline pit hazard (src.pit_decision, which already holds the
adopted rejoin terms), each deciding car's stop probability gets a logit
shift from four plays:

- undercut_attempt (+): stopping now is projected to put the car ahead of the
  car directly ahead after that car's stop next lap. Input: the stop gain's
  undercut margin with its one-car rejoin cost replaced by the projected
  traffic cost (rejoin_data.projected_ahead), capped;
- cover (+): the car behind stopped last lap and, on that lap, its undercut
  threat on me was positive. Input: the threat (s), capped;
- stay_out (-): the overcut pays (the car ahead stops now, I stay out a lap
  and come out ahead) and a later stop (1..STAY_OUT_LAPS laps) still rejoins
  in clear air. Input: the overcut value (s), capped;
- traffic (-): stop now vs stay out k laps (k <= STAY_OUT_LAPS). The stop now
  rejoins in traffic and a later one in clear air: the input is the
  traffic cost now (lowers the probability). The stop now rejoins in clear
  air and every later one in traffic (the gap closes): the input is the
  traffic cost now minus the mean cost of a blocked rejoin (< 0, raises it).

shift = strength x sum(sign x weight x input), 0 outside the pit window:
green lap (no SC / VSC / red), the stop is neither blocked nor forced
(pit_decision.forced_and_blocked), the set has run at least the circuit's
minimum stint (strategy_generator.fit_min_stint_laps, stored in the config)
and more than STAY_OUT_LAPS laps are left (with fewer, "stay out k laps and
then stop" is not an option and the stop gain's stop-next-lap scenarios
have no full horizon).
Strength 0 or no config = off. Deterministic: no random draws.

The baseline hazard's rejoin terms already price the level of the traffic
cost, positions lost and clear air of a stop now, so the strategist only
sees the multi-lap comparisons (now vs later, now vs the car ahead's stop)
and the cover threat, and its weights are fitted on top of that baseline.

Later rejoins (stay out k laps) are not projected again: they are derived
from the stop-now projection's inputs by moving every car k expected laps on
(later_clear_air). Each car keeps its expected lap at the horizon's middle,
nobody else stops, nobody passes and there is no SC: an approximation that
costs one small array operation per lap.

Calibration (fit_strategist): simulated method of moments on the 37-race
held-out replay (pit_decision.simulate_driver with the 5-fold baseline
models, real gaps and real neighbour states). The replay is run once with
the layer at weight 0 (the proposal) and every lap's base probability and
term inputs are recorded; the moments at other weights come from
likelihood-ratio (importance) weights of the replayed paths, which is exact
in expectation because the layer only changes the per-lap stop probability.
The fitted weights are then checked by a direct replay. Targets (data, same
races and drivers): cover rate and base rate by gap bin, undercut and
overcut attempts per driver-race by gap bin (src.reaction_stats
definitions), first-stop quantiles and stop-count shares. Interaction
outcomes (success rates) are not fitted; Monza is not a target.

Shipped on only if the direct replay passes the anti-goal (spec section 7)
and the fold fits bring the held-out races' moments closer to the data than
the layer off; otherwise the fitted weights are saved with strength 0 (off).

Run: python -m src.strategist (replay, fit, fold report, direct replay; about
20-30 min).
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.overtake_model import MAX_ATTACK_GAP_S
from src.pit_data import DRY_COMPOUNDS, EARLY_STOP_MAX_LAP, LAPS_PATH, PROJECT_ROOT
from src.reaction_stats import COVER_MAX_GAP_S, GAP_BINS, GAP_BIN_LABELS, PIT_CYCLE_LAPS

STRATEGIST_PATH = PROJECT_ROOT / "config" / "strategist.json"
STRATEGIST_TERMS = ("undercut_attempt", "cover", "stay_out", "traffic")
# + raises the stop probability, - lowers it (for a positive input)
SIGNS = {"undercut_attempt": 1.0, "cover": 1.0, "stay_out": -1.0, "traffic": -1.0}
# the "stay out k laps" options (spec section 4: k <= 3)
STAY_OUT_LAPS = 3
# nobody on the road within this gap ahead at the rejoin (rejoin.project_rejoin's clear_air)
CLEAR_AIR_S = MAX_ATTACK_GAP_S
NEUTRAL_STATUS = ("sc", "vsc", "red")
# term inputs are capped at this quantile of their positive values in the model rows
CAP_QUANTILE = 0.9
# fit: upper bound of each weight (logit per input unit) and the folds' seed
MAX_WEIGHT = 3.0
SAMPLE_DRAWS = 100
SEED = 0


# ---------------------------------------------------------------- config

def load_strategist(path=STRATEGIST_PATH):
    # the fitted layer, or None without a config file; strength 0 = off (is_on)
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


def save_strategist(params, path=STRATEGIST_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)
        file.write("\n")


def is_on(params):
    return params is not None and float(params.get("strength", 0.0)) > 0 and any(
        float(params["weights"].get(term, 0.0)) != 0 for term in STRATEGIST_TERMS)


def with_strength(params, strength):
    return {**params, "strength": float(strength)}


def with_weights(params, weights):
    return {**params, "weights": {term: float(w) for term, w in zip(STRATEGIST_TERMS, weights)}}


def circuit_min_stint(params, circuit):
    # {compound: laps}: the circuit's minimum stint (global value for an unknown circuit)
    table = params.get("min_stint_laps")
    if not table:
        return {}
    return {c: table["circuits"].get(circuit, {}).get(c, laps) for c, laps in table["global"].items()}


def min_stint_of(params, circuit, compounds):
    limits = circuit_min_stint(params, circuit)
    return np.array([limits.get(c, 0) for c in np.ravel(np.asarray(compounds, dtype=object))], dtype=float)


# ---------------------------------------------------------------- inputs

def later_clear_air(order_start_s, expected_lap_s, stopping, pit_loss_s, laps=STAY_OUT_LAPS):
    """(stopping cars, laps) bool: clear air at the rejoin of a stop k laps later.

    The stop-now projection's inputs moved k = 1..laps expected laps on:
    every car crosses the line at start + k x expected lap, the stopping car
    rejoins pit_loss_s after its own. Clear: no other car within CLEAR_AIR_S
    ahead of that point (project_rejoin's clear_air at k = 0).
    """
    start = np.asarray(order_start_s, dtype=float)
    expected = np.asarray(expected_lap_s, dtype=float)
    cars = np.asarray(stopping, dtype=int).reshape(-1)
    loss = np.asarray(pit_loss_s, dtype=float).reshape(-1)
    others = np.arange(len(start))[None, :] != cars[:, None]
    clear = np.zeros((len(cars), laps), dtype=bool)
    for k in range(1, laps + 1):
        line = start + k * expected
        behind_by = line[cars][:, None] + loss[:, None] - line[None, :]
        clear[:, k - 1] = ~(others & (behind_by > 0) & (behind_by <= CLEAR_AIR_S)).any(axis=1)
    return clear


def add_stay_out_state(laps, contexts):
    """clear_air_later per lap row: a stop 1..STAY_OUT_LAPS laps later rejoins in clear air.

    Start-of-lap state of lap N only, as rejoin_data.lap_projection builds it
    (start times from the gap chain, expected laps at the horizon's middle,
    stop_pit_loss_s). Needs the stop-gain state columns. Lap 1: False.
    """
    from src.rejoin_data import HORIZON_MIDDLE, compound_lap, pace_parts
    from src.stop_gain_data import NO_PACE, RACE_KEYS, start_times

    out = pd.Series(False, index=laps.index)
    for key, race in laps.groupby(RACE_KEYS):
        context = {**NO_PACE, **contexts.get(key, {})}
        offset, degradation, drivers, base = pace_parts(context)
        for _, group in race.groupby("lap_number"):
            start = start_times(group)
            finite = np.isfinite(start)
            if group["lap_number"].iloc[0] <= 1 or finite.sum() < 2:
                continue
            order = np.flatnonzero(finite)[np.argsort(start[finite], kind="stable")]
            rows = group.iloc[order]
            driver = rows["driver"].map(drivers).fillna(base).to_numpy(dtype=float)
            expected = driver + compound_lap(rows["compound"], rows["tyre_life"].to_numpy(dtype=float)
                                             + HORIZON_MIDDLE, offset, degradation)
            known = np.isfinite(expected)
            expected = np.where(known, expected, np.median(expected[known]) if known.any() else 0.0)
            clear = later_clear_air(start[order] - start[order].min(), expected, np.arange(len(rows)),
                                    rows["stop_pit_loss_s"].to_numpy(dtype=float))
            out.loc[rows.index] = clear.any(axis=1)
    laps = laps.copy()
    laps["clear_air_later"] = out.astype(bool)
    return laps


def _values(features, key, n, dtype=float):
    return np.broadcast_to(np.asarray(features[key], dtype=dtype), (n,))


def term_inputs(features, params):
    """{term: input per car} (see the module docstring); caps from params["caps"]."""
    n = len(np.atleast_1d(features["in_pit_window"]))
    caps = params["caps"]
    projected = _values(features, "undercut_projected_ahead", n, bool)
    margin = (_values(features, "undercut_margin_ahead_s", n) + _values(features, "rejoin_cost_s", n)
              - _values(features, "rejoin_traffic_cost_s", n))
    behind = _values(features, "behind_pitted_lag1", n, bool)
    threat = _values(features, "threat_behind_lag1_s", n)
    clear_now = _values(features, "rejoin_clear_air", n, bool)
    clear_later = _values(features, "clear_air_later", n, bool)
    overcut = _values(features, "overcut_value_s", n)
    cost = _values(features, "rejoin_traffic_cost_s", n)
    avoidable = ~clear_now & clear_later
    closing = clear_now & ~clear_later
    traffic = np.where(avoidable, np.clip(cost, 0.0, caps["traffic"]),
                       np.where(closing, np.clip(cost - params["blocked_cost_s"], -caps["traffic"], 0.0), 0.0))
    return {
        "undercut_attempt": np.where(projected, np.clip(margin, 0.0, caps["undercut_attempt"]), 0.0),
        "cover": np.where(behind, np.clip(threat, 0.0, caps["cover"]), 0.0),
        "stay_out": np.where(clear_later, np.clip(overcut, 0.0, caps["stay_out"]), 0.0),
        "traffic": traffic,
    }


def in_pit_window(features, model, min_stint):
    """Bool per car: the strategist may move this stop (module docstring)."""
    from src.pit_decision import forced_and_blocked

    forced, blocked = forced_and_blocked(features, model)
    n = int(np.size(np.asarray(features["tyre_life"])))
    status = np.broadcast_to(np.asarray(features["track_status"], dtype=object), (n,))
    green = ~np.isin(status, NEUTRAL_STATUS)
    life = np.broadcast_to(np.asarray(features["tyre_life"], dtype=float), (n,))
    left = np.broadcast_to(np.asarray(features["laps_remaining"], dtype=float), (n,)) > STAY_OUT_LAPS
    open_ = ~np.broadcast_to(forced, (n,)) & ~np.broadcast_to(blocked, (n,))
    return open_ & green & left & (life >= np.broadcast_to(min_stint, (n,)))


def signed_inputs(features, params):
    # (cars, terms): sign x input, 0 outside the pit window
    window = np.atleast_1d(np.asarray(features["in_pit_window"], dtype=bool))
    inputs = term_inputs(features, params)
    x = np.column_stack([SIGNS[t] * inputs[t] for t in STRATEGIST_TERMS])
    return np.where(window[:, None], x, 0.0)


def strategist_shift(features, params):
    """Logit shift per deciding car; exactly 0 outside the pit window or with the layer off."""
    n = len(np.atleast_1d(features["in_pit_window"]))
    if not is_on(params):
        return np.zeros(n)
    weights = np.array([float(params["weights"].get(t, 0.0)) for t in STRATEGIST_TERMS])
    shift = float(params["strength"]) * (signed_inputs(features, params) @ weights)
    return np.where(np.atleast_1d(np.asarray(features["in_pit_window"], dtype=bool)), shift, 0.0)


def stopped_probability(base_p, shift):
    """The base stop probability moved by a logit shift; exactly base_p where the shift is 0."""
    p = np.asarray(base_p, dtype=float)
    s = np.broadcast_to(np.asarray(shift, dtype=float), np.broadcast_shapes(p.shape, np.shape(shift)))
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    moved = 1 / (1 + np.exp(-(np.log(clipped) - np.log1p(-clipped) + s)))
    out = np.where(s == 0, p, moved)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- reaction moments of replayed paths

COVER_LABELS = [label for label, low in zip(GAP_BIN_LABELS, GAP_BINS) if low < COVER_MAX_GAP_S]
SHARE_STATS = ["stops_0", "stops_1", "stops_2", "stops_3+"]
STOP_STATS = ["stops", "stops_sc", "stops_vsc", "sc_stops_call"]
COVER_STATS = [f"{kind}_{label}" for kind in ("cover_opp", "cover_hit", "base_opp", "base_hit")
               for label in COVER_LABELS]
CYCLE_STATS = [f"{kind}_{label}" for kind in ("undercut", "overcut") for label in GAP_BIN_LABELS]
PATH_STATS = SHARE_STATS + ["first_stop"] + STOP_STATS + COVER_STATS + CYCLE_STATS


def bin_index(gap, labels_edges=GAP_BINS):
    if gap is None or not np.isfinite(gap) or gap < labels_edges[0] or gap >= labels_edges[-1]:
        return -1
    return int(np.searchsorted(labels_edges, gap, side="right")) - 1


def cover_bin(gap):
    # reaction_stats.cover_gap_label: a gap of exactly COVER_MAX_GAP_S is in the last cover bin
    if gap is None or not np.isfinite(gap) or not 0.0 <= gap <= COVER_MAX_GAP_S:
        return -1
    return min(bin_index(gap), len(COVER_LABELS) - 1) if gap < GAP_BINS[-1] else len(COVER_LABELS) - 1


@dataclass
class RaceReactions:
    # per driver of one real race: the reaction opportunities that do not
    # depend on that driver's own stops (reaction_stats definitions)
    race_laps: int
    status: dict          # (driver, lap) -> track status of that car's lap
    neutral_count: dict   # (driver, lap) -> neutral_lap_count
    cover: dict           # driver -> array (lap, bin, behind stopped at lap)
    undercut: dict        # driver -> array (lap, bin, other's stop lap S)
    overcut: dict         # driver -> array (lap, bin, other's next stop after lap, last clear lap, last row lap)


def race_reactions(race):
    """RaceReactions of one race from its real rows (every car, reaction_stats layout)."""
    race = race.sort_values(["driver", "lap_number"])
    laps = race["lap_number"].astype(int).to_numpy()
    drivers = race["driver"].to_numpy()
    rows = {(d, n): r for d, n, r in zip(drivers, laps, race[["car_ahead", "gap_ahead", "car_behind", "gap_behind",
                                                                "position"]].itertuples(index=False))}
    pitted = race["pitted_this_lap"].fillna(False).astype(bool).to_numpy()
    stops = {}
    for d, n in zip(drivers[pitted], laps[pitted]):
        stops.setdefault(d, []).append(int(n))
    bad = race["track_status"].astype(str).str.lower().isin(NEUTRAL_STATUS).to_numpy()
    bad |= race["wet_lap"].fillna(False).astype(bool).to_numpy()
    excluded = set(laps[bad])
    last_lap = int(laps.max())
    # clear_until[L]: the last lap M with laps L..M all clear (L - 1 if L is excluded)
    clear_until = {}
    following = last_lap
    for lap in range(last_lap, 0, -1):
        following = lap - 1 if lap in excluded else following
        clear_until[lap] = following

    def clear(first, last):
        return first >= 1 and clear_until.get(first, first - 1) >= last

    def stopped(driver, first, last):
        return any(first <= n <= last for n in stops.get(driver, ()))

    def next_stop(driver, after):
        return next((n for n in sorted(stops.get(driver, ())) if n > after), None)

    def has_position(driver, lap):
        row = rows.get((driver, lap))
        return row is not None and pd.notna(row[4])

    placed = race[race["position"].notna()]
    last_position = placed.groupby("driver")["lap_number"].max().astype(int).to_dict()
    cover, undercut, overcut = {}, {}, {}
    for (car, lap), (ahead, gap_ahead, behind, gap_behind, _) in rows.items():
        if lap <= EARLY_STOP_MAX_LAP:
            continue
        # cover: car is C, the car ahead (D) is the one that may answer
        if isinstance(ahead, str):
            b = cover_bin(gap_ahead)
            if b >= 0 and (ahead, lap + 2) in rows and clear(lap, lap + 2):
                cover.setdefault(ahead, []).append((lap, b, float(stopped(car, lap, lap))))
        # undercut: car is A (stops at lap first), the car ahead B stops 1-3 laps later
        if isinstance(ahead, str):
            b = bin_index(gap_ahead)
            second = next_stop(ahead, lap - 1)
            if (b >= 0 and second is not None and lap + PIT_CYCLE_LAPS[0] <= second <= lap + PIT_CYCLE_LAPS[-1]
                    and clear(lap, second + 1) and has_position(car, second + 1) and has_position(ahead, second + 1)):
                undercut.setdefault(car, []).append((lap, b, second))
        # overcut: car is B (stops first at lap, real), the car behind A stays out
        if isinstance(behind, str) and stopped(car, lap, lap):
            b = bin_index(gap_behind)
            if b >= 0:
                later = next_stop(car, lap)
                overcut.setdefault(behind, []).append(
                    (lap, b, later if later is not None else 10 ** 6, clear_until.get(lap, lap - 1),
                     last_position.get(car, 0)))
    status = dict(zip(zip(drivers, laps), race["track_status"].astype(str).str.lower()))
    count = dict(zip(zip(drivers, laps), race["neutral_lap_count"]))
    as_array = {name: {d: np.asarray(v, dtype=float) for d, v in table.items()}
                for name, table in (("cover", cover), ("undercut", undercut), ("overcut", overcut))}
    return RaceReactions(int(race["total_laps"].max()), status, count, **as_array)


def path_stats(reactions, driver, stop_laps, last_lap):
    """Per path (row): PATH_STATS of one driver's replayed (or real) stops.

    stop_laps: list (one per path) of the stop laps. last_lap: the driver's
    last lap (its rows end there).
    """
    paths = len(stop_laps)
    size = last_lap + PIT_CYCLE_LAPS[-1] + 3
    matrix = np.zeros((paths, size + 1), dtype=bool)
    for i, laps in enumerate(stop_laps):
        matrix[i, [int(n) for n in laps if 0 <= n <= size]] = True
    cumulative = np.concatenate([np.zeros((paths, 1), dtype=int), np.cumsum(matrix, axis=1)], axis=1)

    def stopped(first, last):
        # (paths, k): any stop in first..last (arrays of laps)
        first, last = np.clip(first, 0, size), np.clip(last, -1, size)
        return (cumulative[:, last + 1] - cumulative[:, first]) > 0

    out = np.zeros((paths, len(PATH_STATS)))
    column = {name: i for i, name in enumerate(PATH_STATS)}
    counts = matrix.sum(axis=1)
    for k in range(4):
        out[:, column[SHARE_STATS[k]]] = (np.minimum(counts, 3) == k)
    first = np.where(counts > 0, matrix.argmax(axis=1), 0)
    out[:, column["first_stop"]] = np.where(counts > 0, first / reactions.race_laps, np.nan)
    out[:, column["stops"]] = counts
    for lap in range(size + 1):
        if not matrix[:, lap].any():
            continue
        status = reactions.status.get((driver, lap))
        call = status == "sc" and reactions.neutral_count.get((driver, lap)) == 1
        out[:, column["stops_sc"]] += matrix[:, lap] * (status == "sc")
        out[:, column["stops_vsc"]] += matrix[:, lap] * (status == "vsc")
        out[:, column["sc_stops_call"]] += matrix[:, lap] * call

    pairs = reactions.cover.get(driver)
    if pairs is not None and len(pairs):
        lap, b, behind = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2] > 0
        open_ = ~stopped(lap - 2, lap)
        hit = stopped(lap + 1, lap + 2) & open_
        for i, label in enumerate(COVER_LABELS):
            for kind, chosen in (("cover", behind), ("base", ~behind)):
                mask = chosen & (b == i)
                out[:, column[f"{kind}_opp_{label}"]] = open_[:, mask].sum(axis=1)
                out[:, column[f"{kind}_hit_{label}"]] = hit[:, mask].sum(axis=1)
    pairs = reactions.undercut.get(driver)
    if pairs is not None and len(pairs):
        lap, b, second = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2].astype(int)
        attempt = matrix[:, np.clip(lap, 0, size)] & ~stopped(lap + 1, second)
        for i, label in enumerate(GAP_BIN_LABELS):
            out[:, column[f"undercut_{label}"]] = attempt[:, b == i].sum(axis=1)
    pairs = reactions.overcut.get(driver)
    if pairs is not None and len(pairs):
        # the driver's first stop from each lap on
        next_stop = np.full((paths, size + 2), 10 ** 6)
        for n in range(size, -1, -1):
            next_stop[:, n] = np.where(matrix[:, n], n, next_stop[:, n + 1])
        lap, b = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
        other_next, clear_last, other_last = pairs[:, 2], pairs[:, 3], pairs[:, 4]
        second = next_stop[:, np.clip(lap, 0, size + 1)]
        attempt = ((second >= lap + PIT_CYCLE_LAPS[0]) & (second <= lap + PIT_CYCLE_LAPS[-1]) & (other_next > second)
                   & (clear_last >= second + 1) & (second + 1 <= last_lap) & (other_last >= second + 1))
        for i, label in enumerate(GAP_BIN_LABELS):
            out[:, column[f"overcut_{label}"]] = attempt[:, b == i].sum(axis=1)
    return out


# ---------------------------------------------------------------- moments

def moment_names():
    names = [f"cover_{label}" for label in COVER_LABELS] + [f"cover_base_{label}" for label in COVER_LABELS]
    names += [f"undercut_{label}" for label in GAP_BIN_LABELS] + [f"overcut_{label}" for label in GAP_BIN_LABELS]
    names += ["first_stop_p25", "first_stop_median", "first_stop_p75", "stops_1", "stops_2", "stops_3+"]
    return names


FIT_MOMENTS = moment_names()


def weighted_quantile(values, weights, q):
    keep = np.isfinite(values) & (weights > 0)
    values, weights = values[keep], weights[keep]
    if not len(values):
        return np.nan
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    # with equal weights this is pandas' linear quantile
    position = (np.cumsum(weights) - weights) / max(weights.sum() - weights[-1], 1e-300) if len(values) > 1 else [0.0]
    return float(np.interp(q, position, values))


def moments(stats, weights=None):
    """Fit moments (FIT_MOMENTS) and anti-goal rows of paths (stats: DataFrame of PATH_STATS)."""
    w = np.ones(len(stats)) if weights is None else np.asarray(weights, dtype=float)

    def total(name):
        return float(w @ stats[name].to_numpy(dtype=float))

    def ratio(num, den):
        d = total(den) if isinstance(den, str) else den
        return total(num) / d if d > 0 else np.nan

    paths = w.sum()
    out = {}
    for label in COVER_LABELS:
        out[f"cover_{label}"] = ratio(f"cover_hit_{label}", f"cover_opp_{label}")
        out[f"cover_base_{label}"] = ratio(f"base_hit_{label}", f"base_opp_{label}")
    for kind in ("undercut", "overcut"):
        for label in GAP_BIN_LABELS:
            out[f"{kind}_{label}"] = 100 * ratio(f"{kind}_{label}", paths)
    first = stats["first_stop"].to_numpy(dtype=float)
    for name, q in (("first_stop_p25", 0.25), ("first_stop_median", 0.5), ("first_stop_p75", 0.75)):
        out[name] = weighted_quantile(first, w, q)
    for k, name in enumerate(SHARE_STATS):
        out[f"stops_{name.removeprefix('stops_')}"] = ratio(name, paths)
    # all-gap cover rates and the replay-check rows (pit_decision.compare_strategies)
    out["cover_all"] = ratio_all(stats, w, "cover_hit", "cover_opp")
    out["cover_base_all"] = ratio_all(stats, w, "base_hit", "base_opp")
    for k, name in enumerate(SHARE_STATS):
        out[f"{k}{'+' if k == 3 else ''} stops_%"] = 100 * ratio(name, paths)
    out["stops_under_sc_%"] = 100 * ratio("stops_sc", "stops")
    out["stops_under_vsc_%"] = 100 * ratio("stops_vsc", "stops")
    out["sc_stops_on_sc_lap_1_%"] = 100 * ratio("sc_stops_call", "stops_sc")
    out["mean_stops"] = ratio("stops", paths)
    return out


def ratio_all(stats, w, num, den):
    n = sum(float(w @ stats[f"{num}_{label}"].to_numpy(dtype=float)) for label in COVER_LABELS)
    d = sum(float(w @ stats[f"{den}_{label}"].to_numpy(dtype=float)) for label in COVER_LABELS)
    return n / d if d > 0 else np.nan


def bootstrap_sd(stats, races, names=FIT_MOMENTS, n=200, seed=SEED):
    # race bootstrap of the data moments (one resample = races with replacement)
    rng = np.random.default_rng(seed)
    unique = np.unique(races)
    groups = {race: np.flatnonzero(races == race) for race in unique}
    values = []
    for _ in range(n):
        pick = rng.choice(unique, len(unique))
        index = np.concatenate([groups[r] for r in pick])
        m = moments(stats.iloc[index])
        values.append([m[name] for name in names])
    values = np.array(values, dtype=float)
    finite = np.isfinite(values).sum(axis=0) > 1
    sd = np.full(len(names), np.nan)
    sd[finite] = np.nanstd(values[:, finite], axis=0, ddof=1)
    return pd.Series(sd, index=names)


# ---------------------------------------------------------------- the replay sample

@dataclass
class ReplaySample:
    """A recorded replay: paths and the decision rows the layer can move.

    paths: one row per (race_id, driver, draw) with PATH_STATS (and race_id).
    rows: the laps of those paths where the stop was open (not forced or
    blocked), in the pit window and with a non-zero term input: path (index
    into paths), base_logit (pit model, no shift), x (signed inputs,
    STRATEGIST_TERMS order), y (stopped), proposal_shift (the shift the
    replay ran with).
    """
    paths: pd.DataFrame
    path: np.ndarray
    base_logit: np.ndarray
    x: np.ndarray
    y: np.ndarray
    proposal_shift: np.ndarray

    def subset(self, keep_paths):
        keep_paths = np.asarray(keep_paths, dtype=bool)
        new_index = np.cumsum(keep_paths) - 1
        rows = keep_paths[self.path]
        return ReplaySample(self.paths[keep_paths].reset_index(drop=True), new_index[self.path[rows]],
                            self.base_logit[rows], self.x[rows], self.y[rows], self.proposal_shift[rows])


def log_sigmoid(z):
    return -np.logaddexp(0.0, -z)


def importance_weights(sample, weights, strength=1.0):
    """Likelihood ratio of every path under the layer with these weights vs the proposal."""
    shift = strength * (sample.x @ np.asarray(weights, dtype=float))
    new = sample.base_logit + shift
    old = sample.base_logit + sample.proposal_shift
    log_ratio = np.where(sample.y, log_sigmoid(new) - log_sigmoid(old), log_sigmoid(-new) - log_sigmoid(-old))
    log_w = np.bincount(sample.path, weights=log_ratio, minlength=len(sample.paths))
    return np.exp(log_w - log_w.max())


def effective_share(w):
    return float(w.sum() ** 2 / (w @ w) / len(w)) if len(w) else float("nan")


def objective(sample, weights, targets, sd, names=FIT_MOMENTS, constraint=None, penalty=1e3):
    w = importance_weights(sample, weights)
    m = moments(sample.paths, w)
    # a moment without spread in the data (no events in a bin) carries no information
    z = np.array([(m[name] - targets[name]) / sd[name] if sd[name] > 0 else np.nan for name in names], dtype=float)
    value = float(np.nansum(z ** 2))
    if constraint is not None:
        value += penalty * constraint(m)
    return value


def fit_weights(sample, targets, sd, names=FIT_MOMENTS, constraint=None, start=None):
    from scipy.optimize import minimize

    def f(theta):
        return objective(sample, theta, targets, sd, names, constraint)

    starts = [np.zeros(len(STRATEGIST_TERMS))] if start is None else [np.asarray(start, dtype=float)]
    starts.append(np.full(len(STRATEGIST_TERMS), 0.5))
    best = None
    for x0 in starts:
        result = minimize(f, x0, method="Powell", bounds=[(0.0, MAX_WEIGHT)] * len(STRATEGIST_TERMS),
                          options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 4000})
        if best is None or result.fun < best.fun:
            best = result
    return np.clip(best.x, 0.0, MAX_WEIGHT), float(best.fun)


def fit_strategist(laps, fold_of, targets, anti_goal=None):
    """Simulated method of moments on the replay, with race-grouped folds.

    laps: the ReplaySample of the 37-race held-out replay (recorded with the
    layer at weight 0). fold_of: fold per path (the race's pit-model fold).
    targets: data paths (DataFrame of PATH_STATS with race_id), one per real
    driver-race. anti_goal: None, or a function of the moment dict that is
    0 when the replay-check rows pass and > 0 otherwise (spec section 7);
    it enters as a penalty (the constrained fit of the fallback).

    Returns {"weights": [...], "objective": Q, "folds": DataFrame, "held_out":
    DataFrame of the pooled held-out moments}.
    """
    sample = laps
    fold_of = np.asarray(fold_of)
    data_fold = targets["fold"].to_numpy() if "fold" in targets else None
    rows, held_out_parts = [], []
    for fold in np.unique(fold_of):
        train = sample.subset(fold_of != fold)
        test = sample.subset(fold_of == fold)
        data_train = targets[data_fold != fold] if data_fold is not None else targets
        data_test = targets[data_fold == fold] if data_fold is not None else targets
        t_train, sd_train = moments(data_train), bootstrap_sd(data_train, data_train["race_id"].to_numpy())
        t_test, sd_test = moments(data_test), bootstrap_sd(data_test, data_test["race_id"].to_numpy())
        weights, q_fit = fit_weights(train, t_train, sd_train, constraint=anti_goal)
        q_fit_zero = objective(train, np.zeros(len(STRATEGIST_TERMS)), t_train, sd_train)
        q_test = objective(test, weights, t_test, sd_test)
        q_test_zero = objective(test, np.zeros(len(STRATEGIST_TERMS)), t_test, sd_test)
        w_test = importance_weights(test, weights)
        rows.append({"fold": int(fold), **dict(zip(STRATEGIST_TERMS, weights)), "Q_fit_layer_off": q_fit_zero,
                     "Q_fit": q_fit, "Q_held_out_layer_off": q_test_zero, "Q_held_out": q_test,
                     "effective_share_held_out": effective_share(w_test)})
        held_out_parts.append((test.paths, w_test))
    pooled_stats = pd.concat([p for p, _ in held_out_parts], ignore_index=True)
    pooled_w = np.concatenate([w for _, w in held_out_parts])
    sd_all = bootstrap_sd(targets, targets["race_id"].to_numpy())
    t_all = moments(targets)
    weights, q = fit_weights(sample, t_all, sd_all, constraint=anti_goal)
    held_out = pd.DataFrame({"data": t_all, "layer off": moments(sample.paths),
                             "held-out folds": moments(pooled_stats, pooled_w),
                             "all races": moments(sample.paths, importance_weights(sample, weights))})
    held_out["data sd"] = sd_all.reindex(held_out.index)
    return {"weights": [float(w) for w in weights], "objective": q,
            "objective_layer_off": objective(sample, np.zeros(len(STRATEGIST_TERMS)), t_all, sd_all),
            "effective_share": effective_share(importance_weights(sample, weights)),
            "folds": pd.DataFrame(rows), "held_out": held_out}


# ---------------------------------------------------------------- inputs measured on the data

def measure_inputs(laps, raw_laps):
    """Caps, the blocked-rejoin cost and the minimum stint, measured on the model rows.

    laps: pit_decision.model_laps rows with the stop gain, the rejoin state
    and clear_air_later; raw_laps: the pit dataset (for the minimum stints).
    """
    from src.pit_decision import completed_stints
    from src.rejoin_data import projected_ahead
    from src.strategy_generator import fit_min_stint_laps

    min_stint = fit_min_stint_laps(completed_stints(raw_laps), raw_laps)
    # the rows the layer can move (in_pit_window without the forced / blocked rule)
    table = {"min_stint_laps": min_stint}
    limit = np.concatenate([min_stint_of(table, circuit, race["compound"])
                            for circuit, race in laps.groupby("circuit", sort=False)])
    laps = pd.concat([race for _, race in laps.groupby("circuit", sort=False)])
    window = (~laps["track_status"].isin(NEUTRAL_STATUS) & (laps["laps_remaining"] > STAY_OUT_LAPS)
              & (laps["tyre_life"].to_numpy(dtype=float) >= limit))
    laps = laps[window.to_numpy()]
    margin = laps["undercut_margin_ahead_s"] + laps["rejoin_cost_s"] - laps["rejoin_traffic_cost_s"]
    projected = projected_ahead(laps["undercut_margin_ahead_s"], laps["rejoin_cost_s"], laps["rejoin_traffic_cost_s"],
                                np.ones(len(laps), dtype=bool)) & laps["undercut_projected_ahead"].astype(bool)
    clear_now, clear_later = laps["rejoin_clear_air"].astype(bool), laps["clear_air_later"].astype(bool)
    positive = {
        "undercut_attempt": margin[projected],
        "cover": laps.loc[laps["behind_pitted_lag1"].astype(bool), "threat_behind_lag1_s"],
        "stay_out": laps.loc[clear_later, "overcut_value_s"],
        "traffic": laps.loc[~clear_now & clear_later, "rejoin_traffic_cost_s"],
    }
    caps = {term: round(float(values[values > 0].quantile(CAP_QUANTILE)), 3) for term, values in positive.items()}
    return {
        "caps": caps,
        "blocked_cost_s": round(float(laps.loc[~clear_now, "rejoin_traffic_cost_s"].mean()), 3),
        "min_stint_laps": min_stint,
    }


# ---------------------------------------------------------------- the replay

def replay_data(cache=None):
    """(all_laps, laps, fold_of, contexts, fresh): the pit dataset as pit_decision.main builds it,
    plus clear_air_later; fold_of as pit_decision.cross_validated_predictions splits the races."""
    from sklearn.model_selection import GroupKFold

    from src.fresh_tyre import load_fresh_tyre
    from src.pit_decision import CV_FOLDS, model_laps
    from src.rejoin_data import add_rejoin_state
    from src.stop_gain_data import add_stop_gain_state, race_contexts, refresh_stop_gain

    raw = pd.read_csv(LAPS_PATH)
    contexts = race_contexts(raw)
    if cache is not None and cache.exists():
        all_laps = pd.read_pickle(cache)
    else:
        state = add_rejoin_state(add_stop_gain_state(raw, contexts), contexts)
        all_laps = add_stay_out_state(refresh_stop_gain(state, None, contexts), contexts)
        if cache is not None:
            all_laps.to_pickle(cache)
    laps = model_laps(all_laps)
    fold_of = np.zeros(len(laps), dtype=int)
    for fold, (_, test) in enumerate(GroupKFold(n_splits=CV_FOLDS).split(laps, groups=laps["race_id"])):
        fold_of[test] = fold
    return raw, all_laps, laps, fold_of, contexts, load_fresh_tyre()


@dataclass
class Replay:
    sample: ReplaySample   # replayed paths and their decision rows
    data: pd.DataFrame     # the real paths (one per driver-race) of the same drivers
    fold_of: np.ndarray    # fold per replayed path


def run_replay(all_laps, laps, fold_of, params, contexts, fresh, draws=SAMPLE_DRAWS, seed=SEED, record=True):
    """The 37-race held-out replay (pit_decision.simulation_check's races, folds and
    seed order) with the layer `params` in every replayed decision.

    Each held-out race is replayed with the baseline model of the folds
    without it. record: keep the decision rows the layer can move (for the
    importance weights).
    """
    from src.pit_decision import (RACE_KEYS, fit_pit_model, sample_race_life_factor, simulate_driver,
                                  simulation_laps)

    sim = simulation_laps(all_laps)
    rng = np.random.default_rng(seed)
    paths, data, rows = [], [], {"path": [], "logit": [], "x": [], "y": [], "shift": []}
    path_folds = []
    for fold in np.unique(fold_of):
        model = fit_pit_model(laps[fold_of != fold])
        held_out = set(laps.loc[fold_of == fold, "race_id"])
        for (season, round_), race in sim.groupby(RACE_KEYS):
            race_id = f"{season}-{round_:02d}"
            if race_id not in held_out:
                continue
            life_factor = sample_race_life_factor(model, rng, draws)
            context = contexts.get((season, round_))
            reactions = race_reactions(all_laps[all_laps["season"].eq(season) & all_laps["round"].eq(round_)])
            for driver, driver_laps in race.groupby("driver"):
                record_rows = [] if record else None
                _, stops = simulate_driver(driver_laps, model, rng, draws, life_factor, context, fresh,
                                           strategist=params, record=record_rows)
                last_lap = int(driver_laps["lap_number"].max())
                by_draw = [[] for _ in range(draws)]
                for draw, lap in zip(stops.get("draw", []), stops.get("lap", [])):
                    by_draw[int(draw)].append(int(lap))
                offset = len(path_folds)
                stats = pd.DataFrame(path_stats(reactions, driver, by_draw, last_lap), columns=PATH_STATS)
                paths.append(stats.assign(race_id=race_id, driver=driver, draw=np.arange(draws), fold=fold))
                path_folds += [fold] * draws
                real = driver_laps.loc[driver_laps["pitted_this_lap"].astype(bool), "lap_number"].astype(int).tolist()
                data.append(pd.DataFrame(path_stats(reactions, driver, [real], last_lap), columns=PATH_STATS)
                            .assign(race_id=race_id, driver=driver, fold=fold))
                for lap, logit, x, shift, y in record_rows or []:
                    keep = np.flatnonzero(np.any(x != 0, axis=1))
                    rows["path"].append(offset + keep)
                    rows["logit"].append(logit[keep])
                    rows["x"].append(x[keep])
                    rows["shift"].append(shift[keep])
                    rows["y"].append(y[keep])
        print(f"  replay fold {fold}: done", flush=True)
    paths = pd.concat(paths, ignore_index=True)
    joined = {key: np.concatenate(values) if values else np.zeros(0) for key, values in rows.items()}
    x = joined["x"].reshape(-1, len(STRATEGIST_TERMS)) if len(joined["x"]) else np.zeros((0, len(STRATEGIST_TERMS)))
    sample = ReplaySample(paths, joined["path"].astype(int), joined["logit"], x, joined["y"].astype(bool),
                          joined["shift"])
    return Replay(sample, pd.concat(data, ignore_index=True), np.array(path_folds))


def anti_goal_rows(m):
    from src.pit_decision import REPLAY_FIRST_STOP_ROWS, REPLAY_NEUTRAL_ROWS, REPLAY_SC_CALL_ROW, REPLAY_SHARE_ROWS

    return {row: m[row] for row in REPLAY_SHARE_ROWS + REPLAY_FIRST_STOP_ROWS + REPLAY_NEUTRAL_ROWS
            + [REPLAY_SC_CALL_ROW]}


def anti_goal_check(row, reference, real):
    """pit_decision.replay_within_real_noise on moment dicts, and the excess per row (0 = within)."""
    from src.pit_decision import (MIN_SC_CALL_SHARE, REPLAY_FIRST_STOP_ROWS, REPLAY_NEUTRAL_ROWS,
                                  REPLAY_SC_CALL_ROW, REPLAY_SHARE_ROWS, REPLAY_TOLERANCE)

    excess = {}
    for rows, tolerance in ((REPLAY_SHARE_ROWS, "share"), (REPLAY_FIRST_STOP_ROWS, "first_stop"),
                            (REPLAY_NEUTRAL_ROWS, "neutral")):
        for r in rows:
            further = abs(row[r] - real[r]) - abs(reference[r] - real[r])
            excess[r] = max(further - REPLAY_TOLERANCE[tolerance], 0.0) / REPLAY_TOLERANCE[tolerance]
    excess[REPLAY_SC_CALL_ROW] = max(MIN_SC_CALL_SHARE - row[REPLAY_SC_CALL_ROW], 0.0) / 10.0
    return excess


def anti_goal_penalty(reference, real, margin=0.5):
    # the constrained fit: 0 while every row stays within `margin` of its
    # tolerance (the importance-weighted rows are estimates), > 0 beyond
    def penalty(m):
        shrunk = {r: reference[r] + (m[r] - reference[r]) / margin for r in anti_goal_rows(m)}
        return sum(value ** 2 for value in anti_goal_check({**m, **shrunk}, reference, real).values())
    return penalty


# ---------------------------------------------------------------- run

def show(title, table, digits=3):
    print(f"\n### {title}\n")
    print(table.round(digits).to_string())


def main(draws=SAMPLE_DRAWS, path=STRATEGIST_PATH):
    # the fit of config/strategist.json and every replay table of docs/strategist_calibration.md
    pd.set_option("display.width", 200)
    raw, all_laps, laps, fold_of, contexts, fresh = replay_data()
    params = {"strength": 1.0, "weights": {t: 0.0 for t in STRATEGIST_TERMS}, **measure_inputs(laps, raw)}
    print(f"Caps {params['caps']}, blocked-rejoin cost {params['blocked_cost_s']} s")
    proposal = run_replay(all_laps, laps, fold_of, params, contexts, fresh, draws)
    sample, data = proposal.sample, proposal.data
    off, real = moments(sample.paths), moments(data)
    fit = fit_strategist(sample, proposal.fold_of, data)
    show("Folds (Q: sum of squared standardised moment errors)", fit["folds"])
    show("Moments: data, layer off, pooled held-out folds, all races", fit["held_out"], 4)
    chosen, kind = fit, "free"
    # weights are saved to 3 decimals, and checked as saved
    direct = run_replay(all_laps, laps, fold_of, with_weights(params, np.round(fit["weights"], 3)), contexts,
                        fresh, draws, record=False)
    checked = moments(direct.sample.paths)
    if any(anti_goal_check(checked, off, real).values()):
        # spec section 7 fallback: refit with the anti-goal rows as constraints
        kind = "constrained"
        chosen = fit_strategist(sample, proposal.fold_of, data, anti_goal_penalty(anti_goal_rows(off),
                                                                                  anti_goal_rows(real)))
        direct = run_replay(all_laps, laps, fold_of, with_weights(params, np.round(chosen["weights"], 3)), contexts,
                            fresh, draws, record=False)
        checked = moments(direct.sample.paths)
    passes = not any(anti_goal_check(checked, off, real).values())
    # held-out agreement: the fold fits must bring the held-out races' moments
    # closer to the data than the layer off (summed over the folds)
    folds = chosen["folds"]
    generalises = bool(folds["Q_held_out"].sum() < folds["Q_held_out_layer_off"].sum())
    show("Anti-goal rows (direct replay)", pd.DataFrame({"layer off": anti_goal_rows(off), "layer on":
                                                         anti_goal_rows(checked), "real": anti_goal_rows(real)}))
    result = with_weights(params, np.round(chosen["weights"], 3))
    result["strength"] = 1.0 if passes and generalises else 0.0
    result["fit"] = {"method": "simulated method of moments, importance-weighted 37-race replay", "kind": kind,
                     "draws": draws, "objective": round(chosen["objective"], 3),
                     "objective_layer_off": round(chosen["objective_layer_off"], 3),
                     "anti_goal_passes": passes, "held_out_improves": generalises}
    save_strategist(result, path)
    print(f"\nSaved {path}: weights {result['weights']}, strength {result['strength']}")


if __name__ == "__main__":
    main()
