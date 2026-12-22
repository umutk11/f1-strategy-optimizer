"""Stop gain: what a stop now is worth against the cars directly around a car.

At the end of lap L, for every deciding car, the expected times of two cars
over the next laps (L+1 .. L+H, H = min(HORIZON_LAPS, laps remaining)) are
compared in the scenario of each decision:

- undercut_margin_ahead_s: I stop now, the car ahead stops next lap; its
  horizon time minus mine, minus gap_ahead and my rejoin cost (> 0: I come
  out ahead);
- undercut_threat_behind_s: the same seen from the car behind (it stops now,
  I stop next lap), minus gap_behind and its rejoin cost (> 0: it comes out
  ahead of me);
- overcut_value_s: the car ahead stops now, I stay out one lap and stop next
  lap; its horizon time minus mine, minus gap_ahead. The ahead car's rejoin
  cost counts for me; my own rejoin a lap later is not known, so it is left out;
- neutralised_gain_s: my horizon time when I stay out and stop next lap at
  green_pit_loss_s, minus my time when I stop now at pit_loss_s, i.e. the
  pit-loss saving of a stop under an SC/VSC plus the tyre-age gain. It needs
  no neighbour;
- rejoin_cost_s: my following loss over the horizon behind the car I would
  rejoin behind (overtake_model.follow_loss at rejoin_gap_s; 0 on a clear
  track). The car behind rejoins gap_behind further back from that car, the
  car ahead gap_ahead closer (no cost once it would rejoin ahead of it).

A lap's time is base pace + compound offset + degradation x tyre age, plus
the fresh-tyre delta from lap 2 on a new set (the out-lap sits in the pit
loss). The new set is of new_compound (ahead_/behind_new_compound for the
neighbours; default and fallback for an unknown one: the current compound).
A stop now costs its pit loss; a stop next lap happens only with the full
horizon ahead (H = HORIZON_LAPS). With fewer laps left that car stays out,
so a late stop is never paid back by a rival's stop that would not come.

The caller picks the neighbours: the first car ahead and behind on the road
that is on the same lap (ahead_/behind_same_lap = False otherwise). Values
are expected values (no random draws), numpy only, vectorised over cars.
"""

import copy

import numpy as np

from src.fresh_tyre import fresh_tyre_delta
from src.overtake_model import FOLLOW_PARAMS, follow_loss

HORIZON_LAPS = 3
# no neighbour, a neighbour not on the same lap, or a compound the pace
# model does not know: no opportunity and no threat
NO_CAR = 0.0


def fresh_delta_table(fresh, compounds):
    # delta[compound index, laps on the set], laps 0 .. HORIZON_LAPS; the
    # out-lap (1) stays 0 because the pit loss already holds it
    table = np.zeros((max(len(compounds), 1), HORIZON_LAPS + 1))
    if fresh is None:
        return table
    for i, compound in enumerate(compounds):
        for laps_on_set in range(2, HORIZON_LAPS + 1):
            table[i, laps_on_set] = fresh_tyre_delta(fresh, compound, laps_on_set)
    return table


# (id(fresh), compounds) -> (fresh, copy of fresh, table)
_DELTA_TABLES = {}


def cached_fresh_delta_table(fresh, compounds):
    # fresh_delta_table, built once per fresh-tyre dict and compound list
    # (rebuilt if the dict was changed in place); the table is only read
    key = (id(fresh), tuple(compounds))
    entry = _DELTA_TABLES.get(key)
    try:
        if entry is not None and entry[0] is fresh and entry[1] == fresh:
            return entry[2]
    except ValueError:  # array values: no cheap comparison, build each time
        return fresh_delta_table(fresh, compounds)
    if len(_DELTA_TABLES) > 64:
        _DELTA_TABLES.clear()
    table = fresh_delta_table(fresh, compounds)
    _DELTA_TABLES[key] = (fresh, copy.deepcopy(fresh), table)
    return table


def per_car(values, n, dtype):
    # values as an array of n entries (np.broadcast_to only when needed: it
    # costs more than the arithmetic on a race's ~20 cars)
    values = np.asarray(values, dtype=dtype)
    return values if values.shape == (n,) else np.broadcast_to(values, (n,))


def compound_index(values, compounds, n):
    # position of each car's compound in `compounds`, -1 when unknown/missing
    values = per_car(values, n, object)
    position = {compound: i for i, compound in enumerate(compounds)}
    return np.array([position.get(value, -1) if isinstance(value, str) else -1 for value in values], dtype=int)


def horizon_time(base, index, new_index, life, stop_lap, horizon, pit_loss, offset, degradation, delta):
    # a car's time over laps L+1 .. L+horizon when it stops at the end of lap
    # L+stop_lap (0 = now, 1 = next lap, only with the full horizon left) and
    # fits a set of new_index; `base` is its base pace against the deciding
    # car. stop_lap may be an array that broadcasts against the others (one
    # call for several scenarios: the same operations per element).
    stop_lap = np.asarray(stop_lap)
    stops = horizon >= np.where(stop_lap == 0, 1, HORIZON_LAPS)
    old, new = np.maximum(index, 0), np.maximum(new_index, 0)
    old_offset, old_degradation = offset[old], degradation[old]
    new_offset, new_degradation = offset[new], degradation[new]
    total = np.where(stops, pit_loss, 0.0)
    for k in range(1, HORIZON_LAPS + 1):
        on_set = k - stop_lap
        old_lap = old_offset + old_degradation * (life + k)
        new_lap = new_offset + new_degradation * on_set + delta[new, np.minimum(np.maximum(on_set, 0), HORIZON_LAPS)]
        lap = np.where(stops & (on_set >= 1), new_lap, old_lap)
        total += np.where(k <= horizon, base + lap, 0.0)
    return total


def stop_gain(state, pace, fresh=None, follow=None):
    """Undercut, threat, overcut, neutralised gain and rejoin cost (s) per car.

    state: arrays (or scalars) with one entry per car; keys compound,
    tyre_life, laps_remaining, pit_loss_s, gap_ahead, gap_behind,
    ahead_/behind_compound, ahead_/behind_tyre_life, ahead_/behind_same_lap,
    pace_diff_ahead/behind (neighbour's base clean-air pace minus mine, s/lap);
    optional rejoin_gap_s (NaN = clear track), green_pit_loss_s (default
    pit_loss_s), new_compound, ahead_/behind_new_compound (default the
    current compound). pace: {"compound": {c: offset}, "degradation":
    {c: s per lap}}. fresh: src.fresh_tyre.load_fresh_tyre() or None.
    follow: following parameters (overtake_model.circuit_follow_params),
    FOLLOW_PARAMS if None.
    """
    n = int(np.prod(np.broadcast_shapes(*{value.shape if isinstance(value, np.ndarray) else np.shape(value)
                                          for value in state.values()})))

    def numbers(key, default=np.nan):
        return per_car(state.get(key, default), n, float)

    def same_lap(key):
        return per_car(np.asarray(state[key], dtype=object) == True, n, bool)  # noqa: E712

    compounds = sorted(set(pace["compound"]) & set(pace["degradation"]))
    offset = np.array([pace["compound"][c] for c in compounds] or [0.0], dtype=float)
    degradation = np.array([pace["degradation"][c] for c in compounds] or [0.0], dtype=float)
    delta = cached_fresh_delta_table(fresh, compounds)

    def indices(current_key, new_key):
        current = compound_index(state[current_key], compounds, n)
        new = compound_index(state.get(new_key, state[current_key]), compounds, n)
        return current, np.where(new >= 0, new, current)

    laps_remaining = numbers("laps_remaining")
    finite_laps = np.isfinite(laps_remaining)
    horizon = np.minimum(np.maximum(np.where(finite_laps, laps_remaining, 0), 0), HORIZON_LAPS)
    pit_loss = numbers("pit_loss_s")
    green_pit_loss = numbers("green_pit_loss_s", np.nan)
    green_pit_loss = np.where(np.isfinite(green_pit_loss), green_pit_loss, pit_loss)
    me, me_new = indices("compound", "new_compound")
    ahead, ahead_new = indices("ahead_compound", "ahead_new_compound")
    behind, behind_new = indices("behind_compound", "behind_new_compound")
    life, ahead_life, behind_life = numbers("tyre_life"), numbers("ahead_tyre_life"), numbers("behind_tyre_life")
    gap_ahead, gap_behind = numbers("gap_ahead"), numbers("gap_behind")
    pace_ahead, pace_behind = numbers("pace_diff_ahead"), numbers("pace_diff_behind")

    follow = FOLLOW_PARAMS if follow is None else follow
    rejoin_gap = numbers("rejoin_gap_s")

    # the following loss over the horizon at my rejoin gap, at the car
    # behind's (rejoin_gap + gap_behind) and the car ahead's (- gap_ahead);
    # 0 when clear (NaN) or when that car would rejoin ahead of it (gap < 0)
    gaps = np.array([rejoin_gap, rejoin_gap + gap_behind, rejoin_gap - gap_ahead])
    behind_it = np.isfinite(gaps) & (gaps >= 0)
    per_lap = np.asarray(follow_loss(np.where(behind_it, gaps, 0.0), 0.0, 0.0, follow), dtype=float)
    my_cost, behind_cost, ahead_cost = np.where(behind_it, per_lap * horizon, 0.0)

    # the six horizon times in one call (rows: scenario; stop_lap 0 = now, 1 = next lap)
    zero = np.zeros(n)
    my_now, my_next, ahead_next, behind_now, ahead_now, my_next_green = horizon_time(
        np.array([zero, zero, pace_ahead, pace_behind, pace_ahead, zero]),
        np.array([me, me, ahead, behind, ahead, me]),
        np.array([me_new, me_new, ahead_new, behind_new, ahead_new, me_new]),
        np.array([life, life, ahead_life, behind_life, ahead_life, life]),
        np.array([0, 1, 1, 0, 0, 1])[:, None], horizon,
        np.array([pit_loss, pit_loss, pit_loss, pit_loss, pit_loss, green_pit_loss]),
        offset, degradation, delta)
    undercut = ahead_next - my_now - gap_ahead - my_cost
    threat = my_next - behind_now - gap_behind - behind_cost
    overcut = ahead_now - my_next - gap_ahead + ahead_cost
    neutralised = my_next_green - my_now

    known = (me >= 0) & finite_laps
    ahead_ok = known & (ahead >= 0) & np.isfinite(gap_ahead) & same_lap("ahead_same_lap")
    behind_ok = known & (behind >= 0) & np.isfinite(gap_behind) & same_lap("behind_same_lap")

    def keep(value, ok):
        return np.where(ok & np.isfinite(value), value, NO_CAR)

    return {
        "undercut_margin_ahead_s": keep(undercut, ahead_ok),
        "undercut_threat_behind_s": keep(threat, behind_ok),
        "overcut_value_s": keep(overcut, ahead_ok),
        "neutralised_gain_s": keep(neutralised, known),
        "rejoin_cost_s": keep(my_cost, finite_laps),
    }
