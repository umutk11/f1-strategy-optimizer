"""Stop gain: what a stop now is worth against the cars directly around a car.

At the end of lap L, for every deciding car, the expected times of two cars
over the next laps (L+1 .. L+H, H = min(HORIZON_LAPS, laps remaining)) are
compared in the scenario of each decision:

- undercut_margin_ahead_s: I stop now, the car ahead stops next lap;
  its horizon time minus mine, minus gap_ahead (> 0: I come out ahead);
- undercut_threat_behind_s: the same seen from the car behind (it stops now,
  I stop next lap), minus gap_behind (> 0: it comes out ahead of me);
- overcut_value_s: the car ahead stops now, I stay out one lap and stop next
  lap; its horizon time minus mine, minus gap_ahead;
- rejoin_cost_s: the following loss over the horizon behind the car I would
  rejoin behind (overtake_model.follow_loss at rejoin_gap_s; 0 on a clear
  track). All three margins subtract it: in the threat the car behind stops
  first and rejoins next to where I would, so it meets the same traffic.

A lap's time is base pace + compound offset + degradation x tyre age
(+ the fresh-tyre delta from lap 2 on a new set; the out-lap sits in the pit
loss). A stop at the end of lap L+s costs pit_loss_s when it falls before the
flag (s < H), so a stop that cannot pay back is not credited a rival's stop
after the flag. A new set is of the car's current compound, so the stop gain
measures the tyre-age difference, not a compound change. Values are expected
values (no random draws), numpy only and vectorised over cars.
"""

import numpy as np

from src.overtake_model import FOLLOW_PARAMS, follow_loss

HORIZON_LAPS = 3
# no neighbour, a neighbour not on the same lap, or a compound the pace
# model does not know: no opportunity and no threat
NO_CAR = 0.0


def _fresh_tyre_delta(params, compound, laps_on_set):
    # the Task 1 rule (src.fresh_tyre.fresh_tyre_delta), used while that
    # module is missing: 0 when not adopted, unknown compound or past the list
    deltas = params.get("delta_s", {}).get(compound) if params.get("adopted") else None
    if not deltas or not 1 <= laps_on_set <= len(deltas):
        return 0.0
    return float(deltas[laps_on_set - 1])


def fresh_delta_table(fresh, compounds):
    # delta[compound index, laps on the set], laps 0 .. HORIZON_LAPS; the
    # out-lap (1) stays 0 because the pit loss already holds it
    table = np.zeros((len(compounds), HORIZON_LAPS + 1))
    if fresh is None:
        return table
    try:
        from src.fresh_tyre import fresh_tyre_delta
    except ImportError:
        fresh_tyre_delta = _fresh_tyre_delta
    for i, compound in enumerate(compounds):
        for laps_on_set in range(2, HORIZON_LAPS + 1):
            table[i, laps_on_set] = fresh_tyre_delta(fresh, compound, laps_on_set)
    return table


def compound_index(values, compounds, n):
    # position of each car's compound in `compounds`, -1 when unknown/missing
    values = np.broadcast_to(np.asarray(values, dtype=object), (n,))
    index = np.full(n, -1)
    for i, compound in enumerate(compounds):
        index[values == compound] = i
    return index


def horizon_time(base, index, life, stop_lap, horizon, pit_loss, offset, degradation, delta):
    # a car's time over laps L+1 .. L+horizon when it stops at the end of lap
    # L+stop_lap (0 = now, 1 = next lap); `base` is its base pace against
    # the deciding car
    safe = np.maximum(index, 0)
    total = np.zeros(len(index))
    for k in range(1, HORIZON_LAPS + 1):
        new_set = k > stop_lap
        age = k - stop_lap if new_set else life + k
        lap = base + offset[safe] + degradation[safe] * age
        if new_set:
            lap = lap + delta[safe, k - stop_lap]
        total += np.where(k <= horizon, lap, 0.0)
    return total + np.where(stop_lap < horizon, pit_loss, 0.0)


def stop_gain(state, pace, fresh=None, follow=None):
    """Undercut, threat, overcut and rejoin cost (s) per deciding car.

    state: arrays (or scalars) with one entry per car; keys compound,
    tyre_life, laps_remaining, pit_loss_s, gap_ahead, gap_behind,
    ahead_/behind_compound, ahead_/behind_tyre_life, ahead_/behind_same_lap,
    pace_diff_ahead/behind (neighbour's base clean-air pace minus mine, s/lap)
    and optionally rejoin_gap_s (NaN = clear track). pace: {"compound":
    {c: offset}, "degradation": {c: s per lap}}. fresh: the fresh-tyre
    parameters (src.fresh_tyre.load_fresh_tyre) or None. follow: following
    parameters (overtake_model.circuit_follow_params), FOLLOW_PARAMS if None.
    """
    n = int(np.prod(np.broadcast_shapes(*(np.shape(value) for value in state.values()))))

    def numbers(key, default=np.nan):
        return np.broadcast_to(np.asarray(state.get(key, default), dtype=float), (n,))

    def same_lap(key):
        return np.broadcast_to(np.asarray(state[key], dtype=object) == True, (n,))  # noqa: E712

    compounds = sorted(set(pace["compound"]) & set(pace["degradation"]))
    offset = np.array([pace["compound"][c] for c in compounds], dtype=float)
    degradation = np.array([pace["degradation"][c] for c in compounds], dtype=float)
    delta = fresh_delta_table(fresh, compounds)
    if not compounds:
        offset = degradation = np.zeros(1)
        delta = np.zeros((1, HORIZON_LAPS + 1))

    laps_remaining = numbers("laps_remaining")
    horizon = np.clip(np.where(np.isfinite(laps_remaining), laps_remaining, 0), 0, HORIZON_LAPS)
    pit_loss = numbers("pit_loss_s")
    me = compound_index(state["compound"], compounds, n)
    ahead = compound_index(state["ahead_compound"], compounds, n)
    behind = compound_index(state["behind_compound"], compounds, n)
    life, ahead_life, behind_life = numbers("tyre_life"), numbers("ahead_tyre_life"), numbers("behind_tyre_life")
    gap_ahead, gap_behind = numbers("gap_ahead"), numbers("gap_behind")
    pace_ahead, pace_behind = numbers("pace_diff_ahead"), numbers("pace_diff_behind")

    def time(base, index, tyre_life, stop_lap):
        return horizon_time(base, index, tyre_life, stop_lap, horizon, pit_loss, offset, degradation, delta)

    follow = FOLLOW_PARAMS if follow is None else follow
    rejoin_gap = numbers("rejoin_gap_s")
    clear = ~np.isfinite(rejoin_gap)
    per_lap = np.asarray(follow_loss(np.where(clear, 0.0, rejoin_gap), 0.0, 0.0, follow), dtype=float)
    rejoin_cost = np.where(clear, 0.0, per_lap * horizon)

    zero = np.zeros(n)
    undercut = time(pace_ahead, ahead, ahead_life, 1) - time(zero, me, life, 0) - gap_ahead - rejoin_cost
    threat = time(zero, me, life, 1) - time(pace_behind, behind, behind_life, 0) - gap_behind - rejoin_cost
    overcut = time(pace_ahead, ahead, ahead_life, 0) - time(zero, me, life, 1) - gap_ahead - rejoin_cost

    known = me >= 0
    ahead_ok = known & (ahead >= 0) & np.isfinite(gap_ahead) & same_lap("ahead_same_lap")
    behind_ok = known & (behind >= 0) & np.isfinite(gap_behind) & same_lap("behind_same_lap")

    def keep(value, ok):
        return np.where(ok & np.isfinite(value), value, NO_CAR)

    return {
        "undercut_margin_ahead_s": keep(undercut, ahead_ok),
        "undercut_threat_behind_s": keep(threat, behind_ok),
        "overcut_value_s": keep(overcut, ahead_ok),
        "rejoin_cost_s": np.where(np.isfinite(rejoin_cost), rejoin_cost, 0.0),
    }
