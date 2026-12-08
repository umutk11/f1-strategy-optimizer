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


def compound_index(values, compounds, n):
    # position of each car's compound in `compounds`, -1 when unknown/missing
    values = np.broadcast_to(np.asarray(values, dtype=object), (n,))
    index = np.full(n, -1)
    for i, compound in enumerate(compounds):
        index[values == compound] = i
    return index


def horizon_time(base, index, new_index, life, stop_lap, horizon, pit_loss, offset, degradation, delta):
    # a car's time over laps L+1 .. L+horizon when it stops at the end of lap
    # L+stop_lap (0 = now, 1 = next lap, only with the full horizon left) and
    # fits a set of new_index; `base` is its base pace against the deciding car
    stops = horizon >= (1 if stop_lap == 0 else HORIZON_LAPS)
    old, new = np.maximum(index, 0), np.maximum(new_index, 0)
    total = np.where(stops, pit_loss, 0.0)
    for k in range(1, HORIZON_LAPS + 1):
        on_set = k - stop_lap
        old_lap = offset[old] + degradation[old] * (life + k)
        if on_set >= 1:
            new_lap = offset[new] + degradation[new] * on_set + delta[new, on_set]
            old_lap = np.where(stops, new_lap, old_lap)
        total += np.where(k <= horizon, base + old_lap, 0.0)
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
    n = int(np.prod(np.broadcast_shapes(*(np.shape(value) for value in state.values()))))

    def numbers(key, default=np.nan):
        return np.broadcast_to(np.asarray(state.get(key, default), dtype=float), (n,))

    def same_lap(key):
        return np.broadcast_to(np.asarray(state[key], dtype=object) == True, (n,))  # noqa: E712

    compounds = sorted(set(pace["compound"]) & set(pace["degradation"]))
    offset = np.array([pace["compound"][c] for c in compounds] or [0.0], dtype=float)
    degradation = np.array([pace["degradation"][c] for c in compounds] or [0.0], dtype=float)
    delta = fresh_delta_table(fresh, compounds)

    def indices(current_key, new_key):
        current = compound_index(state[current_key], compounds, n)
        new = compound_index(state.get(new_key, state[current_key]), compounds, n)
        return current, np.where(new >= 0, new, current)

    laps_remaining = numbers("laps_remaining")
    finite_laps = np.isfinite(laps_remaining)
    horizon = np.clip(np.where(finite_laps, laps_remaining, 0), 0, HORIZON_LAPS)
    pit_loss = numbers("pit_loss_s")
    green_pit_loss = numbers("green_pit_loss_s", np.nan)
    green_pit_loss = np.where(np.isfinite(green_pit_loss), green_pit_loss, pit_loss)
    me, me_new = indices("compound", "new_compound")
    ahead, ahead_new = indices("ahead_compound", "ahead_new_compound")
    behind, behind_new = indices("behind_compound", "behind_new_compound")
    life, ahead_life, behind_life = numbers("tyre_life"), numbers("ahead_tyre_life"), numbers("behind_tyre_life")
    gap_ahead, gap_behind = numbers("gap_ahead"), numbers("gap_behind")
    pace_ahead, pace_behind = numbers("pace_diff_ahead"), numbers("pace_diff_behind")

    def time(base, index, new_index, tyre_life, stop_lap, loss=pit_loss):
        return horizon_time(base, index, new_index, tyre_life, stop_lap, horizon, loss,
                            offset, degradation, delta)

    follow = FOLLOW_PARAMS if follow is None else follow
    rejoin_gap = numbers("rejoin_gap_s")

    def rejoin_cost(gap):
        # following loss over the horizon at `gap`; 0 when clear (NaN) or
        # when the car would rejoin ahead of that car (gap < 0)
        behind_it = np.isfinite(gap) & (gap >= 0)
        per_lap = np.asarray(follow_loss(np.where(behind_it, gap, 0.0), 0.0, 0.0, follow), dtype=float)
        return np.where(behind_it, per_lap * horizon, 0.0)

    my_cost = rejoin_cost(rejoin_gap)
    zero = np.zeros(n)
    my_now = time(zero, me, me_new, life, 0)
    my_next = time(zero, me, me_new, life, 1)
    undercut = time(pace_ahead, ahead, ahead_new, ahead_life, 1) - my_now - gap_ahead - my_cost
    threat = (my_next - time(pace_behind, behind, behind_new, behind_life, 0) - gap_behind
              - rejoin_cost(rejoin_gap + gap_behind))
    overcut = (time(pace_ahead, ahead, ahead_new, ahead_life, 0) - my_next - gap_ahead
               + rejoin_cost(rejoin_gap - gap_ahead))
    neutralised = time(zero, me, me_new, life, 1, green_pit_loss) - my_now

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
