"""Rejoin projection: where a car rejoins if it stops now, and what the traffic there costs.

It generalises stop_gain's rejoin cost (follow_loss at one gap behind one
car) to the whole field. Inputs are the start-of-lap state, as for the stop
gain: a car stopping at the end of the lap rejoins pit_loss_s after its
start-of-lap time, among the other cars at their start-of-lap times
(stop_gain_data.rejoin_gaps). Each stopping car is projected on its own; the
other cars stay out. Expected values only: no random draws, numpy only,
vectorised over the stopping cars.

Who counts (as in race_simulator.resolve_traffic):
- on the road: every other car. They set cars_ahead_1s, cars_ahead_2_5s,
  cars_behind_1s and clear_air;
- rivals: cars not on their in/out lap (in_pit). They set rejoin_position
  and positions_lost. A lead-lap car is ahead of a lapped one; within the
  lead lap or among the lapped cars, the earlier time is ahead. A car in the
  pit lane is not ranked: its own stop moves it;
- holders: rivals on the same lap as the stopping car (on_lead_lap equal).
  Only they hold a car up and form DRS trains; a lapped car gives way (blue
  flags) and an out-lap car is in the pit lane at the line.

Traffic cost over the horizon (the laps after the out-lap, which holds the
pit loss and is not fought): on each lap the stopping car meets the nearest
holder ahead that it has not passed, at gap g, with
pace advantage = holder's expected lap - new_lap_s.
- Pass: when the pass model gives at least even odds (PASS_ODDS) at g, with
  DRS (g < 1 s and drs_enabled), the DRS-train term (the holder is itself
  within 1 s of its own holder) and equal tyre age (the fresh set is in the
  pace advantage). That is the pace advantage above the model's hold-up
  threshold. A pass costs the dirty air of the lap, follow_loss(g, 0, 0), as
  in resolve_traffic, and that car holds it up no more.
- No pass: follow_loss(g, pace advantage, holder's loss, rejoining=True): the
  horizon lies within REJOIN_FOLLOW_LAPS after the out-lap. The holder's loss
  per lap is its own follow loss behind its holder at the start-of-lap gaps,
  front to back (a DRS train passes its leader's delay back), with the same
  pass rule. The car may not cross the line closer behind than the smallest
  measured held-up gap; one that would is put the mean of the measured
  held-up gaps behind (the expectation of resolve_traffic's order floor).
- A neutral lap (SC/VSC) costs nothing and holds the gaps; the neutral laps
  are the first ones of the horizon.
traffic_cost_s is the sum over the horizon (< 0: the tow is worth more than
the dirty air). The field's holders keep their start-of-lap order and per-lap
loss over the horizon.
"""

from functools import lru_cache

import numpy as np

from src.overtake_data import DRS_GAP_S
from src.overtake_model import (FOLLOW_GAP_QUANTILES_S, GAP_LEVELS, MAX_ATTACK_GAP_S, REJOIN_FOLLOW_LAPS, follow_loss,
                                follow_weight, load_overtake_model, overtake_probability)

HORIZON_LAPS = 3
# a projected pass is the pass draw's median outcome
PASS_ODDS = 0.5


def mean_gap(quantiles, levels=GAP_LEVELS):
    # mean of overtake_model.sample_gap's distribution: linear between the
    # quantiles, flat beyond the first and last level
    levels = np.concatenate([[0.0], levels, [1.0]])
    values = np.concatenate([[quantiles[0]], quantiles, [quantiles[-1]]])
    return float(np.sum(np.diff(levels) * (values[1:] + values[:-1]) / 2))


HELD_UP_GAP_S = mean_gap(FOLLOW_GAP_QUANTILES_S)


@lru_cache(maxsize=1)
def default_overtake_model():
    return load_overtake_model()


def passes(gap_s, pace_advantage_s, defender_in_train, drs_enabled, overtake, overtake_factor):
    # the pass rule: within attack range and at least even odds per lap
    # (the odds are only computed for the rows within range)
    gap_s = np.asarray(gap_s, dtype=float)
    in_range = gap_s <= MAX_ATTACK_GAP_S
    out = np.zeros(gap_s.shape, dtype=bool)
    if not in_range.any():
        return out
    gap = gap_s[in_range]

    def in_range_of(values, dtype):
        values = np.asarray(values, dtype=dtype)
        return (values if values.shape == gap_s.shape else np.broadcast_to(values, gap_s.shape))[in_range]

    probability = overtake_probability({
        "gap_s": gap,
        "pace_advantage_s": in_range_of(pace_advantage_s, float),
        "tyre_age_diff": 0.0,
        "drs_available": (gap < DRS_GAP_S) & drs_enabled,
        "defender_drs_available": in_range_of(defender_in_train, None) & drs_enabled,
        "circuit_overtake_factor": overtake_factor,
    }, overtake)
    out[in_range] = np.asarray(probability) >= PASS_ODDS
    return out


def nearest_ahead(candidates, times, reference):
    # per row: index of the latest candidate time before reference, and
    # whether there is one
    ahead = candidates & (times < reference[:, None])
    index = np.argmax(np.where(ahead, times, -np.inf), axis=1)
    return index, ahead.any(axis=1)


def field_losses(start, expected, holder, group, follow, drs_enabled, overtake, overtake_factor, rejoining=None):
    # per car: its holder ahead, whether it is within DRS range of it (it is
    # in a DRS train for the car behind) and its loss per lap behind it.
    # rejoining (bool per car, None = none): follow_loss's rejoin term
    n = len(start)
    rejoining = np.zeros(n, dtype=bool) if rejoining is None else np.asarray(rejoining, dtype=bool)
    same = holder[None, :] & (group[None, :] == group[:, None]) & ~np.eye(n, dtype=bool)
    ahead, has = nearest_ahead(same, np.broadcast_to(start, (n, n)), start)
    has &= holder
    gap = np.where(has, start - start[ahead], np.inf)
    in_train = has & (gap < DRS_GAP_S)
    advantage = expected[ahead] - expected
    passed = has & passes(gap, advantage, in_train[ahead], drs_enabled, overtake, overtake_factor)
    reachable = np.where(has, gap, 0.0)
    # a passing car loses the dirty air only: pace advantage 0
    base = follow_loss(reachable, np.where(passed, 0.0, advantage), 0.0, follow, rejoining)
    weight = np.where(passed, 0.0, follow_weight(reachable, follow))
    base, weight = np.where(has, base, 0.0), np.where(has, weight, 0.0)
    # front to back, so a holder's loss is known before the car behind it
    # (on Python floats: the same arithmetic as numpy's, without its per-item cost)
    loss = [0.0] * n
    base, weight, ahead_of, holds = base.tolist(), weight.tolist(), ahead.tolist(), has.tolist()
    for i in np.argsort(start, kind="stable").tolist():
        if holds[i]:
            loss[i] = base[i] + weight[i] * loss[ahead_of[i]]
    return np.array(loss), in_train


def project_rejoin(order_start_s, expected_lap_s, on_lead_lap, in_pit, stopping, pit_loss_s, new_lap_s,
                   neutral_laps, follow, drs_enabled, horizon=HORIZON_LAPS, overtake=None, overtake_factor=1.0,
                   rejoining=None):
    """Projected rejoin of each stopping car (see the module docstring).

    order_start_s, expected_lap_s, on_lead_lap, in_pit: one entry per running
    car in race order. stopping: indices into that order; pit_loss_s (incl.
    the SC/VSC factor), new_lap_s, neutral_laps (0..horizon): one per
    stopping car. follow: overtake_model.circuit_follow_params. overtake:
    the pass model (config/overtake_model.json when None); overtake_factor:
    the circuit's odds factor (1 = average circuit; callers pass
    overtake_model.circuit_overtake_factor for the real circuit). rejoining:
    bool per running car (None = all False), the field's cars within
    REJOIN_FOLLOW_LAPS after their out-lap, for their own follow losses. The
    stopping car is always rejoining: every horizon lap is within
    REJOIN_FOLLOW_LAPS after its out-lap.
    """
    start = np.asarray(order_start_s, dtype=float)
    expected = np.asarray(expected_lap_s, dtype=float)
    lead = np.asarray(on_lead_lap, dtype=bool)
    pit = np.asarray(in_pit, dtype=bool)
    cars = np.asarray(stopping, dtype=int).reshape(-1)
    loss_s = np.asarray(pit_loss_s, dtype=float).reshape(-1)
    new_lap = np.asarray(new_lap_s, dtype=float).reshape(-1)
    neutral = np.asarray(neutral_laps, dtype=int).reshape(-1)
    overtake = default_overtake_model() if overtake is None else overtake
    n, m = len(start), len(cars)
    rows = np.arange(m)

    rejoin = start[cars] + loss_s
    times = np.broadcast_to(start, (m, n))
    others = np.arange(n)[None, :] != cars[:, None]
    ahead_road = others & (times < rejoin[:, None])
    behind_road = others & ~ahead_road
    behind_by = times - rejoin[:, None]

    rival = others & ~pit[None, :]
    my_lead = lead[cars][:, None]
    rivals_ahead = rival & ((lead[None, :] & ~my_lead) | ((lead[None, :] == my_lead) & ahead_road))
    rejoin_position = 1 + rivals_ahead.sum(axis=1)
    # 1 + the cars before it in the order that are not in the pit lane
    racing = ~pit
    position = 1 + (np.cumsum(racing) - racing)[cars]

    holder = ~pit
    field_loss, in_train = field_losses(start, expected, holder, lead, follow, drs_enabled, overtake, overtake_factor,
                                         rejoining)
    holders = rival & (lead[None, :] == my_lead)
    first, has_first = nearest_ahead(holders, times, rejoin)
    drs_train_ahead = has_first & (rejoin - start[first] <= MAX_ATTACK_GAP_S) & in_train[first]

    # the horizon, lap by lap: t my line time, line the holders' line times
    t, line = rejoin.copy(), times.copy()
    unpassed = holders.copy()
    cost = np.zeros(m)
    field_lap = expected + field_loss
    for lap in range(1, horizon + 1):
        green = lap > neutral
        # every car on a green lap: np.where(green, x, 0.0) is x itself
        all_green = bool(green.all())
        index, has = nearest_ahead(unpassed, line, t)
        if not has.any():
            # nobody left to meet: the rest of the horizon costs nothing
            break
        gap = np.where(has, t - line[rows, index], 0.0)
        advantage = expected[index] - new_lap
        meets = has if all_green else has & green
        passed = meets.copy()
        if meets.any():
            passed &= passes(gap, advantage, in_train[index], drs_enabled, overtake, overtake_factor)
        held = meets & ~passed
        # a pass costs the dirty air only (pace advantage and holder's loss 0);
        # the horizon lies within REJOIN_FOLLOW_LAPS after the out-lap
        lap_cost = np.where(meets, follow_loss(gap, np.where(passed, 0.0, advantage),
                                               np.where(passed, 0.0, field_loss[index]), follow,
                                               rejoining=lap <= REJOIN_FOLLOW_LAPS), 0.0)
        next_line = line + (field_lap if all_green else np.where(green[:, None], field_lap, 0.0))
        end = t + (new_lap + lap_cost if all_green else np.where(green, new_lap + lap_cost, 0.0))
        holder_end = next_line[rows, index]
        floored = held & (end < holder_end + FOLLOW_GAP_QUANTILES_S[0])
        end = np.where(floored, holder_end + HELD_UP_GAP_S, end)
        cost += end - t - new_lap if all_green else np.where(green, end - t - new_lap, 0.0)
        unpassed[rows[passed], index[passed]] = False
        t, line = end, next_line

    return {
        "rejoin_position": rejoin_position,
        "positions_lost": rejoin_position - position,
        "cars_ahead_1s": (ahead_road & (-behind_by <= DRS_GAP_S)).sum(axis=1),
        "cars_ahead_2_5s": (ahead_road & (-behind_by <= MAX_ATTACK_GAP_S)).sum(axis=1),
        "cars_behind_1s": (behind_road & (behind_by <= DRS_GAP_S)).sum(axis=1),
        "drs_train_ahead": drs_train_ahead,
        "traffic_cost_s": cost,
        "clear_air": ~(ahead_road & (-behind_by <= MAX_ATTACK_GAP_S)).any(axis=1),
    }
