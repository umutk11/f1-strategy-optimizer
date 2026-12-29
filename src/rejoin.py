"""Rejoin projection: where a car rejoins if it stops now, and what the traffic there costs.

It generalises stop_gain's rejoin cost (follow_loss at one gap behind one
car) to the whole field. Inputs are the start-of-lap state, as for the stop
gain: a car stopping at the end of the lap rejoins pit_loss_s after its
start-of-lap time, among the other cars at their start-of-lap times
(stop_gain_data.rejoin_gaps). Each stopping car is projected on its own; the
other cars stay out. Expected values only: no random draws. The arithmetic
runs on Python floats, car by car, with the float operations of the
vectorised formulas (numpy's per-call cost on a race's ~20 cars was most of
the projection's time); passes and follow_loss keep their array forms for
other callers.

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

from bisect import bisect_left
from functools import lru_cache

import numpy as np

from src.overtake_data import DRS_GAP_S
from src.overtake_model import (DIRTY_AIR_GAP_S, FOLLOW_GAP_QUANTILES_S, GAP_LEVELS, MAX_ATTACK_GAP_S,
                                REJOIN_FOLLOW_LAPS, SLIPSTREAM_GAP_S, battle_logistic, battle_overtake_probability,
                                battle_weights, follow_loss, follow_weight, load_overtake_model, measured_pace_advantage,
                                overtake_probability)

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


def scalar_rules(follow, drs_enabled, overtake, overtake_factor, true_pace=False):
    # (pass rule, follow loss) on one row of plain floats, with the float
    # operations of passes and follow_loss's array form. true_pace: the pace
    # advantages are the simulator's true ones, which the pass rule reads on
    # the measured scale the pass model is fitted on, as the pass draw does
    # (overtake_model.measured_pace_advantage; without the draw's logit
    # shift), when the model's "true_pace" says so (rejoin_projection)
    dirty, share, reach_gap = follow["dirty_air_s"], follow["follow_share"], follow["follow_gap_s"]
    tow, slip = follow["tow_share"], follow.get("slipstream_s", 0.0)
    slip_gap, rejoin_share = follow.get("slipstream_gap_s", SLIPSTREAM_GAP_S), follow.get("rejoin_pace_share", 0.0)
    drs_enabled = bool(drs_enabled)
    weights = battle_weights(overtake["coefficients"])
    measured = true_pace and overtake.get("true_pace", {}).get("rejoin_projection", False)

    def passes_one(gap, advantage, defender_in_train):
        if not gap <= MAX_ATTACK_GAP_S:
            return False
        if measured:
            advantage = measured_pace_advantage(overtake, advantage)
        if weights is None:
            return battle_overtake_probability(overtake, gap, advantage, 0.0, gap < DRS_GAP_S and drs_enabled,
                                               bool(defender_in_train) and drs_enabled, overtake_factor) >= PASS_ODDS
        return battle_logistic(weights, overtake["intercept"], gap, advantage, 0.0, gap < DRS_GAP_S and drs_enabled,
                               bool(defender_in_train) and drs_enabled, overtake_factor, 0.0, 0.0, 0) >= PASS_ODDS

    def loss_one(gap, pace, defender_loss, rejoining):
        reach = min(max(1 - gap / reach_gap, 0.0), 1.0)
        return (dirty * min(max(1 - gap / DIRTY_AIR_GAP_S, 0.0), 1.0)
                + share * reach * (defender_loss + max(pace, 0.0))
                + tow * reach * min(pace, 0.0)
                + slip * min(max(1 - gap / slip_gap, 0.0), 1.0)
                + rejoin_share * rejoining * reach * max(pace, 0.0))

    return passes_one, loss_one, share, reach_gap


def nearest_of(candidates, times, reference):
    # nearest_ahead of one row: (index of the latest candidate time before
    # reference, the first such index on a tie; 0 when there is none, whether there is one)
    best, index = -np.inf, -1
    for j in candidates:
        time = times[j]
        if time < reference and time > best:
            best, index = time, j
    return (index, True) if index >= 0 else (0, False)


def field_rows(start, expected, holder, group, rules, rejoining):
    # field_losses on lists: (loss per lap, in a DRS train, holder ahead, has one)
    passes_one, loss_one, share, reach_gap = rules
    n = len(start)
    ahead, has = [0] * n, [False] * n
    if any(time != time for time in start):
        # NaN times: nearest_ahead's comparisons, car by car
        members = {}
        for j in range(n):
            if holder[j]:
                members.setdefault(group[j], []).append(j)
        for i in range(n):
            if holder[i]:
                ahead[i], has[i] = nearest_of([j for j in members[group[i]] if j != i], start, start[i])
    else:
        # each group's holders by (time, index): the nearest ahead of a car is
        # the first of the latest time before its own (nearest_of's tie rule)
        members = {}
        for j in sorted(range(n), key=lambda j: (start[j], j)):
            if holder[j]:
                members.setdefault(group[j], []).append(j)
        times = {key: [start[j] for j in order] for key, order in members.items()}
        for i in range(n):
            if holder[i]:
                order, line = members[group[i]], times[group[i]]
                before = bisect_left(line, start[i])
                if before:
                    ahead[i], has[i] = order[bisect_left(line, line[before - 1])], True
    gap = [start[i] - start[ahead[i]] if has[i] else np.inf for i in range(n)]
    in_train = [has[i] and gap[i] < DRS_GAP_S for i in range(n)]
    base, weight = [0.0] * n, [0.0] * n
    for i in range(n):
        if has[i]:
            advantage = expected[ahead[i]] - expected[i]
            passed = passes_one(gap[i], advantage, in_train[ahead[i]])
            # a passing car loses the dirty air only: pace advantage 0
            base[i] = loss_one(gap[i], 0.0 if passed else advantage, 0.0, float(rejoining[i]))
            weight[i] = 0.0 if passed else share * min(max(1 - gap[i] / reach_gap, 0.0), 1.0)
    # front to back, so a holder's loss is known before the car behind it
    loss = [0.0] * n
    for i in sorted(range(n), key=start.__getitem__):
        if has[i]:
            loss[i] = base[i] + weight[i] * loss[ahead[i]]
    return loss, in_train


def field_losses(start, expected, holder, group, follow, drs_enabled, overtake, overtake_factor, rejoining=None):
    # per car: its holder ahead, whether it is within DRS range of it (it is
    # in a DRS train for the car behind) and its loss per lap behind it.
    # rejoining (bool per car, None = none): follow_loss's rejoin term
    start = np.asarray(start, dtype=float).tolist()
    n = len(start)
    rejoining = [False] * n if rejoining is None else np.asarray(rejoining, dtype=bool).tolist()
    loss, in_train = field_rows(start, np.asarray(expected, dtype=float).tolist(),
                                np.asarray(holder, dtype=bool).tolist(), np.asarray(group).tolist(),
                                scalar_rules(follow, drs_enabled, overtake, overtake_factor), rejoining)
    return np.array(loss), np.array(in_train, dtype=bool)


def project_rejoin(order_start_s, expected_lap_s, on_lead_lap, in_pit, stopping, pit_loss_s, new_lap_s,
                   neutral_laps, follow, drs_enabled, horizon=HORIZON_LAPS, overtake=None, overtake_factor=1.0,
                   rejoining=None, true_pace=False):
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
    REJOIN_FOLLOW_LAPS after its out-lap. true_pace: the expected laps are
    the simulator's true pace (scalar_rules).
    """
    projection = RejoinProjection(order_start_s, expected_lap_s, on_lead_lap, in_pit, stopping, pit_loss_s,
                                  new_lap_s, neutral_laps, follow, drs_enabled, horizon, overtake, overtake_factor,
                                  rejoining, true_pace)
    out = projection.outputs()
    out["traffic_cost_s"] = np.array(projection.traffic_costs(range(len(projection.cars))), dtype=float)
    return out


class RejoinProjection:
    # project_rejoin in two parts: everything but the traffic cost at once
    # (outputs, with the field's losses), and the horizon's traffic cost for
    # chosen rows (traffic_costs). The horizon stops early when none of the
    # rows it runs has a car left to meet, so a row's cost can differ from
    # its cost in another batch by the rounding of t + lap - t - lap on the
    # laps in between (~1e-14 s). cost_floor: a lower bound of each row's
    # traffic cost, for a caller that can skip the rows whose cost cannot
    # change its decision.
    def __init__(self, order_start_s, expected_lap_s, on_lead_lap, in_pit, stopping, pit_loss_s, new_lap_s,
                 neutral_laps, follow, drs_enabled, horizon=HORIZON_LAPS, overtake=None, overtake_factor=1.0,
                 rejoining=None, true_pace=False):
        start = np.asarray(order_start_s, dtype=float).tolist()
        expected = np.asarray(expected_lap_s, dtype=float).tolist()
        lead = np.asarray(on_lead_lap, dtype=bool).tolist()
        pit = np.asarray(in_pit, dtype=bool).tolist()
        cars = np.asarray(stopping, dtype=int).reshape(-1).tolist()
        loss_s = np.asarray(pit_loss_s, dtype=float).reshape(-1).tolist()
        overtake = default_overtake_model() if overtake is None else overtake
        n = len(start)
        rejoining = [False] * n if rejoining is None else np.asarray(rejoining, dtype=bool).tolist()
        self.follow, self.horizon = follow, horizon
        self.rules = rules = scalar_rules(follow, drs_enabled, overtake, overtake_factor, true_pace)
        self.start, self.expected, self.cars = start, expected, cars
        self.new_lap = np.asarray(new_lap_s, dtype=float).reshape(-1).tolist()
        self.neutral = np.asarray(neutral_laps, dtype=int).reshape(-1).tolist()

        # 1 + the cars before it in the order that are not in the pit lane
        before, racing_before = 0, []
        for j in range(n):
            racing_before.append(before)
            before += not pit[j]
        self.field_loss, self.in_train = field_rows(start, expected, [not p for p in pit], lead, rules, rejoining)
        in_train = self.in_train
        self.field_lap = [e + f for e, f in zip(expected, self.field_loss)]

        self.rejoin = rejoin = [start[car] + loss for car, loss in zip(cars, loss_s)]
        rejoin_position, positions_lost, drs_train_ahead, clear_air = [], [], [], []
        ahead_1s, ahead_2_5s, behind_1s, self.holders = [], [], [], []
        # per row: the smallest expected lap among its holders (cost_floor)
        self.fastest = []
        for car, t in zip(cars, rejoin):
            my_lead = lead[car]
            rivals_ahead = close_1 = close_2_5 = close_behind = 0
            holders = []
            fastest = np.inf
            for j in range(n):
                if j == car:
                    continue
                ahead_road = start[j] < t
                behind_by = start[j] - t
                if ahead_road:
                    close_1 += -behind_by <= DRS_GAP_S
                    close_2_5 += -behind_by <= MAX_ATTACK_GAP_S
                else:
                    close_behind += behind_by <= DRS_GAP_S
                if not pit[j]:
                    if lead[j] == my_lead:
                        holders.append(j)
                        rivals_ahead += ahead_road
                        if expected[j] < fastest:
                            fastest = expected[j]
                    else:
                        rivals_ahead += lead[j] and not my_lead
            self.fastest.append(fastest if holders else None)
            rejoin_position.append(1 + rivals_ahead)
            positions_lost.append(1 + rivals_ahead - (1 + racing_before[car]))
            first, has_first = nearest_of(holders, start, t)
            drs_train_ahead.append(has_first and t - start[first] <= MAX_ATTACK_GAP_S and in_train[first])
            ahead_1s.append(close_1)
            ahead_2_5s.append(close_2_5)
            behind_1s.append(close_behind)
            clear_air.append(close_2_5 == 0)
            self.holders.append(holders)
        self._outputs = {
            "rejoin_position": np.array(rejoin_position, dtype=int),
            "positions_lost": np.array(positions_lost, dtype=int),
            "cars_ahead_1s": np.array(ahead_1s, dtype=int),
            "cars_ahead_2_5s": np.array(ahead_2_5s, dtype=int),
            "cars_behind_1s": np.array(behind_1s, dtype=int),
            "drs_train_ahead": np.array(drs_train_ahead, dtype=bool),
            "clear_air": np.array(clear_air, dtype=bool),
        }

    def outputs(self):
        # project_rejoin's keys but traffic_cost_s
        return dict(self._outputs)

    def cost_floor(self, margin=1e-9):
        # A lower bound of each row's traffic_cost_s, None when the follow
        # parameters give none (a negative share). A horizon lap costs
        # end - t - lap: 0 when it meets nobody or is neutral, else at least
        # its follow loss (the order floor only adds). With a reach r in
        # [0, 1] that loss is dirty air + slipstream (each at least min(x, 0))
        # + r x ((follow_share + rejoin_pace_share) x max(pace advantage, 0)
        # + follow_share x holder's loss) + tow_share x r x min(pace
        # advantage, 0): at least min(dirty air, 0) + min(slipstream, 0) +
        # follow_share x min(holder's loss, 0) + tow_share x min(pace
        # advantage, 0) when the shares and their sum are not negative, the
        # holder's loss and pace advantage at their smallest over the row's
        # holders (a pass costs the dirty air and slipstream only). margin
        # covers the rounding of the horizon's sums.
        follow = self.follow
        share, tow = follow["follow_share"], follow["tow_share"]
        if share < 0 or tow < 0 or share + min(follow.get("rejoin_pace_share", 0.0), 0.0) < 0:
            return None
        fixed = min(follow["dirty_air_s"], 0.0) + min(follow.get("slipstream_s", 0.0), 0.0)
        loss_low = min(self.field_loss, default=0.0)
        floors = []
        for r, fastest in enumerate(self.fastest):
            if fastest is None:
                floors.append(-margin)
                continue
            lap_low = fixed + share * min(loss_low, 0.0) + tow * min(fastest - self.new_lap[r], 0.0)
            green_laps = max(self.horizon - max(self.neutral[r], 0), 0)
            floors.append(green_laps * min(lap_low, 0.0) - margin)
        return floors

    def traffic_costs(self, rows):
        # traffic_cost_s of the given rows (indices into stopping), run as one batch
        rows = list(rows)
        passes_one, loss_one = self.rules[0], self.rules[1]
        expected, field_loss, field_lap, in_train = self.expected, self.field_loss, self.field_lap, self.in_train
        new_lap = [self.new_lap[r] for r in rows]
        neutral = [self.neutral[r] for r in rows]
        m = len(rows)
        # the horizon, lap by lap: t my line time, line the holders' line times
        # (rows on the same laps share them)
        t = [self.rejoin[r] for r in rows]
        lines = [self.start] * m
        unpassed = [list(self.holders[r]) for r in rows]
        cost = [0.0] * m
        for lap in range(1, self.horizon + 1):
            found = [nearest_of(unpassed[r], lines[r], t[r]) for r in range(m)]
            if not any(has for _, has in found):
                # nobody left to meet: the rest of the horizon costs nothing
                break
            moved = {}
            for r in range(m):
                index, has = found[r]
                line = lines[r]
                green = lap > neutral[r]
                gap = t[r] - line[index] if has else 0.0
                advantage = expected[index] - new_lap[r]
                meets = has and green
                passed = meets and passes_one(gap, advantage, in_train[index])
                # a pass costs the dirty air only (pace advantage and holder's loss 0);
                # the horizon lies within REJOIN_FOLLOW_LAPS after the out-lap
                lap_cost = (loss_one(gap, 0.0 if passed else advantage, 0.0 if passed else field_loss[index],
                                     float(lap <= REJOIN_FOLLOW_LAPS)) if meets else 0.0)
                if green:
                    key = id(line)
                    next_line = moved.get(key)
                    if next_line is None:
                        next_line = moved[key] = [a + b for a, b in zip(line, field_lap)]
                    end = t[r] + (new_lap[r] + lap_cost)
                else:
                    next_line = line
                    end = t[r] + 0.0
                holder_end = next_line[index]
                if meets and not passed and end < holder_end + FOLLOW_GAP_QUANTILES_S[0]:
                    end = holder_end + HELD_UP_GAP_S
                if green:
                    cost[r] += end - t[r] - new_lap[r]
                else:
                    cost[r] += 0.0
                if passed:
                    unpassed[r] = [j for j in unpassed[r] if j != index]
                t[r], lines[r] = end, next_line
        return cost


def rejoin_bounds(order_start_s, expected_lap_s, on_lead_lap, in_pit, stopping, pit_loss_s, new_lap_s, neutral_laps,
                  follow, horizon=HORIZON_LAPS, margin=1e-9):
    """Bounds of project_rejoin's terms without the projection: (lowest
    positions_lost, lowest traffic_cost_s) per stopping car, or None when
    there are none (times not in order, a pit loss not above 0, negative
    follow shares). clear_air and drs_train_ahead are only bounded by True.

    The order is by start-of-lap time, so the cars before a stopping car are
    still ahead at its rejoin: it loses no place but to the lapped cars
    before it (a lapped car itself loses none). The traffic cost floor is
    RejoinProjection.cost_floor's with each field car's loss per lap
    bounded front to back (a loss is at least min(dirty air, 0) +
    min(slipstream, 0) + tow_share x min(pace advantage on the cars ahead,
    0) + follow_share x min(their losses, 0)), not computed.
    """
    start = np.asarray(order_start_s, dtype=float).tolist()
    expected = np.asarray(expected_lap_s, dtype=float).tolist()
    lead = np.asarray(on_lead_lap, dtype=bool).tolist()
    pit = np.asarray(in_pit, dtype=bool).tolist()
    cars = np.asarray(stopping, dtype=int).reshape(-1).tolist()
    loss_s = np.asarray(pit_loss_s, dtype=float).reshape(-1).tolist()
    new_lap = np.asarray(new_lap_s, dtype=float).reshape(-1).tolist()
    neutral = np.asarray(neutral_laps, dtype=int).reshape(-1).tolist()
    share, tow = follow["follow_share"], follow["tow_share"]
    if (share < 0 or tow < 0 or share + min(follow.get("rejoin_pace_share", 0.0), 0.0) < 0
            or not all(a <= b for a, b in zip(start, start[1:])) or not all(loss > 0 for loss in loss_s)
            or any(x != x for x in expected)):
        return None
    fixed = min(follow["dirty_air_s"], 0.0) + min(follow.get("slipstream_s", 0.0), 0.0)
    n = len(start)
    # the field's loss per lap, bounded front to back per lap group behind
    # each car's holder (field_rows' car ahead: the first holder of the
    # latest earlier block of equal times)
    loss_low = 0.0
    state = {}  # group -> (expected lap, loss bound) of the holder of the cars behind
    firsts = {}  # the current block's first holder per group
    block_time = None
    # the two smallest (expected lap, index) of each group's holders (the
    # fastest holder of a car is the group's fastest other car)
    smallest = {}
    lapped_before, before = [], 0
    for k in range(n):
        lapped_before.append(before)
        if start[k] != block_time:
            if firsts:
                state.update(firsts)
                firsts = {}
            block_time = start[k]
        if pit[k]:
            continue
        group, value = lead[k], expected[k]
        before += not group
        ahead = state.get(group)
        if ahead is None:
            low = 0.0
        else:
            low = fixed + tow * min(ahead[0] - value, 0.0) + share * min(ahead[1], 0.0)
            if low < loss_low:
                loss_low = low
        if group not in firsts:
            firsts[group] = (value, low)
        # indices come in order, so a tie keeps the earlier car
        best = smallest.get(group)
        if best is None:
            smallest[group] = [(value, k)]
        elif len(best) == 1:
            if value < best[0][0]:
                best.insert(0, (value, k))
            else:
                best.append((value, k))
        elif value < best[1][0]:
            best[1] = (value, k)
            if value < best[0][0]:
                best[0], best[1] = best[1], best[0]
    low_lost, floors = [], []
    for r, car in enumerate(cars):
        group = lead[car]
        low_lost.append(-lapped_before[car] if group else 0)
        others = [value for value, j in smallest.get(group, ()) if j != car]
        if not others:
            floors.append(-margin)
            continue
        lap_low = fixed + share * min(loss_low, 0.0) + tow * min(others[0] - new_lap[r], 0.0)
        green_laps = max(horizon - max(neutral[r], 0), 0)
        floors.append(green_laps * min(lap_low, 0.0) - margin)
    return low_lost, floors
