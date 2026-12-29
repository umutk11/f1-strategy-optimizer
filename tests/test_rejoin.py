import inspect

import numpy as np
import pytest

from src.overtake_model import FOLLOW_PARAMS, battle_overtake_probability, load_overtake_model, measured_pace_advantage
from src.rejoin import HORIZON_LAPS, PASS_ODDS, RejoinProjection, project_rejoin, rejoin_bounds, scalar_rules

KEYS = ("rejoin_position", "positions_lost", "cars_ahead_1s", "cars_ahead_2_5s", "cars_behind_1s",
        "drs_train_ahead", "traffic_cost_s", "clear_air")
LAP_S = 82.0
# a circuit with a tow: slipstream worth 0.3 s nose to tail, gone at 2.5 s
TOW_FOLLOW = {**FOLLOW_PARAMS, "slipstream_s": -0.3, "slipstream_gap_s": 2.5}


def project(start, stopping, pit_loss, new_lap, expected=None, on_lead_lap=None, in_pit=None,
            neutral=0, follow=FOLLOW_PARAMS, drs_enabled=True):
    start = np.asarray(start, dtype=float)
    n = len(start)
    stopping = np.atleast_1d(np.asarray(stopping, dtype=int))
    m = len(stopping)
    return project_rejoin(
        order_start_s=start,
        expected_lap_s=np.full(n, LAP_S) if expected is None else np.asarray(expected, dtype=float),
        on_lead_lap=np.ones(n, dtype=bool) if on_lead_lap is None else np.asarray(on_lead_lap, dtype=bool),
        in_pit=np.zeros(n, dtype=bool) if in_pit is None else np.asarray(in_pit, dtype=bool),
        stopping=stopping,
        pit_loss_s=np.broadcast_to(np.asarray(pit_loss, dtype=float), (m,)).copy(),
        new_lap_s=np.broadcast_to(np.asarray(new_lap, dtype=float), (m,)).copy(),
        neutral_laps=np.broadcast_to(np.asarray(neutral, dtype=int), (m,)).copy(),
        follow=follow, drs_enabled=drs_enabled)


def test_returns_the_contract_keys_per_stopping_car():
    result = project([0.0, 5.0, 10.0], [0, 2], 20.0, LAP_S - 1)
    assert set(result) == set(KEYS)
    assert all(len(result[key]) == 2 for key in KEYS)


def test_rejoin_into_a_train_costs_more_than_clear_air():
    # the leader (0 s) stops 1 s/lap faster on the new set and rejoins 0.6 s
    # behind the last car of a 4-car DRS train (10.0 .. 11.8 s), behind a
    # lone car, or in clear air
    train = project([0.0, 10.0, 10.6, 11.2, 11.8], 0, 12.4, LAP_S - 1)
    lone = project([0.0, 5.0, 8.0, 11.8, 30.0], 0, 12.4, LAP_S - 1)
    clear = project([0.0, 10.0, 10.6, 11.2, 11.8], 0, 5.0, LAP_S - 1)

    assert train["drs_train_ahead"][0] and not train["clear_air"][0]
    assert train["cars_ahead_1s"][0] == 1 and train["cars_ahead_2_5s"][0] == 4
    assert train["rejoin_position"][0] == 5 and train["positions_lost"][0] == 4
    assert not lone["drs_train_ahead"][0]
    assert clear["clear_air"][0] and clear["rejoin_position"][0] == 1
    assert clear["traffic_cost_s"][0] == 0.0
    assert train["traffic_cost_s"][0] > lone["traffic_cost_s"][0] > 0


def test_tow_can_make_cost_negative():
    # rejoin 1.5 s behind a car of the same pace: no dirty air, no pull, only
    # the circuit's slipstream
    towed = project([0.0, 20.0], 0, 21.5, LAP_S, follow=TOW_FOLLOW)
    pooled = project([0.0, 20.0], 0, 21.5, LAP_S)
    assert towed["traffic_cost_s"][0] < 0
    assert pooled["traffic_cost_s"][0] == pytest.approx(0.0)


def test_rejoin_beyond_last_car_and_ahead_of_leader():
    start = [0.0, 1.0, 2.0, 3.0, 4.0]
    beyond = project(start, 2, 100.0, LAP_S - 1)
    assert beyond["rejoin_position"][0] == 5 and beyond["positions_lost"][0] == 2
    assert beyond["cars_behind_1s"][0] == 0
    assert beyond["cars_ahead_1s"][0] == 0 and beyond["clear_air"][0]
    assert beyond["traffic_cost_s"][0] == 0.0

    leader = project([0.0, 3.0, 4.0], 0, 0.5, LAP_S - 1)
    assert leader["rejoin_position"][0] == 1 and leader["positions_lost"][0] == 0
    assert leader["cars_ahead_2_5s"][0] == 0 and not leader["drs_train_ahead"][0]
    assert leader["traffic_cost_s"][0] == 0.0

    alone = project([0.0], 0, 25.0, LAP_S - 1)
    assert alone["rejoin_position"][0] == 1 and alone["traffic_cost_s"][0] == 0.0

    nobody = project([0.0, 1.0], np.array([], dtype=int), [], [])
    assert all(len(nobody[key]) == 0 for key in KEYS)


def test_lapped_and_pit_lane_cars_are_traffic_not_rivals():
    # race order: L, S (stops), P (on its in/out lap), A, X (lapped, on the road
    # just ahead of where S rejoins), Y (lapped, just behind it)
    start = [0.0, 1.0, 20.2, 30.0, 20.4, 21.5]
    lead = [True, True, True, True, False, False]
    pit = [False, False, True, False, False, False]
    result = project(start, 1, 20.0, LAP_S - 1, on_lead_lap=lead, in_pit=pit)
    # on the road: P and X within 1 s ahead, Y within 1 s behind
    assert result["cars_ahead_1s"][0] == 2 and result["cars_behind_1s"][0] == 1
    assert not result["clear_air"][0]
    # rivals: only L is ahead; P and X are not ranked against S
    assert result["rejoin_position"][0] == 2 and result["positions_lost"][0] == 0
    # nobody that holds S up is in reach (X lapped, P in the pit lane), and
    # P and X 0.2 s apart are not a DRS train
    assert result["traffic_cost_s"][0] == 0.0
    assert not result["drs_train_ahead"][0]

    # the same P racing on the lead lap is a rival and holds S up
    racing = project(start, 1, 20.0, LAP_S - 1, on_lead_lap=lead)
    assert racing["rejoin_position"][0] == 3 and racing["positions_lost"][0] == 1
    assert racing["traffic_cost_s"][0] > 0


def test_neutral_laps_cost_nothing():
    start = [0.0, 10.0, 10.6, 11.2, 11.8]
    costs = [project(start, 0, 12.4, LAP_S - 1, neutral=k)["traffic_cost_s"][0] for k in range(HORIZON_LAPS + 1)]
    assert costs[HORIZON_LAPS] == 0.0
    assert costs[0] > costs[1] > costs[2] > costs[3]
    # the position and the cars around the rejoin do not depend on it
    neutral = project(start, 0, 12.4, LAP_S - 1, neutral=HORIZON_LAPS)
    green = project(start, 0, 12.4, LAP_S - 1)
    for key in KEYS:
        if key != "traffic_cost_s":
            np.testing.assert_array_equal(neutral[key], green[key])


def field():
    start = np.array([0.0, 0.8, 1.5, 4.0, 4.6, 9.0, 9.7, 10.3, 25.0, 26.1, 40.0, 33.0])
    expected = LAP_S + np.array([0.0, 0.1, -0.2, 0.3, 0.0, 0.5, 0.2, 0.4, 0.6, 0.1, 1.0, 1.5])
    lead = np.array([True] * 10 + [False] * 2)
    pit = np.zeros(12, dtype=bool)
    pit[6] = True
    return start, expected, lead, pit


@pytest.mark.parametrize("follow", [FOLLOW_PARAMS, TOW_FOLLOW])
def test_vectorised_matches_scalar(follow):
    start, expected, lead, pit = field()
    stopping = np.array([0, 2, 3, 5, 7, 9, 11])
    pit_loss = np.array([9.5, 3.0, 6.2, 16.0, 0.4, 20.0, 5.0])
    new_lap = expected[stopping] - np.array([1.2, 0.3, 0.8, 1.5, 0.0, 2.0, 0.5])
    neutral = np.array([0, 1, 0, 2, 0, 3, 0])
    common = dict(order_start_s=start, expected_lap_s=expected, on_lead_lap=lead, in_pit=pit,
                  follow=follow, drs_enabled=True)
    together = project_rejoin(stopping=stopping, pit_loss_s=pit_loss, new_lap_s=new_lap, neutral_laps=neutral,
                              **common)
    for i, car in enumerate(stopping):
        alone = project_rejoin(stopping=stopping[i:i + 1], pit_loss_s=pit_loss[i:i + 1],
                               new_lap_s=new_lap[i:i + 1], neutral_laps=neutral[i:i + 1], **common)
        for key in KEYS:
            assert alone[key][0] == pytest.approx(together[key][i]), (car, key)


def test_no_random_draws(monkeypatch):
    assert not {"rng", "seed", "random_state"} & set(inspect.signature(project_rejoin).parameters)
    start, expected, lead, pit = field()
    first = project(start, [0, 3, 5], [9.5, 6.2, 16.0], [81.0, 81.5, 80.0], expected, lead, pit)

    def no_draw(*args, **kwargs):
        raise AssertionError("project_rejoin drew a random number")

    monkeypatch.setattr(np.random, "default_rng", no_draw)
    monkeypatch.setattr(np.random, "random", no_draw)
    monkeypatch.setattr(np.random, "normal", no_draw)
    second = project(start, [0, 3, 5], [9.5, 6.2, 16.0], [81.0, 81.5, 80.0], expected, lead, pit)
    for key in KEYS:
        np.testing.assert_array_equal(first[key], second[key])


def test_rejoin_pace_share_applies_to_the_stopping_car_and_rejoining_field_cars():
    # the stopping car (1 s/lap faster) is held up behind a lone car: with a
    # negative rejoin_pace_share it takes on less of its pace advantage
    share = {**FOLLOW_PARAMS, "rejoin_pace_share": -0.2}
    start = [0.0, 10.0, 30.0]
    plain = project(start, 0, 10.6, LAP_S - 1)
    rejoin = project(start, 0, 10.6, LAP_S - 1, follow=share)
    assert 0 < rejoin["traffic_cost_s"][0] < plain["traffic_cost_s"][0]

    # a field car just out of its own stop and stuck behind a slower car
    # loses less per lap when flagged rejoining; the stopping car behind it
    # takes on that loss
    start = [0.0, 10.0, 10.5]
    expected = [LAP_S - 1.0, LAP_S, LAP_S - 0.4]
    common = dict(order_start_s=np.array(start), expected_lap_s=np.array(expected),
                  on_lead_lap=np.ones(3, dtype=bool), in_pit=np.zeros(3, dtype=bool), stopping=np.array([0]),
                  pit_loss_s=np.array([11.0]), new_lap_s=np.array([LAP_S - 1.2]), neutral_laps=np.array([0]),
                  follow=share, drs_enabled=True)
    default = project_rejoin(**common)
    none = project_rejoin(**common, rejoining=np.zeros(3, dtype=bool))
    flagged = project_rejoin(**common, rejoining=np.array([False, False, True]))
    assert default["traffic_cost_s"][0] == none["traffic_cost_s"][0]
    assert flagged["traffic_cost_s"][0] < none["traffic_cost_s"][0]


@pytest.mark.parametrize("follow", [FOLLOW_PARAMS, TOW_FOLLOW, {**FOLLOW_PARAMS, "rejoin_pace_share": -0.2}])
def test_bounds_are_below_the_projection(follow):
    # rejoin_bounds and cost_floor are lower bounds of positions_lost and
    # traffic_cost_s (choose_stops skips the cars whose draw they settle)
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(2, 21))
        start = np.sort(rng.uniform(0, 40, n))
        start = np.round(start, 0) if rng.random() < 0.3 else start
        expected = LAP_S + rng.normal(0, 0.8, n)
        m = int(rng.integers(1, n + 1))
        stopping = rng.choice(n, m, replace=False)
        kwargs = dict(order_start_s=start - start.min(), expected_lap_s=expected, on_lead_lap=rng.random(n) < 0.85,
                      in_pit=rng.random(n) < 0.1, stopping=stopping, pit_loss_s=rng.uniform(5, 30, m),
                      new_lap_s=expected[stopping] - rng.uniform(-0.5, 2, m), neutral_laps=rng.integers(0, 4, m),
                      follow=follow)
        exact = project_rejoin(**kwargs, drs_enabled=True, rejoining=rng.random(n) < 0.3)
        lost, floor = rejoin_bounds(**kwargs)
        assert np.all(exact["positions_lost"] >= np.array(lost))
        assert np.all(exact["traffic_cost_s"] >= np.array(floor))
        projection = RejoinProjection(**kwargs, drs_enabled=True)
        assert np.all(project_rejoin(**kwargs, drs_enabled=True)["traffic_cost_s"]
                      >= np.array(projection.cost_floor()))
        assert np.array(projection.cost_floor()) @ np.ones(m) >= np.array(floor) @ np.ones(m) - 1e-9 * m


def test_bounds_need_ordered_times_and_a_pit_loss():
    common = dict(expected_lap_s=np.full(3, LAP_S), on_lead_lap=np.ones(3, dtype=bool), in_pit=np.zeros(3, dtype=bool),
                  stopping=np.array([1]), new_lap_s=np.array([LAP_S - 1]), neutral_laps=np.array([0]),
                  follow=FOLLOW_PARAMS)
    assert rejoin_bounds(order_start_s=np.array([0.0, 5.0, 2.0]), pit_loss_s=np.array([20.0]), **common) is None
    assert rejoin_bounds(order_start_s=np.array([0.0, 2.0, 5.0]), pit_loss_s=np.array([0.0]), **common) is None
    assert rejoin_bounds(order_start_s=np.array([0.0, 2.0, 5.0]), pit_loss_s=np.array([20.0]), **common) is not None


def test_true_pace_pass_rule_reads_the_advantage_on_the_measured_scale():
    # the simulator's projection (true_pace) reads its true pace advantage on
    # the measured scale, as the pass draw does, when the model's "true_pace"
    # says so; the real-data projection (measured pace) reads it as is
    saved = load_overtake_model()
    assert saved["true_pace"]["rejoin_projection"]
    gap, advantages = 0.5, np.linspace(0.0, 3.0, 301)
    rule = lambda model, true_pace: scalar_rules(FOLLOW_PARAMS, True, model, 0.9, true_pace)[0]
    as_is = lambda advantage: battle_overtake_probability(saved, gap, advantage, 0.0, True, False, 0.9) >= PASS_ODDS
    simulated, measured = rule(saved, True), rule(saved, False)
    assert all(simulated(gap, a, False) == as_is(measured_pace_advantage(saved, a)) for a in advantages)
    assert all(measured(gap, a, False) == as_is(a) for a in advantages)
    # the measured scale is above the true one, so the simulator's rule passes at a smaller advantage
    assert sum(simulated(gap, a, False) for a in advantages) > sum(measured(gap, a, False) for a in advantages)
    off = {**saved, "true_pace": {**saved["true_pace"], "rejoin_projection": False}}
    assert all(rule(off, True)(gap, a, False) == as_is(a) for a in advantages)
