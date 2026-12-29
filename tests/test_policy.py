"""Reactive pit policy of the optimiser's target car (V2 reactions, Task 5)."""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.race_simulator as race_simulator
from src.race_simulator import build_setup, simulate_race
from src.safety_car import Neutralisation, pit_loss_factor
from src.stop_gain_data import STOP_GAIN_COLUMNS, THREAT_LAG_COLUMN
from src.strategy import MIN_FIRST_STOP_LAP, pit_laps, validate_strategy
from src.strategy_generator import (
    POLICY_GRID,
    Candidate,
    Reaction,
    generate_policies,
    make_candidate,
    reaction_text,
    setup_bounds,
    split_policy_id,
)


DRIVER = "LEC"
ALL_OFF = Reaction(window=4)


@pytest.fixture(scope="module")
def monza():
    # the scenarios below (a rival stopping on a given lap of a given seed)
    # were found with the race tyre life drawn from the prior; the rules they
    # test do not depend on it. The V12 driver traits moved every race, so the
    # scenarios were re-found with the traits on (the real model)
    setup = build_setup("monza", race_life="prior")
    return setup, setup_bounds(setup)


def plan(setup, compounds, laps):
    return make_candidate(compounds, laps, setup.circuit["total_laps"], setup.start_tyre_age[DRIVER])


def policy(base, reaction):
    return generate_policies([base], [reaction])[0]


def run(setup, strategy, seed, driver=DRIVER, neutralisations=None):
    return simulate_race(setup, np.random.default_rng(seed), forced_strategies={driver: strategy},
                         neutralisations=neutralisations)


def stop_laps(result, driver=DRIVER):
    log = result.pit_log
    return log.loc[log["driver"].eq(driver), "lap"].astype(int).tolist() if len(log) else []


@pytest.fixture
def target_features(monkeypatch):
    # {lap: the target's pit features} of the races run while it is active
    seen = {}
    decide = race_simulator.policy_stop

    def spy(target, car, lap, features):
        # a copy of every feature (the lazy rejoin projection included), with
        # the plan-aware SC/VSC gain of a stop now
        complete = features.complete() if isinstance(features, race_simulator.LazyFeatures) else features
        seen[lap] = {**complete, "plan_sc_gain": race_simulator.policy_sc_gain(target, car, lap, features)}
        return decide(target, car, lap, features)

    monkeypatch.setattr(race_simulator, "policy_stop", spy)
    return seen


def value(features, key):
    return float(np.asarray(features[key]).ravel()[0])


# ---------------------------------------------------------------- ids and grid

def test_policy_ids_are_unique_readable_and_parse_back(monza):
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (21,))
    policies = generate_policies([base], POLICY_GRID)

    ids = [p.id for p in policies]
    assert len(set(ids)) == len(ids)
    assert 10 <= len(policies) + 1 <= 20
    for p in policies:
        assert p.stints == base.stints and p.reaction is not None
        assert p.id.startswith(base.id + "~")
        assert split_policy_id(p.id) == (base.id, p.reaction)
    assert split_policy_id(base.id) == (base.id, None)
    full = policy(base, Reaction(window=4, cover=0.0, undercut=0.5, stay_out=True, neutralised=0.0))
    assert full.id == "M-H_p21~w4c0u0.5sn0"
    assert base.reaction is None and Candidate("x", base.stints).reaction is None


def test_reaction_text_is_plain_words():
    assert reaction_text(None) == "fixed plan"
    text = reaction_text(Reaction(window=2, cover=0.0, undercut=0.5, stay_out=True, neutralised=0.0))
    assert text == ("within 2 laps of the plan: cover the car behind if its threat > 0 s, undercut the car ahead if the "
                    "margin > 0.5 s, stay out while the overcut pays; stop on an SC/VSC call lap if the gain on the plan > 0 s")
    assert reaction_text(Reaction(window=0, neutralised=1.5)) ==         "stop on an SC/VSC call lap if the gain on the plan > 1.5 s"
    for words in ("2 laps", "cover", "undercut", "stay out", "SC/VSC"):
        assert words in text


# ---------------------------------------------------------------- the race

@pytest.mark.parametrize("seed", [0, 2])
def test_no_reaction_equals_fixed_plan(monza, seed):
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (21,))

    fixed = run(setup, list(base.stints), seed)
    as_candidate = run(setup, base, seed)
    all_off = run(setup, policy(base, ALL_OFF), seed)

    for other in (as_candidate, all_off):
        pd.testing.assert_frame_equal(other.snapshots, fixed.snapshots)
        pd.testing.assert_frame_equal(other.pit_log, fixed.pit_log)
        pd.testing.assert_frame_equal(other.overtake_log, fixed.overtake_log)
        assert other.strategies == fixed.strategies


def test_cover_fires_when_threatened(monza, target_features):
    # seed 132 (seed 61 before the V12 driver traits, seed 28 before the V3
    # rejoin terms changed the rivals' stops), LEC plans lap 26 (window 4):
    # the car directly behind stops at
    # the end of lap 23 with a positive undercut threat on LEC
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (26,))
    assert stop_laps(run(setup, base, 132)) == [26]

    covered = run(setup, policy(base, Reaction(window=4, cover=0.0)), 132)
    features = target_features[24]
    threat = value(features, THREAT_LAG_COLUMN)
    assert bool(np.asarray(features["behind_pitted_lag1"]).ravel()[0])
    assert threat > 0
    assert not any(bool(np.asarray(target_features[lap]["behind_pitted_lag1"]).ravel()[0])
                   and value(target_features[lap], THREAT_LAG_COLUMN) > 0 for lap in range(22, 24))
    assert stop_laps(covered) == [24]

    target_features.clear()
    not_enough = run(setup, policy(base, Reaction(window=4, cover=threat + 0.01)), 132)
    assert stop_laps(not_enough) == [26]


def test_sc_rule_stops_on_the_call_lap_when_gain_positive(monza, target_features):
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (24,))
    sc = [Neutralisation("sc", 15, 4)]

    stopped = run(setup, policy(base, Reaction(window=0, neutralised=0.0)), 1, neutralisations=sc)
    gain = target_features[15]["plan_sc_gain"]
    assert gain > 0
    # the stop is 9 laps before the plan, more than any window
    assert stop_laps(stopped) == [15]
    assert not stopped.invalid

    target_features.clear()
    above = run(setup, policy(base, Reaction(window=0, neutralised=gain + 0.01)), 1, neutralisations=sc)
    assert stop_laps(above) == [24]


def test_sc_rule_does_not_stop_again_on_an_out_lap(monza, target_features):
    # M-H-H, first stop on lap 15, SC called on lap 16: a second stop on
    # the out-lap would leave a 1-lap Hard stint and run the last Hard set 17
    # laps longer. The plan-aware gain is negative and the stop is too soon
    # after the last one; a later SC (lap 25) still gives a positive gain.
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD", "HARD"), (15, 33))
    rule = policy(base, Reaction(window=0, neutralised=0.0))
    assert race_simulator.sc_stop_min_laps() > 1

    early = run(setup, rule, 1, neutralisations=[Neutralisation("sc", 16, 4)])
    assert stop_laps(early) == [15, 33]
    assert target_features[16]["plan_sc_gain"] < 0
    # the pit-loss saving alone would have said stop
    assert value(target_features[16], "neutralised_gain_s") > 0

    target_features.clear()
    later = run(setup, rule, 1, neutralisations=[Neutralisation("sc", 25, 4)])
    assert target_features[25]["plan_sc_gain"] > 0
    assert stop_laps(later) == [15, 25]


def test_sc_gain_is_the_saving_minus_the_tyre_cost_of_the_move(monza, target_features):
    # on the planned lap the move costs nothing: the gain is the pit-loss saving
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (20,))
    run(setup, policy(base, Reaction(window=0, neutralised=0.0)), 1, neutralisations=[Neutralisation("sc", 20, 3)])

    features = target_features[20]
    saving = value(features, "green_pit_loss_s") - value(features, "stop_pit_loss_s")
    assert saving > 0
    assert features["plan_sc_gain"] == pytest.approx(saving)


def test_sc_stop_min_laps_comes_from_the_call_lap_stops_in_the_data():
    from src.strategy_generator import fit_sc_stop_min_laps

    rows = pd.DataFrame({"stint_lap": [1, 8, 9, 10, 12, 30], "pitted_this_lap": True, "neutral_lap_count": 1,
                         "wet_race": False, "early_stop": False, "red_flag_stop": False, "no_tyre_change": False,
                         "retirement_pit": False})
    rows.loc[5, "neutral_lap_count"] = 0
    assert fit_sc_stop_min_laps(rows, quantile=0.0) == 1
    assert fit_sc_stop_min_laps(rows.iloc[1:], quantile=0.0) == 8
    assert race_simulator.sc_stop_min_laps() == 7


def test_sc_rule_needs_a_completable_rest_of_race(monza):
    # an SC on lap 5 would leave 48 laps on Hard (max age 41): no stop
    setup, bounds = monza
    assert setup.circuit["total_laps"] - 5 > bounds["HARD"][1]
    base = plan(setup, ("MEDIUM", "HARD"), (24,))

    result = run(setup, policy(base, Reaction(window=0, neutralised=-1e9)), 1,
                 neutralisations=[Neutralisation("sc", 5, 3)])

    assert stop_laps(result) == [24]


def test_rivals_draws_unchanged(monza, monkeypatch):
    # two policies whose stops differ on one seed (seed 132, seed 61 before
    # the V12 driver traits): the shared race stream ends in the same state
    # and every car's streams are the same ones
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (26,))
    streams = []
    make_streams = race_simulator.car_streams

    def capture(rng, drivers, total_laps):
        made = make_streams(rng, drivers, total_laps)
        streams.append(made)
        return made

    monkeypatch.setattr(race_simulator, "car_streams", capture)
    rngs = [np.random.default_rng(132), np.random.default_rng(132)]
    results = [simulate_race(setup, rng, forced_strategies={DRIVER: p}) for rng, p in zip(rngs, (
        policy(base, Reaction(window=4, cover=0.0)), policy(base, ALL_OFF)))]

    assert stop_laps(results[0]) != stop_laps(results[1])
    assert rngs[0].bit_generator.state == rngs[1].bit_generator.state
    first, second = streams
    assert list(first) == list(second)
    for driver in first:
        assert np.array_equal(first[driver].pit_draws, second[driver].pit_draws)
        assert first[driver].traffic.bit_generator.seed_seq.spawn_key == \
            second[driver].traffic.bit_generator.seed_seq.spawn_key
        for number in (1, 2, 3):
            assert first[driver].stop_rng(number).bit_generator.seed_seq.spawn_key == \
                second[driver].stop_rng(number).bit_generator.seed_seq.spawn_key
    # the target's own stop draws: each stop uses its own child stream, so
    # the pit loss of stop 1 is drawn from the same stream in both races
    losses = [r.pit_log.loc[r.pit_log["driver"].eq(DRIVER), "pit_loss"].iloc[0] for r in results]
    assert all(math.isfinite(loss) for loss in losses)


def call_laps(result):
    return {period.start_lap for period in result.neutralisations}


# the grid in eight parts, so that the slow check can run in parallel
@pytest.mark.parametrize("part", range(8))
def test_policy_respects_rules(monza, part):
    setup, bounds = monza
    total = setup.circuit["total_laps"]
    max_age = setup.pit_model["constraints"]["max_stint_laps"]
    base = plan(setup, ("MEDIUM", "HARD", "HARD"), (15, 33))
    policies = generate_policies([base], POLICY_GRID)
    fired = 0
    for candidate in policies[part::8]:
        for seed in range(20):
            result = run(setup, candidate, seed)
            strategy = result.strategies[DRIVER]
            label = f"{candidate.id} seed {seed}"
            assert not validate_strategy(strategy, total, max_age), label
            assert tuple(s.compound for s in strategy) == base.compounds, label
            laps = pit_laps(strategy)
            assert laps[0] >= MIN_FIRST_STOP_LAP
            fired += laps != base.pit_laps
            neutral_stops = [lap for lap in laps if lap in call_laps(result)]
            edges = [0, *laps, total]
            for stint, start, end in zip(strategy, edges, edges[1:]):
                low, high = bounds[stint.compound]
                assert stint.start_age + stint.laps <= high, label
                if end not in neutral_stops:
                    assert stint.laps >= low, label
            if not neutral_stops:
                # each stop within the window of its plan, shifted by the stops before
                window = candidate.reaction.window
                planned = [0, *base.pit_laps]
                actual = [0, *laps]
                for k in range(1, len(actual)):
                    moved = (actual[k] - actual[k - 1]) - (planned[k] - planned[k - 1])
                    assert abs(moved) <= window, label
    assert fired > 0


def test_target_features_have_no_nan_when_it_leads_or_runs_last(monza, target_features):
    setup, _ = monza
    total = setup.circuit["total_laps"]
    grid = setup.grid.sort_values("GridPosition")
    for driver in (grid["Abbreviation"].iloc[0], grid["Abbreviation"].iloc[-1]):
        target_features.clear()
        start_age = setup.start_tyre_age[driver]
        base = make_candidate(("MEDIUM", "HARD"), (21,), total, start_age)
        result = simulate_race(setup, np.random.default_rng(0),
                               forced_strategies={driver: policy(base, Reaction(window=4, cover=0.0))})
        positions = result.snapshots[result.snapshots["driver"].eq(driver)].set_index("lap")["position"]
        assert target_features
        for lap, features in target_features.items():
            for key in STOP_GAIN_COLUMNS + [THREAT_LAG_COLUMN]:
                assert np.isfinite(value(features, key)), (driver, lap, key)
            if lap > 1 and positions.get(lap - 1) == 1:
                assert value(features, "undercut_margin_ahead_s") == 0.0
                assert value(features, "overcut_value_s") == 0.0
        assert result.snapshots["lap"].max() == total


def test_threats_include_the_reactive_target(monza, target_features):
    # the target's lag feature is its own threat of the lap before, so the
    # threats table holds the target too
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (22,))
    run(setup, policy(base, Reaction(window=4, cover=0.0)), 3)

    laps = sorted(target_features)
    assert laps[0] == 1
    lagged = [(value(target_features[lap], THREAT_LAG_COLUMN),
               value(target_features[lap - 1], "undercut_threat_behind_s")) for lap in laps[1:]]
    assert all(lag == before for lag, before in lagged)
    assert any(lag != 0.0 for lag, _ in lagged)


# ---------------------------------------------------------------- optimiser and dashboard

def test_search_adds_policies_of_the_top_plans_after_stage_two(monkeypatch):
    import src.optimizer as optimizer
    from src.strategy_generator import generate_strategies

    bounds = {"MEDIUM": (5, 20), "HARD": (6, 26)}
    candidates = generate_strategies(30, bounds)

    def fake(setup, driver, candidate, seeds, neutralisations=None):
        # plans pitting near lap 15 are best; reacting gains 1 s
        seeds = list(seeds)
        base = sum(abs(lap - 15) for lap in candidate.pit_laps) + 10 * candidate.stops
        gain = 1.0 if candidate.reaction is not None and candidate.reaction.cover is not None else 0.0
        times = [100.0 + base - gain + 0.1 * math.sin(seed) for seed in seeds]
        return pd.DataFrame({"seed": seeds, "race_time": times, "time_vs_field": times, "position": 1,
                             "traffic_s": 0.0, "kind": "green", "valid": True})

    monkeypatch.setattr(optimizer, "evaluate_strategy", fake)
    lines = []
    setup = SimpleNamespace(circuit={"total_laps": 30})
    evaluations, finalists = optimizer.search(setup, "AAA", candidates, n_scenarios=100, bounds=bounds,
                                              log=lines.append, policy_grid=POLICY_GRID, policy_top=2)

    assert [line.split(":")[0] for line in lines] == ["stage 1", "stage 2", "refine", "policies", "stage 3"]
    assert f"{len(POLICY_GRID) * 2} reactive policies of the top 2 plans" in lines[3]
    table = optimizer.rank(finalists, evaluations, list(range(100)), "time", 0.0)
    best = table.iloc[0]
    assert "~" in best["id"] and "cover the car behind" in best["reaction"]
    text = optimizer.explain("AAA", table, {}, "time", 100)
    assert best["reaction"] in text
    # against its base plan, when that is a finalist too
    base_id, _ = split_policy_id(best["id"])
    base = next(c for c in candidates if c.id == base_id)
    best_candidate = next(c for c in finalists if c.id == best["id"])
    pair = optimizer.rank([best_candidate, base], evaluations, list(range(100)), "time", 0.0)
    assert f"Its base plan {base_id} run as fixed is +1.0 s slower (paired SE 0.0 s, in-sample" in         optimizer.explain("AAA", pair, {}, "time", 100)
    assert "re-pruned on the stage 2 seeds" in lines[3]
    # out of sample: the best policy and its base plan on fresh seeds
    fresh = optimizer.fresh_policy_gain(table, finalists, evaluations, 0, 100, log=lines.append)
    row = fresh.iloc[0]
    assert row["fresh_gain_s"] == pytest.approx(1.0) and row["fresh_scenarios"] == 100
    fresh_seeds = list(range(optimizer.FRESH_SEED_OFFSET, optimizer.FRESH_SEED_OFFSET + 100))
    assert set(fresh_seeds) <= set(evaluations.rows[best["id"]].index)
    assert set(fresh_seeds) <= set(evaluations.rows[base_id].index)
    text = optimizer.explain("AAA", fresh, {}, "time", 100)
    assert f"On 100 fresh scenarios not used in the search, its reactions save 1.0 s (paired SE 0.0 s) against "            f"its base plan {base_id} run as fixed." in text
    # a fixed plan first: nothing to add
    assert "fresh_gain_s" not in optimizer.fresh_policy_gain(pair.iloc[1:].reset_index(drop=True), [base],
                                                             evaluations, 0, 100).columns
    # without a grid the search is the same as before
    plain_lines = []
    optimizer.search(setup, "AAA", candidates, n_scenarios=100, bounds=bounds, log=plain_lines.append)
    assert [line.split(":")[0] for line in plain_lines] == ["stage 1", "stage 2", "refine", "stage 3"]


def test_dashboard_parses_policy_ids(monza):
    from src import dashboard

    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (21,))
    for candidate in generate_policies([base], POLICY_GRID):
        assert dashboard.strategy_candidate(setup, DRIVER, candidate.id) == candidate
        assert tuple(dashboard.strategy_stints(setup, DRIVER, candidate.id)) == base.stints
    assert dashboard.strategy_candidate(setup, DRIVER, base.id) == base


def test_dashboard_replays_a_reactive_policy_as_searched(monza, monkeypatch):
    # the replay of a reactive id is the race the search scored for that seed
    # (seed 132, the cover scenario; seed 61 before the V12 driver traits)
    import src.optimizer as optimizer
    from src import dashboard

    setup, _ = monza
    policy_id = "M-H_p26~w4c0"
    candidate = dashboard.strategy_candidate(setup, DRIVER, policy_id)
    searched = []
    simulate = optimizer.simulate_race

    def capture(*args, **kwargs):
        result = simulate(*args, **kwargs)
        searched.append(result)
        return result

    monkeypatch.setattr(optimizer, "simulate_race", capture)
    optimizer.run_strategy(setup, DRIVER, candidate, 132)
    replay = dashboard.replay_race(setup, DRIVER, candidate, 132)

    assert stop_laps(replay) == stop_laps(searched[0]) == [24]
    # the base plan run fixed stops on its planned lap: the reaction made the difference
    assert stop_laps(dashboard.replay_race(setup, DRIVER, dashboard.strategy_stints(setup, DRIVER, policy_id), 132)) \
        == [26]


# ---------------------------------------------------------------- projection rules (V3 track position, Task 5)

def spy_projection(monkeypatch):
    # every rejoin_inputs call: (drivers, project, later, margin) and the
    # number of cars each later_clear_air call projects
    calls, later = [], []
    real_inputs = race_simulator.rejoin_inputs
    real_later = race_simulator.later_clear_air

    def inputs(setup, race, cars, *args, **kwargs):
        calls.append(([c.driver for c in cars], kwargs.get("later", False), kwargs.get("margin", False)))
        return real_inputs(setup, race, cars, *args, **kwargs)

    def clear(order_start_s, expected_lap_s, stopping, *args, **kwargs):
        later.append(len(np.atleast_1d(stopping)))
        return real_later(order_start_s, expected_lap_s, stopping, *args, **kwargs)

    monkeypatch.setattr(race_simulator, "rejoin_inputs", inputs)
    monkeypatch.setattr(race_simulator, "later_clear_air", clear)
    return calls, later


def test_projection_only_for_the_target_and_only_when_a_rule_needs_it(monza, monkeypatch):
    setup, _ = monza
    assert setup.strategist is None
    base = plan(setup, ("MEDIUM", "HARD"), (25,))

    def target_calls(reaction):
        calls, later = spy_projection(monkeypatch)
        run(setup, policy(base, reaction), 0)
        return [c for c in calls if c[0] == [DRIVER]], [c for c in calls if c[0] != [DRIVER]], later

    # V2 rules: the target is not projected; the rivals are, as before, without the extra terms
    own, rivals, later = target_calls(Reaction(window=2, cover=0.0, undercut=0.5, stay_out=True, neutralised=0.0))
    assert not own and rivals and not later
    assert not any(c[1] or c[2] for c in rivals)
    # undercut attempt: the margin, no later clear air
    own, rivals, later = target_calls(Reaction(window=2, undercut_attempt=0.0))
    assert own and all(c[2] and not c[1] for c in own)
    assert not later and not any(c[1] or c[2] for c in rivals)
    # traffic avoidance: the later clear air of the target alone
    own, rivals, later = target_calls(Reaction(window=2, avoid_traffic=0.0))
    assert own and all(c[1] and not c[2] for c in own)
    assert later and all(n == 1 for n in later)
    assert not any(c[1] or c[2] for c in rivals)


@pytest.mark.parametrize("seed", [0, 61])
def test_rules_that_never_fire_replay_the_v2_policy_byte_identically(monza, seed):
    # the projection the new rules read draws nothing and moves nothing
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (25,))
    v2 = Reaction(window=2, cover=0.0, undercut=0.5, neutralised=0.0)
    off = v2._replace(undercut_attempt=1e9, avoid_traffic=1e9)

    first, second = run(setup, policy(base, v2), seed), run(setup, policy(base, off), seed)

    pd.testing.assert_frame_equal(first.snapshots, second.snapshots)
    pd.testing.assert_frame_equal(first.pit_log, second.pit_log)
    pd.testing.assert_frame_equal(first.overtake_log, second.overtake_log)
    assert first.strategies == second.strategies


def test_undercut_attempt_fires_when_projected_ahead(monza, target_features):
    # seed 119 (green), LEC plans lap 25 (window 4): on lap 21 the projection
    # puts it 0.32 s ahead of the car ahead after that car's stop (seed 124
    # until the V14 pass draw on the measured pace scale; seed 67
    # until a held-up car kept its whole mistake and degradation trait;
    # seed 13 before the V12 driver traits; seed 10 until the V8 follow
    # model, docs/realism_gaps.md)
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (25,))
    assert stop_laps(run(setup, base, 119, neutralisations=[])) == [25]

    attempted = run(setup, policy(base, Reaction(window=4, undercut_attempt=0.0)), 119, neutralisations=[])
    margin = value(target_features[21], "undercut_projected_margin_s")
    assert margin > 0
    assert all(value(target_features[lap], "undercut_projected_margin_s") <= 0 for lap in (19, 20))
    assert stop_laps(attempted) == [21]

    target_features.clear()
    threshold = margin + 0.01
    not_enough = run(setup, policy(base, Reaction(window=4, undercut_attempt=threshold)), 119, neutralisations=[])
    (lap,) = stop_laps(not_enough)
    assert value(target_features[21], "undercut_projected_margin_s") == margin
    # not on lap 21; a later attempt only where the margin clears the threshold
    assert 21 < lap <= 25
    assert lap == 25 or value(target_features[lap], "undercut_projected_margin_s") > threshold


def test_avoid_traffic_waits_for_clear_air(monza, target_features):
    # seed 12 (green), LEC plans lap 21: a stop on lap 21 rejoins in traffic
    # (projected cost 3.38 s, no clear air), one a lap later in clear air
    # (seed 136 until the V13 pace_gap / pace_low pass terms; seed 128 until
    # the V13 drs_laps pass term; seed 22 until a held-up car
    # kept its whole mistake and degradation
    # trait; seed 38 before the V12 driver traits; seed 4 until the V8
    # follow model, docs/realism_gaps.md)
    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (21,))
    assert stop_laps(run(setup, base, 12, neutralisations=[])) == [21]

    waited = run(setup, policy(base, Reaction(window=4, avoid_traffic=0.5)), 12, neutralisations=[])
    planned = target_features[21]
    cost = value(planned, "rejoin_traffic_cost_s")
    assert cost > 0.5
    assert not bool(np.asarray(planned["rejoin_clear_air"]).ravel()[0])
    assert np.asarray(planned["clear_air_later_laps"]).ravel()[0]
    assert bool(np.asarray(target_features[22]["rejoin_clear_air"]).ravel()[0])
    assert stop_laps(waited) == [22]

    target_features.clear()
    cheap = run(setup, policy(base, Reaction(window=4, avoid_traffic=cost + 0.01)), 12, neutralisations=[])
    assert stop_laps(cheap) == [21]


def test_projection_rules_are_respected_over_20_seeds(monza, target_features):
    # every move of the stop is one the rules allow, from the features of that lap
    setup, bounds = monza
    total = setup.circuit["total_laps"]
    max_age = setup.pit_model["constraints"]["max_stint_laps"]
    reaction = Reaction(window=2, undercut_attempt=0.0, avoid_traffic=0.5)
    base = plan(setup, ("MEDIUM", "HARD"), (21,))
    earlier = later = 0
    for seed in range(20):
        target_features.clear()
        result = run(setup, policy(base, reaction), seed)
        strategy = result.strategies[DRIVER]
        assert not validate_strategy(strategy, total, max_age), seed
        assert tuple(s.compound for s in strategy) == base.compounds
        (lap,) = pit_laps(strategy)
        assert abs(lap - 21) <= reaction.window, seed
        if lap < 21:
            earlier += 1
            assert value(target_features[lap], "undercut_projected_margin_s") > 0, seed
        for waited in range(21, lap):
            later += 1
            features = target_features[waited]
            assert value(features, "rejoin_traffic_cost_s") > 0.5, seed
            assert not bool(np.asarray(features["rejoin_clear_air"]).ravel()[0]), seed
            assert np.asarray(features["clear_air_later_laps"]).ravel()[:21 + reaction.window - waited].any(), seed
        low, high = bounds["MEDIUM"]
        assert low <= lap <= high
    assert earlier > 0 and later > 0


def test_projection_rules_without_the_stop_gain_keep_the_plan(monza):
    # no stop gain, no projection: the rules have nothing to fire on
    from dataclasses import replace

    setup, _ = monza
    base = plan(setup, ("MEDIUM", "HARD"), (21,))
    off = replace(setup, use_stop_gain=False)
    result = run(off, policy(base, Reaction(window=4, undercut_attempt=-1e9, avoid_traffic=-1e9)), 4)
    assert stop_laps(result) == [21]


def test_target_policy_keeps_the_physical_pit_loss(monza, monkeypatch, target_features):
    # V4 Task 3: the rivals' pit model reads the pit-lane time it was fitted
    # on (pit_model_pit_lane_s); the reactive target's rules read the
    # circuit's physical pit loss (the optimiser's knowledge of the cost)
    from dataclasses import replace

    setup, _ = monza
    setup = replace(setup, circuit={**setup.circuit, "pit_loss_s": 25.0, "pit_model_pit_lane_s": 20.0})
    rivals = {}
    features_of = race_simulator.pit_features

    def spy(setup, race, cars, *args, **kwargs):
        features = features_of(setup, race, cars, *args, **kwargs)
        if kwargs.get("rules") is None:
            rivals[race.current_lap] = features
        return features

    monkeypatch.setattr(race_simulator, "pit_features", spy)
    base = plan(setup, ("MEDIUM", "HARD"), (20,))
    run(setup, policy(base, Reaction(window=0, neutralised=0.0)), 1, neutralisations=[Neutralisation("sc", 20, 3)])

    target = target_features[20]
    assert value(target, "pit_loss_s") == 25.0
    assert value(target, "green_pit_loss_s") == 25.0
    factor = pit_loss_factor(setup.safety_car, "sc")
    assert value(target, "stop_pit_loss_s") == pytest.approx(25.0 * factor)
    assert np.allclose(rivals[20]["stop_pit_loss_s"], 20.0 * factor)
    assert np.all(np.asarray(rivals[20]["green_pit_loss_s"]) == 20.0)
    assert np.all(np.asarray(rivals[20]["pit_loss_s"]) == 20.0)
    # the SC rule's saving is the physical one
    assert target["plan_sc_gain"] == pytest.approx(value(target, "green_pit_loss_s")
                                                   - value(target, "stop_pit_loss_s"))
