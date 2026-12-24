import copy

import numpy as np
import pytest

from src import monte_carlo, optimizer
from src.monte_carlo import PoolRunner, SerialRunner, group_tables, seed_tasks
from src.race_simulator import build_setup, car_streams, copy_generator, simulate_group
from src.safety_car import Neutralisation
from src.strategy_generator import POLICY_GRID, Candidate, generate_policies, make_candidate, neighbours, setup_bounds

DRIVER = "LEC"


@pytest.fixture(scope="module")
def setup():
    return build_setup("monza")


def mixed_batch(setup):
    # fixed 1-, 2- and 3-stops on both first compounds, every reaction of the
    # grid on two of them and the SC/VSC rule swept over the pit laps
    total, bounds = setup.circuit["total_laps"], setup_bounds(setup)
    age = setup.start_tyre_age[DRIVER]
    fixed = [make_candidate(("MEDIUM", "HARD"), (lap,), total, age) for lap in (18, 21, 24, 26)]
    fixed += [make_candidate(("MEDIUM", "HARD", "HARD"), (15, 33), total, age),
              make_candidate(("MEDIUM", "HARD", "HARD"), (18, 33), total, age),
              make_candidate(("MEDIUM", "MEDIUM", "HARD", "HARD"), (12, 24, 39), total, age),
              make_candidate(("HARD", "MEDIUM"), (30,), total, age)]
    policies = generate_policies(fixed[1:3] + fixed[4:5], POLICY_GRID)
    sweep = generate_policies(neighbours(fixed[2], total, bounds, max_shift=total), optimizer.SWEEP_GRID)
    return fixed + policies + sweep


@pytest.mark.parametrize("seed, neutralisations", [
    (3, None),
    (5, [Neutralisation("sc", 16, 4)]),
    (5, [Neutralisation("vsc", 22, 2)]),
    (8, []),
])
def test_group_rows_equal_one_race_per_strategy(setup, seed, neutralisations):
    batch = mixed_batch(setup)

    shared = optimizer.evaluate_group(setup, DRIVER, batch, seed, neutralisations)

    for candidate, row in zip(batch, shared):
        assert row == optimizer.run_strategy(setup, DRIVER, candidate, seed, neutralisations), candidate.id


def test_group_shares_the_race_of_plans_that_decide_alike(setup):
    total = setup.circuit["total_laps"]
    one = make_candidate(("MEDIUM", "HARD"), (24,), total, setup.start_tyre_age[DRIVER])
    # the same plan twice and the plan with a rule that cannot act in a green race
    batch = [one, one, Candidate(f"{one.id}~w0n0", one.stints, optimizer.SWEEP_GRID[0])]

    results = simulate_group(setup, 7, DRIVER, batch, neutralisations=[])

    assert results[0] is results[1] is results[2]
    with pytest.raises(ValueError, match="one first stint"):
        simulate_group(setup, 7, DRIVER, [one, make_candidate(("HARD", "MEDIUM"), (30,), total)])


def test_seed_tasks_cover_every_pair_once_and_group_tables_rebuild_the_jobs():
    total = 30
    a = make_candidate(("MEDIUM", "HARD"), (12,), total)
    b = make_candidate(("HARD", "MEDIUM"), (15,), total)
    jobs = [(a, [0, 1, 2]), (b, [2, 0]), (a, [5])]

    pieces = list(seed_tasks(jobs, workers=1))

    pairs = [(seed, index) for seed, members in pieces for index, _ in members]
    assert sorted(pairs) == sorted((s, i) for i, (_, seeds) in enumerate(jobs) for s in seeds)
    rows = [[{"seed": seed, "job": index} for index, _ in members] for seed, members in pieces]
    tables = group_tables(jobs, pieces, rows)
    assert [t["seed"].tolist() for t in tables] == [[0, 1, 2], [2, 0], [5]]
    assert all(t["job"].eq(i).all() for i, t in enumerate(tables))


def test_pool_with_shared_prefixes_gives_the_serial_tables(setup):
    batch = mixed_batch(setup)[::4]
    jobs = [(c, [4, 9] if k % 2 else [9, 4, 6]) for k, c in enumerate(batch)]
    serial = SerialRunner(setup, DRIVER)(jobs, None)
    for share in (True, False):
        runner = PoolRunner(setup, DRIVER, 2, share=share)
        try:
            pooled = runner(jobs, None)
        finally:
            runner.close()
        for a, b in zip(serial, pooled):
            assert a.equals(b) and list(a.dtypes) == list(b.dtypes)
    assert monte_carlo.SHARE_PREFIXES


def test_copy_generator_continues_like_a_deep_copy():
    parent = np.random.default_rng(11).spawn(1)[0]
    parent.standard_normal(3)
    parent.spawn(2)
    for make in (lambda g: g, lambda g: g.spawn(1)[0]):
        generator = make(parent)
        before = generator.bit_generator.state
        deep, fast = copy.deepcopy(generator), copy_generator(generator)
        assert (deep.random(50) == fast.random(50)).all()
        assert (deep.standard_normal(7) == fast.standard_normal(7)).all()
        assert (deep.spawn(1)[0].random(5) == fast.spawn(1)[0].random(5)).all()
        # the original neither advanced nor spawned
        assert generator.bit_generator.state == before
        assert (copy.deepcopy(generator).spawn(1)[0].random(5) == copy_generator(generator).spawn(1)[0].random(5)).all()


def test_group_results_report_only_the_report_drivers(setup):
    total = setup.circuit["total_laps"]
    one = make_candidate(("MEDIUM", "HARD"), (24,), total, setup.start_tyre_age[DRIVER])

    full, = simulate_group(setup, 7, DRIVER, [one])
    light, = simulate_group(setup, 7, DRIVER, [one], report_drivers={DRIVER})

    def only(table, mask):
        return table[mask].reset_index(drop=True)

    assert light.snapshots.equals(only(full.snapshots, full.snapshots["driver"].eq(DRIVER)))
    assert light.pit_log.equals(only(full.pit_log, full.pit_log["driver"].eq(DRIVER)))
    log = full.overtake_log
    assert len(light.overtake_log) > 0
    assert light.overtake_log.equals(only(log, log["attacker"].eq(DRIVER) | log["defender"].eq(DRIVER)))
    assert light.strategies == {DRIVER: full.strategies[DRIVER]}
    assert light.invalid == {k: v for k, v in full.invalid.items() if k == DRIVER}
    assert optimizer.row_of(full, DRIVER, 7) == optimizer.row_of(light, DRIVER, 7)


def test_stop_streams_are_the_parents_children_in_order():
    streams = car_streams(np.random.default_rng(4), ["AAA", "BBB"], 10)
    reference = copy.deepcopy(streams["BBB"].stops)
    # asked out of order, each stop gets the stream stops.spawn would give it
    third, first = streams["BBB"].stop_rng(3), streams["BBB"].stop_rng(1)
    children = reference.spawn(3)
    assert (first.random(5) == children[0].random(5)).all()
    assert (third.random(5) == children[2].random(5)).all()
    # the shared parent is not advanced
    assert streams["BBB"].stops.bit_generator.seed_seq.n_children_spawned == 0
