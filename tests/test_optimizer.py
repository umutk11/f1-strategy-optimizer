import math
import statistics
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.optimizer as optimizer
from src.optimizer import (
    Evaluations,
    best_per_stop_count,
    evaluate_strategy,
    explain,
    optimise,
    paired,
    prune,
    race_time,
    rank,
    run_strategy,
    score,
    search,
    sequential_final,
    stage_seeds,
    subset_table,
    summarise,
)
from src.pit_decision import decide_pit, forced_and_blocked, load_model, pit_probability, with_max_stint_limits
from src.race_simulator import car_streams, simulate_race
from src.strategy_generator import generate_strategies, make_candidate, setup_bounds


TOTAL_LAPS = 30
BOUNDS = {"MEDIUM": (5, 20), "HARD": (6, 26)}
DRIVER = "AAA"


def table_rows(times, seeds, kinds=None, positions=None):
    # scenario rows as evaluate_strategy returns them
    return pd.DataFrame({
        "seed": list(seeds),
        "race_time": times,
        "time_vs_field": [t - 100.0 for t in times],
        "position": positions or [1] * len(times),
        "traffic_s": [1.0] * len(times),
        "kind": kinds or ["green"] * len(times),
        "valid": [True] * len(times),
    })


class FakeEvaluate:
    # stands in for optimizer.evaluate_strategy: time_of(candidate, seed); counts the seeds it runs
    def __init__(self, time_of, kind_of=lambda seed: "green", position_of=None):
        self.time_of, self.kind_of = time_of, kind_of
        self.position_of = position_of or (lambda candidate, seed: 1)
        self.calls = []

    def __call__(self, setup, driver, candidate, seeds, neutralisations=None):
        seeds = list(seeds)
        self.calls.append((candidate.id, seeds))
        return table_rows([self.time_of(candidate, s) for s in seeds], seeds, [self.kind_of(s) for s in seeds],
                          [self.position_of(candidate, s) for s in seeds])


@pytest.fixture
def fake(monkeypatch):
    def install(*args, **kwargs):
        stub = FakeEvaluate(*args, **kwargs)
        monkeypatch.setattr(optimizer, "evaluate_strategy", stub)
        return stub
    return install


def common(seed):
    # scenario noise every strategy shares (common random numbers)
    return 3.0 * math.sin(seed)


# ---------------------------------------------------------------- metrics

def test_race_time_adds_a_leader_lap_per_lap_down():
    assert race_time(SimpleNamespace(total_time=5000.0, laps_down=0), 90.0) == 5000.0
    assert race_time(SimpleNamespace(total_time=5000.0, laps_down=2), 90.0) == 5180.0


def test_score_is_mean_plus_risk_weight_times_std_for_both_objectives():
    rows = table_rows([110.0, 120.0, 130.0], range(3), positions=[1, 3, 5])
    # time_vs_field = 10, 20, 30: std 10; position std 2

    assert score(rows, "time", 0.5) == pytest.approx(120.0 + 0.5 * 10.0)
    assert score(rows, "position", 0.5) == pytest.approx(3.0 + 0.5 * 2.0)
    assert score(rows, "time", 0.0) == pytest.approx(120.0)
    assert score(rows.iloc[:1], "time", 0.5) == pytest.approx(110.0)


def test_summarise_metrics_on_a_hand_made_table():
    rows = pd.DataFrame({
        "seed": [0, 1, 2, 3],
        "race_time": [100.0, 110.0, 120.0, 130.0],
        "time_vs_field": [-2.0, 0.0, 2.0, 4.0],
        "position": [1, 3, 4, 2],
        "traffic_s": [1.0, 2.0, 3.0, 2.0],
        "kind": ["sc", "green", "sc", "vsc only"],
        "valid": [True] * 4,
    })

    summary = summarise(rows, risk_weight=0.5)

    risk_time = statistics.stdev([-2.0, 0.0, 2.0, 4.0])
    risk_position = statistics.stdev([1, 3, 4, 2])
    assert summary["scenarios"] == 4
    assert summary["mean_race_time"] == pytest.approx(115.0)
    assert summary["std_race_time"] == pytest.approx(statistics.stdev([100.0, 110.0, 120.0, 130.0]))
    assert summary["mean_time_vs_field"] == pytest.approx(1.0)
    assert summary["risk_time"] == pytest.approx(risk_time)
    assert summary["mean_traffic_s"] == pytest.approx(2.0)
    assert summary["mean_position"] == pytest.approx(2.5)
    assert summary["std_position"] == pytest.approx(risk_position)
    assert summary["p_win"] == pytest.approx(0.25)
    assert summary["p_podium"] == pytest.approx(0.75)
    assert summary["sc_share"] == pytest.approx(0.5)
    assert summary["score_time"] == pytest.approx(115.0 + 0.5 * risk_time)
    assert summary["score_position"] == pytest.approx(2.5 + 0.5 * risk_position)
    assert summary["score_time"] == pytest.approx(score(rows, "time", 0.5))
    assert summary["score_position"] == pytest.approx(score(rows, "position", 0.5))


def test_summarise_one_scenario_has_no_risk():
    summary = summarise(table_rows([100.0], [0]))

    assert summary["std_race_time"] == 0.0 and summary["risk_time"] == 0.0 and summary["std_position"] == 0.0
    assert summary["score_time"] == pytest.approx(100.0)


def test_paired_difference_mean_and_standard_error():
    rows = table_rows([10.0, 12.0, 14.0], range(3))
    best = table_rows([9.0, 10.0, 11.0], range(3))

    mean, se = paired(rows, best, "race_time")

    assert mean == pytest.approx(2.0)
    assert se == pytest.approx(1.0 / math.sqrt(3))
    assert paired(rows, rows, "race_time") == (0.0, 0.0)
    assert paired(rows.iloc[:1], best.iloc[:1], "race_time") == (1.0, math.inf)


def test_stage_seeds_are_cumulative_and_end_at_the_full_count():
    assert stage_seeds(200, 0) == [list(range(10)), list(range(30)), list(range(90)), list(range(200))]
    assert stage_seeds(20, 5, stages=(4, 10)) == [list(range(5, 9)), list(range(5, 15)), list(range(5, 25))]
    assert [len(seeds) for seeds in stage_seeds(1000, 0)] == [10, 30, 90, 300, 1000]
    assert stage_seeds(10, 0) == [list(range(10))]
    assert stage_seeds(3, 0) == [[0, 1, 2]]


# ---------------------------------------------------------------- cache and pruning

def test_evaluations_only_simulate_missing_seeds(fake):
    stub = fake(lambda c, s: 100.0 + s)
    a = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    b = make_candidate(("HARD", "MEDIUM"), (15,), TOTAL_LAPS)
    evaluations = Evaluations(setup=None, driver=DRIVER)

    first = evaluations.get(a, [0, 1, 2])
    again = evaluations.get(a, [0, 1, 2, 3, 4])
    subset = evaluations.get(a, [4, 1])
    evaluations.get(b, [0, 1])

    assert stub.calls == [(a.id, [0, 1, 2]), (a.id, [3, 4]), (b.id, [0, 1])]
    assert evaluations.races == 7
    assert first["seed"].tolist() == [0, 1, 2]
    assert again["seed"].tolist() == [0, 1, 2, 3, 4] and again["race_time"].tolist() == [100, 101, 102, 103, 104]
    assert subset["seed"].tolist() == [4, 1]


def test_prune_keeps_the_best_the_close_ones_and_each_stop_counts_best(fake):
    a = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    b = make_candidate(("MEDIUM", "HARD"), (15,), TOTAL_LAPS)
    c = make_candidate(("MEDIUM", "HARD"), (18,), TOTAL_LAPS)
    d = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    e = make_candidate(("MEDIUM", "HARD", "HARD"), (12, 21), TOTAL_LAPS)
    alternate = lambda s: 1.0 if s % 2 else -1.0
    offsets = {
        a.id: lambda s: 0.0,
        b.id: lambda s: 1.0 + 5.0 * alternate(s),   # 1 s behind, paired SE ~1.7 s: within 2 SE
        c.id: lambda s: 3.0 + 0.1 * alternate(s),   # 3 s behind, SE ~0.03 s: out
        d.id: lambda s: 20.0,                       # far behind but the best 2-stop
        e.id: lambda s: 25.0,
    }
    fake(lambda cand, s: 100.0 + common(s) + offsets[cand.id](s))
    evaluations = Evaluations(None, DRIVER)
    seeds = list(range(10))
    candidates = [e, d, c, b, a]

    survivors = prune(candidates, evaluations, seeds, "time", 0.0, keep_fraction=0.0, keep_at_least=1)
    assert [s.id for s in survivors] == [a.id, b.id, d.id]

    no_guard = prune(candidates, evaluations, seeds, "time", 0.0, keep_fraction=0.0, guard_se=0.0, keep_at_least=1)
    assert [s.id for s in no_guard] == [a.id, d.id]

    top_three = prune(candidates, evaluations, seeds, "time", 0.0, keep_fraction=0.0, guard_se=0.0, keep_at_least=3)
    assert [s.id for s in top_three] == [a.id, b.id, c.id, d.id]

    # ceil(0.5 * 5) = 3 kept by rank
    half = prune(candidates, evaluations, seeds, "time", 0.0, keep_fraction=0.5, guard_se=0.0, keep_at_least=0)
    assert [s.id for s in half] == [a.id, b.id, c.id, d.id]


def sequential_example(fake):
    # best, a noisy close rival, a 1-stop 3 s behind with little noise and the
    # only 2-stop, far behind
    best = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    close = make_candidate(("MEDIUM", "HARD"), (15,), TOTAL_LAPS)
    beaten = make_candidate(("MEDIUM", "HARD"), (18,), TOTAL_LAPS)
    two_stop = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    alternate = lambda s: 1.0 if s % 2 else -1.0
    offsets = {
        best.id: lambda s: 0.0,
        close.id: lambda s: 0.5 + 5.0 * alternate(s),
        beaten.id: lambda s: 3.0 + 0.1 * alternate(s),
        two_stop.id: lambda s: 20.0 + 0.1 * alternate(s),
    }
    stub = fake(lambda c, s: 100.0 + common(s) + offsets[c.id](s))
    return stub, [best, close, beaten, two_stop]


def test_sequential_final_drops_a_dominated_finalist_early_and_keeps_the_rest_on_every_seed(fake):
    stub, (best, close, beaten, two_stop) = sequential_example(fake)
    evaluations = Evaluations(None, DRIVER)
    seeds = list(range(40))
    evaluations.fill([best, close, beaten, two_stop], seeds[:10])
    lines = []

    kept = sequential_final([best, close, beaten, two_stop], evaluations, seeds[:10], seeds, "time", 0.0,
                            block=5, z=4.0, keep_at_least=2, log=lines.append)

    # survivors first, then the dropped ones: the only 2-stop is dropped too
    assert [c.id for c in kept] == [best.id, close.id, beaten.id, two_stop.id]
    for c in (best, close):
        assert evaluations.rows[c.id]["seed"].tolist() == seeds
        assert c.id not in evaluations.limits
    # dropped at the first look (10 + 5 seeds), never run again, reported on those seeds
    for c in (beaten, two_stop):
        assert evaluations.rows[c.id]["seed"].tolist() == seeds[:15]
        assert evaluations.seeds_of(c.id, seeds) == seeds[:15]
    assert evaluations.races == 2 * 40 + 2 * 15
    # looks while two blocks remain: 15, 20, 25, 30, 35
    assert len(lines) == 5 and lines[0].startswith("sequential: 4 finalists x 15 scenarios -> 2 kept")
    assert beaten.id in lines[0] and two_stop.id in lines[0]


def test_sequential_final_keeps_the_top_k_ties_and_an_unknown_se(fake):
    _, (best, close, beaten, two_stop) = sequential_example(fake)
    seeds = list(range(40))
    evaluations = Evaluations(None, DRIVER)
    kept = sequential_final([best, close, beaten, two_stop], evaluations, [], seeds, "time", 0.0,
                            block=5, keep_at_least=3, log=lambda *_: None)
    # the best 3 run every seed; only the 2-stop is dropped
    assert [c.id for c in kept][:3] == [best.id, close.id, beaten.id]
    assert set(evaluations.limits) == {two_stop.id}

    # a one-seed look has no SE (inf): nobody is dropped
    evaluations = Evaluations(None, DRIVER)
    kept = sequential_final([best, beaten], evaluations, [], [0, 1], "time", 0.0, block=1, keep_at_least=1,
                            log=lambda *_: None)
    assert [c.id for c in kept] == [best.id, beaten.id] and evaluations.limits == {}

    # an exact tie (paired SE 0, gap 0) is kept
    fake(lambda c, s: 100.0 + common(s))
    evaluations = Evaluations(None, DRIVER)
    kept = sequential_final([best, beaten], evaluations, [], seeds, "time", 0.0, block=5, keep_at_least=1,
                            log=lambda *_: None)
    assert {c.id for c in kept} == {best.id, beaten.id} and evaluations.limits == {}


def test_search_sequential_saves_races_and_keeps_the_ranking_of_the_kept(fake):
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    tables = {}
    for sequential in (False, True):
        _, candidates = sequential_example(fake)
        evaluations, finalists = search(setup, DRIVER, candidates, n_scenarios=40, seed=0, risk_weight=0.0,
                                        stages=(10,), log=lambda *_: None, sequential=sequential,
                                        sequential_block=5, sequential_keep=2)
        tables[sequential] = (rank(finalists, evaluations, list(range(40)), "time", 0.0), evaluations.races)
    (old, old_races), (new, new_races) = tables[False], tables[True]
    # the old mode runs every finalist on every seed
    assert len(old) == 4 and old_races == 4 * 40 and old["scenarios"].eq(40).all()
    assert new_races == 2 * 40 + 2 * 15
    # same finalists; the two that ran every seed have the old rows exactly
    assert set(new["id"]) == set(old["id"]) and new["scenarios"].tolist() == [40, 40, 15, 15]
    pd.testing.assert_frame_equal(new.head(2), old.head(2))
    # the dropped ones: ranked after, gaps paired on their 15 seeds (7 odd, 8 even: -0.1 / 15 of noise)
    assert new["time_gap"].iloc[2:].tolist() == pytest.approx([3.0 - 0.1 / 15, 20.0 - 0.1 / 15])
    assert explain(DRIVER, new, {}, "time", 40).count("before it was dropped as clearly beaten") == 1


def test_rank_and_subset_table_report_a_limited_finalist_on_its_own_seeds(fake):
    one = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    two = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    fake(lambda c, s: 100.0 + common(s) + (4.0 + 0.5 * (s % 2) if c.id == two.id else 0.0),
         kind_of=lambda s: "sc" if s % 3 == 0 else "green")
    evaluations = Evaluations(None, DRIVER)
    seeds = list(range(12))
    evaluations.fill([one], seeds)
    evaluations.fill([two], seeds[:6])
    evaluations.limits[two.id] = set(seeds[:6])

    table = rank([two, one], evaluations, seeds, "time", 0.0)
    assert evaluations.races == 18  # nothing re-run to fill the limited finalist
    assert table["id"].tolist() == [one.id, two.id] and table["scenarios"].tolist() == [12, 6]
    assert table.loc[1, "time_gap"] == pytest.approx(4.25)
    assert table.loc[1, "mean_race_time"] == pytest.approx(np.mean([100.0 + common(s) for s in seeds[:6]]) + 4.25)

    sc = subset_table([two, one], evaluations, seeds, "sc", "time", 0.0)
    # sc seeds 0, 3, 6, 9: the limited finalist has 0 and 3
    assert sc["scenarios"].tolist() == [4, 2]
    assert sc.loc[1, "time_gap"] == pytest.approx(4.25)


def retire_example(fake):
    # six close 1-stops and one 2-stop 20 s behind with little noise
    ones = [make_candidate(("MEDIUM", "HARD"), (lap,), TOTAL_LAPS) for lap in range(10, 16)]
    two = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    offsets = {c.id: 0.1 * k for k, c in enumerate(ones)} | {two.id: 20.0}
    fake(lambda c, s: 100.0 + common(s) + offsets[c.id] + (0.3 if (s + c.stops) % 2 else -0.3))
    return ones, two


def test_prune_retires_a_stop_count_best_far_behind_and_limits_it_to_the_stage_seeds(fake):
    ones, two = retire_example(fake)
    seeds = list(range(10))
    evaluations = Evaluations(None, DRIVER)
    retired = []
    survivors = prune(ones + [two], evaluations, seeds, "time", 0.0, keep_at_least=5, retire_se=4.0, retired=retired)
    assert two.id not in {c.id for c in survivors} and retired == [two]
    assert evaluations.seeds_of(two.id, range(40)) == seeds
    # without retire_se it is kept as the best 2-stop
    assert two in prune(ones + [two], Evaluations(None, DRIVER), seeds, "time", 0.0, keep_at_least=5)
    # a huge retire_se keeps it too
    retired = []
    assert two in prune(ones + [two], Evaluations(None, DRIVER), seeds, "time", 0.0, keep_at_least=5,
                        retire_se=1e9, retired=retired) and retired == []


def test_search_reports_a_retired_stop_count_best_on_the_stage_seeds_only_with_a_sequential_stage(fake):
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    results = {}
    for sequential in (True, False):
        ones, two = retire_example(fake)
        lines = []
        evaluations, finalists = search(setup, DRIVER, ones + [two], n_scenarios=40, seed=0, risk_weight=0.0,
                                        stages=(10,), log=lines.append, sequential=sequential,
                                        sequential_block=5)
        results[sequential] = (rank(finalists, evaluations, list(range(40)), "time", 0.0), lines)
    table, lines = results[True]
    row = table.set_index("id").loc[two.id]
    assert row["scenarios"] == 10 and row["rank"] == len(table)
    assert row["time_gap"] == pytest.approx(20.0, abs=0.5)
    assert any(line.startswith("left early") and two.id in line for line in lines)
    old, _ = results[False]
    assert old.set_index("id").loc[two.id, "scenarios"] == 40
    # a run too short for a sequential stage never retires
    ones, two = retire_example(fake)
    evaluations, finalists = search(setup, DRIVER, ones + [two], n_scenarios=15, seed=0, risk_weight=0.0,
                                    stages=(10,), log=lambda *_: None, sequential_block=5)
    assert two in finalists and evaluations.limits == {}


def stage_look_example(fake):
    # six close 1-stops with their own noise and a 1-stop 5 s behind with little noise
    ones = [make_candidate(("MEDIUM", "HARD"), (lap,), TOTAL_LAPS) for lap in range(10, 16)]
    beaten = make_candidate(("MEDIUM", "HARD"), (16,), TOTAL_LAPS)
    alternate = lambda s: 1.0 if s % 2 else -1.0
    offsets = {c.id: (lambda s, k=k: 0.1 * k + (alternate(s + k) if k else 0.0)) for k, c in enumerate(ones)}
    offsets[beaten.id] = lambda s: 5.0 + 0.1 * alternate(s)
    fake(lambda c, s: 100.0 + common(s) + offsets[c.id](s))
    return ones + [beaten]


def test_search_stage_looks_drop_a_clearly_beaten_candidate_inside_a_stage(fake):
    # stages 1 and 40 seeds then 60: long enough for a sequential stage, so
    # stage 2 looks every 5 seeds while two blocks remain (6, 11, ..., 31)
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    runs = {}
    for block in (None, 5):
        candidates = stage_look_example(fake)
        lines = []
        evaluations, finalists = search(setup, DRIVER, candidates, n_scenarios=60, seed=0, risk_weight=0.0,
                                        stages=(1, 40), log=lines.append, sequential_block=10,
                                        stage_look_block=block)
        runs[block] = (rank(finalists, evaluations, list(range(60)), "time", 0.0), evaluations, lines)
    (old, old_evaluations, old_lines), (new, new_evaluations, new_lines) = runs[None], runs[5]
    beaten = stage_look_example(fake)[-1]
    # the beaten one leaves at the first look (6 seeds) instead of the stage end (40)
    assert new_evaluations.rows[beaten.id]["seed"].tolist() == list(range(6))
    assert old_evaluations.rows[beaten.id]["seed"].tolist() == list(range(40))
    assert old_evaluations.races - new_evaluations.races == 40 - 6
    look_lines = [line for line in new_lines if line.startswith("stage 2 look")]
    assert len(look_lines) == 6 and beaten.id in look_lines[0]
    assert look_lines[0].startswith("stage 2 look: 7 candidates x 6 scenarios -> 6 kept")
    assert not any("look" in line for line in old_lines)
    # it was not a finalist either way: the same finalists with the same numbers
    pd.testing.assert_frame_equal(new, old)


def test_search_stage_looks_only_in_runs_with_a_sequential_stage(fake):
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    for n_scenarios, sequential in ((45, True), (60, False)):
        candidates = stage_look_example(fake)
        lines = []
        evaluations, _ = search(setup, DRIVER, candidates, n_scenarios=n_scenarios, seed=0, risk_weight=0.0,
                                stages=(1, 40), log=lines.append, sequential=sequential, sequential_block=10,
                                stage_look_block=5)
        assert not any("look" in line for line in lines)
        assert evaluations.rows[candidates[-1].id]["seed"].tolist() == list(range(40))


def test_search_below_two_blocks_after_the_last_stage_never_looks(fake):
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    _, candidates = sequential_example(fake)
    lines = []
    evaluations, finalists = search(setup, DRIVER, candidates, n_scenarios=200, seed=0, risk_weight=0.0,
                                    log=lines.append, sequential_keep=1)
    assert not any(line.startswith("sequential") for line in lines)
    assert len(finalists) == 4 and evaluations.races == 4 * 200


# ---------------------------------------------------------------- ranking and explanation

def ranked_example(fake, objective="time"):
    one = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    two = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    two_late = make_candidate(("MEDIUM", "HARD", "HARD"), (12, 21), TOTAL_LAPS)
    offsets = {one.id: 0.0, two.id: 4.0, two_late.id: 6.0}
    places = {one.id: 3, two.id: 1, two_late.id: 2}
    fake(lambda c, s: 100.0 + common(s) + offsets[c.id] + (0.5 if s % 2 else 0.0) * (c.id == two.id),
         kind_of=lambda s: "sc" if s % 3 == 0 else "green",
         position_of=lambda c, s: places[c.id])
    evaluations = Evaluations(None, DRIVER)
    seeds = list(range(12))
    return [two_late, two, one], evaluations, seeds


def test_rank_orders_by_score_with_zero_gap_for_rank_one(fake):
    finalists, evaluations, seeds = ranked_example(fake)

    table = rank(finalists, evaluations, seeds, "time", 0.0)

    assert table["rank"].tolist() == [1, 2, 3]
    assert table["id"].tolist() == ["M-H_p12", "M-H-H_p9-18", "M-H-H_p12-21"]
    assert table["stops"].tolist() == [1, 2, 2]
    assert table["score"].is_monotonic_increasing
    assert table["score"].tolist() == table["score_time"].tolist()
    assert table.loc[0, "time_gap"] == 0.0 and table.loc[0, "time_gap_se"] == 0.0
    assert table.loc[0, "position_gap"] == 0.0 and table.loc[0, "position_gap_se"] == 0.0
    assert table.loc[1, "time_gap"] == pytest.approx(4.25)
    assert table.loc[1, "time_gap_se"] > 0
    assert table.loc[2, "time_gap"] == pytest.approx(6.0)
    assert table.loc[1, "position_gap"] == pytest.approx(-2.0)
    assert table.loc[0, "strategy"] == "M12 -> H18"
    assert best_per_stop_count(table)["id"].tolist() == ["M-H_p12", "M-H-H_p9-18"]


def test_rank_on_the_position_objective(fake):
    finalists, evaluations, seeds = ranked_example(fake)

    table = rank(finalists, evaluations, seeds, "position", 0.0)

    assert table["id"].tolist() == ["M-H-H_p9-18", "M-H-H_p12-21", "M-H_p12"]
    assert table["score"].tolist() == [1.0, 2.0, 3.0]


def test_subset_table_ranks_on_one_race_kind(fake):
    finalists, evaluations, seeds = ranked_example(fake)

    sc = subset_table(finalists, evaluations, seeds, "sc", "time", 0.0)

    assert sc["scenarios"].tolist() == [4, 4, 4]   # seeds 0, 3, 6, 9
    assert sc.loc[0, "id"] == "M-H_p12"
    assert subset_table(finalists, evaluations, seeds, "vsc only", "time", 0.0) is None


def test_explain_names_the_best_and_the_best_other_stop_count(fake):
    finalists, evaluations, seeds = ranked_example(fake)
    table = rank(finalists, evaluations, seeds, "time", 0.0)
    by_kind = {kind: subset_table(finalists, evaluations, seeds, kind, "time", 0.0) for kind in ("green", "sc")}

    text = explain(DRIVER, table, by_kind, "time", len(seeds))

    assert text.startswith(f"{DRIVER}: M-H_p12 (M12 -> H18) ranks first of 3 finalists over 12 scenarios")
    assert "The best 2-stop option, M-H-H_p9-18, is +4.2 s slower" in text
    assert "In the 8 green scenarios" in text and "In the 4 sc scenarios" in text
    assert "The runner-up, M-H-H_p9-18" in text


def test_explain_flags_a_stint_past_the_race_data(fake):
    finalists, evaluations, seeds = ranked_example(fake)
    table = rank(finalists, evaluations, seeds, "time", 0.0)
    note = "Its Medium stint of 12 laps on the set is longer than any Medium stint in the race data (10)"

    assert note in explain(DRIVER, table, {}, "time", len(seeds), observed={"MEDIUM": 10})
    assert "extrapolated" not in explain(DRIVER, table, {}, "time", len(seeds), observed={"MEDIUM": 12})
    assert "extrapolated" not in explain(DRIVER, table, {}, "time", len(seeds), observed={})
    # by default, the fitted race's (Medium 21 laps): M12 is inside it
    assert "extrapolated" not in explain(DRIVER, table, {}, "time", len(seeds))


def test_explain_without_another_stop_count(fake):
    finalists, evaluations, seeds = ranked_example(fake)
    two_stops = [c for c in finalists if c.stops == 2]
    table = rank(two_stops, evaluations, seeds, "time", 0.0)

    text = explain(DRIVER, table, {"green": None, "sc": None}, "time", len(seeds))

    assert "M-H-H_p9-18" in text and "-stop option" not in text


# ---------------------------------------------------------------- search

TARGETS = {1: (15,), 2: (11, 21), 3: (8, 16, 23)}
PREFERRED = {1: ("MEDIUM", "HARD"), 2: ("MEDIUM", "HARD", "HARD"), 3: ("MEDIUM", "HARD", "HARD", "HARD")}


def strategy_cost(candidate):
    # best: a 2-stop at laps 11 and 21 (11 is off the 3-lap grid)
    stop_cost = 10.0 * abs(candidate.stops - 2)
    lap_cost = 0.3 * sum(abs(lap - t) for lap, t in zip(candidate.pit_laps, TARGETS[candidate.stops]))
    order_cost = 0.0 if candidate.compounds == PREFERRED[candidate.stops] else 2.0
    return stop_cost + lap_cost + order_cost


def search_time(candidate, seed):
    own = 0.2 * ((seed * 7 + sum(candidate.pit_laps)) % 5 - 2)
    return 5000.0 + strategy_cost(candidate) + common(seed) + own


def test_search_compares_every_stop_count_and_refines_off_grid(fake):
    stub = fake(search_time, kind_of=lambda s: "sc" if s % 4 == 0 else "green")
    candidates = generate_strategies(TOTAL_LAPS, BOUNDS)
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})

    evaluations, finalists = search(setup, DRIVER, candidates, n_scenarios=20, seed=0, risk_weight=0.0,
                                    bounds=BOUNDS, stages=(4, 10), log=lambda *_: None)

    assert {c.stops for c in candidates} == {1, 2, 3}
    assert {c.stops for c in finalists} == {1, 2, 3}
    assert len(finalists) < len(candidates)
    assert evaluations.races < len(candidates) * 20
    for c in finalists:
        assert evaluations.rows[c.id]["seed"].tolist() == list(range(20))
    # no (candidate, seed) is simulated twice
    pairs = [(cid, s) for cid, seeds in stub.calls for s in seeds]
    assert len(pairs) == len(set(pairs)) == evaluations.races
    table = rank(finalists, evaluations, list(range(20)), "time", 0.0)
    assert table.loc[0, "id"] == "M-H-H_p11-21"


def test_search_without_bounds_does_not_refine(fake):
    fake(search_time)
    candidates = generate_strategies(TOTAL_LAPS, BOUNDS)
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})

    evaluations, finalists = search(setup, DRIVER, candidates, n_scenarios=20, seed=0, risk_weight=0.0,
                                    stages=(4, 10), log=lambda *_: None)

    assert set(evaluations.rows) <= {c.id for c in candidates}
    assert all(lap % 3 == 0 for c in finalists for lap in c.pit_laps)


def test_optimise_picks_the_stop_count_itself(fake, monkeypatch):
    fake(search_time, kind_of=lambda s: "sc" if s % 4 == 0 else "green")
    monkeypatch.setattr(optimizer, "setup_bounds", lambda setup: BOUNDS)
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS}, start_tyre_age={DRIVER: 0})

    table, by_kind, evaluations, _ = optimise(DRIVER, n_scenarios=20, risk_weight=0.0, setup=setup,
                                              log=lambda *_: None)

    # stages (10, 30, 90) -> 10 then 20 scenarios, no refinement stage
    assert table.loc[0, "id"] == "M-H-H_p12-21"
    assert set(table["stops"]) == {1, 2, 3}
    assert set(best_per_stop_count(table)["stops"]) == {1, 2, 3}
    assert by_kind["sc"]["scenarios"].iloc[0] == 5
    text = explain(DRIVER, table, by_kind, "time", 20)
    assert "M-H-H_p12-21" in text and "-stop option" in text


# ---------------------------------------------------------------- real race simulator

@pytest.fixture(scope="module")
def monza():
    from src.race_simulator import build_setup

    setup = build_setup("monza")
    return setup, setup_bounds(setup)


def even_candidate(candidates, stops, total_laps):
    # the candidate of `stops` stops closest to equal stints
    even = [total_laps * (i + 1) / (stops + 1) for i in range(stops)]
    pool = [c for c in candidates if c.stops == stops]
    return min(pool, key=lambda c: (sum(abs(a - b) for a, b in zip(c.pit_laps, even)), c.id))


def test_real_simulator_same_seed_same_rows_and_stop_counts_compared(monza):
    setup, bounds = monza
    driver = "LEC"
    total = setup.circuit["total_laps"]
    candidates = generate_strategies(total, bounds, setup.start_tyre_age.get(driver, 0))
    chosen = [even_candidate(candidates, stops, total) for stops in (1, 2, 3)]
    evaluations = Evaluations(setup, driver)

    rows = {c.id: evaluations.get(c, [0, 1]) for c in chosen}

    assert run_strategy(setup, driver, chosen[0], 0) == rows[chosen[0].id].iloc[0].to_dict()
    assert evaluate_strategy(setup, driver, chosen[1], [1]).iloc[0].to_dict() == rows[chosen[1].id].iloc[1].to_dict()
    for r in rows.values():
        assert r["valid"].all()
        assert r["position"].between(1, len(setup.grid)).all()
    # the seed fixes the SC/VSC draw: every strategy sees the same race kind
    assert len({tuple(r["kind"]) for r in rows.values()}) == 1
    table = rank(chosen, evaluations, [0, 1], "time", 0.5)
    assert sorted(table["stops"]) == [1, 2, 3]
    assert table["score"].is_monotonic_increasing
    assert evaluations.races == 6


# ---------------------------------------------------------------- per-car random streams (common random numbers)

def pit_state(**overrides):
    car = {
        "compound": "MEDIUM", "tyre_life": 10, "target_laps": 18.0, "laps_remaining": 30, "total_laps": 50,
        "track_status": "green", "neutral_lap_count": 0,
        "behind_pitted_lag1": False, "ahead_pitted_lag1": False,
        "behind_pitted_lag2": False, "ahead_pitted_lag2": False, "teammate_pitted_last_lap": False,
        "gap_behind": 1.0, "pit_loss_s": 22.0, "position": 5,
        "dry_compounds_used": 2, "stops_so_far": 1, "pace_drop_s": 0.0,
        # stop-gain input of the saved model (sc_gain; 0 on these green laps)
        "neutralised_gain_s": 0.0,
        # rejoin-projection inputs of the saved model (docs/rejoin_model.md)
        "rejoin_positions_lost": 3.0, "rejoin_traffic_cost_s": 0.0, "rejoin_clear_air": True,
    }
    return {**car, **overrides}


def test_decide_pit_uses_the_given_uniform_draws():
    model = with_max_stint_limits(load_model(), "Monza")
    eligible = [pit_state(tyre_life=life, compound=compound)
                for life, compound in ((3, "MEDIUM"), (12, "MEDIUM"), (20, "HARD"), (30, "HARD"))]
    forced = pit_state(dry_compounds_used=1, stops_so_far=0, laps_remaining=1, tyre_life=5)
    blocked = [pit_state(laps_remaining=0), pit_state(laps_remaining=49, tyre_life=1)]
    cars = pd.DataFrame(eligible + [forced] + blocked)
    n = len(eligible)
    assert not forced_and_blocked(cars.iloc[:n], model)[0].any()
    assert not forced_and_blocked(cars.iloc[:n], model)[1].any()

    all_zero = decide_pit(cars, model, None, np.zeros(len(cars)))
    all_one = decide_pit(cars, model, None, np.ones(len(cars)))

    assert all_zero.tolist() == [True] * n + [True, False, False]
    assert all_one.tolist() == [False] * n + [True, False, False]
    # a car pits exactly when its draw is below its probability
    probability = pit_probability(cars.iloc[:n], model)
    assert decide_pit(cars.iloc[:n], model, None, probability - 1e-9).all()
    assert not decide_pit(cars.iloc[:n], model, None, probability).any()
    assert decide_pit(eligible[1], model, None, 0.0) is True
    assert decide_pit(eligible[1], model, None, 1.0) is False


def test_car_streams_are_reproducible_per_driver_and_do_not_advance_the_race_rng():
    drivers = ["AAA", "BBB", "CCC"]
    rng = np.random.default_rng(5)

    first = car_streams(rng, drivers, 50)
    second = car_streams(np.random.default_rng(5), drivers, 50)

    for d in drivers:
        assert np.array_equal(first[d].pit_draws, second[d].pit_draws)
        assert first[d].pit_draws.shape == (50,)
        assert first[d].traffic.random() == second[d].traffic.random()
    assert not np.array_equal(first["AAA"].pit_draws, first["BBB"].pit_draws)
    assert rng.random() == np.random.default_rng(5).random()
    # a car's streams depend on its grid slot, not on how many cars follow
    shorter = car_streams(np.random.default_rng(5), drivers[:2], 50)
    assert np.array_equal(shorter["BBB"].pit_draws, first["BBB"].pit_draws)


def test_stop_rng_is_the_same_whatever_stops_came_before():
    in_order = car_streams(np.random.default_rng(9), ["AAA"], 50)["AAA"]
    skipped = car_streams(np.random.default_rng(9), ["AAA"], 50)["AAA"]

    first_stop = in_order.stop_rng(1).random(3)
    second_stop = in_order.stop_rng(2).random(3)

    assert np.array_equal(skipped.stop_rng(2).random(3), second_stop)
    assert np.array_equal(skipped.stop_rng(1).random(3), first_stop)
    assert not np.array_equal(first_stop, second_stop)
    assert in_order.stop_rng(2) is in_order.stop_rng(2)


def test_forcing_one_car_leaves_the_safety_car_and_most_rivals_unchanged(monza):
    # Per-car streams: moving LEC's stop by 3 laps changes the race only
    # through the track. The unchanged share is judged over seeds 0-5, not
    # one seed: it varies by seed (V4: 13-18 of 18, mean 0.87); with one
    # shared rng for every car (scratch experiment) it was 0.11-0.39, so
    # 0.75 has margin both ways.
    setup, _ = monza
    early, late = (make_candidate(("MEDIUM", "HARD"), (lap,), setup.circuit["total_laps"]) for lap in (21, 24))

    shares = []
    for seed in range(6):
        first, second = (simulate_race(setup, np.random.default_rng(seed), forced_strategies={"LEC": list(c.stints)})
                         for c in (early, late))
        assert first.neutralisations == second.neutralisations
        assert first.strategies["LEC"] != second.strategies["LEC"]
        rivals = [d for d in first.strategies if d != "LEC"]
        assert len(rivals) >= 15
        shares.append(sum(first.strategies[d] == second.strategies[d] for d in rivals) / len(rivals))
    assert np.mean(shares) >= 0.75


def test_search_sweeps_the_sc_rule_over_the_best_plans_pit_laps(fake):
    # fixed plans best near lap 15; the SC/VSC rule gains 3 s only on M-H lap 20 (the Medium's
    # longest stint), a plan the top POLICY_TOP base plans never reach
    from src.strategy_generator import POLICY_GRID

    def time_of(c, s):
        gain = 3.0 if c.reaction == optimizer.SWEEP_GRID[0] and tuple(c.pit_laps) == (20,) else 0.0
        return 100.0 + 0.1 * sum(abs(lap - 15) for lap in c.pit_laps) + 10 * (c.stops - 1) - gain + common(s)

    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS})
    best = {}
    for sweep in (None, optimizer.SWEEP_GRID):
        fake(time_of)
        lines = []
        evaluations, finalists = search(setup, DRIVER, generate_strategies(TOTAL_LAPS, BOUNDS), n_scenarios=40,
                                        seed=0, risk_weight=0.0, bounds=BOUNDS, stages=(4, 10), log=lines.append,
                                        policy_grid=POLICY_GRID, sweep_grid=sweep)
        best[sweep] = rank(finalists, evaluations, list(range(40)), "time", 0.0).loc[0, "id"]
        swept = {lap for lap in range(1, TOTAL_LAPS) if f"M-H_p{lap}~w0n0" in evaluations.rows}
        # with the sweep: every M-H pit lap the Medium's bounds (5-20) allow, run on the stage 2 seeds
        if sweep:
            assert swept == set(range(5, 21))
            assert all(len(evaluations.rows[f"M-H_p{lap}~w0n0"]) >= 10 for lap in swept)
        else:
            assert len(swept) <= 3
    assert best[None] != "M-H_p20~w0n0" and best[optimizer.SWEEP_GRID] == "M-H_p20~w0n0"
