import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import src.monte_carlo as monte_carlo
import src.optimizer as optimizer
from src.monte_carlo import (
    MODES,
    REFERENCE_FINALISTS,
    REFERENCE_STAGED_RACES,
    MonteCarloResult,
    PoolRunner,
    Progress,
    SerialRunner,
    chunks,
    estimate_races,
    join,
    estimate_runtime,
    outcome_probabilities,
    plot_distributions,
    run_monte_carlo,
    save_results,
    scenario_count,
)
from src.strategy_generator import generate_strategies, make_candidate


# ---------------------------------------------------------------- scenario counts

def test_modes_are_debug_quick_final():
    assert MODES == {"debug": 10, "quick": 100, "final": 1000}


@pytest.mark.parametrize("mode, expected", [("debug", 10), ("quick", 100), ("final", 1000)])
def test_scenario_count_of_each_mode(mode, expected):
    assert scenario_count(mode) == expected
    assert scenario_count(mode=mode) == expected


def test_scenario_count_explicit_count_wins_over_the_mode():
    assert scenario_count(n_scenarios=37) == 37
    assert scenario_count("final", 7) == 7
    assert scenario_count(mode="debug", n_scenarios=250) == 250


def test_scenario_count_unknown_mode_raises():
    with pytest.raises(ValueError):
        scenario_count("turbo")


def test_scenario_count_defaults_to_quick():
    assert scenario_count() == MODES["quick"] == 100


# ---------------------------------------------------------------- outcome probabilities

def test_outcome_probabilities_on_a_hand_made_table():
    rows = pd.DataFrame({"position": [1, 2, 3, 4, 10, 11, 1, 15]})

    p = outcome_probabilities(rows)

    assert set(p) >= {"p_win", "p_podium", "p_top10"}
    assert p["p_win"] == pytest.approx(2 / 8)
    assert p["p_podium"] == pytest.approx(4 / 8)
    assert p["p_top10"] == pytest.approx(6 / 8)   # 10 counts, 11 and 15 do not


def test_outcome_probabilities_all_wins():
    p = outcome_probabilities(pd.DataFrame({"position": [1, 1, 1]}))

    assert (p["p_win"], p["p_podium"], p["p_top10"]) == pytest.approx((1.0, 1.0, 1.0))


def test_outcome_probabilities_none_in_the_top_ten():
    p = outcome_probabilities(pd.DataFrame({"position": [11, 12, 20]}))

    assert (p["p_win"], p["p_podium"], p["p_top10"]) == pytest.approx((0.0, 0.0, 0.0))


# ---------------------------------------------------------------- runtime estimate

def test_estimate_runtime_is_seconds_per_race_times_races():
    assert estimate_runtime(0.1, 1000) == pytest.approx(100.0)
    assert estimate_runtime(0.25, 40) == pytest.approx(10.0)
    assert estimate_runtime(0.5, 0) == 0.0


# ---------------------------------------------------------------- race count estimate

def finished(n_scenarios, finalists, races):
    # what estimate_races reads from a MonteCarloResult
    return SimpleNamespace(n_scenarios=n_scenarios, races=races, table=pd.DataFrame({"id": range(finalists)}))


def test_estimate_races_reproduces_the_monza_reference():
    # Monza/LEC 200 scenarios: 3,890 staged races, 11 finalists on seeds 90-199
    monza = finished(200, 11, 3890 + 11 * 110)

    assert estimate_races(monza, 1000) == 3890 + 11 * 910 == 13_900
    assert estimate_races(monza, 200) == monza.races


def test_estimate_races_counts_the_fresh_seed_check_of_a_policy():
    # quick run with policies: 5,390 staged, 10 finalists, best policy and
    # its base plan on 100 fresh seeds
    run = finished(100, 10, 5390 + 10 * 10 + 2 * 100)
    run.table["fresh_scenarios"] = [100.0] + [None] * 9

    assert estimate_races(run, 1000) == 5390 + 10 * 910 + 2 * 200 == 14_890
    assert estimate_races(run, 100) == run.races
    # a run that stopped before 90 seeds uses the reference with policies
    assert estimate_races(finished(30, 5, 0), 1000) == REFERENCE_STAGED_RACES + 10 * 910 + 400 == 14_890


def test_estimate_races_from_a_run_past_the_last_stage():
    # staged = 500 - 4 x (120 - 90) = 380
    run = finished(120, 4, 500)

    assert estimate_races(run, 1000) == 380 + 4 * 910
    assert estimate_races(run, 120) == 500


def test_estimate_races_from_a_run_past_the_300_stage():
    # staged = 12,000 - 9 x (1000 - 300): the finalists share seeds 300-999
    run = finished(1000, 9, 12_000)

    assert estimate_races(run, 1000) == 12_000
    assert estimate_races(run, 2000) == 12_000 + 9 * 1000


def test_estimate_races_counts_a_dropped_finalist_as_staged():
    # 1000 scenarios: 3 finalists on every seed, one dropped at 400 seeds
    run = SimpleNamespace(n_scenarios=1000, races=5000 + 3 * 700 + 100,
                          table=pd.DataFrame({"id": range(4), "scenarios": [1000, 1000, 1000, 400]}))

    assert estimate_races(run, 1000) == run.races
    assert estimate_races(run, 2000) == run.races + 3 * 1000


def test_estimate_races_falls_back_to_the_reference_for_a_short_run():
    # a debug run never reaches the last stage: its own races say nothing about stages 1-3
    debug = finished(10, 3, 30)

    assert estimate_races(debug, 1000) == REFERENCE_STAGED_RACES + REFERENCE_FINALISTS * 910 + 2 * 200 == 14_890


# ---------------------------------------------------------------- progress lines

class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now


def progress_numbers(line):
    # (label, done, total, seconds) of "stage 1: 40/100 races, ETA 18 s" / "...: 100/100 races in 30 s"
    match = re.fullmatch(r"(.+): (\d+)/(\d+) races(?:, ETA | in )(\d+) s", line)
    assert match, line
    label, done, total, seconds = match.groups()
    return label, int(done), int(total), int(seconds)


def test_progress_is_throttled_and_its_eta_is_the_rate_so_far(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(monte_carlo, "time", clock)
    lines = []
    progress = Progress(lines.append, every_s=10.0)

    def at(t, *args):
        clock.now = t
        progress(*args)

    at(100.0, "stage 1", 0, 100)     # batch start: starts the clock, says nothing
    at(103.0, "stage 1", 10, 100)    # 3 s since the start: too soon
    assert lines == []
    at(112.0, "stage 1", 40, 100)    # 12 s: 0.3 s per race, 60 left
    at(115.0, "stage 1", 50, 100)    # 3 s since the last line
    at(130.0, "stage 1", 100, 100)   # finished: always logged
    at(131.0, "stage 2", 0, 5)
    at(132.0, "stage 2", 5, 5)       # finished at once: logged though < every_s

    assert [progress_numbers(line) for line in lines] == [
        ("stage 1", 40, 100, 18),
        ("stage 1", 100, 100, 30),
        ("stage 2", 5, 5, 1),
    ]
    assert "ETA" in lines[0] and "ETA" not in lines[1]


def test_progress_new_label_restarts_the_clock_without_a_zero_report(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(monte_carlo, "time", clock)
    lines = []
    progress = Progress(lines.append, every_s=10.0)

    clock.now = 0.0
    progress("stage 1", 0, 20)
    clock.now = 50.0
    progress("refine", 20, 20)

    assert [progress_numbers(line) for line in lines] == [("refine", 20, 20, 0)]


# ---------------------------------------------------------------- chunking and reassembly

def test_chunks_split_each_job_in_seed_order():
    a, b = "cand_a", "cand_b"
    jobs = [(a, list(range(7))), (b, [20, 21]), (a, [30, 31, 32])]

    pieces = list(chunks(jobs, size=3))

    assert pieces == [
        (0, a, [0, 1, 2]), (0, a, [3, 4, 5]), (0, a, [6]),
        (1, b, [20, 21]),
        (2, a, [30, 31, 32]),
    ]
    assert list(chunks(jobs, size=10)) == [(0, a, list(range(7))), (1, b, [20, 21]), (2, a, [30, 31, 32])]


def test_chunks_for_a_pool_shrink_near_the_end_of_the_batch():
    a, b = "cand_a", "cand_b"
    jobs = [(a, list(range(100))), (b, list(range(200, 230)))]

    pieces = list(chunks(jobs, size=10, workers=2))

    # at most the races left over 2 x workers: full chunks while >= 40 remain, then shrinking to 1
    sizes = [len(seeds) for _, _, seeds in pieces]
    assert sizes[:9] == [10] * 9 and max(sizes) == 10 and sizes[-1] == 1
    assert sizes == sorted(sizes, reverse=True)
    # every seed once, in job and seed order
    for index, (candidate, seeds) in enumerate(jobs):
        assert [s for i, c, part in pieces if i == index for s in part] == seeds
        assert {c for i, c, _ in pieces if i == index} == {candidate}
    # without workers, the plain split
    assert [len(s) for _, _, s in chunks(jobs, size=10)] == [10] * 13


def test_default_workers_is_half_the_cpus_capped():
    assert monte_carlo.default_workers(16) == 8
    assert monte_carlo.default_workers(64) == monte_carlo.MAX_DEFAULT_WORKERS
    assert monte_carlo.default_workers(6) == 3
    assert monte_carlo.default_workers(1) == 1 and monte_carlo.default_workers(None) >= 1


def test_pool_workers_are_capped_on_windows_only():
    assert monte_carlo.pool_workers(100, platform="nt") == monte_carlo.WINDOWS_MAX_WORKERS == 61
    assert monte_carlo.pool_workers(8, platform="nt") == 8
    assert monte_carlo.pool_workers(100, platform="posix") == 100


def test_a_pool_that_cannot_start_leaves_no_setup_file(monkeypatch):
    written = []
    real_write = monte_carlo.write_setup

    def spy_write(setup):
        written.append(real_write(setup))
        return written[-1]

    def failing_pool(**kwargs):
        raise ValueError("max_workers must be <= 61")

    monkeypatch.setattr(monte_carlo, "write_setup", spy_write)
    monkeypatch.setattr(monte_carlo, "ProcessPoolExecutor", failing_pool)
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS}, start_tyre_age={DRIVER: 3})
    with pytest.raises(ValueError):
        PoolRunner(setup, DRIVER, 4)
    assert len(written) == 1 and not Path(written[0]).exists()


def test_worker_setup_round_trips_through_its_file():
    setup = SimpleNamespace(circuit={"total_laps": TOTAL_LAPS}, start_tyre_age={DRIVER: 3})
    path = monte_carlo.write_setup(setup)
    try:
        monte_carlo.init_worker(path)
        assert monte_carlo.WORKER_SETUP == setup and monte_carlo.WORKER_SETUP is not setup
    finally:
        monte_carlo.WORKER_SETUP = None
        Path(path).unlink()


def test_join_keeps_chunk_order_with_a_fresh_index():
    parts = [pd.DataFrame({"seed": [0, 1]}), pd.DataFrame({"seed": [2]})]

    joined = join(parts)

    assert joined["seed"].tolist() == [0, 1, 2]
    assert joined.index.tolist() == [0, 1, 2]


def test_serial_runner_reassembles_multi_chunk_jobs(monkeypatch):
    # 23 and 12 seeds: 3 and 2 chunks of at most CHUNK_RACES (10)
    monkeypatch.setattr(optimizer, "evaluate_strategy", fake_evaluate)
    one = make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS)
    two = make_candidate(("MEDIUM", "HARD", "HARD"), (9, 18), TOTAL_LAPS)
    jobs = [(one, list(range(5, 28))), (two, list(range(40, 52)))]
    reports = []

    tables = SerialRunner(None, DRIVER)(jobs, lambda done, total: reports.append((done, total)))

    assert [t["seed"].tolist() for t in tables] == [list(range(5, 28)), list(range(40, 52))]
    for (candidate, seeds), table in zip(jobs, tables):
        pd.testing.assert_frame_equal(table, fake_evaluate(None, DRIVER, candidate, seeds))
    assert reports == [(0, 35), (10, 35), (20, 35), (23, 35), (33, 35), (35, 35)]


def test_pool_runner_reassembles_multi_chunk_jobs_like_the_serial_runner(monza_setup):
    # real races: a 12-seed job (chunks of 10 + 2, the short one likely done
    # first) and a 3-seed job; the pool must put rows back in job and seed order
    total = monza_setup.circuit["total_laps"]
    one = make_candidate(("MEDIUM", "HARD"), (21,), total)
    two = make_candidate(("MEDIUM", "HARD", "HARD"), (15, 33), total)
    jobs = [(one, list(range(12))), (two, [3, 4, 5])]
    serial_reports, pool_reports = [], []

    serial = SerialRunner(monza_setup, "LEC")(jobs, lambda *r: serial_reports.append(r))
    runner = PoolRunner(monza_setup, "LEC", 2)
    try:
        # the workers load the setup from a temporary file
        assert Path(runner.setup_path).is_file()
        pooled = runner(jobs, lambda *r: pool_reports.append(r))
    finally:
        runner.close()
    assert not Path(runner.setup_path).exists()

    assert [t["seed"].tolist() for t in pooled] == [list(range(12)), [3, 4, 5]]
    for a, b in zip(serial, pooled):
        pd.testing.assert_frame_equal(a, b)
    assert pool_reports[0] == (0, 15) and pool_reports[-1] == (15, 15)
    assert sorted(done for done, _ in pool_reports) == [done for done, _ in pool_reports]
    assert serial_reports[-1] == (15, 15)


# ---------------------------------------------------------------- run_monte_carlo with a stubbed race

TOTAL_LAPS = 30
BOUNDS = {"MEDIUM": (5, 20), "HARD": (6, 26)}
DRIVER = "AAA"


def fake_race(candidate, seed):
    # one deterministic scenario row in (candidate, seed); best is a 1-stop near lap 15
    cost = 10.0 * (candidate.stops - 1) + 0.5 * abs(candidate.pit_laps[0] - 15)
    noise = ((seed * 7 + sum(candidate.pit_laps)) % 5) - 2
    return {
        "seed": seed,
        "race_time": 5000.0 + cost + noise,
        "time_vs_field": cost + noise,
        "position": 1 + (seed + candidate.stops * 4 + sum(candidate.pit_laps)) % 14,
        "traffic_s": 1.0 + seed % 3,
        "kind": "sc" if seed % 4 == 0 else "green",
        "valid": True,
    }


def fake_evaluate(setup, driver, candidate, seeds, neutralisations=None):
    # stands in for optimizer.evaluate_strategy (the seam monte_carlo.run_chunk uses in-process)
    return pd.DataFrame([fake_race(candidate, s) for s in seeds])


@pytest.fixture
def stubbed(monkeypatch):
    # fake setup and bounds; races come from fake_evaluate (workers=1 only: a pool would not see the stub)
    monkeypatch.setattr(optimizer, "evaluate_strategy", fake_evaluate)
    monkeypatch.setattr(optimizer, "setup_bounds", lambda setup: BOUNDS)
    return SimpleNamespace(circuit={"total_laps": TOTAL_LAPS}, start_tyre_age={DRIVER: 0})


def stub_run(setup, n_scenarios=20, seed=0, progress=False, log=None):
    messages = []
    result = run_monte_carlo(DRIVER, n_scenarios=n_scenarios, seed=seed, risk_weight=0.0, workers=1,
                             progress=progress, setup=setup, log=log or messages.append)
    return result, messages


def test_run_monte_carlo_fields_and_scenario_rows(stubbed):
    candidates = generate_strategies(TOTAL_LAPS, BOUNDS)
    result, _ = stub_run(stubbed, n_scenarios=20, seed=3)

    assert isinstance(result, MonteCarloResult)
    assert (result.driver, result.circuit, result.n_scenarios, result.seed) == (DRIVER, "monza", 20, 3)
    assert isinstance(result.elapsed, float) and result.elapsed >= 0.0
    table, scenarios = result.table, result.scenarios
    finalists = len(table)
    # stages: every candidate on 10 seeds, then the survivors on the full 20
    assert 1 < finalists < len(candidates)
    assert result.races == len(candidates) * 10 + finalists * 10
    assert list(scenarios.columns) == ["id", "seed", "race_time", "time_vs_field", "position", "traffic_s", "kind",
                                       "valid"]
    assert len(scenarios) == finalists * 20
    # rank order, then seed order; every finalist on the same seeds
    assert scenarios["id"].drop_duplicates().tolist() == table["id"].tolist()
    for _, rows in scenarios.groupby("id", sort=False):
        assert rows["seed"].tolist() == list(range(3, 23))
    # the rows are the stub's own
    by_id = {c.id: c for c in candidates}
    first = scenarios.iloc[0]
    assert first["race_time"] == fake_race(by_id[first["id"]], int(first["seed"]))["race_time"]


def test_run_monte_carlo_table_is_ranked_with_consistent_probabilities(stubbed):
    result, _ = stub_run(stubbed)
    table, scenarios = result.table, result.scenarios

    assert table["rank"].tolist() == list(range(1, len(table) + 1))
    assert table["score"].is_monotonic_increasing
    assert table.loc[0, "stops"] == 1
    # p_top10 sits next to the other outcome probabilities
    columns = list(table.columns)
    assert columns.index("p_top10") == columns.index("p_podium") + 1
    for _, row in table.iterrows():
        rows = scenarios[scenarios["id"].eq(row["id"])]
        p = outcome_probabilities(rows)
        assert row["p_top10"] == pytest.approx(p["p_top10"])
        assert row["p_win"] == pytest.approx(p["p_win"])
        assert row["p_podium"] == pytest.approx(p["p_podium"])
        assert row["mean_position"] == pytest.approx(rows["position"].mean())
    assert 0.0 < table["p_top10"].min() < 1.0   # the stub's positions run 1-14


def test_run_monte_carlo_mode_sets_the_scenario_count(stubbed):
    result = run_monte_carlo(DRIVER, mode="debug", risk_weight=0.0, progress=False, setup=stubbed,
                             log=lambda *_: None)

    assert result.n_scenarios == 10
    assert len(result.scenarios) == 10 * len(result.table)


def progress_lines(messages):
    # Progress lines: "stage 1: 40/40 races in 0 s" / "...: 12/40 races, ETA 3 s"
    return [m for m in messages if re.search(r"\d+/\d+ races", m)]


def test_progress_messages_only_when_progress_is_on(stubbed):
    _, on = stub_run(stubbed, progress=True)
    _, off = stub_run(stubbed, progress=False)

    assert progress_lines(on)
    # one final line per batch at least: both stages reach done == total
    assert any(m.startswith("stage 1:") and "races in" in m for m in progress_lines(on))
    assert any(m.startswith("stage 2:") and "races in" in m for m in progress_lines(on))
    assert progress_lines(off) == []
    assert all(isinstance(m, str) for m in on + off)


def test_progress_goes_through_log_not_stdout(stubbed, capsys):
    stub_run(stubbed, progress=True)

    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- output files

def test_save_results_writes_both_csvs_and_round_trips(stubbed, tmp_path):
    result, _ = stub_run(stubbed)

    paths = save_results(result, tmp_path / "out")

    assert set(paths) == {"table", "scenarios"}
    assert paths["table"] == tmp_path / "out" / f"mc_table_{DRIVER}_20.csv"
    assert paths["scenarios"] == tmp_path / "out" / f"mc_scenarios_{DRIVER}_20.csv"
    table = pd.read_csv(paths["table"])
    scenarios = pd.read_csv(paths["scenarios"])
    pd.testing.assert_frame_equal(table, result.table.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(scenarios, result.scenarios.reset_index(drop=True), check_dtype=False)


def test_plot_distributions_writes_a_png(stubbed, tmp_path):
    result, _ = stub_run(stubbed)

    path = plot_distributions(result, tmp_path / "plots" / "dist.png", top=3)

    assert Path(path) == tmp_path / "plots" / "dist.png"
    data = Path(path).read_bytes()
    assert len(data) > 1000 and data[:8] == b"\x89PNG\r\n\x1a\n"


def test_run_monte_carlo_reports_dropped_finalists_on_the_seeds_they_ran(stubbed, tmp_path):
    # 500 scenarios: one sequential look at 400 seeds after the 300 stage
    result, messages = stub_run(stubbed, n_scenarios=500)
    table = result.table

    assert any(m.startswith("sequential: ") for m in messages)
    full = table["scenarios"].eq(500)
    assert full.head(5).all() and (~full).any()
    # dropped at the 400-seed look, or (clearly beaten stop-count bests) at a stage
    assert table.loc[~full, "scenarios"].isin([10, 30, 90, 300, 400]).all()
    assert any(m.startswith("left early") for m in messages)
    # the finalists that ran every seed rank first
    assert full.tolist() == sorted(full.tolist(), reverse=True)
    # one scenario row per seed a finalist was reported on
    counts = result.scenarios.groupby("id").size()
    assert counts.loc[table["id"]].tolist() == table["scenarios"].tolist()
    last_seed = result.scenarios.groupby("id")["seed"].max().loc[table.loc[~full, "id"]]
    assert (last_seed + 1).tolist() == table.loc[~full, "scenarios"].tolist()
    # the best of each stop count stays in the table
    assert set(table["stops"]) == {1, 2, 3}
    assert estimate_races(result, 500) == result.races
    assert Path(plot_distributions(result, tmp_path / "dist.png")).exists()


# ---------------------------------------------------------------- real race simulator: reproducibility

def even_candidate(candidates, stops, total_laps):
    # the candidate of `stops` stops closest to equal stints (as in test_optimizer)
    even = [total_laps * (i + 1) / (stops + 1) for i in range(stops)]
    pool = [c for c in candidates if c.stops == stops]
    return min(pool, key=lambda c: (sum(abs(a - b) for a, b in zip(c.pit_laps, even)), c.id))


def three_candidates(total_laps, bounds, start_age=0, step=3):
    # a 1-, 2- and 3-stop candidate: debug mode runs 3 x 10 real races
    candidates = generate_strategies(total_laps, bounds, start_age, step=step)
    return [even_candidate(candidates, stops, total_laps) for stops in (1, 2, 3)]


@pytest.fixture(scope="module")
def monza_setup():
    from src.race_simulator import build_setup

    return build_setup("monza")


@pytest.fixture(scope="module")
def monza_runs(monza_setup):
    setup = monza_setup
    quiet = lambda *_: None
    runs, pools = {}, []

    def spy_pool(*args, **kwargs):
        pools.append(args)
        return real_pool(*args, **kwargs)

    real_pool = monte_carlo.PoolRunner
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "generate_strategies", three_candidates)
        patch.setattr(monte_carlo, "PoolRunner", spy_pool)
        for name, seed, workers in (("a", 0, 1), ("again", 0, 1), ("other", 1, 1), ("pool", 0, 2)):
            runs[name] = run_monte_carlo("LEC", mode="debug", seed=seed, workers=workers, progress=False,
                                         setup=setup, log=quiet)
    runs["pools"] = pools
    return runs


def test_real_run_same_seed_gives_the_same_result(monza_runs):
    a, again = monza_runs["a"], monza_runs["again"]

    assert a.races == again.races == 30
    assert len(a.scenarios) == 30 and sorted(a.table["stops"]) == [1, 2, 3]
    assert a.scenarios["valid"].all()
    pd.testing.assert_frame_equal(a.table, again.table)
    pd.testing.assert_frame_equal(a.scenarios, again.scenarios)


def test_real_run_another_seed_gives_other_scenarios(monza_runs):
    a, other = monza_runs["a"], monza_runs["other"]

    assert other.scenarios.groupby("id")["seed"].apply(list).map(lambda s: s == list(range(1, 11))).all()
    # shared seeds 1-9 match row for row; seed 10 is new and seed 0 is gone
    merged = a.scenarios.merge(other.scenarios, on=["id", "seed"], suffixes=("_a", "_b"))
    assert len(merged) == 27
    assert (merged["race_time_a"] == merged["race_time_b"]).all()
    assert not a.scenarios["race_time"].reset_index(drop=True).equals(other.scenarios["race_time"].reset_index(drop=True))
    assert not a.table["mean_race_time"].equals(other.table["mean_race_time"])


def test_real_run_is_the_same_with_a_process_pool(monza_runs):
    a, pool = monza_runs["a"], monza_runs["pool"]

    # only the workers=2 run started a process pool
    assert len(monza_runs["pools"]) == 1

    pd.testing.assert_frame_equal(a.table, pool.table)
    pd.testing.assert_frame_equal(a.scenarios, pool.scenarios)
    assert a.races == pool.races
