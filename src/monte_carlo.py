import argparse
import math
import os
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.models import OUTPUTS_DIR
from src import optimizer
from src.optimizer import OBJECTIVES, PRINT_COLUMNS, RISK_WEIGHT, STAGE_SCENARIOS, TOP, best_per_stop_count, \
    explain, optimise
from src.race_simulator import build_setup


# Phase 9: the Phase 8 search at a fixed scenario count per mode, with a
# process pool, progress, per-scenario output and outcome distributions.
MODES = {"debug": 10, "quick": 100, "final": 1000}
SCENARIO_COLUMNS = ["id", "seed", "race_time", "time_vs_field", "position", "traffic_s", "kind", "valid"]
# seconds between progress lines
PROGRESS_EVERY_S = 10.0
# races per pool task: small enough for progress and load balance, large
# enough that pickling and scheduling stay negligible next to ~0.1 s a race
CHUNK_RACES = 10
# The CLI's default process count. Throughput is flat from about 6 workers on
# the reference laptop (i7-13620H: 6 P-cores with HT + 4 E-cores): a
# 1200-race batch took 0.029 s per race at 4 workers, 0.019-0.025 at 6, 8, 10
# and 12; the 1000-scenario final run took 501 s at 8 workers against
# 512-553 s at 12. More workers only add start-up and memory.
MAX_DEFAULT_WORKERS = 8
# The pool runs each seed's candidates of a batch together
# (optimizer.evaluate_group): the laps before their first different decision
# are simulated once. Same rows as one race per candidate; False = one race
# per candidate and seed (the behaviour before V8).
SHARE_PREFIXES = True
# Races before the full count in the Monza/LEC quick run with reactive
# policies (V2 reactions: 136 x 10, 47 x 20, refine 15 x 30, policies 42 x 30,
# 23 x 60 = 5,390) and its finalists; used to project the race count of a
# larger run from one that stopped before 90 seeds. Its best plan was a
# policy, so the fresh-seed check (optimizer.fresh_policy_gain) is counted too.
REFERENCE_STAGED_RACES = 5390
REFERENCE_STAGE = 90
REFERENCE_FINALISTS = 10
# the colour order of the distribution plot (fixed per rank)
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


@dataclass
class MonteCarloResult:
    driver: str
    circuit: str
    n_scenarios: int
    seed: int
    table: pd.DataFrame      # ranked finalists: optimizer.rank() plus p_top10
    scenarios: pd.DataFrame  # one row per finalist x seed (SCENARIO_COLUMNS), in rank then seed order
    races: int               # races simulated by the search
    elapsed: float           # wall time of the search in seconds (pool start included)
    by_kind: dict = None     # optimizer.subset_table per race kind ("green", "sc"), for explain


def scenario_count(mode=None, n_scenarios=None):
    if n_scenarios is not None:
        if int(n_scenarios) < 1:
            raise ValueError(f"n_scenarios must be at least 1, got {n_scenarios}")
        return int(n_scenarios)
    if mode is None:
        return MODES["quick"]
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r} (modes: {', '.join(MODES)})")
    return MODES[mode]


def outcome_probabilities(rows):
    position = rows["position"]
    return {
        "p_win": float(position.eq(1).mean()),
        "p_podium": float(position.le(3).mean()),
        "p_top10": float(position.le(10).mean()),
    }


def estimate_runtime(seconds_per_race, races):
    return float(seconds_per_race) * races


def fresh_races(n_scenarios):
    # the best policy and its base plan on fresh seeds (optimizer.fresh_policy_gain)
    return 2 * min(n_scenarios, optimizer.FRESH_SCENARIOS)


def estimate_races(result, n_scenarios):
    # Races a run of n_scenarios would need: the staged races (every stage
    # below the full count), each finalist on the remaining seeds and the
    # fresh-seed check when the best plan is a policy. Taken from `result`
    # when it got past the reference stage, else from the reference run. Stages
    # that only the larger run has drop finalists, so this is an upper bound.
    last_stage = max([REFERENCE_STAGE] + [s for s in STAGE_SCENARIOS if s < result.n_scenarios])
    # finalists that ran every seed; a dropped one's races count as staged
    finalists = (int(result.table["scenarios"].eq(result.n_scenarios).sum()) if "scenarios" in result.table
                 else len(result.table))
    if result.n_scenarios > last_stage:
        fresh = "fresh_scenarios" in result.table and result.table["fresh_scenarios"].notna().any()
        staged = (result.races - finalists * (result.n_scenarios - last_stage)
                  - (fresh_races(result.n_scenarios) if fresh else 0))
    else:
        staged, finalists, fresh = REFERENCE_STAGED_RACES, REFERENCE_FINALISTS, True
    return staged + finalists * max(n_scenarios - last_stage, 0) + (fresh_races(n_scenarios) if fresh else 0)


# ---------------------------------------------------------------- progress

class Progress:
    # Throttled "stage 2: 120/470 races, ETA 45 s" lines through log. The
    # runners report (0, total) when a batch starts, which starts the clock
    # (pool start-up and the first chunk included) and logs nothing.
    def __init__(self, log, every_s=PROGRESS_EVERY_S):
        self.log, self.every_s = log, every_s
        self.label, self.started, self.last = None, 0.0, 0.0

    def __call__(self, label, done, total):
        now = time.perf_counter()
        if done == 0 or label != self.label:
            self.label, self.started, self.last = label, now, now
            if done == 0:
                return
        if done < total and now - self.last < self.every_s:
            return
        self.last = now
        rate = (now - self.started) / max(done, 1)
        eta = f", ETA {rate * (total - done):.0f} s" if done < total else f" in {now - self.started:.0f} s"
        self.log(f"{label}: {done}/{total} races{eta}")


# ---------------------------------------------------------------- runners

def run_chunk(setup, driver, candidate, seeds):
    # one candidate on a list of seeds (looked up on the module, so a test
    # stub of optimizer.evaluate_strategy is used in-process)
    return optimizer.evaluate_strategy(setup, driver, candidate, seeds)


def join(parts):
    # a job's chunk tables, in seed order
    return pd.concat(parts, ignore_index=True)


def chunks(jobs, size=CHUNK_RACES, workers=None):
    # (job index, candidate, seeds) pieces of at most `size` seeds, in job
    # order. With `workers`, a piece is also at most the races still to cut
    # over 2 x workers (at least 1), so the pieces shrink near the end of the
    # batch: the pool's last round is short and the workers finish together
    # instead of waiting for a few full chunks at each stage's barrier.
    remaining = sum(len(seeds) for _, seeds in jobs)
    for index, (candidate, seeds) in enumerate(jobs):
        start = 0
        while start < len(seeds):
            step = size if workers is None else max(1, min(size, math.ceil(remaining / (2 * workers))))
            piece = list(seeds[start:start + step])
            start += len(piece)
            remaining -= len(piece)
            yield index, candidate, piece


def seed_tasks(jobs, workers):
    # (seed, [(job index, candidate), ...]) pieces for optimizer.evaluate_group:
    # every candidate a seed is asked for in the batch, ordered so that plans
    # that decide alike longest are together (first stint, pit laps, id), in
    # pieces of at most the batch's pairs over 3 x workers, so the pool still
    # has several tasks per worker
    by_seed = {}
    for index, (candidate, seeds) in enumerate(jobs):
        for seed in seeds:
            by_seed.setdefault(seed, []).append((index, candidate))
    pairs = sum(len(seeds) for _, seeds in jobs)
    size = max(1, math.ceil(pairs / (3 * max(workers, 1))))
    for seed in sorted(by_seed):
        members = sorted(by_seed[seed], key=lambda item: (item[1].stints[0].compound, item[1].stints[0].start_age,
                                                          item[1].pit_laps, item[1].id))
        for start in range(0, len(members), size):
            yield seed, members[start:start + size]


def group_tables(jobs, pieces, results):
    # one table per job (its seeds in order) from the rows of seed_tasks' pieces
    rows = [{} for _ in jobs]
    for (seed, members), piece_rows in zip(pieces, results):
        for (index, _), row in zip(members, piece_rows):
            rows[index][seed] = row
    return [pd.DataFrame([rows[index][seed] for seed in seeds]) for index, (_, seeds) in enumerate(jobs)]


class SerialRunner:
    # in-process runner for optimizer.Evaluations, with per-chunk progress
    def __init__(self, setup, driver):
        self.setup, self.driver = setup, driver

    def __call__(self, jobs, report):
        parts = [[] for _ in jobs]
        total, done = sum(len(seeds) for _, seeds in jobs), 0
        if report is not None:
            report(0, total)
        for index, candidate, seeds in chunks(jobs):
            parts[index].append(run_chunk(self.setup, self.driver, candidate, seeds))
            done += len(seeds)
            if report is not None:
                report(done, total)
        return [join(p) for p in parts]

    def close(self):
        pass


# The worker's setup, set once per process by init_worker. Windows starts
# workers with spawn (a fresh interpreter), so the setup is sent pickled
# instead of relying on fork-inherited globals; a custom setup passed to
# run_monte_carlo therefore reaches the workers unchanged. It goes through a
# temporary file, not initargs: spawn writes the process object (initargs
# included) into a small pipe that the child reads only after importing the
# main module, so a ~35 kB setup blocked the parent ~2 s per worker and
# 12 workers came up one after another in ~19 s instead of together in ~3 s.
WORKER_SETUP = None


def init_worker(setup_path):
    global WORKER_SETUP
    with open(setup_path, "rb") as file:
        WORKER_SETUP = pickle.load(file)


def write_setup(setup):
    # the setup pickled to a temporary file (PoolRunner.close removes it)
    descriptor, path = tempfile.mkstemp(prefix="mc_setup_", suffix=".pkl")
    with os.fdopen(descriptor, "wb") as file:
        pickle.dump(setup, file, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def worker_chunk(driver, candidate, seeds):
    return run_chunk(WORKER_SETUP, driver, candidate, seeds)


def worker_group(driver, seed, candidates):
    return optimizer.evaluate_group(WORKER_SETUP, driver, candidates, seed)


# ProcessPoolExecutor refuses more than 61 workers on Windows (ValueError)
WINDOWS_MAX_WORKERS = 61


def pool_workers(workers, platform=None):
    # the workers a process pool can take on this platform
    platform = os.name if platform is None else platform
    return min(int(workers), WINDOWS_MAX_WORKERS) if platform == "nt" else int(workers)


def start_pool(setup, workers, initializer):
    # (pool, setup file): the setup goes to a temporary file that every worker
    # loads in `initializer`; the file is removed if the pool cannot start
    path = write_setup(setup)
    try:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=(path,))
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return pool, path


class PoolRunner:
    # Process-pool runner: the batch is split into chunks of one candidate's
    # seeds, run in any order and put back in job and seed order. A race
    # depends only on (setup, candidate, seed), so the rows equal SerialRunner's.
    def __init__(self, setup, driver, workers, share=None):
        # share: run each seed's candidates together (optimizer.evaluate_group;
        # SHARE_PREFIXES when None) instead of chunks of one candidate's seeds
        self.driver, self.workers = driver, pool_workers(workers)
        self.share = SHARE_PREFIXES if share is None else share
        self.pool, self.setup_path = start_pool(setup, self.workers, init_worker)

    def __call__(self, jobs, report):
        total, done = sum(len(seeds) for _, seeds in jobs), 0
        if report is not None:
            report(0, total)
        if self.share:
            return self.run_groups(jobs, report, total)
        pieces = list(chunks(jobs, workers=self.workers))
        futures = {self.pool.submit(worker_chunk, self.driver, candidate, seeds): number
                   for number, (_, candidate, seeds) in enumerate(pieces)}
        results = [None] * len(pieces)
        for future in as_completed(futures):
            number = futures[future]
            results[number] = future.result()
            done += len(pieces[number][2])
            if report is not None:
                report(done, total)
        parts = [[] for _ in jobs]
        for (index, _, _), table in zip(pieces, results):
            parts[index].append(table)
        return [join(p) for p in parts]

    def run_groups(self, jobs, report, total):
        pieces = list(seed_tasks(jobs, self.workers))
        futures = {self.pool.submit(worker_group, self.driver, seed, [c for _, c in members]): number
                   for number, (seed, members) in enumerate(pieces)}
        results, done = [None] * len(pieces), 0
        for future in as_completed(futures):
            number = futures[future]
            results[number] = future.result()
            done += len(pieces[number][1])
            if report is not None:
                report(done, total)
        return group_tables(jobs, pieces, results)

    def close(self):
        # after a worker error, drop the queued chunks instead of running them
        self.pool.shutdown(cancel_futures=True)
        Path(self.setup_path).unlink(missing_ok=True)


def default_workers(cpus=None):
    # half the logical CPUs (about the physical cores), at most MAX_DEFAULT_WORKERS
    cpus = os.cpu_count() if cpus is None else cpus
    return max(1, min(MAX_DEFAULT_WORKERS, (cpus or 1) // 2))


def make_runner(setup, driver, workers):
    return PoolRunner(setup, driver, workers) if workers > 1 else SerialRunner(setup, driver)


# ---------------------------------------------------------------- run

def scenario_rows(table, evaluations, seeds):
    # one row per finalist x seed it was reported on (fewer for a finalist the
    # sequential stage dropped), in rank order
    parts = []
    for candidate_id in table["id"]:
        rows = evaluations.rows[candidate_id].loc[evaluations.seeds_of(candidate_id, seeds)].reset_index(drop=True)
        parts.append(rows.assign(id=candidate_id))
    return pd.concat(parts, ignore_index=True)[SCENARIO_COLUMNS]


def add_top10(table, scenarios):
    p_top10 = scenarios.groupby("id")["position"].apply(lambda p: p.le(10).mean())
    table = table.copy()
    table.insert(table.columns.get_loc("p_podium") + 1, "p_top10", table["id"].map(p_top10).astype(float))
    return table


def run_monte_carlo(driver, circuit="monza", mode=None, n_scenarios=None, seed=0, objective="time",
                    risk_weight=RISK_WEIGHT, workers=1, progress=True, setup=None, log=print,
                    candidate_filter=None):
    # candidate_filter: see optimizer.optimise (None = every candidate)
    n = scenario_count(mode, n_scenarios)
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r} (objectives: {', '.join(OBJECTIVES)})")
    workers = max(int(workers or 1), 1)
    setup = setup or build_setup(circuit)
    started = time.perf_counter()
    runner = make_runner(setup, driver, workers)
    try:
        table, by_kind, evaluations, _ = optimise(driver, circuit, n, seed, objective, risk_weight, setup=setup,
                                                  log=log, runner=runner,
                                                  progress=Progress(log) if progress else None,
                                                  candidate_filter=candidate_filter)
    finally:
        runner.close()
    elapsed = time.perf_counter() - started
    seeds = list(range(seed, seed + n))
    scenarios = scenario_rows(table, evaluations, seeds)
    return MonteCarloResult(driver=driver, circuit=circuit, n_scenarios=n, seed=seed,
                            table=add_top10(table, scenarios), scenarios=scenarios,
                            races=evaluations.races, elapsed=elapsed, by_kind=by_kind)


# ---------------------------------------------------------------- output

def save_results(result, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "table": out_dir / f"mc_table_{result.driver}_{result.n_scenarios}.csv",
        "scenarios": out_dir / f"mc_scenarios_{result.driver}_{result.n_scenarios}.csv",
    }
    result.table.to_csv(paths["table"], index=False)
    result.scenarios.to_csv(paths["scenarios"], index=False)
    return paths


def plot_distributions(result, path, top=5):
    # Two panels for the top strategies plus the best of each other stop
    # count (the top ones are often all one-stops within noise): the share of
    # scenarios at each finishing position, and the cumulative distribution of
    # the time vs the median other car (left = better). Colour follows rank.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = result.table["id"].head(top).tolist()
    if "stops" in result.table:
        ids += [i for i in best_per_stop_count(result.table)["id"] if i not in ids]
    ids = ids[:len(SERIES_COLOURS)]
    stops = result.table.set_index("id")["stops"].to_dict() if "stops" in result.table else {}
    figure = Figure(figsize=(12, 4.8), layout="constrained")
    position_axis, time_axis = figure.subplots(1, 2)
    max_position = int(result.scenarios["position"].max())
    for colour, candidate_id in zip(SERIES_COLOURS, ids):
        rows = result.scenarios[result.scenarios["id"].eq(candidate_id)]
        shares = rows["position"].value_counts(normalize=True).reindex(range(1, max_position + 1), fill_value=0.0)
        name = f"{candidate_id} ({stops[candidate_id]}-stop)" if candidate_id in stops else candidate_id
        if len(rows) < result.n_scenarios:
            name += f", {len(rows)} scenarios"
        label = f"{name}, P(win) {100 * rows['position'].eq(1).mean():.1f}%"
        position_axis.plot(shares.index, 100 * shares.to_numpy(), color=colour, linewidth=2, marker="o",
                           markersize=5, label=label)
        times = rows["time_vs_field"].sort_values().to_numpy()
        time_axis.step(times, 100 * np.arange(1, len(times) + 1) / len(times), where="post",
                       color=colour, linewidth=2, label=name)
    position_axis.set(title="Finishing position", xlabel="Position", ylabel="Share of scenarios (%)")
    position_axis.set_xticks(range(1, max_position + 1))
    position_axis.set_ylim(bottom=0)
    time_axis.set(title="Race time vs the median other car (cumulative)", xlabel="Time vs field (s, lower is better)",
                  ylabel="Scenarios at or below (%)")
    for axis in (position_axis, time_axis):
        axis.grid(True, color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle(f"{result.driver} at {result.circuit.title()}: top {min(top, len(ids))} strategies and the best "
                    f"of each stop count over "
                    f"{result.n_scenarios} scenarios (seeds {result.seed}-{result.seed + result.n_scenarios - 1})")
    figure.savefig(path, dpi=120)
    return path


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description="Monte Carlo strategy run (Phase 9)")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--mode", choices=list(MODES), default="quick")
    parser.add_argument("--scenarios", type=int, default=None, help="overrides --mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help=f"processes (default: half the CPUs, at most {MAX_DEFAULT_WORKERS}; "
                             f"this machine: {os.cpu_count()} CPUs)")
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="time")
    parser.add_argument("--risk-weight", type=float, default=RISK_WEIGHT)
    args = parser.parse_args()

    result = run_monte_carlo(args.driver, args.circuit, args.mode, args.scenarios, args.seed, args.objective,
                             args.risk_weight, args.workers)
    n = result.n_scenarios
    per_race = result.elapsed / max(result.races, 1)
    columns = PRINT_COLUMNS[:PRINT_COLUMNS.index("p_podium") + 1] + ["p_top10"] \
        + PRINT_COLUMNS[PRINT_COLUMNS.index("p_podium") + 1:]
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.2f}".format):
        print(f"\nTop {TOP} ({n} scenarios, seeds {args.seed}-{args.seed + n - 1}, {args.objective} score, "
              f"risk weight {args.risk_weight}; gaps are vs rank 1 with paired SEs):")
        print(result.table[columns].head(TOP).to_string(index=False))
        print("\nBest of each stop count:")
        print(best_per_stop_count(result.table)[columns].to_string(index=False))
    print("\n" + explain(args.driver, result.table, result.by_kind or {}, args.objective, n))
    best = result.table.iloc[0]
    print(f"\nBest strategy {best['id']}: P(win) {100 * best['p_win']:.1f}%, P(podium) {100 * best['p_podium']:.1f}%, "
          f"P(top 10) {100 * best['p_top10']:.1f}%")
    print(f"\nRuntime: {result.races} races in {result.elapsed:.0f} s with {args.workers} worker(s) "
          f"({per_race:.3f} s per race)")
    final = MODES["final"]
    races = estimate_races(result, final)
    print(f"Estimate for {final} scenarios: ~{races} races, ~{estimate_runtime(per_race, races) / 60:.0f} min "
          f"at this rate")
    paths = save_results(result, OUTPUTS_DIR)
    paths["plot"] = plot_distributions(result, OUTPUTS_DIR / f"mc_distributions_{args.driver}_{n}.png")
    for path in paths.values():
        print(f"Saved {path.relative_to(OUTPUTS_DIR.parent)}")


if __name__ == "__main__":
    main()
