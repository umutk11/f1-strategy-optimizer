"""Strategy robustness: how sure is the recommendation if the assumptions are off?

The full search is not run again per assumption. A short list of plans is
taken from a baseline result (its best few, the best of every stop count and
the recommended plan with its first stop moved by a few laps) and that fixed
list is raced under each perturbed setup on the same scenario seeds, ranked
with src.optimizer.rank (score, paired gaps to the best). One perturbation is
changed at a time; the "baseline" row runs the unchanged setup, so every other
row is read against it.

Usage: python -m src.sensitivity --driver LEC --scenarios 100 --workers 4
"""

import argparse
import pickle
import time
from concurrent.futures import as_completed
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from src.dashboard import strategy_candidate, with_sc_scale
from src.models import OUTPUTS_DIR
from src.monte_carlo import chunks, join, pool_workers, run_chunk, start_pool
from src.optimizer import FRESH_SCENARIOS, FRESH_SEED_OFFSET, OBJECTIVES, RISK_WEIGHT, Evaluations, rank
from src.race_simulator import build_setup
from src.strategy_generator import neighbours, setup_bounds, split_policy_id


SCENARIOS = 100
# the baseline result the short list comes from (src.monte_carlo's final run)
BASELINE_TABLE = OUTPUTS_DIR / "mc_table_{driver}_1000.csv"
# best few of the baseline table, on top of the best of every stop count
TOP_PLANS = 3
# first-stop moves of the recommended plan (laps), kept when within the stint bounds
FIRST_STOP_SHIFTS = (-6, -3, 3, 6)
# a gap within this many paired SEs is reported as within noise
NOISE_SE = 2.0
# The check runs on fresh seeds, not the search's: the short list was chosen
# on seeds seed .. seed + n - 1, so re-racing it there favours the plan that
# won on them (winner's curse). Fresh seeds start past the search and past
# the fresh-seed policy check (seed + FRESH_SEED_OFFSET, FRESH_SCENARIOS seeds).
ROBUSTNESS_SEED_OFFSET = FRESH_SEED_OFFSET + 1_000
assert FRESH_SCENARIOS <= ROBUSTNESS_SEED_OFFSET - FRESH_SEED_OFFSET


def fresh_start(seed=0):
    # first seed of the check for a search run from `seed`
    return seed + ROBUSTNESS_SEED_OFFSET


class Perturbation(NamedTuple):
    name: str
    # "baseline", "sc" (factor on every SC/VSC call hazard), "pit_loss"
    # (seconds added to the pit-lane loss), "degradation" (factor on every
    # compound's degradation rate), "race_life" ("prior" or "replay")
    kind: str
    value: object
    label: str


PERTURBATIONS = (
    Perturbation("baseline", "baseline", None, "the baseline assumptions"),
    Perturbation("sc_x0", "sc", 0.0, "no Safety Car or VSC"),
    Perturbation("sc_x2", "sc", 2.0, "2x Safety Car / VSC likelihood"),
    Perturbation("pit_loss_-2s", "pit_loss", -2.0, "pit-lane loss 2 s shorter"),
    Perturbation("pit_loss_+2s", "pit_loss", 2.0, "pit-lane loss 2 s longer"),
    Perturbation("deg_x0.8", "degradation", 0.8, "tyre degradation x0.8 on every compound"),
    Perturbation("deg_x1.2", "degradation", 1.2, "tyre degradation x1.2 on every compound"),
    Perturbation("life_prior", "race_life", "prior", "the field's tyre life from the pit model's prior "
                                                     "instead of this race's own"),
)
BY_NAME = {p.name: p for p in PERTURBATIONS}

SUMMARY_COLUMNS = ["perturbation", "label", "scenarios", "best_id", "best_strategy", "best_stops",
                   "best_first_pit", "same_plan", "baseline_id", "baseline_rank", "candidates",
                   "baseline_time_gap", "baseline_time_gap_se", "baseline_score_gap", "best_mean_race_time",
                   "sc_share", "summary", "first_seed"]


# ---------------------------------------------------------------- perturbations

def apply_perturbation(setup, perturbation):
    # A copy of setup under one perturbation. Only the changed parts are
    # copied; the input setup (and the dicts it shares) is never changed.
    kind, value = perturbation.kind, perturbation.value
    if kind == "baseline":
        return replace(setup)
    if kind == "sc":
        return with_sc_scale(setup, value)
    if kind == "pit_loss":
        # the physical loss (race time of a stop, the reactive target) and the
        # pit decision model's lane loss move together: every car pays it and
        # every car's decision sees it. The in-lap part stays, so the out-lap
        # carries the change (pit_model.split_pit_loss).
        circuit = dict(setup.circuit)
        circuit["pit_loss_s"] = float(circuit["pit_loss_s"]) + value
        if "pit_model_pit_lane_s" in circuit:
            circuit["pit_model_pit_lane_s"] = float(circuit["pit_model_pit_lane_s"]) + value
        return replace(setup, circuit=circuit)
    if kind == "degradation":
        # the pace model's linear tyre-age term, for every car; the stop gain
        # reads the same dict (race_simulator.stop_gain_context)
        pace = setup.pace_model
        rates = {c: rate * value for c, rate in pace.degradation_rate.items()}
        return replace(setup, pace_model=replace(pace, degradation_rate=rates))
    if kind == "race_life":
        if value == "prior":
            return replace(setup, race_life=None)
        raise ValueError("race_life perturbation: only 'prior' (the baseline is the replay)")
    raise ValueError(f"unknown perturbation kind {kind!r}")


# ---------------------------------------------------------------- short list

def first_stop_shifts(setup, driver, candidate, shifts=FIRST_STOP_SHIFTS):
    # the candidate with its first stop moved by each shift (the later stops
    # and the reaction kept), within the setup's stint bounds
    base_id, reaction = split_policy_id(candidate.id)
    _, _, rules = candidate.id.partition("~")
    base = strategy_candidate(setup, driver, base_id)
    first = base.pit_laps[0]
    moved = []
    for other in neighbours(base, setup.circuit["total_laps"], setup_bounds(setup), max_shift=max(map(abs, shifts))):
        if other.pit_laps[1:] == base.pit_laps[1:] and other.pit_laps[0] - first in shifts:
            moved.append(other._replace(id=other.id + (f"~{rules}" if rules else ""), reaction=reaction))
    return sorted(moved, key=lambda c: c.pit_laps[0])


def short_list(setup, driver, table, top=TOP_PLANS, shifts=FIRST_STOP_SHIFTS):
    # Candidates from a ranked baseline table (src.optimizer.rank): its best
    # `top`, the best of every stop count, then the first-stop moves of rank
    # 1. The first candidate is the recommendation.
    table = table.sort_values("rank")
    ids = list(table["id"].head(top)) + list(table.groupby("stops")["id"].first())
    candidates = {}
    for candidate_id in ids:
        candidates.setdefault(candidate_id, strategy_candidate(setup, driver, candidate_id))
    for moved in first_stop_shifts(setup, driver, candidates[ids[0]], shifts):
        candidates.setdefault(moved.id, moved)
    return list(candidates.values())


def baseline_table(driver, path=None):
    path = Path(path) if path else Path(str(BASELINE_TABLE).format(driver=driver))
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------- runners

# One pool for every perturbation: the workers get the unchanged setup once
# and build each perturbed copy on first use (a race depends only on its
# setup, candidate and seed, so the rows equal an in-process run's).
WORKER_SETUP = None
WORKER_CACHE = {}


def init_worker(setup_path):
    # the setup from the pool's temporary file (monte_carlo.start_pool), as in
    # monte_carlo.init_worker: initargs would make the workers start one by one
    global WORKER_SETUP
    with open(setup_path, "rb") as file:
        WORKER_SETUP = pickle.load(file)
    WORKER_CACHE.clear()


def worker_chunk(perturbation, driver, candidate, seeds):
    if perturbation not in WORKER_CACHE:
        WORKER_CACHE[perturbation] = apply_perturbation(WORKER_SETUP, perturbation)
    return run_chunk(WORKER_CACHE[perturbation], driver, candidate, seeds)


class PerturbedPool:
    # runner_for(perturbation) is an optimizer.Evaluations runner on the
    # perturbed setup, served by one process pool
    def __init__(self, setup, driver, workers):
        self.driver, self.workers = driver, pool_workers(workers)
        self.pool, self.setup_path = start_pool(setup, self.workers, init_worker)

    def runner_for(self, perturbation):
        def run(jobs, report):
            pieces = list(chunks(jobs, workers=self.workers))
            futures = {self.pool.submit(worker_chunk, perturbation, self.driver, candidate, seeds): number
                       for number, (_, candidate, seeds) in enumerate(pieces)}
            results, done, total = [None] * len(pieces), 0, sum(len(seeds) for _, seeds in jobs)
            for future in as_completed(futures):
                number = futures[future]
                results[number] = future.result()
                done += len(pieces[number][2])
                if report is not None:
                    report(done, total)
            parts = [[] for _ in jobs]
            for (index, _, _), part in zip(pieces, results):
                parts[index].append(part)
            return [join(p) for p in parts]
        return run

    def close(self):
        self.pool.shutdown(cancel_futures=True)
        Path(self.setup_path).unlink(missing_ok=True)


class SerialPerturbed:
    # the in-process equivalent (workers = 1, tests)
    def __init__(self, setup, driver):
        self.setup, self.driver = setup, driver

    def runner_for(self, perturbation):
        perturbed = apply_perturbation(self.setup, perturbation)

        def run(jobs, report):
            parts = [[] for _ in jobs]
            for index, candidate, seeds in chunks(jobs):
                parts[index].append(run_chunk(perturbed, self.driver, candidate, seeds))
            return [join(p) for p in parts]
        return run

    def close(self):
        pass


# ---------------------------------------------------------------- evaluation

def evaluate_perturbations(setup, driver, candidates, perturbations=PERTURBATIONS, n_scenarios=SCENARIOS, seed=0,
                           objective="time", risk_weight=RISK_WEIGHT, workers=1, log=print):
    # {perturbation name: src.optimizer.rank table of the candidates} on the
    # common seeds seed .. seed + n_scenarios - 1
    seeds = list(range(seed, seed + n_scenarios))
    pool = PerturbedPool(setup, driver, workers) if workers > 1 else SerialPerturbed(setup, driver)
    tables = {}
    try:
        for perturbation in perturbations:
            started = time.perf_counter()
            evaluations = Evaluations(apply_perturbation(setup, perturbation), driver,
                                      runner=pool.runner_for(perturbation))
            evaluations.fill(candidates, seeds)
            tables[perturbation.name] = rank(candidates, evaluations, seeds, objective, risk_weight)
            log(f"{perturbation.name}: {len(candidates)} plans x {n_scenarios} scenarios in "
                f"{time.perf_counter() - started:.0f} s, best {tables[perturbation.name].loc[0, 'id']}")
    finally:
        pool.close()
    return tables


def first_pit(candidate_id):
    base, _ = split_policy_id(candidate_id)
    return int(base.split("_p")[1].split("-")[0])


def summary_text(perturbation, row):
    # one plain-language line per perturbation
    best = f"{row['best_id']} ({row['best_strategy']})"
    if row["baseline_rank"] == 1:
        return f"With {perturbation.label} the best plan is still {best}."
    if row["same_plan"]:
        head = f"With {perturbation.label} the best is the same plan with other pit rules, {best}"
    elif row["best_stops"] != row["baseline_stops"]:
        head = f"With {perturbation.label} the best becomes a {row['best_stops']}-stop, {best}"
    elif row["best_first_pit"] != row["baseline_first_pit"]:
        head = f"With {perturbation.label} the best first stop moves to lap {row['best_first_pit']}, {best}"
    else:
        head = f"With {perturbation.label} the best plan is {best}"
    gap, se = row["baseline_time_gap"], row["baseline_time_gap_se"]
    noise = " (within noise)" if abs(gap) <= NOISE_SE * se else ""
    speed = f"{gap:.1f} s (SE {se:.1f}) slower" if gap >= 0 else f"{-gap:.1f} s (SE {se:.1f}) faster but riskier"
    return (f"{head}; the recommendation {row['baseline_id']} ranks {row['baseline_rank']} of "
            f"{row['candidates']}, {speed}{noise}.")


def summarise_tables(tables, perturbations, baseline_id, first_seed=0):
    # one row per perturbation: its best plan and where the recommendation ranks
    rows = []
    for perturbation in perturbations:
        table = tables[perturbation.name]
        best = table.iloc[0]
        own = table[table["id"].eq(baseline_id)].iloc[0]
        row = {
            "perturbation": perturbation.name, "label": perturbation.label, "scenarios": int(best["scenarios"]),
            "best_id": best["id"], "best_strategy": best["strategy"], "best_stops": int(best["stops"]), "best_first_pit": first_pit(best["id"]),
            "same_plan": best["strategy"] == own["strategy"], "baseline_id": baseline_id,
            "baseline_rank": int(own["rank"]), "candidates": len(table),
            # paired on the common seeds (src.optimizer.rank)
            "baseline_time_gap": float(own["time_gap"]), "baseline_time_gap_se": float(own["time_gap_se"]),
            "baseline_score_gap": float(own["score"] - best["score"]),
            "best_mean_race_time": float(best["mean_race_time"]), "sc_share": float(best["sc_share"]),
            "baseline_stops": int(own["stops"]), "baseline_first_pit": first_pit(baseline_id),
        }
        row["summary"] = summary_text(perturbation, row)
        row["first_seed"] = first_seed
        rows.append(row)
    return pd.DataFrame(rows)[SUMMARY_COLUMNS]


def plans_table(tables):
    # every candidate under every perturbation (long form)
    return pd.concat([t.assign(perturbation=name) for name, t in tables.items()], ignore_index=True)[
        ["perturbation", "rank", "id", "strategy", "reaction", "scenarios", "score", "mean_race_time", "time_gap",
         "time_gap_se", "mean_position", "sc_share"]]


def robustness(setup, driver, candidates, perturbations=PERTURBATIONS, n_scenarios=SCENARIOS, workers=1, seed=0,
               objective="time", risk_weight=RISK_WEIGHT, log=print, fresh=True):
    # The dashboard's entry point: candidates[0] is the recommendation; one
    # summary row per perturbation (SUMMARY_COLUMNS). `seed` is the search's
    # first seed; with fresh (the default) the races are fresh_start(seed)
    # onwards, which the search did not use. The per-plan tables are in the
    # result's attrs["tables"].
    first = fresh_start(seed) if fresh else seed
    tables = evaluate_perturbations(setup, driver, candidates, perturbations, n_scenarios, first, objective,
                                    risk_weight, workers, log)
    summary = summarise_tables(tables, perturbations, candidates[0].id, first)
    summary.attrs["tables"] = tables
    return summary


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description="Strategy robustness under perturbed assumptions")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=0,
                        help="the search's first seed; the check races fresh seeds from seed + "
                             f"{ROBUSTNESS_SEED_OFFSET} on")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="time")
    parser.add_argument("--table", default=None,
                        help="ranked baseline table (default outputs/mc_table_<driver>_1000.csv; without one "
                             "the search is run first at --scenarios)")
    parser.add_argument("--top", type=int, default=TOP_PLANS)
    parser.add_argument("--perturbations", nargs="*", choices=list(BY_NAME), default=list(BY_NAME))
    args = parser.parse_args()

    started = time.perf_counter()
    setup = build_setup(args.circuit)
    table = baseline_table(args.driver, args.table)
    if table is None:
        from src.monte_carlo import run_monte_carlo
        print("no baseline table: running the search first")
        table = run_monte_carlo(args.driver, args.circuit, n_scenarios=args.scenarios, seed=args.seed,
                                objective=args.objective, workers=args.workers, setup=setup).table
    candidates = short_list(setup, args.driver, table, args.top)
    perturbations = [p for p in PERTURBATIONS if p.name in args.perturbations or p.kind == "baseline"]
    print(f"{len(candidates)} plans: {', '.join(c.id for c in candidates)}")
    print(f"{len(perturbations)} setups x {len(candidates)} plans x {args.scenarios} scenarios = "
          f"{len(perturbations) * len(candidates) * args.scenarios} races on fresh seeds "
          f"{fresh_start(args.seed)}-{fresh_start(args.seed) + args.scenarios - 1}, {args.workers} workers")
    summary = robustness(setup, args.driver, candidates, perturbations, args.scenarios, args.workers, args.seed,
                         args.objective)
    elapsed = time.perf_counter() - started
    shown = ["perturbation", "best_id", "best_first_pit", "best_stops", "baseline_rank", "baseline_time_gap",
             "baseline_time_gap_se", "sc_share"]
    with pd.option_context("display.width", 200, "display.precision", 2):
        print("\n" + summary[shown].to_string(index=False))
    print("\n" + "\n".join(summary["summary"]))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"sensitivity_{args.driver}.csv"
    summary.to_csv(path, index=False)
    plans_table(summary.attrs["tables"]).to_csv(OUTPUTS_DIR / f"sensitivity_{args.driver}_plans.csv", index=False)
    print(f"\nSaved {path.relative_to(OUTPUTS_DIR.parent)} and sensitivity_{args.driver}_plans.csv "
          f"({elapsed:.0f} s in all)")


if __name__ == "__main__":
    main()
