"""Pit window: how the expected race time changes with the first stop lap.

For one driver, every one-stop plan of a few plan types (compound order, and
the plan fixed or with the SC/VSC rule) is raced at every first-stop lap its
stint bounds allow, on the same fresh scenario seeds (common random numbers:
the seed fixes the Safety Cars, the pace draws and every rival's luck, so two
laps on a seed differ by the lap only). Each lap gets its mean race time, the
paired gap to the best lap of all and that gap's standard error, so the
curve's shape is far more precise than the spread of race times suggests.

The point is how flat the window is: the search picks one lap, but a lap a few
laps away is often within noise of it.

Usage: python -m src.pit_window --driver LEC --scenarios 200 --workers 4
"""

import argparse
import time
from typing import NamedTuple

import pandas as pd

from src import optimizer
from src.models import OUTPUTS_DIR, PROCESSED_LAPS_PATH
from src.monte_carlo import PoolRunner, group_tables, seed_tasks
from src.optimizer import SWEEP_GRID, Evaluations, paired
from src.race_simulator import build_setup
from src.sensitivity import ROBUSTNESS_SEED_OFFSET, SCENARIOS as ROBUSTNESS_SCENARIOS, baseline_table, first_pit
from src.strategy import fitted_race_tyre_life, stints_beyond_observed
from src.strategy_generator import Reaction, make_candidate, reaction_id, setup_bounds, split_policy_id


SCENARIOS = 200
# Fresh seeds: past the search (seed ..), the fresh-seed policy check
# (seed + 10,000 ..) and the robustness check (seed + 11,000 ..), so no plan
# here was chosen on the races it is measured on.
PIT_WINDOW_SEED_OFFSET = ROBUSTNESS_SEED_OFFSET + 1_000
assert ROBUSTNESS_SCENARIOS <= PIT_WINDOW_SEED_OFFSET - ROBUSTNESS_SEED_OFFSET
# a gap within this many paired SEs of the best lap is within noise
NOISE_SE = 2.0
# laps whose gap to the best is below this are "within a second"
FLAT_S = 1.0
# the SC/VSC rule alone (stop on a call lap when it pays), as the search's sweep
SC_RULE = SWEEP_GRID[0]

COLUMNS = ["driver", "series", "compounds", "rules", "id", "pit_lap", "scenarios", "first_seed", "mean_race_time",
           "delta_s", "delta_se_s", "within_noise", "extrapolated", "mean_position", "sc_share"]


class Series(NamedTuple):
    # one plan type: a one-stop compound order, fixed or with a reaction
    compounds: tuple
    reaction: Reaction | None = None

    @property
    def code(self):
        return "-".join(c[0] for c in self.compounds)

    @property
    def rules(self):
        return "fixed" if self.reaction is None else reaction_id(self.reaction)

    @property
    def name(self):
        return self.code if self.reaction is None else f"{self.code} + SC rule"


SERIES = (
    Series(("MEDIUM", "HARD")),
    Series(("MEDIUM", "HARD"), SC_RULE),
    Series(("HARD", "MEDIUM")),
    Series(("HARD", "MEDIUM"), SC_RULE),
)


def fresh_start(seed=0):
    # first seed of the pit window for a search run from `seed`
    return seed + PIT_WINDOW_SEED_OFFSET


# ---------------------------------------------------------------- plans

def series_candidates(setup, driver, series, bounds=None, laps=None):
    # the series' plan at every first-stop lap whose stints are within the
    # stint bounds (min laps, max set age), in lap order; `laps` limits them
    bounds = setup_bounds(setup) if bounds is None else bounds
    if any(c not in bounds for c in series.compounds):
        return []
    total, start_age = setup.circuit["total_laps"], setup.start_tyre_age[driver]
    (low_first, high_first), (low_last, high_last) = (bounds[c] for c in series.compounds)
    first = max(low_first, total - high_last)
    last = min(high_first - start_age, total - low_last)
    candidates = []
    for lap in range(first, last + 1):
        if laps is not None and lap not in laps:
            continue
        plan = make_candidate(series.compounds, [lap], total, start_age)
        if series.reaction is not None:
            plan = plan._replace(id=f"{plan.id}~{reaction_id(series.reaction)}", reaction=series.reaction)
        candidates.append(plan)
    return candidates


def window_plans(setup, driver, series=SERIES, bounds=None, laps=None):
    # [(series, candidate)] of every series
    bounds = setup_bounds(setup) if bounds is None else bounds
    return [(s, c) for s in series for c in series_candidates(setup, driver, s, bounds, laps)]


def plan_count(setup, driver, series=SERIES, bounds=None, laps=None):
    return len(window_plans(setup, driver, series, bounds, laps))


# ---------------------------------------------------------------- runners

class SerialGroupRunner:
    # in-process optimizer.Evaluations runner that races a seed's plans
    # together (optimizer.evaluate_group), as the pool does
    def __init__(self, setup, driver):
        self.setup, self.driver = setup, driver

    def __call__(self, jobs, report):
        pieces = list(seed_tasks(jobs, 1))
        total, done, results = sum(len(seeds) for _, seeds in jobs), 0, []
        for seed, members in pieces:
            results.append(optimizer.evaluate_group(self.setup, self.driver, [c for _, c in members], seed))
            done += len(members)
            if report is not None:
                report(done, total)
        return group_tables(jobs, pieces, results)

    def close(self):
        pass


def make_runner(setup, driver, workers):
    return PoolRunner(setup, driver, workers) if workers > 1 else SerialGroupRunner(setup, driver)


# ---------------------------------------------------------------- the window

def window_table(plans, evaluations, seeds, driver, first_seed):
    # COLUMNS, one row per plan, the gaps paired to the best mean race time
    rows = {c.id: evaluations.get(c, seeds) for _, c in plans}
    best_id = min(rows, key=lambda i: rows[i]["race_time"].mean())
    observed = fitted_race_tyre_life()
    records = []
    for series, candidate in plans:
        own = rows[candidate.id]
        delta, se = paired(own, rows[best_id], "race_time")
        if candidate.id == best_id:
            se = 0.0
        records.append({
            "driver": driver, "series": series.name, "compounds": series.code, "rules": series.rules,
            "id": candidate.id, "pit_lap": candidate.pit_laps[0], "scenarios": len(own), "first_seed": first_seed,
            "mean_race_time": float(own["race_time"].mean()), "delta_s": delta, "delta_se_s": se,
            "within_noise": bool(candidate.id == best_id or abs(delta) <= NOISE_SE * se),
            # a stint whose set ends older than any of its compound in the race data
            "extrapolated": bool(stints_beyond_observed(candidate.stints, observed)),
            "mean_position": float(own["position"].mean()), "sc_share": float(own["kind"].eq("sc").mean()),
        })
    return pd.DataFrame(records, columns=COLUMNS)


def pit_window(setup, driver, series=SERIES, n_scenarios=SCENARIOS, seed=0, workers=1, laps=None, fresh=True,
               log=print, progress=None):
    # The window table (COLUMNS) of `driver`. `seed` is the search's first
    # seed; with fresh (the default) the races are fresh_start(seed) onwards.
    # progress(done, total) gets the race count as the batch runs.
    first = fresh_start(seed) if fresh else seed
    seeds = list(range(first, first + n_scenarios))
    plans = window_plans(setup, driver, series, laps=laps)
    if not plans:
        raise ValueError(f"no one-stop plan of {', '.join(s.name for s in series)} fits the stint bounds")
    started = time.perf_counter()
    runner = make_runner(setup, driver, workers)
    try:
        evaluations = Evaluations(setup, driver, runner=runner,
                                  progress=None if progress is None else (lambda label, done, total: progress(done, total)))
        evaluations.fill([c for _, c in plans], seeds)
    finally:
        runner.close()
    log(f"{len(plans)} plans x {n_scenarios} scenarios in {time.perf_counter() - started:.0f} s")
    return window_table(plans, evaluations, seeds, driver, first)


# ---------------------------------------------------------------- reading it

def best_row(table):
    return table.loc[table["delta_s"].idxmin()]


def series_summary(table, flat_s=FLAT_S):
    # per series: its best lap and gap, the laps within noise and within flat_s of the best
    rows = []
    for name, group in table.groupby("series", sort=False):
        group = group.sort_values("pit_lap")
        best = group.loc[group["delta_s"].idxmin()]
        noise = group.loc[group["within_noise"], "pit_lap"]
        flat = group.loc[group["delta_s"] <= flat_s, "pit_lap"]
        rows.append({
            "series": name, "best_lap": int(best["pit_lap"]), "best_delta_s": float(best["delta_s"]),
            "best_delta_se_s": float(best["delta_se_s"]), "laps": len(group),
            "noise_first": int(noise.min()) if len(noise) else None,
            "noise_last": int(noise.max()) if len(noise) else None, "noise_laps": len(noise),
            "flat_first": int(flat.min()) if len(flat) else None,
            "flat_last": int(flat.max()) if len(flat) else None, "flat_laps": len(flat),
        })
    summary = pd.DataFrame(rows)
    for column in ("noise_first", "noise_last", "flat_first", "flat_last"):
        summary[column] = summary[column].astype("Int64")
    return summary


def gap_at(table, series_name, lap):
    # (gap, SE) of a series at a first-stop lap, or None when it has no such plan
    row = table[table["series"].eq(series_name) & table["pit_lap"].eq(lap)]
    return None if row.empty else (float(row["delta_s"].iloc[0]), float(row["delta_se_s"].iloc[0]))


def lap_range_text(first, last):
    return f"lap {first}" if first == last else f"laps {first}-{last}"


def best_text(table):
    best = best_row(table)
    return (f"Best first stop: lap {int(best['pit_lap'])} ({best['series']}), "
            f"{best['mean_race_time']:.1f} s on average over {int(best['scenarios'])} races.")


def flat_text(table, series_name=None, flat_s=FLAT_S):
    # how flat a series is around the best lap ("" when no lap is within flat_s);
    # the best lap's series by default
    name = best_row(table)["series"] if series_name is None else series_name
    summary = series_summary(table, flat_s).set_index("series")
    if name not in summary.index or not summary.loc[name, "flat_laps"]:
        return ""
    own = summary.loc[name]
    return (f"With {name}, stopping on any of {lap_range_text(int(own['flat_first']), int(own['flat_last']))} "
            f"costs at most {flat_s:.0f} s on average; {int(own['noise_laps'])} of its {int(own['laps'])} laps "
            f"are within noise ({NOISE_SE:.0f} paired SEs) of the best.")


def real_text(table, real, series_names=None):
    # the real stop's gap on every series of its compound order (or of
    # series_names), one line each; real = (lap, compound order code)
    if real is None:
        return []
    lap, code = real
    lines = []
    for name in table["series"].unique():
        if name.split(" ")[0] != code or (series_names is not None and name not in series_names):
            continue
        gap = gap_at(table, name, lap)
        if gap is not None:
            lines.append(f"The real stop, lap {lap} on {name}: {gap[0]:+.1f} s (SE {gap[1]:.1f}) against the best.")
    return lines


def window_text(table, real=None, flat_s=FLAT_S):
    # plain lines on the window: the best lap, how flat it is, and the real stop
    return [line for line in [best_text(table), flat_text(table, flat_s=flat_s)] if line] + real_text(table, real)


def real_first_stop(driver, laps=None):
    # (first stop lap, compound order code "M-H") of the driver's real race
    # from the lap data, or None (no data, no stop)
    from src.backtest import real_strategies
    if laps is None:
        if not PROCESSED_LAPS_PATH.exists():
            return None
        laps = pd.read_csv(PROCESSED_LAPS_PATH)
    stints = real_strategies(laps, [driver]).get(driver)
    if not stints or len(stints) < 2:
        return None
    return stints[0].laps, "-".join(s.compound[0] for s in stints)


def recommended_stop(driver, table=None):
    # (first stop lap, plan id) of rank 1 of the stored search table, or None
    table = baseline_table(driver) if table is None else table
    if table is None or table.empty:
        return None
    best = table.sort_values("rank").iloc[0]
    return first_pit(best["id"]), best["id"]


def window_path(driver, directory=OUTPUTS_DIR):
    return directory / f"pit_window_{driver}.csv"


def load_window(driver, directory=OUTPUTS_DIR):
    path = window_path(driver, directory)
    return pd.read_csv(path) if path.exists() else None


def series_of_plan(plan_id):
    # the window series name of a plan id: "M-H_p26~w0n0" -> "M-H + SC rule"
    base, reaction = split_policy_id(plan_id)
    code = base.split("_p")[0]
    if reaction is None:
        return code
    return f"{code} + SC rule" if reaction == SC_RULE else None


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description="Expected race time against the first stop lap")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=0,
                        help=f"the search's first seed; the window races fresh seeds from seed + "
                             f"{PIT_WINDOW_SEED_OFFSET} on")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    started = time.perf_counter()
    setup = build_setup(args.circuit)
    count = plan_count(setup, args.driver)
    print(f"{count} plans ({', '.join(s.name for s in SERIES)}) x {args.scenarios} scenarios = "
          f"{count * args.scenarios} races on fresh seeds {fresh_start(args.seed)}-"
          f"{fresh_start(args.seed) + args.scenarios - 1}, {args.workers} workers")
    table = pit_window(setup, args.driver, n_scenarios=args.scenarios, seed=args.seed, workers=args.workers)
    elapsed = time.perf_counter() - started
    real = real_first_stop(args.driver)
    recommended = recommended_stop(args.driver)
    with pd.option_context("display.width", 200, "display.precision", 2, "display.max_rows", 200):
        print("\n" + table[["series", "pit_lap", "delta_s", "delta_se_s", "within_noise", "extrapolated"]]
              .to_string(index=False))
        print("\n" + series_summary(table).to_string(index=False))
    print()
    if recommended is not None:
        print(f"The search's recommendation: lap {recommended[0]} ({recommended[1]})")
    print("\n".join(window_text(table, real)))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = window_path(args.driver)
    table.to_csv(path, index=False)
    print(f"\nSaved {path.relative_to(OUTPUTS_DIR.parent)} ({elapsed:.0f} s in all)")


if __name__ == "__main__":
    main()
