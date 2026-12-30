"""Reactive rivals (V14): the target's direct rivals answer its plan like strategists.

The default model drives every other car with the data-fitted pit decision
model (src.pit_decision): a rival's stop does not depend on the target's
plan beyond what the fitted hazard reads (the car behind / ahead pitted last
lap). This module is an optional scenario mode on top of it, a robustness
check of the target's plan against rivals that respond to it. It does not
change the default model: simulate_race and the optimiser never call it.

At the end of every green lap, each direct rival (running, not forced, on
the target's lap and within window_s of it at the start of the lap, the
pit dataset's convention) that still owes its compound change and has run
the circuit's minimum stint may override its data-model decision:

- cover (rival ahead of the target): the target stopped last lap and, on
  that lap, the target's undercut threat on the rival was above `cover`
  (stop_gain's undercut_threat_behind_s with the target as the car behind
  and its real new compound): the rival stops now;
- overcut (rival behind the target): the target stops now and so does the
  rival (data model); if the overcut value (stay out one lap, stop next lap;
  stop_gain's overcut_value_s with the target as the car ahead) is above
  `overcut`, the rival stays out and stops next lap with the same set;
- undercut (rival behind the target, the target still owes its stop and does
  not stop now): the rival's undercut margin on the target (it stops now,
  the target next lap) is above `undercut`: the rival stops now.

The projections are the stop gain's expected values (src.stop_gain) for the
pair, at the circuit's physical pit loss (what a strategist knows), with the
one-car rejoin cost; they draw nothing. A rule stop draws its compound and
pit loss from the rival's own stop stream (CarStreams.stop_rng), as its
data-model stop would, so the common random numbers hold: a seed gives the
same SC/VSC periods, pace deviations and per-car streams in every mode, and
with the rules off (rules None) the race is simulate_race's.

Run: python -m src.rival_response --driver LEC --workers 3
"""

import argparse
import time
from concurrent.futures import as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src import monte_carlo
from src.dashboard import strategy_candidate
from src.models import OUTPUTS_DIR
from src.optimizer import RISK_WEIGHT, paired, row_of, summarise
from src.pit_decision import choose_compound
from src.race_simulator import (RUNNING, build_setup, flag_lap, lap_after_stops, lap_before_stops, race_result,
                                run_stops, start_race, stop_gain_inputs)
from src.stop_gain import HORIZON_LAPS, stop_gain
from src.stop_gain_data import stop_gain_state
from src.strategy import as_stints
from src.strategist import load_strategist, min_stint_of
from src.strategy_generator import Candidate, reaction_text

# fresh seeds of this study (the search used 0.., the fresh check 10 000..)
RIVAL_SEED_OFFSET = 30_000
SCENARIOS = 1000
GRID_SCENARIOS = 400
CHUNK_RACES = 25
# the search's top policies checked against the reactive rivals
TOP_POLICIES = 8
# best-response grid: one-stop M-H plans, fixed and with the SC rule
GRID_LAPS = tuple(range(14, 35, 2))
SC_RULE_SUFFIX = "~w0n0"
GRID_MODES = ("data", "reactive", "aggressive")
TABLE_PATH = OUTPUTS_DIR / "mc_table_{driver}_1000.csv"


class RivalRules(NamedTuple):
    # thresholds in seconds; None turns a rule off
    cover: float | None = 0.0
    overcut: float | None = 0.0
    undercut: float | None = None
    # the rivals: within this start-of-lap gap of the target (None: the
    # circuit's pit loss); drivers: only these (None: any car)
    window_s: float | None = None
    drivers: tuple | None = None


# the study's modes; "data" = the default model (no rule)
MODES = {
    "data": None,
    "cover": RivalRules(cover=0.0, overcut=None, undercut=None),
    "reactive": RivalRules(cover=0.0, overcut=0.0, undercut=0.0),
    # risk-averse strategists: they react when the projection is within a
    # few seconds of paying (the projection's own error, docs/stop_gain_model.md)
    "aggressive": RivalRules(cover=-3.0, overcut=-1.0, undercut=-1.0),
}


class RivalMemory:
    # one race's rule state: the target's threat on each rival on the lap it
    # stopped, the held (overcut) stops by lap, and the rule log
    def __init__(self):
        self.threats = {}
        self.held = {}
        self.events = []


_MIN_STINT = {}


def min_stint(circuit, compound):
    # the circuit's minimum stint of a compound (strategist config; 0 without one)
    key = (circuit, compound)
    if key not in _MIN_STINT:
        params = load_strategist()
        _MIN_STINT[key] = float(min_stint_of(params, circuit, [compound])[0]) if params else 0.0
    return _MIN_STINT[key]


def rival_drivers(run, driver, rules):
    # the target's direct rivals at the start of this lap, ahead first
    race, starts = run.race, run.history[run.race.current_lap]
    by_driver = {car.driver: car for car in race.cars}
    target = by_driver[driver]
    window = float(run.setup.circuit["pit_loss_s"]) if rules.window_s is None else rules.window_s
    rivals = []
    for car in race.cars:
        other = car.driver
        if (other == driver or car.status != RUNNING or other in run.forced or car.lap != target.lap
                or other not in starts or (rules.drivers is not None and other not in rules.drivers)):
            continue
        gap = starts[driver]["start_s"] - starts[other]["start_s"]
        if abs(gap) <= window:
            rivals.append((other, gap))
    return sorted(rivals, key=lambda item: -item[1])


def pair_gain(run, rival, driver, side, loss_factor, target_new=None):
    # stop_gain of `rival` with the target as its car `side` ("ahead" /
    # "behind"), at the physical pit loss; target_new: the target's new
    # compound (its expected one when None)
    setup, race = run.setup, run.race
    lap, starts = race.current_lap, run.history[race.current_lap]
    by_driver = {car.driver: car for car in race.cars}
    car, target = by_driver[rival], by_driver[driver]
    laps_remaining = np.array([flag_lap(race, car) - lap])
    own = stop_gain_inputs(setup, race, [car], starts, run.used, laps_remaining, loss_factor,
                           float(setup.circuit["pit_loss_s"]))
    pace = setup.pace_model.driver_base_pace
    own[f"gap_{side}"] = np.array([abs(starts[driver]["start_s"] - starts[rival]["start_s"])])
    own[f"{side}_same_lap"] = np.array([True])
    own[f"{side}_compound"] = np.array([target.compound], dtype=object)
    own[f"{side}_tyre_life"] = np.array([float(target.tyre_age)])
    own[f"{side}_dry_compounds_used"] = np.array([float(len(run.used[driver]))])
    own[f"pace_diff_{side}"] = np.array([pace[driver] - pace[rival]])
    state = stop_gain_state(own, setup.pit_model)
    if target_new is not None:
        state[f"{side}_new_compound"] = np.array([target_new], dtype=object)
    gain = stop_gain(state, run.gain_context["pace"], setup.fresh_tyre, run.gain_context["follow"])
    return {key: float(value[0]) for key, value in gain.items()}


def rule_stop(run, rival):
    # (compound, 0) of a rule-made stop: the compound from the rival's own
    # stream of that stop, as choose_stops draws a data-model stop's
    race = run.race
    car = next(c for c in race.cars if c.driver == rival)
    compound = choose_compound(car.compound, flag_lap(race, car) - race.current_lap, len(run.used[rival]),
                               run.setup.pit_model, run.streams[rival].stop_rng(car.pit_stops + 1))
    return compound, 0


def respond(run, driver, rules, stops, memory, loss_factor):
    # this lap's stops ({driver: (compound, tyre age)}) after the rivals' rules
    race, lap = run.race, run.race.current_lap
    by_driver = {car.driver: car for car in race.cars}
    target = by_driver[driver]
    out = dict(stops)
    for rival, compound in memory.held.pop(lap, {}).items():
        if by_driver[rival].status == RUNNING and lap < race.total_laps:
            out[rival] = (compound, 0)
            memory.events.append((lap, rival, "overcut_stop"))
    if (race.track_status != "GREEN" or loss_factor != 1.0 or target.status != RUNNING
            or lap > race.total_laps - HORIZON_LAPS):
        return out
    circuit = run.setup.circuit["pit_model_circuit"]
    target_stops = driver in stops
    target_stopped_last = driver in run.pitted.get(lap - 1, set())
    target_owes = len(run.used[driver]) < 2
    for rival, gap in rival_drivers(run, driver, rules):
        car = by_driver[rival]
        if len(run.used[rival]) >= 2 or car.tyre_age < min_stint(circuit, car.compound):
            continue
        if gap > 0:
            # the rival is ahead: cover the target's stop of last lap
            if (rules.cover is not None and target_stopped_last and rival not in out
                    and rival not in run.pitted.get(lap - 1, set())
                    and memory.threats.get((lap - 1, rival), -np.inf) > rules.cover):
                out[rival] = rule_stop(run, rival)
                memory.events.append((lap, rival, "cover"))
            if target_stops and rival not in stops:
                memory.threats[(lap, rival)] = pair_gain(run, rival, driver, "behind", loss_factor,
                                                         stops[driver][0])["undercut_threat_behind_s"]
        elif target_stops:
            # the rival is behind and the target stops now: overcut
            if rules.overcut is not None and rival in out and rival in stops:
                value = pair_gain(run, rival, driver, "ahead", loss_factor, stops[driver][0])["overcut_value_s"]
                if value > rules.overcut:
                    compound = out.pop(rival)[0]
                    memory.held.setdefault(lap + 1, {})[rival] = compound
                    memory.events.append((lap, rival, "overcut_hold"))
        elif rules.undercut is not None and target_owes and rival not in out:
            # the rival is behind and the target has not stopped: undercut it
            if pair_gain(run, rival, driver, "ahead", loss_factor)["undercut_margin_ahead_s"] > rules.undercut:
                out[rival] = rule_stop(run, rival)
                memory.events.append((lap, rival, "undercut"))
    return out


def simulate_with_rivals(setup, seed, driver, strategy, rules=None, neutralisations=None):
    # (SimulatedRace, rule events) of seed's race with driver on strategy
    # (stints or a Candidate, as optimizer.run_strategy) and its direct
    # rivals on `rules` (None: the data model, simulate_race's race)
    reactive = isinstance(strategy, Candidate) and strategy.reaction is not None
    stints = strategy if reactive else as_stints(strategy.stints if isinstance(strategy, Candidate) else strategy)
    run = start_race(setup, np.random.default_rng(seed), {driver: stints}, None, f"rival_{seed}", neutralisations)
    memory = RivalMemory()
    for lap_number in range(1, run.race.total_laps + 1):
        loss_factor = lap_before_stops(run, lap_number)
        stops = run_stops(run, loss_factor)
        if rules is not None:
            stops = respond(run, driver, rules, stops, memory, loss_factor)
        lap_after_stops(run, lap_number, loss_factor, stops)
    return race_result(run), memory.events


def rival_row(setup, driver, strategy, seed, rules=None):
    # optimizer.row_of's row plus the rule counts
    result, events = simulate_with_rivals(setup, seed, driver, strategy, rules)
    row = row_of(result, driver, seed)
    for rule in ("cover", "overcut_hold", "undercut"):
        row[rule] = sum(1 for _, _, kind in events if kind == rule)
    return row


# ---------------------------------------------------------------- study

def run_chunk(setup, driver, candidate_id, mode, seeds):
    candidate = strategy_candidate(setup, driver, candidate_id)
    return pd.DataFrame([rival_row(setup, driver, candidate, seed, MODES[mode]) for seed in seeds])


def worker_chunk(driver, candidate_id, mode, seeds):
    return run_chunk(monte_carlo.WORKER_SETUP, driver, candidate_id, mode, seeds)


def run_jobs(setup, driver, jobs, workers=1, log=print):
    # {(candidate id, mode): rows} of jobs [(candidate id, mode, seeds)]
    pieces = [(cid, mode, list(seeds[i:i + CHUNK_RACES])) for cid, mode, seeds in jobs
              for i in range(0, len(seeds), CHUNK_RACES)]
    total, done, started = sum(len(p[2]) for p in pieces), 0, time.perf_counter()
    results = {}
    if workers > 1:
        pool, path = monte_carlo.start_pool(setup, monte_carlo.pool_workers(workers), monte_carlo.init_worker)
        try:
            futures = {pool.submit(worker_chunk, driver, *piece): piece for piece in pieces}
            for future in as_completed(futures):
                cid, mode, seeds = futures[future]
                results.setdefault((cid, mode), []).append(future.result())
                done += len(seeds)
                if log and done % 1000 < len(seeds):
                    log(f"  {done}/{total} races, {time.perf_counter() - started:.0f} s")
        finally:
            pool.shutdown(cancel_futures=True)
            Path(path).unlink(missing_ok=True)
    else:
        for cid, mode, seeds in pieces:
            results.setdefault((cid, mode), []).append(run_chunk(setup, driver, cid, mode, seeds))
    return {key: pd.concat(parts).sort_values("seed").reset_index(drop=True) for key, parts in results.items()}


def summary_rows(setup, driver, part, rows, reference):
    # one row per (plan, mode): summarise, the paired change vs the data
    # model (same plan) and the paired gap to `reference` (same mode)
    out = []
    for (cid, mode), table in rows.items():
        candidate = strategy_candidate(setup, driver, cid)
        stats = summarise(table, RISK_WEIGHT)
        base = rows.get((cid, "data"))
        ref = rows.get((reference, mode))
        vs_data, vs_data_se = paired(table, base, "race_time") if base is not None else (np.nan, np.nan)
        gap, gap_se = paired(table, ref, "race_time") if ref is not None else (np.nan, np.nan)
        pos_vs_data, pos_vs_data_se = paired(table, base, "position") if base is not None else (np.nan, np.nan)
        out.append({
            "part": part, "id": cid, "mode": mode,
            "strategy": " -> ".join(f"{s.compound[0]}{s.laps}" for s in candidate.stints),
            "reaction": reaction_text(candidate.reaction),
            "scenarios": stats["scenarios"], "mean_race_time": stats["mean_race_time"],
            "score_time": stats["score_time"], "mean_position": stats["mean_position"],
            "p_win": stats["p_win"], "p_podium": stats["p_podium"],
            "vs_data_s": vs_data, "vs_data_se": vs_data_se,
            "vs_data_position": pos_vs_data, "vs_data_position_se": pos_vs_data_se,
            "gap_to_reference_s": gap, "gap_to_reference_se": gap_se, "reference": reference,
            "covers_per_race": table["cover"].mean(), "overcut_holds_per_race": table["overcut_hold"].mean(),
            "undercuts_per_race": table["undercut"].mean(),
        })
    frame = pd.DataFrame(out)
    frame["rank_in_mode"] = frame.groupby(["part", "mode"])["score_time"].rank(method="first").astype(int)
    return frame.sort_values(["part", "mode", "rank_in_mode"]).reset_index(drop=True)


def top_policies(driver, n=TOP_POLICIES):
    table = pd.read_csv(str(TABLE_PATH).format(driver=driver)).sort_values("rank")
    return list(table["id"].head(n))


def grid_ids():
    return [f"M-H_p{lap}" for lap in GRID_LAPS] + [f"M-H_p{lap}{SC_RULE_SUFFIX}" for lap in GRID_LAPS]


def study(setup, driver, scenarios=SCENARIOS, grid_scenarios=GRID_SCENARIOS, seed=0, workers=1, log=print):
    # part "plans": the search's top policies (+ rank 1's fixed base plan)
    # in every mode; part "grid": the best response over one-stop plans
    # against the data-model and the reactive rivals
    start = seed + RIVAL_SEED_OFFSET
    seeds = list(range(start, start + scenarios))
    grid_seeds = list(range(start, start + grid_scenarios))
    plans = top_policies(driver)
    base = plans[0].split("~")[0]
    if base not in plans:
        plans.append(base)
    jobs = [(cid, mode, seeds) for cid in plans for mode in MODES]
    log(f"plans: {len(plans)} x {len(MODES)} modes x {scenarios} seeds")
    plan_rows = run_jobs(setup, driver, jobs, workers, log)
    grid = grid_ids()
    log(f"grid: {len(grid)} plans x {len(GRID_MODES)} modes x {grid_scenarios} seeds")
    grid_rows = run_jobs(setup, driver, [(cid, mode, grid_seeds) for cid in grid for mode in GRID_MODES],
                         workers, log)
    first = summary_rows(setup, driver, "plans", plan_rows, plans[0])
    # the grid's reference: the best plan against the data-model rivals
    grid_table = summary_rows(setup, driver, "grid", grid_rows, grid[0])
    best = grid_table[(grid_table["mode"] == "data") & (grid_table["rank_in_mode"] == 1)]["id"].iloc[0]
    grid_table = summary_rows(setup, driver, "grid", grid_rows, best)
    return pd.concat([first, grid_table], ignore_index=True)


def output_path(driver):
    return OUTPUTS_DIR / f"rival_response_{driver}.csv"


def main():
    parser = argparse.ArgumentParser(description="The target's plans against rivals that react to it")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--grid-scenarios", type=int, default=GRID_SCENARIOS)
    parser.add_argument("--seed", type=int, default=0, help=f"seeds from seed + {RIVAL_SEED_OFFSET} on")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    started = time.perf_counter()
    setup = build_setup(args.circuit)
    table = study(setup, args.driver, args.scenarios, args.grid_scenarios, args.seed, args.workers)
    columns = ["part", "mode", "rank_in_mode", "id", "mean_race_time", "score_time", "mean_position", "p_win",
               "vs_data_s", "vs_data_se", "gap_to_reference_s", "gap_to_reference_se", "covers_per_race",
               "overcut_holds_per_race", "undercuts_per_race"]
    with pd.option_context("display.width", 250, "display.precision", 3, "display.max_rows", 300):
        print(table[columns].to_string(index=False))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path(args.driver), index=False)
    print(f"\nSaved {output_path(args.driver).relative_to(OUTPUTS_DIR.parent)} "
          f"({time.perf_counter() - started:.0f} s in all)")


if __name__ == "__main__":
    main()
