import argparse
import math
import time

import numpy as np
import pandas as pd

from src.models import FINISHED, OUTPUTS_DIR
from src.race_simulator import build_setup, race_kind, simulate_group, simulate_race, strategy_text
from src.strategy import as_stints, extrapolation_text, fitted_race_tyre_life, parse_strategy_text
from src.strategy_generator import (
    PIT_LAP_STEP,
    POLICY_GRID,
    Candidate,
    Reaction,
    generate_policies,
    generate_strategies,
    neighbours,
    reaction_text,
    setup_bounds,
    split_policy_id,
)


SEED = 0
SCENARIOS = 200
RISK_WEIGHT = 0.5
TOP = 5
# objective: (per-scenario value that is averaged, per-scenario value whose std is the risk)
OBJECTIVES = {"time": ("race_time", "time_vs_field"), "position": ("position", "position")}
# Successive halving: cumulative scenarios of each stage before the full count.
# Every stage keeps the best KEEP_FRACTION, every candidate within GUARD_SE
# paired standard errors of the best and the best of each stop count.
# The 300 stage only acts in runs above 300 scenarios (the final run). Replayed
# on the V4 final run it drops 7 of 16 finalists and 23% of the races; over
# 2,000 random scenario orders it lost the best plan in 0.05% of them, by 0.07 s.
STAGE_SCENARIOS = (10, 30, 90, 300)
KEEP_FRACTION = 1 / 3
GUARD_SE = 2.0
# Sequential final stage: after the last stage the finalists get the remaining
# seeds in blocks of SEQUENTIAL_BLOCK. After each block (while at least two
# blocks remain, so a look always saves a block) a finalist is dropped once
# its score is worse than the best's by more than SEQUENTIAL_Z paired SEs; the
# best SEQUENTIAL_KEEP always run on every seed. A dropped finalist (the best
# 2- or 3-stop too) stays in the table, reported on the seeds it ran
# (Evaluations.limits; rank's scenarios column, paired gaps on the common
# seeds), after the finalists that ran every seed. z = 4 is a fixed
# Bonferroni-style bound over the looks: one-sided 3.2e-5 per look, ~2e-4 over
# the 6 looks of a 1000-scenario run. Replayed on the V6 final run (LEC, 1000
# scenarios, 8 finalists) it stops M-H_p19~w0n0 at 600 seeds and the best 2-
# and 3-stop (+17.8 s, +40.2 s) at 400: 1,600 of the 5,600 finalist races,
# top 5 and their numbers unchanged; over 500 random scenario orders it never
# changed rank 1 and changed the top 5 once. z = 3.5 saved about as much but
# changed the top 5 in 5 of the 500 orders. Runs below the last stage + 2
# blocks (quick, debug, tests) never look.
SEQUENTIAL_BLOCK = 100
SEQUENTIAL_Z = 4.0
SEQUENTIAL_KEEP = 5
# Looks inside the pruning stages (runs with a sequential final stage only):
# a stage's new seeds are filled in blocks of STAGE_LOOK_BLOCK and, while two
# blocks remain, a candidate leaves once it is more than SEQUENTIAL_Z paired
# SEs behind the best, unless it is in the top that the stage end keeps
# anyway (max(TOP, KEEP_FRACTION of the stage's candidates)) or its stop
# count's best. A candidate that far behind would almost surely be pruned at
# the stage end (2 SE guard). The final run gets one look in stage 3 (at 60
# seeds) and six in stage 4 (120 to 270). Measured on the final run: 4 of
# stage 4's 14 candidates left at 150 or 180 seeds (510 of 13,490 races),
# with the same top 5, numbers and fresh-seed gain.
STAGE_LOOK_BLOCK = 30
# after the second stage the best few are refined to the pit laps between the grid's
REFINE_TOP = 8
# then the best few base plans also run as reactive policies (POLICY_GRID)
POLICY_TOP = 3
# The SC/VSC call-lap rule alone (w0n0) is also tried on the best base plan
# with each pit lap moved anywhere in its stint bounds (V8). The fixed plans
# near the best are within noise of each other, so the top POLICY_TOP alone
# left the rule untried on e.g. M-H_p26 (the Medium's longest stint, off the
# pit-lap grid): out of sample (seeds 100-399) M-H_p26~w0n0 beat the V7
# recommendation M-H_p20~w0n0 by 1.38 s (SE 0.30). The extra policies enter
# with the other policies and are pruned like them.
SWEEP_GRID = (Reaction(0, neutralised=0.0),)
# The best policy against its base plan is measured again on fresh seeds
# (seed + FRESH_SEED_OFFSET onwards) that took no part in choosing it, so the
# gain is out of sample. min(n_scenarios, FRESH_SCENARIOS) seeds: 2 x 200 more
# races add ~3% to a final run, ~4% to a quick run.
FRESH_SEED_OFFSET = 10_000
FRESH_SCENARIOS = 200


# ---------------------------------------------------------------- one strategy

def race_time(car, leader_lap_s):
    # a lapped car took the flag a lap early: add a leader lap per lap down
    return car.total_time + car.laps_down * leader_lap_s


def run_strategy(setup, driver, strategy, seed, neutralisations=None):
    # One scenario: the race of `seed` with `driver` forced onto `strategy`;
    # every other car uses the pit decision model. The seed fixes the SC/VSC
    # periods, the pace draws and every car's own random streams (common
    # random numbers), so two strategies on one seed differ by the strategy.
    # A reactive policy (a Candidate with a reaction) is passed whole; its
    # reactions draw nothing, so the common random numbers still hold.
    reactive = isinstance(strategy, Candidate) and strategy.reaction is not None
    stints = strategy if reactive else as_stints(strategy.stints if isinstance(strategy, Candidate) else strategy)
    result = simulate_race(setup, np.random.default_rng(seed), forced_strategies={driver: stints},
                           scenario_id=f"opt_{seed}", neutralisations=neutralisations)
    return row_of(result, driver, seed)


def row_of(result, driver, seed):
    # run_strategy's row of a simulated race
    classified = [car for car in result.race.cars if car.status == FINISHED]
    leader_lap = classified[0].total_time / result.race.total_laps
    times = {car.driver: race_time(car, leader_lap) for car in classified}
    own = times.pop(driver)
    snapshots = result.snapshots
    car = next(car for car in classified if car.driver == driver)
    return {
        "seed": seed,
        "race_time": own,
        # vs the median other car: free of the time every car loses to an SC
        "time_vs_field": own - float(np.median(list(times.values()))),
        "position": car.position,
        "traffic_s": float(snapshots.loc[snapshots["driver"].eq(driver), "traffic_penalty"].sum()),
        "kind": race_kind(result.neutralisations),
        "valid": driver not in result.invalid,
    }


def evaluate_group(setup, driver, strategies, seed, neutralisations=None):
    # run_strategy's row of every strategy on one seed, in order, with the
    # laps before their first different decision simulated once per first
    # stint (race_simulator.simulate_group); the same rows as run_strategy
    by_first = {}
    for index, strategy in enumerate(strategies):
        first = as_stints(strategy.stints if isinstance(strategy, Candidate) else strategy)[0]
        by_first.setdefault((first.compound, first.start_age), []).append(index)
    rows = [None] * len(strategies)
    for indices in by_first.values():
        group = [strategies[i] for i in indices]
        group = [g if isinstance(g, Candidate) and g.reaction is not None
                 else as_stints(g.stints if isinstance(g, Candidate) else g) for g in group]
        results = simulate_group(setup, seed, driver, group, scenario_id=f"opt_{seed}",
                                 neutralisations=neutralisations, timing_drivers={driver})
        for i, result in zip(indices, results):
            rows[i] = row_of(result, driver, seed)
    return rows


def evaluate_strategy(setup, driver, strategy, scenarios, neutralisations=None):
    # one row per scenario seed
    return pd.DataFrame([run_strategy(setup, driver, strategy, seed, neutralisations) for seed in scenarios])


def summarise(rows, risk_weight=RISK_WEIGHT):
    position = rows["position"]
    risk_time = rows["time_vs_field"].std(ddof=1) if len(rows) > 1 else 0.0
    risk_position = position.std(ddof=1) if len(rows) > 1 else 0.0
    return {
        "scenarios": len(rows),
        "mean_race_time": rows["race_time"].mean(),
        "std_race_time": rows["race_time"].std(ddof=1) if len(rows) > 1 else 0.0,
        "mean_time_vs_field": rows["time_vs_field"].mean(),
        "risk_time": risk_time,
        "mean_traffic_s": rows["traffic_s"].mean(),
        "mean_position": position.mean(),
        "std_position": risk_position,
        "p_win": position.eq(1).mean(),
        "p_podium": position.le(3).mean(),
        "sc_share": rows["kind"].eq("sc").mean(),
        # scenarios where the target's strategy broke a rule (scored, but flagged)
        "invalid_share": 1.0 - rows["valid"].mean(),
        # score = expected value + risk_weight * risk (score below). The time
        # risk is the std of the time vs the field: the raw race time's std is
        # mostly the SC time every car loses, which no strategy changes.
        **{f"score_{objective}": score(rows, objective, risk_weight) for objective in OBJECTIVES},
    }


def score(rows, objective, risk_weight):
    value, risk = OBJECTIVES[objective]
    spread = rows[risk].std(ddof=1) if len(rows) > 1 else 0.0
    return rows[value].mean() + risk_weight * spread


def paired(rows, best_rows, column):
    # mean and standard error of the per-scenario difference (common seeds)
    diff = rows[column].to_numpy() - best_rows[column].to_numpy()
    se = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else np.inf
    return float(diff.mean()), float(se)


# ---------------------------------------------------------------- search

def run_jobs(setup, driver, jobs, report=None):
    # In-process runner: jobs = [(candidate, seeds)], one evaluate_strategy
    # table per job, in job order; report(done races, total races) after each.
    total = sum(len(seeds) for _, seeds in jobs)
    tables, done = [], 0
    for candidate, seeds in jobs:
        tables.append(evaluate_strategy(setup, driver, candidate, seeds))
        done += len(seeds)
        if report is not None:
            report(done, total)
    return tables


class Evaluations:
    # Cached rows per candidate id and seed, so a later stage only adds seeds.
    # runner(jobs, report) runs a batch of (candidate, seeds) jobs and returns
    # one table per job (run_jobs; a process pool in src.monte_carlo). Every
    # race depends only on its candidate and seed, so any runner gives the
    # same rows. progress(label, done, total) is passed to the runner as
    # report, with label = the search stage.
    def __init__(self, setup, driver, runner=None, progress=None):
        self.setup, self.driver = setup, driver
        self.runner = runner or (lambda jobs, report: run_jobs(setup, driver, jobs, report))
        self.progress = progress
        self.label = "evaluate"
        self.rows = {}
        self.races = 0
        # candidate id -> the seeds it is reported on (set by sequential_final
        # when it drops a finalist); absent = every seed asked for
        self.limits = {}

    def seeds_of(self, candidate_id, seeds):
        limit = self.limits.get(candidate_id)
        return list(seeds) if limit is None else [s for s in seeds if s in limit]

    def fill(self, candidates, seeds):
        # run every missing (candidate, seed) pair in one batch
        jobs = []
        for c in candidates:
            have = self.rows.get(c.id)
            missing = [s for s in seeds if have is None or s not in have.index]
            if missing:
                jobs.append((c, missing))
        if not jobs:
            return
        label = self.label
        report = None if self.progress is None else (lambda done, total: self.progress(label, done, total))
        for (candidate, missing), new in zip(jobs, self.runner(jobs, report)):
            new = new.set_index("seed", drop=False)
            have = self.rows.get(candidate.id)
            self.rows[candidate.id] = new if have is None else pd.concat([have, new])
            self.races += len(missing)

    def get(self, candidate, seeds):
        self.fill([candidate], seeds)
        return self.rows[candidate.id].loc[list(seeds)]


def prune(candidates, evaluations, seeds, objective, risk_weight, keep_fraction=KEEP_FRACTION, guard_se=GUARD_SE,
          keep_at_least=TOP, keep_stop_best=True, retire_se=None, retired=None):
    # retire_se / retired: a stop count's best kept only by keep_stop_best
    # that is more than retire_se paired SEs behind the best leaves instead:
    # it is appended to `retired` and limited (evaluations.limits) to `seeds`,
    # so the final table still reports it, on those seeds. None = never.
    # survivors in score order
    evaluations.fill(candidates, seeds)
    rows = {c.id: evaluations.get(c, seeds) for c in candidates}
    scores = {c.id: score(rows[c.id], objective, risk_weight) for c in candidates}
    ranked = sorted(candidates, key=lambda c: scores[c.id])
    best = ranked[0]
    value = OBJECTIVES[objective][0]
    keep = max(keep_at_least, math.ceil(keep_fraction * len(ranked)))
    champions = {}
    for c in ranked:
        champions.setdefault(c.stops, c.id)
    # The guard only adds survivors. Its SE is the paired SE of the value
    # column; the risk term's sampling error is left out, so with
    # risk_weight > 0 the guard is a little narrow (the top keep_fraction is
    # kept anyway). A one-seed stage has no SE (inf): it keeps everyone.
    survivors = []
    for rank, c in enumerate(ranked):
        _, se = paired(rows[c.id], rows[best.id], value)
        close = scores[c.id] - scores[best.id] <= guard_se * se
        if rank < keep or close:
            survivors.append(c)
        elif keep_stop_best and champions[c.stops] == c.id:
            if retire_se is not None and scores[c.id] - scores[best.id] > retire_se * se:
                evaluations.limits[c.id] = set(seeds)
                retired.append(c)
            else:
                survivors.append(c)
    return survivors


def looks(alive, evaluations, n, seeds, objective, risk_weight, block, z, keep_at_least, keep_stop_best, log,
          name):
    # Fill alive (n = the seeds they all have, a prefix of seeds) block by
    # block while at least two blocks of seeds remain (so a look always saves
    # a block), dropping after each block those more than z paired SEs behind
    # the best: prune with keep_fraction 0, the best keep_at_least kept (and
    # each stop count's best with keep_stop_best); an infinite SE or a tie
    # never drops. Returns alive in score order (they have seeds[:n] for the
    # last look's n, not yet every seed) and [(dropped candidate, seed count
    # it ran)] in drop order.
    dropped = []
    while n + 2 * block <= len(seeds):
        n += block
        before = alive
        alive = prune(alive, evaluations, seeds[:n], objective, risk_weight, keep_fraction=0.0, guard_se=z,
                      keep_at_least=keep_at_least, keep_stop_best=keep_stop_best)
        kept = {c.id for c in alive}
        out = [c for c in before if c.id not in kept]
        dropped += [(c, n) for c in out]
        log(f"{name}: {len(before)} {'finalists' if name == 'sequential' else 'candidates'} x {n} scenarios -> "
            f"{len(alive)} kept (dropped when > {z:g} paired SE behind: {', '.join(c.id for c in out) or 'none'}; "
            f"{evaluations.races} races so far)")
    return alive, dropped


def sequential_final(alive, evaluations, done, seeds, objective, risk_weight, block=SEQUENTIAL_BLOCK,
                     z=SEQUENTIAL_Z, keep_at_least=SEQUENTIAL_KEEP, log=print):
    # Fill the finalists (alive, done = the seeds they all have, a prefix of
    # seeds) up to every seed of `seeds`, block by block, dropping the
    # dominated ones on the way (SEQUENTIAL_*; looks with no stop-count rule:
    # the guard of z paired SEs and the best keep_at_least stay). Returns
    # every finalist: the survivors (every seed of `seeds`) in score order,
    # then the dropped ones in drop order, each limited (evaluations.limits)
    # to the seeds it ran.
    alive, dropped = looks(alive, evaluations, len(done), seeds, objective, risk_weight, block, z, keep_at_least,
                           False, log, "sequential")
    for c, n in dropped:
        evaluations.limits[c.id] = set(seeds[:n])
    evaluations.fill(alive, seeds)
    return alive + [c for c, _ in dropped]


def stage_seeds(n_scenarios, seed, stages=STAGE_SCENARIOS):
    counts = [n for n in stages if n < n_scenarios] + [n_scenarios]
    return [list(range(seed, seed + n)) for n in counts]


def search(setup, driver, candidates, n_scenarios=SCENARIOS, seed=SEED, objective="time",
           risk_weight=RISK_WEIGHT, bounds=None, stages=STAGE_SCENARIOS, refine_top=REFINE_TOP,
           step=PIT_LAP_STEP, log=print, runner=None, progress=None, policy_grid=None, policy_top=POLICY_TOP,
           sequential=True, sequential_block=SEQUENTIAL_BLOCK, sequential_z=SEQUENTIAL_Z,
           sequential_keep=SEQUENTIAL_KEEP, stage_look_block=STAGE_LOOK_BLOCK, sweep_grid=None):
    # Staged search over the candidates on common scenario seeds. Returns the
    # Evaluations and the finalists: those that reached the full scenario
    # count, then those the sequential rule limited to fewer seeds.
    # runner / progress: see Evaluations (None = in-process, no progress).
    # policy_grid: reactions (strategy_generator.POLICY_GRID) tried on the
    # best policy_top base plans after the second stage; None = none.
    # sweep_grid: reactions also tried on the best base plan with each pit lap
    # moved anywhere in the bounds (SWEEP_GRID; needs bounds; None = none).
    # sequential: the last fill is sequential_final (False = every finalist
    # on every seed, the behaviour before V7). stage_look_block: the blocks of
    # the looks inside the pruning stages when the run has a sequential stage
    # (None = no looks, the behaviour before V8).
    evaluations = Evaluations(setup, driver, runner, progress)
    alive = list(candidates)
    total_laps = setup.circuit["total_laps"]
    schedule = stage_seeds(n_scenarios, seed, stages)
    # In a run with a sequential stage, a stop count's best that is more than
    # sequential_z paired SEs behind at a stage leaves there (prune retire_se)
    # and is reported on that stage's seeds. On the V6 final run the best 2-
    # and 3-stop are 6.2 and 9.7 SEs behind at 30 seeds: they leave at stage
    # 2 instead of running to 400 seeds, ~740 races. Smaller runs (quick,
    # debug, tests) keep every stop count's best on every seed.
    retired = []
    retire = dict(retire_se=sequential_z, retired=retired) if (
        sequential and len(schedule) > 1 and len(schedule[-2]) + 2 * sequential_block <= n_scenarios) else {}
    for number, seeds in enumerate(schedule):
        evaluations.label = f"stage {number + 1}"
        if number == len(schedule) - 1:
            if sequential and number > 0:
                alive = sequential_final(alive, evaluations, schedule[number - 1], seeds, objective, risk_weight,
                                         sequential_block, sequential_z, sequential_keep, log)
            else:
                evaluations.fill(alive, seeds)
            break
        before = len(alive)
        keep = max(TOP, math.ceil(KEEP_FRACTION * before))
        if retire and stage_look_block and number > 0:
            alive, _ = looks(alive, evaluations, len(schedule[number - 1]), seeds, objective, risk_weight,
                             stage_look_block, sequential_z, keep, True, log, f"stage {number + 1} look")
        # the stage's keep count is that of the candidates it started with
        alive = prune(alive, evaluations, seeds, objective, risk_weight, keep_fraction=0.0, keep_at_least=keep,
                      **retire)
        log(f"stage {number + 1}: {before} candidates x {len(seeds)} scenarios -> {len(alive)} kept "
            f"({evaluations.races} races so far)")
        if number == 1 and bounds is not None and refine_top:
            known = {c.id for c in alive} | set(evaluations.rows)
            extra = {}
            for c in alive[:refine_top]:
                for other in neighbours(c, total_laps, bounds, max_shift=step // 2):
                    if other.id not in known:
                        extra[other.id] = other
            before = len(alive) + len(extra)
            evaluations.label = "refine"
            alive = prune(alive + list(extra.values()), evaluations, seeds, objective, risk_weight, **retire)
            log(f"refine: {len(extra)} neighbouring pit laps of the top {refine_top} -> {before} candidates "
                f"x {len(seeds)} scenarios -> {len(alive)} kept ({evaluations.races} races so far)")
        if number == 1 and policy_grid and policy_top:
            # the best base plans (alive is in score order) as reactive
            # policies, on the same seeds; they then go through the later
            # stages like every other candidate
            known = {c.id for c in alive} | set(evaluations.rows)
            bases = [c for c in alive if c.reaction is None][:policy_top]
            extra = [p for p in generate_policies(bases, policy_grid) if p.id not in known]
            swept = ""
            if sweep_grid and bases and bounds is not None:
                lead = bases[0]
                moved = sorted(neighbours(lead, total_laps, bounds, max_shift=total_laps), key=lambda c: c.pit_laps)
                ids = known | {p.id for p in extra}
                sweep = [p for p in generate_policies([lead] + moved, sweep_grid) if p.id not in ids]
                extra += sweep
                swept = f" and {len(sweep)} more on other pit laps of {lead.id}"
            before = len(alive) + len(extra)
            evaluations.label = "policies"
            alive = prune(alive + extra, evaluations, seeds, objective, risk_weight, **retire)
            log(f"policies: {len(extra)} reactive policies of the top {len(bases)} plans{swept} -> {before} candidates "
                f"x {len(seeds)} scenarios, re-pruned on the stage {number + 1} seeds -> {len(alive)} kept "
                f"({evaluations.races} races so far)")
    if retired:
        log(f"left early as clearly beaten stop-count bests: "
            + ", ".join(f"{c.id} ({len(evaluations.limits[c.id])} scenarios)" for c in retired))
    return evaluations, alive + retired


def rank(finalists, evaluations, seeds, objective, risk_weight):
    # One row per finalist: metrics on `seeds`, score and paired gaps to the
    # best. A finalist the sequential stage dropped is measured on the seeds it
    # ran (scenarios column; its gaps are paired on those seeds) and ranked
    # after the finalists that ran every seed.
    rows = {c.id: evaluations.get(c, evaluations.seeds_of(c.id, seeds)) for c in finalists}
    table = pd.DataFrame([
        {"id": c.id, "stops": c.stops, "strategy": strategy_text(c.stints), "reaction": reaction_text(c.reaction),
         **summarise(rows[c.id], risk_weight)}
        for c in finalists
    ])
    table["score"] = table[f"score_{objective}"]
    table = table.sort_values("score")
    full = table["scenarios"].eq(table["scenarios"].max())
    table = pd.concat([table[full], table[~full]]).reset_index(drop=True)
    best = rows[table.loc[0, "id"]]
    for column, label in (("race_time", "time"), ("position", "position")):
        gaps = [paired(rows[i], best.loc[rows[i].index], column) for i in table["id"]]
        table[f"{label}_gap"] = [g for g, _ in gaps]
        table[f"{label}_gap_se"] = [se if i else 0.0 for i, (_, se) in enumerate(gaps)]
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def subset_table(finalists, evaluations, seeds, kind, objective, risk_weight):
    # the ranking on the scenarios of one race kind ("green", "sc", "vsc only")
    # the race kind depends on the seed only: read it off a finalist with every seed
    widest = max(finalists, key=lambda c: len(evaluations.seeds_of(c.id, seeds)))
    any_rows = evaluations.get(widest, evaluations.seeds_of(widest.id, seeds))
    chosen = [s for s, k in zip(any_rows["seed"], any_rows["kind"]) if k == kind]
    return rank(finalists, evaluations, chosen, objective, risk_weight) if len(chosen) > 1 else None


def fresh_policy_gain(table, finalists, evaluations, seed, n_scenarios, log=print):
    # If rank 1 is a reactive policy: its base plan's race time minus its own
    # (> 0: the reactions save time) and the paired SE on fresh seeds, in
    # the columns fresh_gain_s, fresh_gain_se_s, fresh_scenarios of that row.
    # The base plan is the policy without its reaction (it may come from
    # the refine stage, so it need not be a generated candidate).
    table = table.copy()
    best_id = table.loc[0, "id"]
    base_id, reaction = split_policy_id(best_id)
    if reaction is None:
        return table
    policy = next(c for c in finalists if c.id == best_id)
    base = policy._replace(id=base_id, reaction=None)
    start = seed + FRESH_SEED_OFFSET
    fresh = list(range(start, start + min(n_scenarios, FRESH_SCENARIOS)))
    evaluations.label = "fresh seeds"
    evaluations.fill([policy, base], fresh)
    gain, se = paired(evaluations.get(base, fresh), evaluations.get(policy, fresh), "race_time")
    table.loc[0, ["fresh_gain_s", "fresh_gain_se_s", "fresh_scenarios"]] = [gain, se, len(fresh)]
    log(f"fresh seeds {fresh[0]}-{fresh[-1]}: {best_id} vs its base plan {base_id}: {gain:+.2f} s (SE {se:.2f})")
    return table


# ---------------------------------------------------------------- explanation

def gap_text(gap):
    # "+4.2 s slower" / "1.2 s faster" for a race time gap to rank 1
    return f"{gap:+.1f} s slower" if gap >= 0 else f"{-gap:.1f} s faster"


def plan_text(row):
    # "M21 -> H32", plus the reaction rules of a reactive policy
    reaction = row.get("reaction", "fixed plan")
    if not isinstance(reaction, str) or reaction == "fixed plan":
        return row["strategy"]
    return f"{row['strategy']}, {reaction}"


def explain(driver, table, by_kind, objective, n_scenarios, observed=None):
    # observed: the oldest set per compound in the race data (strategy.
    # observed_tyre_life); None = the fitted race's, {} = no extrapolation note
    best = table.iloc[0]
    lines = [f"{driver}: {best['id']} ({plan_text(best)}) ranks first of {len(table)} finalists over "
             f"{n_scenarios} scenarios on the {objective} score: mean race time {best['mean_race_time']:.1f} s, "
             f"mean position {best['mean_position']:.2f}, P(win) {100 * best['p_win']:.0f}%, "
             f"P(podium) {100 * best['p_podium']:.0f}%."]
    extrapolated = extrapolation_text(parse_strategy_text(best["strategy"]),
                                      fitted_race_tyre_life() if observed is None else observed)
    if extrapolated:
        lines.append(f"{extrapolated[0].upper()}{extrapolated[1:]}.")
    base_id, reaction = split_policy_id(best["id"])
    base = table[table["id"].eq(base_id)]
    if reaction is not None and pd.notna(best.get("fresh_gain_s", np.nan)):
        gain = best["fresh_gain_s"]
        lines.append(f"On {int(best['fresh_scenarios'])} fresh scenarios not used in the search, its reactions "
                     f"{'save' if gain >= 0 else 'lose'} {abs(gain):.1f} s (paired SE {best['fresh_gain_se_s']:.1f} s) "
                     f"against its base plan {base_id} run as fixed.")
    elif reaction is not None and len(base):
        # in-sample: the seeds the policy was selected on (time_gap can be
        # negative when the risk term ranks a slower plan first)
        base = base.iloc[0]
        lines.append(f"Its base plan {base_id} run as fixed is {gap_text(base['time_gap'])} (paired SE "
                     f"{base['time_gap_se']:.1f} s, in-sample: on the seeds the policy was selected on).")
    # the best option of every other stop count (search keeps one of each to the end)
    others = table[table["stops"] != best["stops"]].drop_duplicates("stops").sort_values("stops")
    for _, alt in others.iterrows():
        partial = (f" (on the {alt['scenarios']} scenarios it ran before it was dropped as clearly beaten)"
                   if alt["scenarios"] < best["scenarios"] else "")
        lines.append(
            f"The best {alt['stops']}-stop option, {alt['id']}{partial}, is {gap_text(alt['time_gap'])} "
            f"(paired SE {alt['time_gap_se']:.1f} s) and {alt['position_gap']:+.2f} places "
            f"(SE {alt['position_gap_se']:.2f}); it loses {alt['mean_traffic_s']:.1f} s in traffic against "
            f"{best['mean_traffic_s']:.1f} s and its time vs the field varies by {alt['risk_time']:.1f} s "
            f"against {best['risk_time']:.1f} s.")
        for kind, subset in by_kind.items():
            if subset is None:
                continue
            gap = subset.set_index("id").loc[alt["id"], "time_gap"] - subset.set_index("id").loc[best["id"], "time_gap"]
            lines.append(f"In the {subset.iloc[0]['scenarios']} {kind} scenarios that gap is {gap:+.1f} s.")
    for kind, subset in by_kind.items():
        if subset is not None:
            leader = subset.iloc[0]["id"]
            lines.append(f"The best finalist in the {kind} scenarios alone is {leader}"
                         + (" (the same)." if leader == best["id"] else "."))
    if len(table) > 1:
        runner = table.iloc[1]
        lines.append(f"The runner-up, {runner['id']} ({plan_text(runner)}), is {gap_text(runner['time_gap'])} "
                     f"(SE {runner['time_gap_se']:.1f} s) and {abs(runner['position_gap']):.2f} places "
                     f"{'ahead' if runner['position_gap'] < 0 else 'behind'} on average.")
    flagged = table[table["invalid_share"] > 0]
    if len(flagged):
        lines.append("Warning: some scenarios broke a strategy rule for "
                     + ", ".join(f"{r['id']} ({100 * r['invalid_share']:.0f}%)" for _, r in flagged.iterrows()) + ".")
    return " ".join(lines)


# ---------------------------------------------------------------- CLI

def optimise(driver, circuit="monza", n_scenarios=SCENARIOS, seed=SEED, objective="time", risk_weight=RISK_WEIGHT,
             step=PIT_LAP_STEP, setup=None, log=print, runner=None, progress=None, candidate_filter=None,
             sequential=True):
    # runner / progress: see Evaluations (src.monte_carlo passes a process pool).
    # candidate_filter(candidate) -> bool keeps only some candidates (the
    # dashboard's start tyre); None keeps all. The refine stage only moves pit
    # laps and the policies only add reactions, so both keep the compounds of
    # the candidates kept.
    setup = setup or build_setup(circuit)
    if driver not in setup.start_tyre_age:
        raise ValueError(f"{driver} is not a simulated driver at {circuit} "
                         f"(simulated: {', '.join(sorted(setup.start_tyre_age))})")
    bounds = setup_bounds(setup)
    start_age = setup.start_tyre_age[driver]
    candidates = generate_strategies(setup.circuit["total_laps"], bounds, start_age, step=step)
    if candidate_filter is not None:
        candidates = [c for c in candidates if candidate_filter(c)]
        if not candidates:
            raise ValueError("no candidate strategy passes the candidate filter")
    counts = pd.Series([c.stops for c in candidates]).value_counts().sort_index().to_dict()
    log(f"{len(candidates)} candidate strategies (by stops {counts}), stint bounds {bounds}, pit-lap step {step}")
    started = time.perf_counter()
    evaluations, finalists = search(setup, driver, candidates, n_scenarios, seed, objective, risk_weight,
                                    bounds=bounds, step=step, log=log, runner=runner, progress=progress,
                                    policy_grid=POLICY_GRID, sequential=sequential, sweep_grid=SWEEP_GRID)
    seeds = list(range(seed, seed + n_scenarios))
    table = rank(finalists, evaluations, seeds, objective, risk_weight)
    by_kind = {kind: subset_table(finalists, evaluations, seeds, kind, objective, risk_weight)
               for kind in ("green", "sc")}
    table = fresh_policy_gain(table, finalists, evaluations, seed, n_scenarios, log)
    elapsed = time.perf_counter() - started
    log(f"search: {evaluations.races} races in {elapsed:.0f} s ({elapsed / max(evaluations.races, 1):.3f} s per race)")
    return table, by_kind, evaluations, elapsed


PRINT_COLUMNS = ["rank", "id", "strategy", "reaction", "scenarios", "score", "mean_race_time", "time_gap", "time_gap_se", "mean_position",
                 "position_gap", "position_gap_se", "p_win", "p_podium", "risk_time", "mean_traffic_s"]


def best_per_stop_count(table):
    return table.groupby("stops", as_index=False).first()


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo pit strategy optimiser")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--risk-weight", type=float, default=RISK_WEIGHT)
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="time")
    parser.add_argument("--step", type=int, default=PIT_LAP_STEP)
    args = parser.parse_args()

    table, by_kind, _, _ = optimise(args.driver, args.circuit, args.scenarios, args.seed, args.objective,
                                    args.risk_weight, args.step)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
        print(f"\nTop {TOP} ({args.scenarios} scenarios, seeds {args.seed}-{args.seed + args.scenarios - 1}, "
              f"{args.objective} score, risk weight {args.risk_weight}; gaps are vs rank 1 with paired SEs):")
        print(table[PRINT_COLUMNS].head(TOP).to_string(index=False))
        print("\nBest of each stop count:")
        print(best_per_stop_count(table)[PRINT_COLUMNS].to_string(index=False))
        for kind, subset in by_kind.items():
            if subset is not None:
                print(f"\n{kind} scenarios only ({subset.iloc[0]['scenarios']}):")
                print(subset[PRINT_COLUMNS].head(TOP).to_string(index=False))
    print("\n" + explain(args.driver, table, by_kind, args.objective, args.scenarios))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"strategy_top{TOP}_{args.driver}.csv"
    table.head(TOP).to_csv(path, index=False)
    print(f"\nSaved {path.relative_to(OUTPUTS_DIR.parent)}")


if __name__ == "__main__":
    main()
