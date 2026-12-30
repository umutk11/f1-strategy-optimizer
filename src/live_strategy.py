"""In-race re-optimisation (V14).

At a decision lap L (the end of lap L, before its stop decisions) a new
strategy search runs for the target over the remaining laps, from the race
state the pre-race plan has reached, given an event on lap L: an SC or VSC
called on lap L, a rival's stop at the end of lap L, or a change of the
target's own pace from lap L + 1. The candidates keep what has happened (the
stops made before L, the sets used, the current set's age) and must still
meet the two-compound rule and the stint bounds.

Scenarios. On every seed the race is the optimiser's race of that seed
(src.optimizer.run_strategy: same pace draws, same cars' streams) with the
event imposed and no SC/VSC before the event (the state "nothing neutralised
before L"): the seed's own SC/VSC periods are kept only from the first lap
after the event (an SC/VSC event's own period: from its restart lap). The
race state at L therefore differs from seed to seed (gaps, the rivals'
stops): the plan found is the best single decision given what is known at L
(lap, event, own stops and tyres), averaged over the races that could have
led there. Every candidate of a seed shares the laps up to L and the laps
before its first different decision (race_simulator.run_riders, the prefix
sharing of simulate_group), so plans are compared on common random numbers.

The value of re-optimising is the paired race-time gain of the plan found
over continuing the pre-race plan (with its reactions), measured on fresh
seeds that took no part in choosing it (as optimizer.fresh_policy_gain).
"""

import argparse
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import monte_carlo
from src.models import OUTPUTS_DIR
from src.optimizer import (
    FRESH_SEED_OFFSET,
    OBJECTIVES,
    RISK_WEIGHT,
    paired,
    rank,
    row_of,
    search,
)
from src.pit_data import DRY_COMPOUNDS
from src.race_simulator import (
    Rider,
    TargetPolicy,
    build_setup,
    run_riders,
    start_race,
    strategy_text,
)
from src.safety_car import Neutralisation, sample_duration, sample_neutralisations
from src.strategy import MIN_FIRST_STOP_LAP, Stint, as_stints, pit_laps, validate_strategy
from src.strategy_generator import (
    PIT_LAP_STEP,
    POLICY_GRID,
    STOP_COUNTS,
    Candidate,
    make_candidate,
    reaction_text,
    sc_stop_min_laps,
    setup_bounds,
    split_policy_id,
)


EVENTS = ("none", "sc", "vsc", "rival", "pace")
SCENARIOS = 100
SEED = 0
# More stops the live search may add after L (the race's total stays within
# STOP_COUNTS). The next stop is searched on every lap; the later ones on the
# optimiser's pit-lap grid (PIT_LAP_STEP).
MAX_EXTRA_STOPS = 2
# the SC/VSC length of an event's own period is drawn per seed from the
# circuit's duration model with this child of the seed (None = given laps)
EVENT_STREAM = 1414
# the pre-race plan of the stored final run (outputs/mc_table_<driver>_1000.csv)
PLAN_TABLES = ("mc_table_{driver}_1000.csv", "strategy_top5_{driver}.csv")
# scores this close (s) count as a tie, which the pre-race plan keeps
TIE_S = 1e-6


# ---------------------------------------------------------------- state

@dataclass(frozen=True)
class LiveScenario:
    driver: str
    # the decision is at the end of this lap (0 = before the start)
    at_lap: int
    # the pre-race plan (a strategy_generator.Candidate, with or without a reaction)
    plan: Candidate
    event: str = "none"
    # SC/VSC events: the period's leader laps (None = drawn per seed)
    sc_laps: int | None = None
    # rival event: the rival stops at the end of at_lap onto rival_compound
    # (its only stop; forced from the start, so it does not stop before)
    rival: str | None = None
    rival_compound: str = "HARD"
    # pace event: added to the target's clean-air lap after at_lap, in s per
    # lap and in s per lap of tyre life (a tyre that degrades faster)
    pace_delta: float = 0.0
    degradation_delta: float = 0.0

    def __post_init__(self):
        if self.event not in EVENTS:
            raise ValueError(f"unknown event {self.event!r} (events: {', '.join(EVENTS)})")
        if self.event == "rival" and not self.rival:
            raise ValueError("a rival event needs a rival")
        if self.event != "none" and self.at_lap < 1:
            raise ValueError("an event needs a decision lap of at least 1")
        if self.at_lap < 0:
            raise ValueError(f"the decision lap must be 0 or later, got {self.at_lap}")
        if self.event == "rival" and self.rival == self.driver:
            raise ValueError(f"the rival must be another car than {self.driver}")
        if self.sc_laps is not None and self.sc_laps < 1:
            raise ValueError(f"an SC/VSC period lasts at least 1 lap, got {self.sc_laps}")


def check_scenario(setup, scenario):
    # what LiveScenario cannot check without the race: the decision lap is
    # before the flag and a rival is on the grid
    total = setup.circuit["total_laps"]
    if scenario.at_lap >= total:
        raise ValueError(f"the decision lap must be before the last lap ({total}), got {scenario.at_lap}")
    if scenario.event == "rival" and scenario.rival not in setup.start_compounds:
        raise ValueError(f"{scenario.rival} is not on the grid")


def history(scenario):
    # (stints completed before L, the current stint's compound, start age and
    # start lap): the pre-race plan's stops before L, as made
    stints = as_stints(scenario.plan.stints)
    laps = pit_laps(stints)
    done = [lap for lap in laps if lap < scenario.at_lap]
    start = done[-1] if done else 0
    current = stints[len(done)]
    return stints[:len(done)], current.compound, current.start_age, start


def continuation(candidate, at_lap):
    # the plan from lap L on, in words ("box at the end of lap 20 for Hard")
    stints = as_stints(candidate.stints)
    laps = pit_laps(stints)
    parts = [f"lap {lap} -> {stints[i + 1].compound.title()}" for i, lap in enumerate(laps) if lap >= at_lap]
    text = "stops " + ", ".join(parts) if parts else "no further stop"
    if candidate.reaction is not None:
        text += f" ({reaction_text(candidate.reaction)})"
    return text


def live_candidates(setup, scenario, max_extra_stops=MAX_EXTRA_STOPS, step=PIT_LAP_STEP):
    # Every full-race plan that keeps the history and adds 0..max_extra_stops
    # stops at or after L: the current set ends within its max age and at
    # least sc_stop_min_laps after its start (its green minimum is waived: the
    # point of a live call is to cut a stint short); every later stint within
    # the stint bounds; two dry compounds over the race; at most
    # max(STOP_COUNTS) stops. Ids are the full race's (strategy_id).
    check_scenario(setup, scenario)
    bounds = setup_bounds(setup)
    total = setup.circuit["total_laps"]
    done, compound, age, start = history(scenario)
    if compound not in bounds:
        raise ValueError(f"the current set {compound} has no stint bounds")
    used = {s.compound for s in done} | {compound}
    stops_cap = max(STOP_COUNTS) - len(done)
    base_compounds = [s.compound for s in done] + [compound]
    base_laps = pit_laps(list(done) + [Stint(compound, 1, age)])[:len(done)]
    earliest_now = max(scenario.at_lap, MIN_FIRST_STOP_LAP, start + sc_stop_min_laps())
    result = []

    def emit(sequence, laps):
        compounds = base_compounds + sequence
        candidate = make_candidate(compounds, base_laps + laps, total, as_stints(scenario.plan.stints)[0].start_age)
        result.append(candidate)

    def extend(sequence, laps):
        last_start = laps[-1] if laps else start
        last_compound = sequence[-1] if sequence else compound
        last_age = 0 if laps else age
        low, high = bounds[last_compound]
        remaining = total - last_start
        if remaining + last_age <= high and (not laps or remaining >= low) \
                and len((used | set(sequence)) & set(DRY_COMPOUNDS)) >= 2:
            emit(sequence, laps)
        if len(laps) >= min(max_extra_stops, stops_cap):
            return
        first = earliest_now if not laps else last_start + low
        last = min(last_start + high - last_age, total - 1)
        for lap in range(first, last + 1):
            if laps and lap % step:
                continue
            for new in bounds:
                extend(sequence + [new], laps + [lap])

    extend([], [])
    return result


# ---------------------------------------------------------------- one seed

@dataclass
class ShiftedDeviation:
    # a car's pace deviation with the pace event added after from_lap
    base: object
    from_lap: int
    pace: float
    degradation: float

    def at(self, lap_number, tyre_life):
        value = self.base.at(lap_number, tyre_life)
        if lap_number > self.from_lap:
            value += self.pace + self.degradation * tyre_life
        return value


def natural_periods(setup, seed):
    # the SC/VSC periods the optimiser's race of `seed` samples (start_race:
    # the first child of default_rng(seed), drawn before anything else)
    params = setup.safety_car
    if not params:
        return []
    return sample_neutralisations(params, setup.circuit["total_laps"], np.random.default_rng(seed).spawn(1)[0])


def scenario_periods(setup, scenario, seed):
    # the neutralisations of the seed's live race; None = the seed's own
    # (no event at lap 0: the optimiser's race exactly)
    if scenario.at_lap == 0:
        return None
    total = setup.circuit["total_laps"]
    natural = natural_periods(setup, seed)
    if scenario.event in ("sc", "vsc"):
        laps = scenario.sc_laps
        if laps is None:
            laps = sample_duration(setup.safety_car, scenario.event, np.random.default_rng([seed, EVENT_STREAM]))
        event = Neutralisation(scenario.event, scenario.at_lap, min(int(laps), total - scenario.at_lap + 1))
        return [event] + [p for p in natural if p.start_lap >= event.restart_lap]
    return [p for p in natural if p.start_lap > scenario.at_lap]


def rival_stints(setup, scenario):
    check_scenario(setup, scenario)
    known = setup_bounds(setup)
    if scenario.rival_compound not in known:
        raise ValueError(f"the rival's new tyre must be one the pace model knows ({', '.join(known)}), "
                         f"got {scenario.rival_compound}")
    start = Stint(setup.start_compounds[scenario.rival], scenario.at_lap, setup.start_tyre_age[scenario.rival])
    if scenario.rival_compound == start.compound:
        raise ValueError(f"{scenario.rival} starts on {start.compound}: its stop needs another compound")
    return [start, Stint(scenario.rival_compound, setup.circuit["total_laps"] - scenario.at_lap, 0)]


class LiveRider:
    # A candidate in the live race: before L it makes the history's stops (the
    # pre-race plan's); from L on it is the candidate's own Rider. A reactive
    # candidate's features are still computed before L (its cover rule reads
    # the last lap's threat), but its decision there is discarded.
    def __init__(self, index, candidate, policy, at_lap):
        self.index = index
        self.stints = as_stints(candidate.stints)
        self.inner = Rider(index, self.stints, policy)
        self.policy = policy
        self.at_lap = at_lap
        self.history = {lap for lap in pit_laps(self.stints) if lap < at_lap}

    def decide(self, run, car, lap, loss_factor):
        if lap >= self.at_lap:
            return self.inner.decide(run, car, lap, loss_factor)
        if self.policy is not None:
            saved = list(self.policy.laps)
            self.inner.decide(run, car, lap, loss_factor)
            self.policy.laps[:] = saved
        if car.lap in self.history:
            stint = self.stints[car.pit_stops + 1]
            return stint.compound, stint.start_age
        return None


def live_row(result, driver, seed):
    # optimizer.row_of plus the target's stop laps ("20-38")
    row = row_of(result, driver, seed)
    stints = result.strategies.get(driver)
    row["pit_laps"] = "-".join(str(lap) for lap in pit_laps(stints)) if stints else ""
    return row


def live_group(setup, scenario, seed, candidates):
    # live_row of every candidate on one seed (all keep the history, so they
    # share the first stint and the laps up to L)
    check_scenario(setup, scenario)
    driver = scenario.driver
    first = as_stints(scenario.plan.stints)[:1]
    for candidate in candidates:
        own = as_stints(candidate.stints)[0]
        if (own.compound, own.start_age) != (first[0].compound, first[0].start_age):
            raise ValueError(f"{candidate.id} does not start on the plan's first set")
    forced = {driver: first}
    if scenario.event == "rival":
        forced[scenario.rival] = rival_stints(setup, scenario)
    run = start_race(setup, np.random.default_rng(seed), forced, None, f"opt_{seed}",
                     scenario_periods(setup, scenario, seed))
    next(car for car in run.race.cars if car.driver == driver).pit_laps = []
    run.report_drivers = frozenset({driver})
    if scenario.event == "pace":
        run.deviation = {**run.deviation, driver: ShiftedDeviation(run.deviation[driver], scenario.at_lap,
                                                                     scenario.pace_delta,
                                                                     scenario.degradation_delta)}
    bounds = setup_bounds(setup)
    total = setup.circuit["total_laps"]
    riders = []
    for index, candidate in enumerate(candidates):
        stints = as_stints(candidate.stints)
        policy = None if candidate.reaction is None else TargetPolicy(
            stints, candidate.reaction, pit_laps(stints), bounds, total, run.gain_context["pace"],
            sc_stop_min_laps())
        riders.append(LiveRider(index, candidate, policy, scenario.at_lap))
    rows = [None] * len(candidates)
    for result, members in run_riders(run, driver, riders, 1):
        row = live_row(result, driver, seed)
        for rider in members:
            rows[rider.index] = dict(row)
    return rows


# ---------------------------------------------------------------- runners

def by_seed_tables(jobs, rows):
    # one table per job (its seeds in order) from {(job index, seed): row}
    return [pd.DataFrame([rows[(index, seed)] for seed in seeds]) for index, (_, seeds) in enumerate(jobs)]


class LiveSerialRunner:
    # in-process runner for optimizer.Evaluations: each seed's candidates together
    def __init__(self, setup, scenario):
        self.setup, self.scenario = setup, scenario

    def __call__(self, jobs, report):
        by_seed = {}
        for index, (candidate, seeds) in enumerate(jobs):
            for seed in seeds:
                by_seed.setdefault(seed, []).append((index, candidate))
        total, done, rows = sum(len(s) for _, s in jobs), 0, {}
        for seed in sorted(by_seed):
            members = by_seed[seed]
            for (index, _), row in zip(members, live_group(self.setup, self.scenario, seed, [c for _, c in members])):
                rows[(index, seed)] = row
            done += len(members)
            if report is not None:
                report(done, total)
        return by_seed_tables(jobs, rows)

    def close(self):
        pass


def worker_live_group(scenario, seed, candidates):
    return live_group(monte_carlo.WORKER_SETUP, scenario, seed, candidates)


class LivePoolRunner(monte_carlo.PoolRunner):
    # monte_carlo.PoolRunner's seed pieces (seed_tasks), each run by live_group
    def __init__(self, setup, scenario, workers):
        super().__init__(setup, scenario.driver, workers, share=True)
        self.scenario = scenario

    def run_groups(self, jobs, report, total):
        pieces = list(monte_carlo.seed_tasks(jobs, self.workers))
        futures = {self.pool.submit(worker_live_group, self.scenario, seed, [c for _, c in members]): number
                   for number, (seed, members) in enumerate(pieces)}
        results, done = [None] * len(pieces), 0
        for future in monte_carlo.as_completed(futures):
            number = futures[future]
            results[number] = future.result()
            done += len(pieces[number][1])
            if report is not None:
                report(done, total)
        return monte_carlo.group_tables(jobs, pieces, results)


# ---------------------------------------------------------------- search

@dataclass
class LiveResult:
    scenario: LiveScenario
    table: pd.DataFrame      # ranked finalists and the pre-race plan
    best_id: str
    gain_s: float            # pre-race plan minus best, fresh seeds (> 0: re-optimising saves time)
    gain_se_s: float
    position_gain: float     # pre-race plan's mean position minus the best's, fresh seeds
    position_gain_se: float
    fresh_scenarios: int
    in_sample_gain_s: float  # the same on the search seeds (optimistic: the best was chosen on them)
    in_sample_gain_se_s: float
    plan_stop_share: float   # fresh seeds on which the pre-race plan stops at the end of lap L
    best_stop_share: float
    candidates: int
    races: int
    elapsed: float
    # the pre-race plan's base plan run as fixed minus the plan, fresh seeds:
    # what its reactions already capture here (NaN for a fixed plan)
    reaction_gain_s: float = float("nan")
    reaction_gain_se_s: float = float("nan")
    explanation: str = ""
    rows: dict = field(default_factory=dict)  # {"plan": fresh rows, "best": fresh rows}


def stop_share(rows, lap):
    return float(np.mean([str(lap) in str(laps).split("-") for laps in rows["pit_laps"]])) if len(rows) else 0.0


def reoptimise(setup, scenario, n_scenarios=SCENARIOS, seed=SEED, objective="time", risk_weight=RISK_WEIGHT,
               runner=None, log=print, fresh_scenarios=None, policy_grid=POLICY_GRID, max_extra_stops=MAX_EXTRA_STOPS,
               step=PIT_LAP_STEP, candidates=None, **search_options):
    # The staged search (optimizer.search, its successive halving and its
    # policy stage) over live_candidates on the seeds seed .. seed + n - 1,
    # then the best plan against the pre-race plan on fresh seeds
    # (seed + FRESH_SEED_OFFSET onwards, fresh_scenarios of them: n when None).
    check_scenario(setup, scenario)
    runner = runner or LiveSerialRunner(setup, scenario)
    plan = scenario.plan
    if candidates is None:
        candidates = live_candidates(setup, scenario, max_extra_stops, step)
    candidates = list({c.id: c for c in [*candidates]}.values())
    base_id, _ = split_policy_id(plan.id)
    if base_id not in {c.id for c in candidates}:
        candidates.append(plan._replace(id=base_id, reaction=None))
    log(f"{scenario.driver} at lap {scenario.at_lap} ({event_text(scenario)}): {len(candidates)} candidate plans "
        f"keep the stops before lap {scenario.at_lap} of {plan.id}")
    started = time.perf_counter()
    evaluations, finalists = search(setup, scenario.driver, candidates, n_scenarios, seed, objective, risk_weight,
                                    bounds=None, refine_top=0, log=log, runner=runner, policy_grid=policy_grid,
                                    **search_options)
    seeds = list(range(seed, seed + n_scenarios))
    if plan.id not in {c.id for c in finalists}:
        finalists = finalists + [plan]
    evaluations.label = "pre-race plan"
    evaluations.fill([plan], seeds)
    table = rank(finalists, evaluations, seeds, objective, risk_weight)
    # a plan that ties the pre-race plan's score (they race alike on every
    # seed, e.g. a fixed stop on the SC lap that the plan's rule makes too)
    # does not replace it
    plan_score = float(table.loc[table["id"].eq(plan.id), "score"].iloc[0])
    if table.loc[0, "id"] != plan.id and plan_score <= table.loc[0, "score"] + TIE_S:
        table = pd.concat([table[table["id"].eq(plan.id)], table[~table["id"].eq(plan.id)]], ignore_index=True)
        table["rank"] = range(1, len(table) + 1)
    best_id = table.loc[0, "id"]
    best = next(c for c in finalists if c.id == best_id)
    by_id = {c.id: c for c in finalists}
    plan_rows = evaluations.get(plan, seeds)
    gaps = [paired(plan_rows.loc[evaluations.get(by_id[i], evaluations.seeds_of(i, seeds)).index],
                   evaluations.get(by_id[i], evaluations.seeds_of(i, seeds)), "race_time") for i in table["id"]]
    table["gain_vs_plan_s"] = [g for g, _ in gaps]
    table["gain_vs_plan_se_s"] = [se if i != plan.id else 0.0 for i, (_, se) in zip(table["id"], gaps)]
    table.insert(3, "from_lap", [continuation(by_id[i], scenario.at_lap) for i in table["id"]])
    table["pre_race_plan"] = table["id"].eq(plan.id)
    in_gain, in_se = paired(plan_rows, evaluations.get(best, seeds), "race_time")
    start = seed + FRESH_SEED_OFFSET
    fresh = list(range(start, start + (fresh_scenarios or n_scenarios)))
    evaluations.label = "fresh seeds"
    evaluations.fill([plan] if best.id == plan.id else [plan, best], fresh)
    plan_fresh, best_fresh = evaluations.get(plan, fresh), evaluations.get(best, fresh)
    if best.id == plan.id:
        gain, se, pgain, pse = 0.0, 0.0, 0.0, 0.0
    else:
        gain, se = paired(plan_fresh, best_fresh, "race_time")
        pgain, pse = paired(plan_fresh, best_fresh, "position")
    reaction = {}
    if plan.reaction is not None:
        fixed = plan._replace(id=base_id, reaction=None)
        evaluations.fill([fixed], fresh)
        reaction_gain, reaction_se = paired(evaluations.get(fixed, fresh), plan_fresh, "race_time")
        reaction = dict(reaction_gain_s=reaction_gain, reaction_gain_se_s=reaction_se)
    elapsed = time.perf_counter() - started
    result = LiveResult(scenario, table, best_id, gain, se, pgain, pse, len(fresh), in_gain,
                        in_se if best.id != plan.id else 0.0, stop_share(plan_fresh, scenario.at_lap),
                        stop_share(best_fresh, scenario.at_lap), len(candidates), evaluations.races, elapsed,
                        rows={"plan": plan_fresh, "best": best_fresh}, **reaction)
    result.explanation = explain(result)
    log(f"live search: {evaluations.races} races in {elapsed:.0f} s")
    return result


# ---------------------------------------------------------------- explanation

def event_text(scenario):
    lap = scenario.at_lap
    if scenario.event == "sc" or scenario.event == "vsc":
        length = f"{scenario.sc_laps} laps" if scenario.sc_laps else "length drawn per race"
        return f"{scenario.event.upper()} called on lap {lap}, {length}"
    if scenario.event == "rival":
        return f"{scenario.rival} stops at the end of lap {lap} for {scenario.rival_compound.title()}"
    if scenario.event == "pace":
        return (f"pace {scenario.pace_delta:+g} s/lap and degradation {scenario.degradation_delta:+g} s/lap per "
                f"tyre lap from lap {lap + 1}")
    return f"no event, lap {lap}"


def explain(result):
    s, table = result.scenario, result.table
    best = table.iloc[0]
    plan = table[table["pre_race_plan"]].iloc[0]
    lines = [f"{s.driver}, lap {s.at_lap} ({event_text(s)}), pre-race plan {s.plan.id}."]
    if result.best_id == s.plan.id:
        lines.append(f"Re-optimising keeps the pre-race plan ({plan['from_lap']}): no other plan of the "
                     f"{result.candidates} searched beats it on these scenarios.")
    else:
        lines.append(f"Best plan from here: {best['id']} ({best['from_lap']}). On {result.fresh_scenarios} fresh "
                     f"scenarios it is {abs(result.gain_s):.1f} s {'faster' if result.gain_s >= 0 else 'slower'} "
                     f"than continuing the pre-race plan (paired SE {result.gain_se_s:.1f} s) and "
                     f"{result.position_gain:+.2f} places (SE {result.position_gain_se:.2f}); on the search seeds "
                     f"{result.in_sample_gain_s:+.1f} s (SE {result.in_sample_gain_se_s:.1f} s).")
        if abs(result.gain_s) < 2 * result.gain_se_s:
            lines.append("That gain is within two standard errors of zero: the pre-race plan's own rules "
                         "already capture this call or the plans are equivalent.")
    lines.append(f"The pre-race plan stops at the end of lap {s.at_lap} in {100 * result.plan_stop_share:.0f}% of "
                 f"the fresh scenarios, the best plan in {100 * result.best_stop_share:.0f}%.")
    if not np.isnan(result.reaction_gain_s):
        lines.append(f"Its reactions alone are worth {result.reaction_gain_s:+.1f} s (SE "
                     f"{result.reaction_gain_se_s:.1f} s) here against its base plan run as fixed.")
    return " ".join(lines)


# ---------------------------------------------------------------- plans

def plan_from_id(plan_id, setup, driver):
    # a Candidate from an optimiser id ("M-H_p26~w0n0"); ValueError when the
    # id is malformed or the plan breaks a race rule (the laps, the stop
    # order, the max set age, the two-compound rule)
    plan_id = str(plan_id).strip()
    base, reaction = split_policy_id(plan_id)
    letters, separator, laps = base.partition("_p")
    known = setup_bounds(setup)
    by_letter = {c[0]: c for c in known}
    try:
        compounds = [by_letter[letter.upper()] for letter in letters.split("-")]
        laps = [int(lap) for lap in laps.split("-")] if laps else []
    except (KeyError, ValueError):
        raise ValueError(f"not a plan id: {plan_id!r} (e.g. M-H_p26 or M-H-H_p18-36~w0n0; compounds "
                         f"{', '.join(c[0] for c in known)})") from None
    if not separator or len(laps) != len(compounds) - 1:
        raise ValueError(f"not a plan id: {plan_id!r}: {len(compounds)} compounds need {len(compounds) - 1} "
                         f"stop laps after _p")
    total = setup.circuit["total_laps"]
    if laps != sorted(set(laps)) or (laps and not (1 <= laps[0] and laps[-1] < total)):
        raise ValueError(f"{plan_id!r}: the stop laps must increase and lie between 1 and {total - 1}")
    candidate = make_candidate(compounds, laps, total, setup.start_tyre_age[driver])
    problems = validate_strategy(candidate.stints, total, {c: high for c, (_, high) in known.items()})
    if problems:
        raise ValueError(f"{plan_id!r} breaks a race rule: {'; '.join(problems)}")
    if reaction is None:
        return candidate
    return Candidate(f"{candidate.id}~{plan_id.partition('~')[2]}", candidate.stints, reaction)


def stored_plan_id(driver):
    # rank 1 of the stored pre-race run (the 1000-scenario table first)
    for name in PLAN_TABLES:
        path = OUTPUTS_DIR / name.format(driver=driver)
        if path.exists():
            return str(pd.read_csv(path, usecols=["id"]).loc[0, "id"])
    raise FileNotFoundError(f"no stored pre-race plan for {driver}: run src.monte_carlo first or pass --plan")


# ---------------------------------------------------------------- study

# (name, LiveScenario keyword arguments; plan_id: another pre-race plan) of the docs/live_strategy.md study
STUDY = (
    *((f"sc_L{lap}", dict(event="sc", at_lap=lap)) for lap in (10, 15, 20, 25, 30)),
    ("vsc_L20", dict(event="vsc", at_lap=20)),
    ("rival_PIA_L18", dict(event="rival", at_lap=18, rival="PIA")),
    ("rival_NOR_L20", dict(event="rival", at_lap=20, rival="NOR")),
    ("pace_slow_L20", dict(event="pace", at_lap=20, pace_delta=0.5)),
    ("degradation_L12", dict(event="pace", at_lap=12, degradation_delta=0.05)),
    ("degradation_high_L12", dict(event="pace", at_lap=12, degradation_delta=0.15)),
    ("none_L20", dict(event="none", at_lap=20)),
    # the same SC calls for the pre-race plan's base plan run as fixed
    *((f"sc_L{lap}_fixed_plan", dict(event="sc", at_lap=lap, plan_id="M-H_p26")) for lap in (15, 20)),
)


def study_row(name, result):
    best = result.table.iloc[0]
    return {"case": name, "event": event_text(result.scenario), "at_lap": result.scenario.at_lap,
            "plan": result.scenario.plan.id, "best": result.best_id, "best_from_lap": best["from_lap"],
            "gain_s": result.gain_s, "gain_se_s": result.gain_se_s, "position_gain": result.position_gain,
            "position_gain_se": result.position_gain_se, "in_sample_gain_s": result.in_sample_gain_s,
            "reaction_gain_s": result.reaction_gain_s, "reaction_gain_se_s": result.reaction_gain_se_s,
            "plan_stop_share": result.plan_stop_share, "best_stop_share": result.best_stop_share,
            "fresh_scenarios": result.fresh_scenarios, "candidates": result.candidates, "races": result.races,
            "elapsed_s": result.elapsed}


def run_study(setup, driver, plan, n_scenarios, seed, workers, cases=STUDY, log=print):
    rows = []
    for name, options in cases:
        options = dict(options)
        own = options.pop("plan_id", None)
        scenario = LiveScenario(driver=driver, plan=plan if own is None else plan_from_id(own, setup, driver),
                                **options)
        runner = make_runner(setup, scenario, workers)
        try:
            result = reoptimise(setup, scenario, n_scenarios, seed, runner=runner, log=lambda *_: None)
        finally:
            runner.close()
        rows.append(study_row(name, result))
        log(f"{name}: best {result.best_id}, gain {result.gain_s:+.2f} s (SE {result.gain_se_s:.2f}), "
            f"{result.races} races in {result.elapsed:.0f} s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CLI

def make_runner(setup, scenario, workers):
    return LiveSerialRunner(setup, scenario) if workers <= 1 else LivePoolRunner(setup, scenario, workers)


def output_path(scenario):
    return OUTPUTS_DIR / f"live_{scenario.driver}_{scenario.event}_L{scenario.at_lap}.csv"


TABLE_COLUMNS = ["rank", "id", "from_lap", "scenarios", "mean_race_time", "gain_vs_plan_s", "gain_vs_plan_se_s",
                 "mean_position", "p_win", "p_podium", "pre_race_plan"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="In-race re-optimisation from a decision lap")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--at-lap", type=int, default=20)
    parser.add_argument("--event", choices=EVENTS, default="sc")
    parser.add_argument("--sc-laps", type=int, default=None)
    parser.add_argument("--rival", default=None)
    parser.add_argument("--rival-compound", default="HARD")
    parser.add_argument("--pace-delta", type=float, default=0.0)
    parser.add_argument("--degradation-delta", type=float, default=0.0)
    parser.add_argument("--plan", default=None, help="pre-race plan id (default: the stored run's rank 1)")
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--objective", choices=list(OBJECTIVES), default="time")
    parser.add_argument("--workers", type=int, default=monte_carlo.default_workers())
    parser.add_argument("--study", action="store_true", help="run the docs/live_strategy.md study instead")
    args = parser.parse_args(argv)

    setup = build_setup(args.circuit)
    plan = plan_from_id(args.plan or stored_plan_id(args.driver), setup, args.driver)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.study:
        started = time.perf_counter()
        table = run_study(setup, args.driver, plan, args.scenarios, args.seed, args.workers)
        path = OUTPUTS_DIR / f"live_study_{args.driver}.csv"
        table.to_csv(path, index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
            print(table.drop(columns=["event"]).to_string(index=False))
        print(f"\nstudy: {time.perf_counter() - started:.0f} s; saved {path.relative_to(OUTPUTS_DIR.parent)}")
        return
    scenario = LiveScenario(driver=args.driver, at_lap=args.at_lap, plan=plan, event=args.event,
                            sc_laps=args.sc_laps, rival=args.rival, rival_compound=args.rival_compound.upper(),
                            pace_delta=args.pace_delta, degradation_delta=args.degradation_delta)
    runner = make_runner(setup, scenario, args.workers)
    started = time.perf_counter()
    try:
        result = reoptimise(setup, scenario, args.scenarios, args.seed, args.objective, runner=runner)
    finally:
        runner.close()
    wall = time.perf_counter() - started
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2,
                           "display.max_colwidth", 70):
        print(result.table[TABLE_COLUMNS].head(8).to_string(index=False))
    print("\n" + result.explanation)
    path = output_path(scenario)
    result.table.to_csv(path, index=False)
    print(f"\n{result.races} races, {wall:.0f} s wall with {args.workers} workers; saved "
          f"{path.relative_to(OUTPUTS_DIR.parent)}")


if __name__ == "__main__":
    main()
