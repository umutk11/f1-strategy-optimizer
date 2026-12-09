import functools
import itertools
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.pit_data import DRY_COMPOUNDS, LAPS_PATH
from src.pit_decision import (
    RACE_KEYS,
    circuit_max_stint_laps,
    completed_stints,
    fit_max_stint_laps,
)
from src.strategy import Stint, is_valid_strategy, pit_laps


STOP_COUNTS = (1, 2, 3)
# Shortest sensible stint = this quantile of the length of green (no SC/VSC
# lap), non-final completed stints, per circuit shrunk toward the global value
# like the maximum. Final stints are left out: the short ones are fastest-lap
# runs (a point until 2024), not race-time strategy.
MIN_STINT_QUANTILE = 0.05
# Pit laps are on a grid of this step (lap % step == 0); the optimiser refines
# the leading candidates to every lap around them (neighbours).
PIT_LAP_STEP = 3


class Reaction(NamedTuple):
    # Reaction rules of a policy (V2 reactions). They move only the next
    # planned stop; None turns a rule off.
    # window: laps a planned stop may move earlier (cover, undercut) or later
    #   (stay out) than its planned lap.
    window: int
    # cover: stop now if the car directly behind (same lap) stopped last lap
    #   and its undercut threat on that lap (threat_behind_lag1_s) is above this.
    cover: float | None = None
    # undercut: stop now if the undercut margin on the car ahead is above this.
    undercut: float | None = None
    # stay_out: on and after the planned lap, stay out while the overcut value
    #   is positive, up to the window.
    stay_out: bool = False
    # neutralised: stop at the end of an SC/VSC call lap if the plan-aware
    #   gain is above this: the pit-loss saving minus the tyre time of moving
    #   the stop from its planned lap (race_simulator.policy_sc_gain), at
    #   least sc_stop_min_laps laps after the last stop. It may bring
    #   the stop forward by more than the window, as long as the rest of the
    #   plan can still be completed. Only the stint that this stop ends may be
    #   shorter than the minimum stint (that minimum is measured on green
    #   stints); its max set age, the later stints' min and max and the
    #   two-compound rule still hold (race_simulator.policy_can_stop).
    neutralised: float | None = None


class Candidate(NamedTuple):
    id: str
    stints: tuple
    # None: the plan is run as given (a fixed plan)
    reaction: Reaction | None = None

    @property
    def stops(self):
        return len(self.stints) - 1

    @property
    def pit_laps(self):
        return pit_laps(self.stints)

    @property
    def compounds(self):
        return tuple(stint.compound for stint in self.stints)


def strategy_id(compounds, laps):
    # "M-H_p15", "M-H-H_p18-36"
    return "-".join(c[0] for c in compounds) + "_p" + "-".join(str(lap) for lap in laps)


# A policy id is its base plan's id, "~" and the reaction:
#   w<window>, then c<cover>, u<undercut>, s (stay out), n<neutralised> for
#   the rules that are on, thresholds in seconds ("M-H_p21~w4c0u0.5sn0").
POLICY_ID = re.compile(r"^w(?P<window>\d+)(?:c(?P<cover>[-+.\de]+?))?(?:u(?P<undercut>[-+.\de]+?))?"
                       r"(?P<stay_out>s)?(?:n(?P<neutralised>[-+.\de]+))?$")


def reaction_id(reaction):
    parts = [f"w{reaction.window}"]
    for key, threshold in (("c", reaction.cover), ("u", reaction.undercut)):
        if threshold is not None:
            parts.append(f"{key}{threshold:g}")
    if reaction.stay_out:
        parts.append("s")
    if reaction.neutralised is not None:
        parts.append(f"n{reaction.neutralised:g}")
    return "".join(parts)


def split_policy_id(candidate_id):
    # (base plan id, Reaction or None) of a candidate id
    base, _, rules = candidate_id.partition("~")
    if not rules:
        return base, None
    match = POLICY_ID.match(rules)
    if match is None:
        raise ValueError(f"not a policy id: {candidate_id!r}")

    def number(key):
        return None if match[key] is None else float(match[key])

    return base, Reaction(int(match["window"]), number("cover"), number("undercut"), match["stay_out"] is not None,
                          number("neutralised"))


def reaction_text(reaction):
    # the rules of a reaction in plain words ("fixed plan" without one)
    if reaction is None:
        return "fixed plan"
    rules = []
    if reaction.cover is not None:
        rules.append(f"cover the car behind if its threat > {reaction.cover:g} s")
    if reaction.undercut is not None:
        rules.append(f"undercut the car ahead if the margin > {reaction.undercut:g} s")
    if reaction.stay_out:
        rules.append("stay out while the overcut pays")
    text = f"within {reaction.window} laps of the plan: " + ", ".join(rules) if rules else ""
    if reaction.neutralised is not None:
        text += ("; " if text else "") + (f"stop on an SC/VSC call lap if the gain on the plan > "
                                          f"{reaction.neutralised:g} s")
    return text or "fixed plan"


def make_candidate(compounds, laps, total_laps, start_age=0):
    bounds = [0, *laps, total_laps]
    stints = tuple(Stint(c, end - start, start_age if i == 0 else 0)
                   for i, (c, start, end) in enumerate(zip(compounds, bounds, bounds[1:])))
    return Candidate(strategy_id(compounds, laps), stints)


def fit_min_stint_laps(stints, laps, quantile=MIN_STINT_QUANTILE):
    # stints: pit_decision.completed_stints; laps: the pit dataset (for each
    # driver's last stint number). Same table layout as max_stint_laps.
    keys = RACE_KEYS + ["driver"]
    last = laps.groupby(keys)["stint_number"].max().rename("last_stint")
    stints = stints.join(last, on=keys)
    planned = stints[stints["neutral_laps"].eq(0) & stints["stint_number"].lt(stints["last_stint"])]
    return fit_max_stint_laps(planned.assign(tyre_life=planned["laps"]), quantile)


def stint_bounds(circuit, compounds, min_table, max_table):
    # {compound: (min laps, max set age)} at the circuit
    low = circuit_max_stint_laps(min_table, circuit)
    high = circuit_max_stint_laps(max_table, circuit)
    return {c: (low[c], high[c]) for c in compounds}


def compound_sequences(compounds, stops):
    # every order of `stops + 1` sets using at least two dry compounds
    return [seq for seq in itertools.product(compounds, repeat=stops + 1) if len(set(seq)) >= 2]


def pit_windows(sequence, total_laps, bounds, start_age=0, step=PIT_LAP_STEP):
    # every grid of pit laps whose stints are within the bounds; the first set
    # already has start_age laps on it
    windows = []

    def extend(index, lap, laps):
        low, high = bounds[sequence[index]]
        if index == 0:
            high -= start_age
        if index == len(sequence) - 1:
            if low <= total_laps - lap <= high:
                windows.append(tuple(laps))
            return
        for pit in range(lap + low, min(lap + high, total_laps - 1) + 1):
            if pit % step == 0:
                extend(index + 1, pit, laps + [pit])

    extend(0, 0, [])
    return windows


def generate_strategies(total_laps, bounds, start_age=0, stop_counts=STOP_COUNTS, step=PIT_LAP_STEP):
    # bounds: stint_bounds; its compounds are the ones allowed
    max_age = {c: high for c, (_, high) in bounds.items()}
    candidates = []
    for stops in stop_counts:
        for sequence in compound_sequences(list(bounds), stops):
            for laps in pit_windows(sequence, total_laps, bounds, start_age, step):
                candidate = make_candidate(sequence, laps, total_laps, start_age)
                if is_valid_strategy(candidate.stints, total_laps, max_age):
                    candidates.append(candidate)
    return candidates


def neighbours(candidate, total_laps, bounds, max_shift=1):
    # the candidate with one pit lap moved by up to max_shift laps, within the bounds
    start_age = candidate.stints[0].start_age
    max_age = {c: high for c, (_, high) in bounds.items()}
    result = []
    for index, lap in enumerate(candidate.pit_laps):
        for shift in range(-max_shift, max_shift + 1):
            laps = list(candidate.pit_laps)
            laps[index] = lap + shift
            if shift == 0 or laps != sorted(set(laps)):
                continue
            other = make_candidate(candidate.compounds, laps, total_laps, start_age)
            low_ok = all(stint.laps >= bounds[stint.compound][0] for stint in other.stints)
            if low_ok and is_valid_strategy(other.stints, total_laps, max_age):
                result.append(other)
    return result


# Reaction grid of the policies searched for the best base plans. Not the
# full product of the axes (window {2, 4}, cover {off, 0}, undercut {off, 0,
# 0.5}, stay out, neutralised {off, 0}: 48 per plan): each window rule alone
# at both windows, the SC/VSC rule alone (it needs no window), and two
# combinations at both windows. With the base plan itself (no reaction),
# that is 15 policies per base plan. The SC/VSC rule alone runs at two
# thresholds of its plan-aware gain (race_simulator.policy_sc_gain).
WINDOWS = (2, 4)
POLICY_GRID = (
    *(reaction for window in WINDOWS for reaction in (
        Reaction(window, cover=0.0),
        Reaction(window, undercut=0.0),
        Reaction(window, undercut=0.5),
        Reaction(window, stay_out=True),
    )),
    Reaction(0, neutralised=0.0),
    Reaction(0, neutralised=2.0),
    *(Reaction(window, cover=0.0, undercut=0.5, neutralised=0.0) for window in WINDOWS),
    *(Reaction(window, cover=0.0, undercut=0.0, stay_out=True, neutralised=0.0) for window in WINDOWS),
)


def generate_policies(base_candidates, grid=POLICY_GRID):
    # every base plan with every reaction of the grid (the base plan itself,
    # with no reaction, is the all-off policy and is not repeated)
    return [Candidate(f"{base.id}~{reaction_id(reaction)}", base.stints, reaction)
            for base in base_candidates for reaction in grid]


def fit_sc_stop_min_laps(laps, quantile=MIN_STINT_QUANTILE):
    # Fewest laps since the last stop (or the start) before an SC/VSC
    # call-lap stop of a reactive policy: this quantile of the stint length
    # (stint_lap) at the dry strategy stops made on a call lap in the pit
    # dataset (2023-24: 125 stops, 5% quantile 7 laps; the shortest are
    # 1, 3, 5 laps). Without it the call-lap rule could stop again on an
    # out-lap.
    flags = ["wet_race", "early_stop", "red_flag_stop", "no_tyre_change", "retirement_pit"]
    stops = laps["pitted_this_lap"].astype(bool) & laps["neutral_lap_count"].eq(1)
    for flag in flags:
        stops &= ~laps[flag].astype(bool)
    return max(int(np.floor(laps.loc[stops, "stint_lap"].quantile(quantile))), 1)


@functools.lru_cache(maxsize=1)
def sc_stop_min_laps():
    # fit_sc_stop_min_laps on the pit dataset, once per process
    return fit_sc_stop_min_laps(pd.read_csv(LAPS_PATH))


@functools.lru_cache(maxsize=1)
def default_min_stint_table():
    # fit_min_stint_laps on the pit dataset, once per process (the reactive
    # target's simulator reads the bounds in every race)
    laps = pd.read_csv(LAPS_PATH)
    return fit_min_stint_laps(completed_stints(laps), laps)


def setup_bounds(setup, laps=None):
    # bounds for a race_simulator.RaceSetup: compounds its pace model knows
    compounds = [c for c in DRY_COMPOUNDS if c in setup.pace_model.compound_offset]
    min_table = default_min_stint_table() if laps is None else fit_min_stint_laps(completed_stints(laps), laps)
    low = circuit_max_stint_laps(min_table, setup.circuit["pit_model_circuit"])
    # the maximum the simulator validates with (with_max_stint_limits: the
    # circuit's limits and any stricter event mandate)
    high = setup.pit_model["constraints"]["max_stint_laps"]
    return {c: (low[c], high[c]) for c in compounds}


def main():
    from src.race_simulator import build_setup

    laps = pd.read_csv(LAPS_PATH)
    setup = build_setup("monza")
    min_table = fit_min_stint_laps(completed_stints(laps), laps)
    print(f"Min stint laps (p{100 * MIN_STINT_QUANTILE:g} of green non-final stints): global {min_table['global']}, "
          f"Monza {circuit_max_stint_laps(min_table, 'Monza')}")
    bounds = setup_bounds(setup, laps)
    print(f"Monza bounds (min laps, max age): {bounds}")
    total = setup.circuit["total_laps"]
    for step in (1, 2, PIT_LAP_STEP):
        counts = pd.Series([c.stops for c in generate_strategies(total, bounds, step=step)]).value_counts().sort_index()
        print(f"pit-lap step {step}: {counts.sum()} strategies, by stops {counts.to_dict()}")


if __name__ == "__main__":
    main()
