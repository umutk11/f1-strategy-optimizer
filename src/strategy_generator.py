import itertools
from typing import NamedTuple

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


class Candidate(NamedTuple):
    id: str
    stints: tuple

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


def setup_bounds(setup, laps=None):
    # bounds for a race_simulator.RaceSetup: compounds its pace model knows
    laps = pd.read_csv(LAPS_PATH) if laps is None else laps
    compounds = [c for c in DRY_COMPOUNDS if c in setup.pace_model.compound_offset]
    min_table = fit_min_stint_laps(completed_stints(laps), laps)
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
