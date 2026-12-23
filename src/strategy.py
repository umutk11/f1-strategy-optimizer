import re
from functools import lru_cache
from typing import NamedTuple

import pandas as pd

from src.models import PROCESSED_LAPS_PATH
from src.pit_data import DRY_COMPOUNDS, LAPS_PATH, WET_COMPOUNDS
from src.pit_decision import (
    circuit_max_stint_laps,
    completed_stints,
    fit_max_stint_laps,
    load_model,
    save_model,
)


KNOWN_COMPOUNDS = DRY_COMPOUNDS + WET_COMPOUNDS
# lap 1 stops are damage, not strategy (the pit decision model blocks them too)
MIN_FIRST_STOP_LAP = 2


class Stint(NamedTuple):
    compound: str
    laps: int
    # laps already on the set when it is fitted (used sets, race-start tyres)
    start_age: int = 0


def as_stints(strategy):
    return [Stint(*stint) for stint in strategy]


STINT_TEXT = re.compile(r"([A-Z])(\d+)(?:\(\+(\d+)\))?")
COMPOUND_BY_LETTER = {c[0]: c for c in DRY_COMPOUNDS}


def parse_strategy_text(text):
    # the stints of race_simulator.strategy_text ("M21(+1) -> H32")
    return [Stint(COMPOUND_BY_LETTER[letter], int(laps), int(age or 0))
            for letter, laps, age in STINT_TEXT.findall(str(text))]


def observed_tyre_life(laps):
    # the oldest set (TyreLife, laps on the set) per compound in a race's laps:
    # how far the tyre data the pace model was fitted on reach
    life = laps.dropna(subset=["Compound", "TyreLife"]).groupby("Compound")["TyreLife"].max()
    return {compound: int(value) for compound, value in life.items()}


@lru_cache(maxsize=1)
def fitted_race_tyre_life():
    # observed_tyre_life of the race the simulator is fitted on (Monza 2024:
    # Medium 21, Hard 43 laps); {} without the lap file
    if not PROCESSED_LAPS_PATH.exists():
        return {}
    return observed_tyre_life(pd.read_csv(PROCESSED_LAPS_PATH, usecols=["Compound", "TyreLife"]))


def stints_beyond_observed(strategy, observed):
    # (stint number from 1, stint, its age at the end, the oldest observed set
    # of its compound) for each stint whose set ends older than any set of
    # that compound in the race data: the tyre model is extrapolated there
    beyond = []
    for number, stint in enumerate(as_stints(strategy), start=1):
        limit = observed.get(stint.compound)
        if limit is not None and stint.start_age + stint.laps > limit:
            beyond.append((number, stint, stint.start_age + stint.laps, limit))
    return beyond


def extrapolation_text(strategy, observed):
    # one sentence on the stints past the race data, "" when there are none
    parts = [f"its {stint.compound.title()} stint of {age} laps on the set is longer than any "
             f"{stint.compound.title()} stint in the race data ({limit})"
             for _, stint, age, limit in stints_beyond_observed(strategy, observed)]
    if not parts:
        return ""
    return " and ".join(parts) + ": the tyre model is extrapolated there"


def pit_laps(strategy):
    # laps at whose end the car pits, as in CarState.pit_laps
    laps, total = [], 0
    for stint in as_stints(strategy)[:-1]:
        total += stint.laps
        laps.append(total)
    return laps


def stint_limit(max_stint_laps, compound):
    if isinstance(max_stint_laps, dict):
        return max_stint_laps.get(compound)
    return max_stint_laps


def validate_strategy(strategy, total_laps, max_stint_laps=None, require_two_compounds=True):
    # Returns readable rule violations; an empty list means the strategy is
    # valid. max_stint_laps is None, one limit, or {compound: limit}; it caps
    # the set's age at the end of the stint. require_two_compounds=False
    # waives the FIA two-dry-compound rule (declared wet race); using an
    # Intermediate or Wet tyre waives it automatically.
    stints = as_stints(strategy)
    if not stints:
        return ["strategy has no stints"]
    problems = []
    for number, stint in enumerate(stints, start=1):
        name = f"stint {number} ({stint.compound})"
        if stint.compound not in KNOWN_COMPOUNDS:
            problems.append(f"{name}: unknown compound, expected one of {', '.join(KNOWN_COMPOUNDS)}")
        if stint.laps < 1:
            problems.append(f"{name}: {stint.laps} laps, a stint needs at least 1 lap")
        if stint.start_age < 0:
            problems.append(f"{name}: negative tyre age {stint.start_age}")
        limit = stint_limit(max_stint_laps, stint.compound)
        if limit is not None and stint.start_age + stint.laps > limit:
            problems.append(f"{name}: tyres reach {stint.start_age + stint.laps} laps old, "
                            f"over the {limit}-lap maximum")
    laps = sum(stint.laps for stint in stints)
    if laps != total_laps:
        problems.append(f"stints cover {laps} laps, the race has {total_laps}")
    stops = pit_laps(stints)
    if stops and stops[0] < MIN_FIRST_STOP_LAP:
        problems.append(f"first stop at the end of lap {stops[0]}, not allowed before lap {MIN_FIRST_STOP_LAP}")
    wet = any(stint.compound in WET_COMPOUNDS for stint in stints)
    dry_used = {stint.compound for stint in stints} & set(DRY_COMPOUNDS)
    if require_two_compounds and not wet and len(dry_used) < 2:
        problems.append("dry race needs at least two different dry compounds (FIA two-compound rule)")
    return problems


def is_valid_strategy(strategy, total_laps, max_stint_laps=None, require_two_compounds=True):
    return not validate_strategy(strategy, total_laps, max_stint_laps, require_two_compounds)


def strategy_from_pit_log(driver, start_compound, laps_completed, pit_log, start_tyre_age=0):
    # A simulated car's stints from its start tyre and its RaceState.pit_log
    # entries. laps_completed is car.lap (the race distance for a finisher).
    stints, compound, age, last_lap = [], start_compound, start_tyre_age, 0
    for stop in sorted((s for s in pit_log if s["driver"] == driver), key=lambda s: s["lap"]):
        stints.append(Stint(compound, stop["lap"] - last_lap, age))
        compound, age, last_lap = stop["new_compound"], stop.get("new_tyre_age", 0), stop["lap"]
    stints.append(Stint(compound, laps_completed - last_lap, age))
    return stints


def main():
    stints = completed_stints(pd.read_csv(LAPS_PATH))
    table = fit_max_stint_laps(stints)
    model = load_model()
    model["max_stint_laps"] = table
    save_model(model)

    monza = circuit_max_stint_laps(table, "Monza")
    print(f"Completed dry stints: {len(stints)} from {stints[['season', 'round']].drop_duplicates().shape[0]} races")
    print(f"Max stint laps (p{100 * table['quantile']:g} of set age at stint end): "
          f"global {table['global']}, Monza {monza}")
    for compound in DRY_COMPOUNDS:
        life = stints.loc[stints["compound"].eq(compound), "tyre_life"]
        at_monza = stints.loc[stints["compound"].eq(compound) & stints["circuit"].eq("Monza"), "tyre_life"]
        over = stints[stints["compound"].eq(compound) & (stints["tyre_life"] > table["global"][compound])]
        print(f"{compound}: {len(life)} stints, median {life.median():g}, max {life.max():g}; "
              f"Monza {len(at_monza)} stints, max {at_monza.max() if len(at_monza) else '-'}; "
              f"over the limit {len(over)}, of which {int(over['neutral_laps'].ge(3).sum())} had 3+ SC/VSC laps")


if __name__ == "__main__":
    main()
