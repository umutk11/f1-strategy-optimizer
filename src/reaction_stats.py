"""Reaction statistics (V2 reactions, Task 6a): cover, undercut and overcut.

The same functions run on the 2023-24 pit dataset (`pit_data.LAPS_PATH`) and
on simulated races (`sim_to_laps`). They need one row per car and lap with
LAP_COLUMNS and a race key (`season` + `round`, or `race`):

- `car_ahead`, `gap_ahead`, `car_behind`, `gap_behind`: neighbours and gaps at
  the START of the lap in race order (cars on the same lap number, ordered by
  the time they start it), as `pit_data.add_gaps`. The gaps are race gaps, so
  a lapped car is a full lap or more away and never counts as a neighbour
  within the gap limits below. Lap 1 starts from the grid and has none.
- `position`: order at the END of the lap.
- `pitted_this_lap`: a strategy stop at the end of the lap (the lap is the in-lap).
- `track_status` ("green", "yellow", "sc", "vsc", "red") and `wet_lap`.

An excluded lap is one on which any car of the race is under SC, VSC or a
red flag, or on wet tyres / in rain. Stops on laps 1-2 (damage, the
`pit_data.EARLY_STOP_MAX_LAP` rule) never start an attempt. Every lap of an
attempt's window must not be excluded; the window is given per statistic.

Run: python -m src.reaction_stats (2023-24 data vs Monza 2023 / 2024 simulations).
"""

import numpy as np
import pandas as pd

from src.pit_data import EARLY_STOP_MAX_LAP, LAPS_PATH


LAP_COLUMNS = [
    "driver", "lap_number", "position", "car_ahead", "gap_ahead", "car_behind", "gap_behind",
    "pitted_this_lap", "track_status", "wet_lap",
]
EXCLUDED_STATUS = ("sc", "vsc", "red")
COVER_MAX_GAP_S = 3.0
# laps after the first stop in which the answer counts
COVER_LAPS = (1, 2)
PIT_CYCLE_LAPS = (1, 2, 3)
# gap bins [low, high) in seconds at the start of the first car's in-lap
GAP_BINS = [0.0, 1.0, 2.0, 3.0, 5.0]
GAP_BIN_LABELS = ["0-1", "1-2", "2-3", "3-5"]
SIM_RACE_NAMES = ("monza_2024", "monza_2023")
SIM_RACES = 100
SEED = 0


def race_keys(laps):
    return ["season", "round"] if {"season", "round"} <= set(laps.columns) else ["race"]


class RaceIndex:
    # lookups over one dataset: rows by (race, driver, lap), stop laps by
    # (race, driver), excluded laps by (race, lap)
    def __init__(self, laps):
        laps = laps.reset_index(drop=True)
        race = laps.groupby(race_keys(laps), sort=False).ngroup().to_numpy()
        drivers, lap_numbers = laps["driver"].to_numpy(), laps["lap_number"].astype(int).to_numpy()
        values = zip(laps["car_ahead"], laps["gap_ahead"], laps["car_behind"], laps["gap_behind"], laps["position"])
        self.rows = {(r, d, n): v for r, d, n, v in zip(race, drivers, lap_numbers, values)}
        pitted = laps["pitted_this_lap"].fillna(False).astype(bool).to_numpy()
        self.stops = {}
        for r, d, n in zip(race[pitted], drivers[pitted], lap_numbers[pitted]):
            self.stops.setdefault((r, d), []).append(n)
        for key in self.stops:
            self.stops[key].sort()
        bad = laps["track_status"].astype(str).str.lower().isin(EXCLUDED_STATUS).to_numpy()
        bad |= laps["wet_lap"].fillna(False).astype(bool).to_numpy()
        self.excluded = set(zip(race[bad], lap_numbers[bad]))

    def stop_events(self):
        # (race, driver, lap) of every stop that can start an attempt
        for (r, d), stop_laps in self.stops.items():
            for n in stop_laps:
                if n > EARLY_STOP_MAX_LAP:
                    yield r, d, n

    def stopped(self, r, driver, first, last):
        return any(first <= n <= last for n in self.stops.get((r, driver), ()))

    def next_stop(self, r, driver, after):
        return next((n for n in self.stops.get((r, driver), ()) if n > after), None)

    def clear(self, r, first, last):
        return all((r, n) not in self.excluded for n in range(first, last + 1))

    def position(self, r, driver, lap):
        row = self.rows.get((r, driver, lap))
        return row[4] if row is not None and pd.notna(row[4]) else None


def gap_label(gap):
    if pd.isna(gap) or gap < GAP_BINS[0] or gap >= GAP_BINS[-1]:
        return None
    return GAP_BIN_LABELS[int(np.searchsorted(GAP_BINS, gap, side="right")) - 1]


def cover_gap_label(gap, max_gap_s):
    # GAP_BINS label, with a gap of exactly max_gap_s in the last bin it closes
    shown = [label for label, low in zip(GAP_BIN_LABELS, GAP_BINS) if low < max_gap_s]
    label = gap_label(gap)
    return label if label in shown else (shown[-1] if shown else None)


def cover_events(laps, max_gap_s=COVER_MAX_GAP_S, behind_stopped=True):
    """One row per cover opportunity (or base-rate pair), column `covered`.

    Opportunity: car C stops at the end of lap L (L > 2) while the car D
    directly ahead of it at the start of lap L is within `max_gap_s` (same
    lap, race gap). D must not have stopped on laps L-2 to L (then C is the
    one reacting, or both stopped together) and must still be running on
    lap L+2. Laps L to L+2 must not be excluded. Covered: D stops at the end
    of lap L+1 or L+2.

    behind_stopped=False gives the base-rate pairs instead: the same pairs,
    gap and window where C did NOT stop at the end of lap L; `covered` then
    says D stopped on L+1 or L+2 anyway.
    """
    index = RaceIndex(laps)
    if behind_stopped:
        candidates = index.stop_events()
    else:
        candidates = ((r, d, n) for r, d, n in index.rows
                      if n > EARLY_STOP_MAX_LAP and not index.stopped(r, d, n, n))
    rows = []
    for r, car, lap in candidates:
        ahead, gap = index.rows[(r, car, lap)][:2]
        if pd.isna(ahead) or pd.isna(gap) or not 0.0 <= gap <= max_gap_s:
            continue
        if index.stopped(r, ahead, lap - 2, lap) or (r, ahead, lap + COVER_LAPS[-1]) not in index.rows:
            continue
        if not index.clear(r, lap, lap + COVER_LAPS[-1]):
            continue
        covered = index.stopped(r, ahead, lap + COVER_LAPS[0], lap + COVER_LAPS[-1])
        rows.append({"race": r, "driver": car, "lap": lap, "car_ahead": ahead, "gap": gap,
                     "gap_bin": cover_gap_label(gap, max_gap_s), "covered": covered})
    return pd.DataFrame(rows, columns=["race", "driver", "lap", "car_ahead", "gap", "gap_bin", "covered"])


def share(events):
    return float(events["covered"].mean()) if len(events) else float("nan")


def cover_rate(laps, max_gap_s=COVER_MAX_GAP_S):
    """Share of cover opportunities (see `cover_events`) that the car ahead
    answered with a stop 1-2 laps later; NaN without opportunities."""
    return share(cover_events(laps, max_gap_s))


def cover_base_rate(laps, max_gap_s=COVER_MAX_GAP_S):
    """Baseline of `cover_rate`: over the same pairs and window where the car
    behind did NOT stop at the end of lap L, the share in which the car ahead
    stopped on lap L+1 or L+2 anyway; NaN without pairs."""
    return share(cover_events(laps, max_gap_s, behind_stopped=False))


def cover_by_gap(laps, max_gap_s=COVER_MAX_GAP_S):
    """Cover rate and its base rate by gap bin (bins below max_gap_s, plus
    "all"): attempts, successes, rate, base_pairs, base_stops, base_rate."""
    events = cover_events(laps, max_gap_s)
    base = cover_events(laps, max_gap_s, behind_stopped=False)
    labels = [label for label, low in zip(GAP_BIN_LABELS, GAP_BINS) if low < max_gap_s] + ["all"]
    rows = []
    for label in labels:
        chosen = events if label == "all" else events[events["gap_bin"] == label]
        chosen_base = base if label == "all" else base[base["gap_bin"] == label]
        rows.append({"gap_bin": label, "attempts": len(chosen), "successes": int(chosen["covered"].sum()),
                     "rate": share(chosen), "base_pairs": len(chosen_base),
                     "base_stops": int(chosen_base["covered"].sum()), "base_rate": share(chosen_base)})
    return pd.DataFrame(rows)


def pit_cycle_events(laps, first_is_behind):
    # first_is_behind: the car behind stops first (undercut) or the car ahead
    # does (overcut); the attacker is always the car behind at the start of L
    index = RaceIndex(laps)
    rows = []
    for r, first, lap in index.stop_events():
        ahead, gap_ahead, behind, gap_behind, _ = index.rows[(r, first, lap)]
        other, gap = (ahead, gap_ahead) if first_is_behind else (behind, gap_behind)
        label = gap_label(gap)
        if pd.isna(other) or label is None:
            continue
        # the other car's first stop from lap L on must come 1-3 laps later
        second = index.next_stop(r, other, lap - 1)
        if second is None or not lap + PIT_CYCLE_LAPS[0] <= second <= lap + PIT_CYCLE_LAPS[-1]:
            continue
        if index.stopped(r, first, lap + 1, second) or not index.clear(r, lap, second + 1):
            continue
        attacker, defender = (first, other) if first_is_behind else (other, first)
        attacker_position = index.position(r, attacker, second + 1)
        defender_position = index.position(r, defender, second + 1)
        if attacker_position is None or defender_position is None:
            continue
        rows.append({"race": r, "attacker": attacker, "defender": defender, "lap": lap, "second_stop": second,
                     "gap": gap, "gap_bin": label, "success": attacker_position < defender_position})
    columns = ["race", "attacker", "defender", "lap", "second_stop", "gap", "gap_bin", "success"]
    return pd.DataFrame(rows, columns=columns)


def by_gap_bin(events):
    rows = []
    for label in GAP_BIN_LABELS + ["all"]:
        chosen = events if label == "all" else events[events["gap_bin"] == label]
        attempts, successes = len(chosen), int(chosen["success"].sum())
        rows.append({"gap_bin": label, "attempts": attempts, "successes": successes,
                     "rate": successes / attempts if attempts else float("nan")})
    return pd.DataFrame(rows)


def undercut_success(laps):
    """Undercut attempts and successes by gap bin (plus an "all" row).

    Attempt: car A stops at the end of lap L (L > 2) while the car B directly
    ahead of it at the start of lap L (same lap, race gap in a GAP_BINS bin)
    makes its next stop 1-3 laps later, at the end of lap S; B did not stop
    on lap L and A does not stop again before S. Laps L to S+1 must not be
    excluded, and both cars must be running on lap S+1. Success: A is ahead
    of B at the end of lap S+1 (both out-laps done).
    """
    return by_gap_bin(pit_cycle_events(laps, first_is_behind=True))


def overcut_success(laps):
    """Overcut attempts and successes by gap bin (plus an "all" row).

    The mirror of `undercut_success`: the car B ahead stops first at the end
    of lap L (L > 2), the car A directly behind it at the start of lap L
    (same lap, gap in a bin) stays out and makes its next stop 1-3 laps
    later (lap S); B does not stop again before S. Same exclusions. Success:
    A, the car that stayed out, is ahead at the end of lap S+1.
    """
    return by_gap_bin(pit_cycle_events(laps, first_is_behind=False))


def sim_to_laps(result):
    """A simulated race (`race_simulator.SimulatedRace`: snapshots and pit
    log) in the layout above. Lap L's neighbours and gaps are the running
    cars' order and intervals in the snapshot of lap L-1, as
    `race_simulator.start_of_lap_order` gives them (race gaps, so lapped cars
    are a lap away); position, track status and the stop flag are lap L's
    (snapshot and pit log). `race` is the scenario id; no lap is wet.
    """
    snapshots = result.snapshots
    rows = []
    for lap, current in snapshots.groupby("lap", sort=True):
        previous = snapshots[(snapshots["lap"] == lap - 1) & (snapshots["status"] == "RUNNING")]
        previous = previous.sort_values("position")
        drove = previous["driver"].tolist() if lap > 1 else current.sort_values("position")["driver"].tolist()
        gaps = previous["interval_to_ahead"].tolist()
        end = current.set_index("driver")
        for index, driver in enumerate(drove):
            has_ahead, has_behind = lap > 1 and index > 0, lap > 1 and index + 1 < len(drove)
            retired = end.at[driver, "status"] == "RETIRED"
            rows.append({
                "race": end.at[driver, "scenario_id"],
                "driver": driver,
                "lap_number": int(lap),
                "position": np.nan if retired else end.at[driver, "position"],
                "car_ahead": drove[index - 1] if has_ahead else None,
                "gap_ahead": gaps[index] if has_ahead else np.nan,
                "car_behind": drove[index + 1] if has_behind else None,
                "gap_behind": gaps[index + 1] if has_behind else np.nan,
                "track_status": str(end.at[driver, "track_status"]).lower(),
            })
    laps = pd.DataFrame(rows)
    pit_log = result.pit_log
    stops = set(zip(pit_log["driver"], pit_log["lap"])) if len(pit_log) else set()
    laps["pitted_this_lap"] = [(d, n) in stops for d, n in zip(laps["driver"], laps["lap_number"])]
    laps["wet_lap"] = False
    return laps


def reaction_table(data_laps, sim_laps):
    """Cover rate with its base rate, and undercut / overcut success, by gap
    bin, data and simulation side by side: one row per statistic with
    attempts, successes and rate of each ("cover base": pairs, stops of the
    car ahead anyway, base rate)."""
    def stats(laps):
        rows = []
        for row in cover_by_gap(laps).itertuples(index=False):
            suffix = "" if row.gap_bin == "all" else f" {row.gap_bin}"
            rows.append({"statistic": f"cover{suffix}", "attempts": row.attempts,
                         "successes": row.successes, "rate": row.rate})
            rows.append({"statistic": f"cover base{suffix}", "attempts": row.base_pairs,
                         "successes": row.base_stops, "rate": row.base_rate})
        for name, table in (("undercut", undercut_success(laps)), ("overcut", overcut_success(laps))):
            for row in table.itertuples(index=False):
                rows.append({"statistic": f"{name} {row.gap_bin}", "attempts": row.attempts,
                             "successes": row.successes, "rate": row.rate})
        return pd.DataFrame(rows).set_index("statistic")

    data, sim = stats(data_laps), stats(sim_laps)
    return pd.concat([data.add_prefix("data_"), sim.add_prefix("sim_")], axis=1).reset_index()


def simulated_laps(race_name, n_races=SIM_RACES, seed=SEED):
    # n seeded races of a backtest race (SC/VSC periods sampled), every car on the pit model
    from src.backtest import RACES, load_race
    from src.race_simulator import build_setup, simulate_race

    laps, results = load_race(race_name)
    setup = build_setup(RACES[race_name]["circuit"], laps, results)
    return pd.concat([
        sim_to_laps(simulate_race(setup, np.random.default_rng(seed + run), scenario_id=f"{race_name}_{run}"))
        for run in range(n_races)
    ], ignore_index=True)


def main():
    data = pd.read_csv(LAPS_PATH)
    data = data[data["season"].isin([2023, 2024])]
    print(f"Data: {data.groupby(['season', 'round']).ngroups} races of 2023-24, "
          f"cover within {COVER_MAX_GAP_S} s")
    pd.set_option("display.width", 160)
    for race_name in SIM_RACE_NAMES:
        sim = simulated_laps(race_name)
        print(f"\nData vs {race_name} ({SIM_RACES} simulated races, pit model for every car)")
        print(reaction_table(data, sim).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
