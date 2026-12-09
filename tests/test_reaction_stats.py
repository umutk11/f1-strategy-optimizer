import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.race_simulator import build_setup, simulate_race
from src.reaction_stats import (
    GAP_BIN_LABELS,
    LAP_COLUMNS,
    cover_base_rate,
    cover_by_gap,
    cover_events,
    cover_rate,
    overcut_success,
    reaction_table,
    sim_to_laps,
    undercut_success,
)

LAP_S = 80.0


def hand_race(lap_times, offsets, stops, status=None, wet=()):
    # A race in the pit dataset's layout: each car starts lap N at its offset
    # plus its earlier lap times; neighbours and gaps from the start-of-lap
    # order (lap 1 starts from the grid, so no gaps), position from the end
    # of the lap. stops: {(driver, lap)}; status: {lap: "sc" / "vsc" / ...}
    status = status or {}
    rows = []
    for driver, times in lap_times.items():
        start = offsets[driver]
        for lap, lap_time in enumerate(times, start=1):
            rows.append({"driver": driver, "lap_number": lap, "start": start, "end": start + lap_time})
            start += lap_time
    laps = pd.DataFrame(rows)
    laps = laps.sort_values(["lap_number", "start"]).reset_index(drop=True)
    by_lap = laps.groupby("lap_number")
    lap_one = laps["lap_number"].eq(1)
    laps["car_ahead"] = by_lap["driver"].shift(1).mask(lap_one)
    laps["car_behind"] = by_lap["driver"].shift(-1).mask(lap_one)
    laps["gap_ahead"] = by_lap["start"].diff().mask(lap_one)
    laps["gap_behind"] = (-by_lap["start"].diff(-1)).mask(lap_one)
    laps["position"] = by_lap["end"].rank(method="first")
    laps["pitted_this_lap"] = [(d, n) in stops for d, n in zip(laps["driver"], laps["lap_number"])]
    laps["track_status"] = laps["lap_number"].map(status).fillna("green")
    laps["wet_lap"] = laps["lap_number"].isin(wet)
    laps["season"], laps["round"] = 2024, 1
    return laps.drop(columns=["start", "end"])


def undercut_race(fresh_lap=77.0, offset=0.8, status=None, wet=()):
    # A starts lap 3 `offset` s behind B and stops first (lap 3), B stops on
    # lap 4; each stop costs 10 s on the in-lap and 10 s on the out-lap
    a = [LAP_S, LAP_S, LAP_S + 10, LAP_S + 10] + [fresh_lap] * 4
    b = [LAP_S, LAP_S, LAP_S, LAP_S + 10, LAP_S + 10] + [fresh_lap] * 3
    return hand_race({"A": a, "B": b}, {"A": offset, "B": 0.0}, {("A", 3), ("B", 4)}, status, wet)


def bin_row(table, label):
    return table.set_index("gap_bin").loc[label]


def test_undercut_that_swaps_positions_is_a_success():
    table = undercut_success(undercut_race())
    row = bin_row(table, "0-1")
    assert (row["attempts"], row["successes"], row["rate"]) == (1, 1, 1.0)
    assert bin_row(table, "all")["attempts"] == 1
    assert table["attempts"].sum() == 2  # the bin and the "all" row
    assert list(table["gap_bin"]) == GAP_BIN_LABELS + ["all"]


def test_undercut_without_a_swap_is_a_failure():
    row = bin_row(undercut_success(undercut_race(fresh_lap=LAP_S)), "0-1")
    assert (row["attempts"], row["successes"], row["rate"]) == (1, 0, 0.0)


def test_gap_sets_the_bin():
    table = undercut_success(undercut_race(offset=2.5))
    assert bin_row(table, "2-3")["attempts"] == 1
    assert bin_row(table, "0-1")["attempts"] == 0
    assert math.isnan(bin_row(table, "0-1")["rate"])


def test_sc_and_wet_laps_are_excluded():
    assert bin_row(undercut_success(undercut_race(status={3: "sc"})), "all")["attempts"] == 0
    assert bin_row(undercut_success(undercut_race(status={4: "vsc"})), "all")["attempts"] == 0
    assert bin_row(undercut_success(undercut_race(status={5: "red"})), "all")["attempts"] == 0
    assert bin_row(undercut_success(undercut_race(wet=(3,))), "all")["attempts"] == 0
    # a local yellow is a racing lap
    assert bin_row(undercut_success(undercut_race(status={3: "yellow"})), "all")["attempts"] == 1


def test_overcut_by_staying_out_is_a_success():
    # B (ahead) stops first on lap 3 with no fresh-tyre gain, A stays out
    # one lap on a quick old set and comes out ahead
    b = [LAP_S, LAP_S, LAP_S + 10, LAP_S + 10] + [LAP_S] * 4
    a = [LAP_S, LAP_S, LAP_S - 1, LAP_S + 10, LAP_S + 10] + [LAP_S - 1] * 3
    laps = hand_race({"A": a, "B": b}, {"A": 0.8, "B": 0.0}, {("B", 3), ("A", 4)})
    row = bin_row(overcut_success(laps), "0-1")
    assert (row["attempts"], row["successes"]) == (1, 1)
    # the same race holds no undercut attempt: the car behind stopped second
    assert bin_row(undercut_success(laps), "all")["attempts"] == 0


def cover_race(gap, covered=True):
    # C starts lap 3 `gap` s behind D and stops; D stops on lap 4 (or never)
    stops = {("C", 3)} | ({("D", 4)} if covered else set())
    times = {"C": [LAP_S] * 8, "D": [LAP_S] * 8}
    return hand_race(times, {"C": gap, "D": 0.0}, stops)


def test_answered_stop_within_the_gap_is_a_cover():
    assert cover_rate(cover_race(2.0)) == 1.0
    assert cover_rate(cover_race(2.0, covered=False)) == 0.0


def test_stop_with_no_car_within_max_gap_behind_is_not_a_cover():
    assert math.isnan(cover_rate(cover_race(4.0)))
    assert cover_rate(cover_race(4.0), max_gap_s=5.0) == 1.0


def test_cover_base_rate_counts_pairs_where_the_car_behind_stayed_out():
    # C runs 2 s behind D for 8 laps and never stops; D stops on lap 5.
    # D's stop rules out laps 5-7 (D stopped on L-2..L) and lap 8 has no
    # L+2, so the base pairs are laps 3 and 4, and D stops 1-2 laps after both
    times = {"C": [LAP_S] * 8, "D": [LAP_S] * 8}
    laps = hand_race(times, {"C": 2.0, "D": 0.0}, {("D", 5)})
    assert math.isnan(cover_rate(laps))
    events = cover_events(laps, behind_stopped=False)
    assert sorted(events["lap"]) == [3, 4]
    assert cover_base_rate(laps) == 1.0
    # nobody stops: pairs on laps 3-6, none followed by a stop of D
    laps = hand_race(times, {"C": 2.0, "D": 0.0}, set())
    assert len(cover_events(laps, behind_stopped=False)) == 4
    assert cover_base_rate(laps) == 0.0
    # a stop by the car behind is an attempt, not a base pair
    laps = hand_race(times, {"C": 2.0, "D": 0.0}, {("C", 3), ("D", 4)})
    assert cover_rate(laps) == 1.0
    assert 3 not in set(cover_events(laps, behind_stopped=False)["lap"])
    # out of the gap: no base pairs
    assert math.isnan(cover_base_rate(hand_race(times, {"C": 4.0, "D": 0.0}, {("D", 5)})))


def test_cover_by_gap_bins_the_attempts_and_the_base():
    table = cover_by_gap(cover_race(2.0)).set_index("gap_bin")
    assert list(table.index) == ["0-1", "1-2", "2-3", "all"]
    assert (table.loc["2-3", "attempts"], table.loc["2-3", "successes"]) == (1, 1)
    assert table.loc["all", "attempts"] == 1
    assert table.loc["0-1", "attempts"] == 0
    # a gap of exactly max_gap_s sits in the last bin
    assert cover_by_gap(cover_race(3.0)).set_index("gap_bin").loc["2-3", "attempts"] == 1


def test_lapped_cars_are_not_neighbours():
    # C is a lap down: 1 s behind D on the road, but it starts each lap 81 s
    # after D, so its stop is not one D has to cover
    assert math.isnan(cover_rate(cover_race(LAP_S + 1.0)))
    laps = undercut_race(offset=LAP_S + 0.8)
    assert bin_row(undercut_success(laps), "all")["attempts"] == 0


def fake_result():
    # two cars, four laps: B leads lap 1, A passes on lap 2 and stops at the
    # end of lap 2; A retires at the end of lap 4 is not modelled here
    rows = []
    order = {1: ["B", "A"], 2: ["A", "B"], 3: ["B", "A"], 4: ["B", "A"]}
    interval = {1: 0.5, 2: 1.2, 3: 15.0, 4: 14.0}
    for lap, drivers in order.items():
        for position, driver in enumerate(drivers, start=1):
            rows.append({"scenario_id": "s1", "lap": lap, "driver": driver, "position": position,
                         "interval_to_ahead": 0.0 if position == 1 else interval[lap], "laps_down": 0,
                         "status": "RUNNING", "track_status": "SC" if lap == 3 else "GREEN"})
    pit_log = pd.DataFrame([{"lap": 2, "driver": "A", "old_compound": "MEDIUM", "new_compound": "HARD"}])
    return SimpleNamespace(snapshots=pd.DataFrame(rows), pit_log=pit_log)


def test_sim_to_laps_uses_the_start_of_lap_order():
    laps = sim_to_laps(fake_result())
    assert set(LAP_COLUMNS) <= set(laps.columns)
    laps = laps.set_index(["driver", "lap_number"])
    # lap 1 starts from the grid: no neighbours
    assert laps.loc[("A", 1), ["car_ahead", "car_behind"]].isna().all()
    # lap 2 starts in the order after lap 1: B ahead of A by 0.5 s
    assert laps.loc[("A", 2), "car_ahead"] == "B"
    assert laps.loc[("A", 2), "gap_ahead"] == 0.5
    assert laps.loc[("B", 2), "car_behind"] == "A"
    assert laps.loc[("B", 2), "gap_behind"] == 0.5
    assert pd.isna(laps.loc[("B", 2), "car_ahead"])
    # position at the end of the lap, stop flag from the pit log
    assert laps.loc[("A", 2), "position"] == 1
    assert bool(laps.loc[("A", 2), "pitted_this_lap"])
    assert laps["pitted_this_lap"].sum() == 1
    assert laps.loc[("A", 3), "track_status"] == "sc"
    assert not laps["wet_lap"].any()


@pytest.fixture(scope="module")
def simulated_laps():
    setup = build_setup("monza")
    results = [simulate_race(setup, np.random.default_rng(seed), scenario_id=f"r{seed}") for seed in range(3)]
    return results, pd.concat([sim_to_laps(result) for result in results], ignore_index=True)


def test_statistics_run_on_simulated_races(simulated_laps):
    results, laps = simulated_laps
    assert laps["pitted_this_lap"].sum() == sum(len(result.pit_log) for result in results)
    assert laps.groupby("race").ngroups == 3
    for table in (undercut_success(laps), overcut_success(laps)):
        assert (table["successes"] <= table["attempts"]).all()
    rate = cover_rate(laps)
    assert math.isnan(rate) or 0.0 <= rate <= 1.0


def test_reaction_table_puts_data_and_simulation_side_by_side():
    data = undercut_race()
    sim = undercut_race(fresh_lap=LAP_S)
    table = reaction_table(data, sim).set_index("statistic")
    assert {"data_attempts", "data_successes", "data_rate", "sim_attempts", "sim_successes", "sim_rate"} \
        <= set(table.columns)
    assert table.loc["undercut 0-1", "data_rate"] == 1.0
    assert table.loc["undercut 0-1", "sim_rate"] == 0.0
    assert "cover" in table.index
    assert {"cover base", "cover 0-1", "cover base 2-3"} <= set(table.index)
    assert "overcut all" in table.index
