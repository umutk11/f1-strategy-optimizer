"""The simulator against the real Monza 2024 race (src.realism scorecard).

A failing in-tolerance check means a change made the simulator less like the
real race. The known gaps are strict xfails: when one comes inside its
tolerance the test fails as XPASS, so the gap can be moved to the checks.
Each row is the mean over the scorecard's seeds (src.realism.SEEDS), so one
seed's noise does not decide a row near its tolerance.
"""

import numpy as np
import pandas as pd
import pytest

from src.realism import (
    CHECKS, SC_CHECKS, SEEDS, Check, lap_metrics, lap_table, map_seeds, real_lap_table, rows_of, sc_scorecard,
    scorecard,
)


@pytest.fixture(scope="module")
def card():
    return scorecard()


@pytest.mark.parametrize("metric", [c.metric for c in CHECKS if not c.known_gap])
def test_simulator_matches_the_real_race(card, metric):
    row = card.loc[metric]
    assert row["ok"], f"{metric}: sim {row['sim']:.2f} vs real {row['real']:.2f} (tolerance {row['tolerance']})"


@pytest.mark.parametrize("metric", [
    pytest.param(c.metric, marks=pytest.mark.xfail(strict=True, reason="known gap, README Known limitations"))
    for c in CHECKS if c.known_gap
])
def test_known_gaps_are_still_outside_their_tolerance(card, metric):
    assert card.loc[metric, "ok"]


@pytest.fixture(scope="module")
def sc_card():
    return sc_scorecard()


@pytest.mark.parametrize("metric", [c.metric for c in SC_CHECKS])
def test_sc_and_vsc_stops_match_the_real_races(sc_card, metric):
    row = sc_card.loc[metric]
    assert row["ok"], f"{metric}: sim {row['sim']:.2f} vs real {row['real']:.2f} (tolerance {row['tolerance']})"


def test_scorecard_compares_every_check_once(card):
    assert list(card.index) == [c.metric for c in CHECKS]
    assert card[["real", "sim", "seed sd"]].notna().all().all()
    assert len(SEEDS) > 1 and (card["seed sd"] > 0).any()


def test_rows_score_the_mean_over_the_seeds_with_the_single_seed_tolerance():
    card = rows_of((Check("x", 1.0),), [{"x": 0.5}, {"x": 1.9}], {"x": 0.0})
    row = card.loc["x"]
    assert row["sim"] == pytest.approx(1.2)
    assert row["seed sd"] == pytest.approx(np.std([0.5, 1.9], ddof=1))
    assert not row["ok"] and row["tolerance"] == 1.0
    assert rows_of((Check("x", 1.0),), [{"x": 0.5}], {"x": 0.0}).loc["x", "seed sd"] == 0.0


def test_map_seeds_keeps_the_seed_order_with_any_number_of_processes():
    assert map_seeds(pow, [1, 2, 3], 2, workers=2) == map_seeds(pow, [1, 2, 3], 2, workers=1) == [2, 4, 8]


def snapshots(rows):
    columns = ["scenario_id", "driver", "lap", "total_time", "status", "compound", "track_status",
               "pit_in", "pit_out"]
    return pd.DataFrame(rows, columns=columns)


def test_lap_table_drops_retired_cars_and_the_lapped_cars_repeated_flag_row():
    table = lap_table(snapshots([
        ("s", "AAA", 1, 90.0, "RUNNING", "MEDIUM", "GREEN", False, False),
        ("s", "AAA", 2, 175.0, "FINISHED", "MEDIUM", "GREEN", False, False),
        # lapped: took the flag on lap 1, its lap-2 row repeats the time
        ("s", "BBB", 1, 95.0, "FINISHED", "MEDIUM", "GREEN", False, False),
        ("s", "BBB", 2, 95.0, "FINISHED", "MEDIUM", "GREEN", False, False),
        ("s", "CCC", 1, 92.0, "RUNNING", "HARD", "GREEN", False, False),
        ("s", "CCC", 2, 92.0, "RETIRED", "HARD", "GREEN", False, False),
    ]))
    assert sorted(zip(table["driver"], table["lap"], table["lap_time"])) == [
        ("AAA", 1, 90.0), ("AAA", 2, 85.0), ("CCC", 1, 92.0)]


def test_lap_metrics_keep_pit_and_neutralised_laps_out_of_the_clean_laps():
    table = pd.DataFrame({
        "driver": "AAA", "scenario_id": "s", "lap": [1, 2, 3, 4, 5],
        "lap_time": [92.0, 85.0, 120.0, 90.0, 105.0], "compound": "HARD",
        "green": [True, True, False, True, True],
        "pit_in": [False, False, False, True, False], "pit_out": [False, False, False, False, True],
    })
    metrics = lap_metrics(table)
    assert metrics["green lap median, s"] == 85.0
    assert metrics["lap 1 median, s"] == 92.0
    assert metrics["in-lap median, s"] == 90.0
    assert metrics["out-lap median, s"] == 105.0
    assert np.isnan(metrics["MEDIUM lap median, s"])


def test_real_lap_table_reads_the_processed_laps():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA"], "LapNumber": [1, 2], "LapTimeSeconds": [92.0, np.nan], "Compound": "HARD",
        "IsSafetyCarLap": [False, False], "IsPitInLap": [False, True], "IsPitOutLap": [False, False],
    })
    table = real_lap_table(laps)
    assert table["lap_time"].tolist() == [92.0]
    assert table["green"].all()


def test_geometric_traffic_rows_are_informational_only(card):
    # V10 §2-3 counts sit beside the checks: no tolerance, never scored
    from src.realism import GEOMETRY_METRICS
    info = card.attrs["info"]
    assert list(info.index) == list(GEOMETRY_METRICS.values())
    assert info[["real", "sim", "seed sd"]].notna().all().all()
    assert not set(info.index) & set(card.index)
