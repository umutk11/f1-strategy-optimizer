import numpy as np
import pandas as pd

from src import traffic_geometry as tg


def _laps(n_laps=6, overrides=None):
    # A leads, B follows A, C follows B; B's expected lap is 0.5 s faster than
    # A's, C's 0.2 s slower than B's
    rows = []
    for lap in range(1, n_laps + 1):
        for pos, (d, ahead, gap, exp) in enumerate(
                [("A", None, np.nan, 90.0), ("B", "A", 0.8, 89.5), ("C", "B", 2.0, 89.7)], start=1):
            rows.append(dict(
                season=2024, round=16, driver=d, lap_number=lap, team=d, compound="MEDIUM",
                tyre_life=lap, expected_lap_s=exp, lap_time_s=exp, position=pos, pit_in_raw=False,
                pit_out_lap=False, wet_lap=False, track_status="green", car_ahead=ahead, gap_ahead=gap))
    laps = pd.DataFrame(rows)
    for (d, lap), cols in (overrides or {}).items():
        m = laps["driver"].eq(d) & laps["lap_number"].eq(lap)
        for c, v in cols.items():
            laps.loc[m, c] = v
    return laps


def test_geometric_pairs_drop_lap_one_and_keep_close_pairs():
    g = tg.geometric_pairs(_laps())
    assert set(g["lap_number"]) == {2, 3, 4, 5, 6}
    assert len(g) == 10  # B and C on laps 2-6
    assert g["race_id"].unique().tolist() == ["2024-16"]
    b = g[g["driver"].eq("B")]
    assert np.allclose(b["pace_advantage_s"], 0.5)


def test_geometric_pairs_filters_gap_status_and_pit_laps():
    laps = _laps(overrides={
        ("C", 3): {"gap_ahead": 3.5},           # too far
        ("A", 4): {"pit_in_raw": True},         # the car ahead pits: B's row goes
        ("B", 5): {"track_status": "yellow"},  # not green
        ("C", 6): {"expected_lap_s": np.nan},   # unknown pace is kept
    })
    g = tg.geometric_pairs(laps)
    keys = set(zip(g["driver"], g["lap_number"]))
    assert ("C", 3) not in keys
    assert ("B", 4) not in keys and ("C", 4) in keys
    assert ("B", 5) not in keys
    assert ("C", 6) in keys


def test_restart_lap_is_dropped():
    laps = _laps()
    laps.loc[laps["lap_number"].eq(3), "track_status"] = "sc"
    g = tg.geometric_pairs(laps)
    # lap 3 neutral, lap 4 is the restart lap (racing index 1)
    assert set(g["lap_number"]) == {2, 5, 6}


def test_laps_since_out_lap_counts_laps_not_tyre_life():
    laps = _laps(overrides={("C", 2): {"pit_out_lap": True, "tyre_life": 5}})
    s = tg.laps_since_out_lap(laps)
    c = laps.assign(s=s)[laps["driver"].eq("C")].set_index("lap_number")["s"]
    assert np.isnan(c[1])
    assert c[2] == 0 and c[3] == 1 and c[6] == 4
    assert laps.assign(s=s)[laps["driver"].eq("A")]["s"].isna().all()

    g = tg.geometric_pairs(laps)
    post = tg.post_stop_pairs(g)
    assert set(post["driver"]) == {"C"}
    assert set(post["lap_number"]) == {3, 4, 5, 6}


def test_car_summary_and_race_summary():
    laps = _laps(overrides={("C", 5): {"position": 2}, ("B", 5): {"position": 3}})
    g = tg.geometric_pairs(laps)
    s = tg.car_summary(g).set_index("driver")
    assert s.loc["B", "geometric_laps"] == 5
    assert s.loc["B", "close_laps"] == 5           # 0.8 s behind A
    assert s.loc["B", "faster_follower_laps"] == 5  # 0.5 s/lap faster
    assert s.loc["C", "close_laps"] == 0
    assert s.loc["C", "faster_follower_laps"] == 0  # 0.2 s/lap slower than B
    assert s.loc["C", "passes"] == 1

    r = tg.race_summary(g, cars_per_race=3)
    assert r["races"] == 1
    assert r["close_laps_per_car"] == 5 / 3
    assert r["faster_follower_laps_per_car"] == 5 / 3
    assert r["passes_per_race"] == 1
