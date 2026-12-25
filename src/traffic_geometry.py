"""Geometric (coverage-matched) traffic counts, as in realism_gaps.md V10 §2-3.

The battle rows of overtake_data.extract_battles drop pairs whose expected
pace is unknown or that hold an incident lap. Those filters cover 78% of the
real close pairs and 91% of the simulated ones, so counts on battle rows do
not compare like with like. These functions count on the lap geometry only:
the gap to the car directly ahead on the same lap count at the timing line,
both cars green, no in/out laps, no lap 1 or restart lap.
"""
import numpy as np

from src.overtake_data import RACE_KEYS, battle_candidates

GEOMETRIC_GAP_S = 3.0
CLOSE_GAP_S = 1.0
FASTER_FOLLOWER_S = (0.3, 1.0)
POST_STOP_LAPS = (1, 5)


def laps_since_out_lap(laps):
    # 0 on an out-lap, 1 on the next lap, ...; NaN before the first stop.
    # Counted by laps, not tyre life: a stop onto a used set has tyre life > 2
    # on its first racing lap in the real data (V10 §2).
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"])
    out = laps["pit_out_lap"].astype(bool)
    keys = [laps[k] for k in RACE_KEYS + ["driver"]]
    out_lap = laps["lap_number"].where(out).groupby(keys).ffill()
    return (laps["lap_number"] - out_lap).reindex(laps.index)


def geometric_pairs(laps, max_gap=GEOMETRIC_GAP_S):
    # one row per follower lap within max_gap of the car ahead on the same lap
    # count; expected pace and incidents are not filtered (that is the point)
    laps = laps.assign(laps_since_out=laps_since_out_lap(laps))
    p = battle_candidates(laps)
    flag = lambda c: p[c].fillna(False).astype(bool)
    keep = (
        p["gap_ahead"].lt(max_gap)
        & p["racing_lap_index"].gt(1)
        & p["track_status"].eq("green") & p["opponent_track_status"].eq("green")
        & ~(flag("pit_in_raw") | flag("pit_out_lap") | flag("opponent_pit_in_raw") | flag("opponent_pit_out_lap"))
        & ~(flag("wet_lap") | flag("opponent_wet_lap"))
        & p["lap_time_s"].notna() & p["opponent_lap_time_s"].notna()
        & p["position"].notna() & p["opponent_position"].notna()
    )
    g = p[keep].copy()
    g["race_id"] = g["season"].astype(str) + "-" + g["round"].astype(str).str.zfill(2)
    # positive = the follower's expected lap is faster than the car ahead's
    g["pace_advantage_s"] = g["opponent_expected_lap_s"] - g["expected_lap_s"]
    g["passed"] = g["position"] < g["opponent_position"]
    return g.reset_index(drop=True)


def post_stop_pairs(pairs, laps=POST_STOP_LAPS):
    # rows on laps 1..5 after the follower's out-lap
    lo, hi = laps
    return pairs[pairs["laps_since_out"].between(lo, hi)]


def faster_follower(pairs, band=FASTER_FOLLOWER_S):
    return pairs["pace_advantage_s"].between(*band)


def car_summary(pairs, close_gap=CLOSE_GAP_S, band=FASTER_FOLLOWER_S):
    # per car with a geometric row: laps within close_gap of the car ahead, and
    # laps within the geometric gap with the follower band s/lap faster
    s = pairs.assign(
        close=pairs["gap_ahead"].lt(close_gap),
        ff=faster_follower(pairs, band),
    ).groupby(["race_id", "driver"]).agg(
        geometric_laps=("gap_ahead", "size"),
        close_laps=("close", "sum"),
        faster_follower_laps=("ff", "sum"),
        passes=("passed", "sum"),
    )
    return s.astype(int).reset_index()


def race_summary(pairs, cars_per_race=20):
    # per-car means as reported in V10 §3 (per race, divided by the grid size)
    n = max(pairs["race_id"].nunique(), 1)
    return {
        "races": int(pairs["race_id"].nunique()),
        "close_laps_per_car": float(pairs["gap_ahead"].lt(CLOSE_GAP_S).sum() / n / cars_per_race),
        "faster_follower_laps_per_car": float(faster_follower(pairs).sum() / n / cars_per_race),
        "passes_per_race": float(np.sum(pairs["passed"]) / n),
    }
