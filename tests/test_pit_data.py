import numpy as np
import pandas as pd

from src.pit_data import (
    add_gaps,
    add_pace_drop,
    add_pit_targets,
    add_rival_pitted,
    add_stint_features,
    add_teammate_pitted,
    expand_stints,
    lap_track_status,
    parse_track_status,
    track_status_periods,
)


def race(rows):
    # rows: (driver, team, lap, stint, compound, pit_in, track_status, lap_start_s)
    laps = pd.DataFrame(rows, columns=[
        "Driver", "Team", "LapNumber", "Stint", "Compound", "IsPitInLap", "TrackStatus", "LapStartSeconds",
    ])
    laps["IsPitOutLap"] = False
    laps["TyreLife"] = laps.groupby(["Driver", "Stint"]).cumcount() + 1
    return laps


def two_car_race():
    # AAA leads, BBB 2 s behind; AAA pits at the end of lap 3, BBB at the end of lap 4
    rows = []
    for lap in range(1, 7):
        start = (lap - 1) * 90.0
        rows.append(("AAA", "T1", lap, 1 if lap <= 3 else 2, "MEDIUM" if lap <= 3 else "HARD",
                     lap == 3, "1", start))
        rows.append(("BBB", "T2", lap, 1 if lap <= 4 else 2, "MEDIUM" if lap <= 4 else "HARD",
                     lap == 4, "1", start + 2.0))
    return race(rows)


def with_targets(laps):
    return add_pit_targets(parse_track_status(laps))


def row(laps, driver, lap):
    return laps[(laps["Driver"] == driver) & (laps["LapNumber"] == lap)].iloc[0]


def test_pit_target_marks_in_lap_and_next_compound():
    laps = with_targets(two_car_race())
    pitted = laps[laps["pitted_this_lap"]]
    assert list(zip(pitted["Driver"], pitted["LapNumber"])) == [("AAA", 3), ("BBB", 4)]
    assert row(laps, "AAA", 3)["next_compound"] == "HARD"
    assert pd.isna(row(laps, "AAA", 2)["next_compound"])


def test_retirement_pit_entry_is_not_a_stop():
    laps = two_car_race()
    # BBB pits at the end of lap 4 and never comes back out
    laps = laps[~((laps["Driver"] == "BBB") & (laps["LapNumber"] > 4))]
    laps = with_targets(laps)
    in_lap = row(laps, "BBB", 4)
    assert in_lap["retirement_pit"]
    assert not in_lap["pitted_this_lap"]


def test_red_flag_and_no_tyre_change_entries_are_not_stops():
    laps = two_car_race()
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 3), "TrackStatus"] = "5"
    # BBB comes in on lap 4 but keeps the same set (drive-through)
    laps.loc[laps["Driver"] == "BBB", "Stint"] = 1
    laps = with_targets(laps)
    assert row(laps, "AAA", 3)["red_flag_stop"]
    assert row(laps, "BBB", 4)["no_tyre_change"]
    assert not laps["pitted_this_lap"].any()


def test_lap_one_stop_is_flagged_early():
    laps = two_car_race()
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 1), "IsPitInLap"] = True
    second_set = (laps["Driver"] == "AAA") & laps["LapNumber"].between(2, 3)
    laps.loc[second_set, ["Stint", "Compound"]] = [2, "SOFT"]
    laps.loc[second_set, "TyreLife"] = [1, 2]
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] > 3), "Stint"] = 3
    laps = with_targets(laps)
    assert row(laps, "AAA", 1)["early_stop"]
    assert not row(laps, "AAA", 3)["early_stop"]


def test_track_status_parsing_and_new_deployment():
    laps = race([
        ("AAA", "T1", 1, 1, "SOFT", False, "1", 0.0),
        ("AAA", "T1", 2, 1, "SOFT", False, "14", 90.0),
        ("AAA", "T1", 3, 1, "SOFT", False, "4", 180.0),
        ("AAA", "T1", 4, 1, "SOFT", False, "1", 270.0),
        ("AAA", "T1", 5, 1, "SOFT", False, "67", 360.0),
        ("AAA", "T1", 6, 1, "SOFT", False, "25", 450.0),
    ])
    laps = parse_track_status(laps)
    assert list(laps["track_status"]) == ["green", "sc", "sc", "green", "vsc", "red"]
    assert list(laps["sc_new"]) == [False, True, False, False, False, False]
    assert list(laps["vsc_new"]) == [False, False, False, False, True, False]
    assert list(laps["neutral_lap_count"]) == [0, 1, 2, 0, 1, 0]


def test_race_control_periods_become_lap_status():
    start = pd.Timestamp("2024-01-01T12:00:00Z")
    messages = pd.DataFrame({
        "date": ["2024-01-01T12:05:00Z", "2024-01-01T12:08:00Z",
                 "2024-01-01T12:20:00Z", "2024-01-01T12:21:00Z", "2024-01-01T12:21:30Z"],
        "message": ["SAFETY CAR DEPLOYED", "TRACK CLEAR",
                    "VIRTUAL SAFETY CAR DEPLOYED", "VIRTUAL SAFETY CAR ENDING", "TRACK CLEAR"],
        "flag": [None, "CLEAR", None, None, "CLEAR"],
        "scope": [None, "Track", None, None, "Track"],
        "sector": [np.nan] * 5,
    })
    periods = track_status_periods(messages, start)
    assert list(periods["code"]) == ["4", "6", "7"]
    # laps (in seconds from the start): before SC, during SC, during VSC, after
    status = lap_track_status([0, 290, 1190, 1300], [290, 380, 1280, 1390], periods)
    assert status == ["1", "4", "67", "1"]


def test_stint_lap_and_dry_compounds_used():
    laps = add_stint_features(two_car_race())
    assert list(row_values(laps, "AAA", "stint_lap")) == [1, 2, 3, 1, 2, 3]
    assert list(row_values(laps, "AAA", "dry_compounds_used")) == [1, 1, 1, 2, 2, 2]


def row_values(laps, driver, column):
    return laps[laps["Driver"] == driver].sort_values("LapNumber")[column]


def test_stint_that_starts_on_in_lap_is_moved_to_out_lap():
    stints = pd.DataFrame({
        "driver_number": [1, 1],
        "stint_number": [1, 2],
        "lap_start": [1, 5],
        "lap_end": [4, 8],
        "compound": ["SOFT", "HARD"],
        "tyre_age_at_start": [3, 0],
    })
    # pit-in at the end of lap 5, out on lap 6, but OpenF1 starts stint 2 on lap 5
    laps = expand_stints(stints, {(1, 6)}).set_index("LapNumber")
    assert laps.loc[5, "Compound"] == "SOFT"
    assert laps.loc[5, "TyreLife"] == 8
    assert laps.loc[6, "Compound"] == "HARD"
    assert laps.loc[6, "TyreLife"] == 1
    assert laps.loc[1, "TyreLife"] == 4


def test_gaps_and_rival_pitted_previous_lap():
    laps = with_targets(two_car_race())
    laps = add_rival_pitted(add_gaps(laps))
    assert row(laps, "BBB", 3)["car_ahead"] == "AAA"
    assert row(laps, "BBB", 3)["gap_ahead"] == 2.0
    assert row(laps, "AAA", 3)["gap_behind"] == 2.0
    assert pd.isna(row(laps, "BBB", 1)["gap_ahead"])
    # AAA (ahead of BBB) pitted at the end of lap 3, so BBB sees it on lap 4
    assert row(laps, "BBB", 4)["ahead_pitted_lag1"]
    assert row(laps, "BBB", 5)["ahead_pitted_lag2"]
    assert not row(laps, "BBB", 3)["ahead_pitted_lag1"]
    # BBB (behind AAA) pitted at the end of lap 4
    assert row(laps, "AAA", 5)["behind_pitted_lag1"]


def test_teammate_pitted():
    laps = two_car_race()
    laps["Team"] = "T1"
    laps = add_teammate_pitted(with_targets(laps))
    assert row(laps, "BBB", 3)["teammate_pitted_this_lap"]
    assert row(laps, "BBB", 4)["teammate_pitted_last_lap"]
    assert not row(laps, "AAA", 3)["teammate_pitted_this_lap"]


def test_pace_drop_uses_previous_clean_laps_only():
    laps = race([("AAA", "T1", lap, 1, "MEDIUM", False, "1", lap * 90.0) for lap in range(1, 9)])
    # fuel-corrected times: 90 on laps 2-5, then 1 s slower per lap
    total_laps = 8
    fuel = 3.3 * (total_laps - laps["LapNumber"] + 1) / total_laps
    slower = (laps["LapNumber"] - 5).clip(lower=0)
    laps["LapTimeSeconds"] = 90.0 + fuel + slower
    laps = add_pace_drop(parse_track_status(laps), total_laps)
    drop = laps.set_index("LapNumber")["pace_drop_s"]
    assert drop.loc[1:4].isna().all()
    assert np.isclose(drop[5], 0.0)
    # lap 8 sees laps 5-7: mean (0 + 1 + 2) / 3 = 1.0 above the best window
    assert np.isclose(drop[8], 1.0)


def test_neutral_lap_count_starts_on_lap_one():
    laps = race([("AAA", "T1", lap, 1, "SOFT", False, status, lap * 90.0)
                 for lap, status in zip(range(1, 6), ["4", "4", "1", "6", "6"])])
    laps = parse_track_status(laps)
    assert list(laps["neutral_lap_count"]) == [1, 2, 0, 1, 2]
    assert list(laps["sc_new"]) == [True, False, False, False, False]
