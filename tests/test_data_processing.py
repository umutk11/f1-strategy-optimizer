import pandas as pd
import pytest

import src.data_processing as data_processing
from src.data_processing import RAW_DIR, prepare_laps, validate_laps


def sample_data():
    laps = pd.DataFrame({
        "Driver": [" alb ", "ALB"],
        "LapNumber": [1, 2],
        "LapTime": ["0 days 00:01:30", "0 days 00:01:29"],
        "Sector1Time": ["0 days 00:00:30", "0 days 00:00:29"],
        "Sector2Time": ["0 days 00:00:30", "0 days 00:00:30"],
        "Sector3Time": ["0 days 00:00:30", "0 days 00:00:30"],
        "PitInTime": [pd.NA, "0 days 01:00:00"],
        "PitOutTime": [pd.NA, pd.NA],
        "TrackStatus": ["1", "4"],
        "Stint": [1, 1],
        "TyreLife": [1, 2],
    })

    results = pd.DataFrame({
        "Abbreviation": ["ALB"],
        "TeamName": ["Williams"],
        "GridPosition": [9],
        "Status": ["Finished"],
    })
    return laps, results


def test_lap_and_sector_times_are_converted():
    laps, results = sample_data()
    processed = prepare_laps(laps, results)

    assert processed["LapTimeSeconds"].tolist() == [90.0, 89.0]
    assert processed["Sector1Seconds"].tolist() == [30.0, 29.0]


def test_pit_flags():
    laps, results = sample_data()
    processed = prepare_laps(laps, results)

    assert processed["IsPitInLap"].tolist() == [False, True]
    assert processed["IsPitRelatedLap"].tolist() == [False, True]


def test_safety_car_flag():
    laps, results = sample_data()
    processed = prepare_laps(laps, results)

    assert processed["IsSafetyCarLap"].tolist() == [False, True]


def test_driver_and_cumulative_time():
    laps, results = sample_data()
    processed = prepare_laps(laps, results)
    validate_laps(processed)

    assert processed["Driver"].tolist() == ["ALB", "ALB"]
    assert processed["ElapsedLapTimeSeconds"].tolist() == [90.0, 179.0]


def test_stint_and_tyre_age_reset_after_pit_stop():
    laps = pd.DataFrame({
        "Driver": ["ALB"] * 4,
        "LapNumber": [1, 2, 3, 4],
        "LapTime": ["0 days 00:01:30"] * 4,
        "Sector1Time": ["0 days 00:00:30"] * 4,
        "Sector2Time": ["0 days 00:00:30"] * 4,
        "Sector3Time": ["0 days 00:00:30"] * 4,
        "PitInTime": [pd.NA, "0 days 01:00:00", pd.NA, pd.NA],
        "PitOutTime": [pd.NA, pd.NA, "0 days 01:00:20", pd.NA],
        "TrackStatus": ["1"] * 4,
        "Stint": [1, 1, 2, 2],
        "TyreLife": [1, 2, 3, 4],
    })
    _, results = sample_data()
    processed = prepare_laps(laps, results)
    validate_laps(processed)

    assert processed["StintNumber"].tolist() == [1, 1, 2, 2]
    assert processed["TyreAge"].tolist() == [1, 2, 1, 2]


def test_retired_driver_is_excluded_from_simulation():
    laps, results = sample_data()
    results["Status"] = "Retired"
    processed = prepare_laps(laps, results)

    assert processed["IncludeInSimulation"].tolist() == [False, False]


def test_finished_driver_is_included_in_simulation():
    laps, results = sample_data()
    processed = prepare_laps(laps, results)

    assert processed["IncludeInSimulation"].tolist() == [True, True]


def test_missing_raw_data_stops_with_the_download_step(tmp_path, monkeypatch, capsys):
    # a fresh clone has no data/raw: the CLI names the file and the notebook, not a traceback
    monkeypatch.setattr(data_processing, "RAW_DIR", tmp_path)

    with pytest.raises(SystemExit) as stop:
        data_processing.main()

    message = str(stop.value)
    assert str(tmp_path / "monza_2024_race_laps.csv") in message
    assert "notebooks/01_eda.ipynb" in message


@pytest.mark.skipif(
    not (RAW_DIR / "monza_2024_race_laps.csv").exists(),
    reason="data/raw is not in git; download it with notebooks/01_eda.ipynb",
)
def test_one_command_rebuilds_the_committed_simulation_table(tmp_path, monkeypatch):
    # Phase 2 checkpoint: `python -m src.data_processing` turns data/raw into
    # data/processed/monza_2024_laps.csv; here it writes to tmp_path instead
    committed = data_processing.PROCESSED_DIR / "monza_2024_laps.csv"
    monkeypatch.setattr(data_processing, "PROCESSED_DIR", tmp_path)

    data_processing.main()

    assert (tmp_path / "monza_2024_laps.csv").read_bytes() == committed.read_bytes()
