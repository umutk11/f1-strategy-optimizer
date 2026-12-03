import numpy as np
import pandas as pd
import pytest

from src.circuit_features import build_features, load_circuit_features, measure_lap, save_features


def telemetry(throttle, speed, drs):
    # one sample per second
    dates = pd.Timestamp("2024-09-01T13:00:00Z") + pd.to_timedelta(np.arange(len(speed)), unit="s")
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00"), "throttle": throttle,
                         "speed": speed, "drs": drs})


def test_measure_lap_reads_throttle_speed_and_drs_zones():
    # 10 samples: flat out on 6, the flap open on samples 0-1 and 9 (one zone
    # across the line) and on 5-6 (a second zone)
    data = telemetry(throttle=[100, 100, 100, 50, 0, 100, 100, 99, 20, 100],
                     speed=[360] * 10, drs=[12, 12, 8, 1, 1, 10, 14, 8, 0, 12])
    lap = measure_lap(data)
    # the last sample has no interval after it
    assert lap["full_throttle_share"] == pytest.approx(6 / 9)
    assert lap["top_speed_kph"] == 360
    assert lap["lap_length_km"] == pytest.approx(0.9)
    assert lap["drs_zones"] == 2
    assert lap["drs_share"] == pytest.approx(4 / 9)


def test_features_json_round_trip(tmp_path):
    row = {"circuit": "Monza", "season": 2024, "race_fastest_lap_s": 81.0, "qualifying_lap_s": 79.3,
           "full_throttle_share": 0.65, "top_speed_kph": 330.0, "lap_length_km": 5.8,
           "qualifying_full_throttle_share": 0.75, "drs_zones": 2, "drs_share": 0.26}
    features = build_features([row])
    path = tmp_path / "features.json"
    save_features(features, path)
    loaded = load_circuit_features(path)
    assert loaded == features
    assert loaded["circuits"]["Monza"]["2024"]["average_speed_kph"] == pytest.approx(3600 * 5.8 / 81.0, abs=0.05)
