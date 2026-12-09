import json

import numpy as np
import pandas as pd

from src.models import exit_if_missing
from src.pit_data import CACHE_DIR, PROJECT_ROOT, fetch_json


FEATURES_PATH = PROJECT_ROOT / "config" / "circuit_features.json"
# throttle at or above this (%) counts as flat out
FULL_THROTTLE = 99
# OpenF1 car_data "drs": 10, 12 and 14 = flap open
DRS_OPEN = (10, 12, 14)
# a qualifying lap slower than this x the race's fastest lap was not a dry,
# full-DRS lap (wet qualifying): its DRS reading is not used
WET_QUALIFYING_RATIO = 1.0


# ---------------------------------------------------------------- telemetry

def cached_json(path, endpoint, params):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = fetch_json(endpoint, params)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def fastest_lap(laps):
    laps = pd.DataFrame(laps)
    laps = laps[laps["lap_duration"].notna() & ~laps["is_pit_out_lap"].fillna(False).astype(bool)]
    return laps.loc[laps["lap_duration"].idxmin()]


def lap_car_data(session_key, lap, path):
    start = pd.Timestamp(lap["date_start"])
    end = start + pd.Timedelta(seconds=float(lap["lap_duration"]))
    return pd.DataFrame(cached_json(path, "car_data", {
        "session_key": session_key, "driver_number": int(lap["driver_number"]),
        "date>": start.isoformat(), "date<": end.isoformat(),
    }))


def measure_lap(car_data):
    # One flying lap of OpenF1 car_data (about 3.7 samples per second):
    # share of the time flat out, top speed, length, and the DRS zones
    # (runs of samples with the flap open) as a count and a share of the distance.
    data = car_data.sort_values("date")
    seconds = pd.to_datetime(data["date"], format="ISO8601").astype("int64").to_numpy() / 1e9
    dt = np.diff(seconds, append=seconds[-1])
    metres = data["speed"].to_numpy(dtype=float) / 3.6 * dt
    open_flap = data["drs"].isin(DRS_OPEN).to_numpy()
    flat = data["throttle"].to_numpy(dtype=float) >= FULL_THROTTLE
    return {
        "full_throttle_share": float(dt[flat].sum() / dt.sum()),
        "top_speed_kph": float(data["speed"].max()),
        "lap_length_km": float(metres.sum() / 1000),
        # runs counted around the lap, so a zone across the line counts once
        "drs_zones": int((open_flap & ~np.roll(open_flap, 1)).sum()),
        "drs_share": float(metres[open_flap].sum() / metres.sum()),
    }


def race_features(race_dir):
    # race fastest lap: throttle, speed and length in race trim; fastest
    # qualifying lap: the DRS zones (free use in every zone)
    session = json.loads((race_dir / "session.json").read_text(encoding="utf-8"))
    race_lap = fastest_lap(json.loads((race_dir / "laps.json").read_text(encoding="utf-8")))
    race = measure_lap(lap_car_data(session["session_key"], race_lap, race_dir / "fastest_lap_car_data.json"))
    qualifying = cached_json(race_dir / "qualifying_session.json", "sessions",
                             {"meeting_key": session["meeting_key"], "session_name": "Qualifying"})[0]
    q_laps = cached_json(race_dir / "qualifying_laps.json", "laps", {"session_key": qualifying["session_key"]})
    q_lap = fastest_lap(q_laps)
    q = measure_lap(lap_car_data(qualifying["session_key"], q_lap, race_dir / "qualifying_lap_car_data.json"))
    dry = q_lap["lap_duration"] < race_lap["lap_duration"] * WET_QUALIFYING_RATIO
    return {
        "circuit": session["circuit_short_name"], "season": int(session["year"]),
        "race_fastest_lap_s": float(race_lap["lap_duration"]),
        "qualifying_lap_s": float(q_lap["lap_duration"]),
        **{key: race[key] for key in ("full_throttle_share", "top_speed_kph", "lap_length_km")},
        "qualifying_full_throttle_share": q["full_throttle_share"] if dry else None,
        "drs_zones": q["drs_zones"] if dry else None,
        "drs_share": q["drs_share"] if dry else None,
    }


SOURCES = {
    "telemetry": "OpenF1 car_data (https://openf1.org) of the race's fastest lap (full_throttle_share, "
                 "top_speed_kph, lap_length_km, average_speed_kph) and of the fastest qualifying lap "
                 "(drs_zones, drs_share = share of the lap distance with the flap open; free DRS use in "
                 "qualifying). Built by python -m src.circuit_features.",
    "full_throttle_share": f"share of the lap time with throttle >= {FULL_THROTTLE}%",
    "missing": "null = wet qualifying (no dry DRS lap): the circuit's other season is used",
}


def build_features(rows):
    circuits = {}
    for row in sorted(rows, key=lambda r: (r["circuit"], r["season"])):
        values = {key: (round(v, 4) if isinstance(v, float) else v)
                  for key, v in row.items() if key not in ("circuit", "season")}
        values["average_speed_kph"] = round(3600 * row["lap_length_km"] / row["race_fastest_lap_s"], 1)
        circuits.setdefault(row["circuit"], {})[str(row["season"])] = values
    return {"sources": SOURCES, "circuits": circuits}


def save_features(features, path=FEATURES_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(features, file, indent=2)
        file.write("\n")


def load_circuit_features(path=FEATURES_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main():
    exit_if_missing([CACHE_DIR], "data/cache/openf1 is not in git: download the 2023-24 OpenF1 races once with "
                    "python -m src.pit_data (network, long first run), see README Installation.")
    rows = [race_features(race_dir) for race_dir in sorted(CACHE_DIR.iterdir())
            if (race_dir / "session.json").exists()]
    save_features(build_features(rows))
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
