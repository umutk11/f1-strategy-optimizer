import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "openf1"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LAPS_PATH = PROCESSED_DIR / "pit_laps_2023_2024.csv.gz"
STOPS_PATH = PROCESSED_DIR / "pit_stops_2023_2024.csv"

# FastF1 3.9 needs an F1TV subscription token for livetiming, so the same
# timing data is read from the public OpenF1 API. OpenF1 starts in 2023,
# so 2022 is requested but only logged as missing.
OPENF1_URL = "https://api.openf1.org/v1"
SEASONS = [2022, 2023, 2024]
ENDPOINTS = ["laps", "stints", "pit", "race_control", "weather", "session_result", "drivers"]
REQUEST_PAUSE_S = 2.5
MAX_RETRIES = 5

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
WET_COMPOUNDS = ["INTERMEDIATE", "WET"]
# FastF1 TrackStatus codes
STATUS_YELLOW, STATUS_SC, STATUS_RED, STATUS_VSC, STATUS_VSC_ENDING = "2", "4", "5", "6", "7"
# rough fuel effect used to make the pace signal comparable across a stint:
# 0.03 s/kg x 110 kg burned over the race (same rule as the pace model)
FUEL_EFFECT_RACE_S = 3.3
PACE_WINDOW_LAPS = 3
# pit stops on these laps are usually lap-1 damage, not strategy
EARLY_STOP_MAX_LAP = 2
REACTION_LAGS = [1, 2]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- download

def fetch_json(endpoint, params):
    # urllib uses the system certificate store, which works behind
    # TLS-inspecting proxies; OpenF1 rate-limits anonymous use, so retry
    url = f"{OPENF1_URL}/{endpoint}?{urllib.parse.urlencode(params)}"
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = json.load(response)
            time.sleep(REQUEST_PAUSE_S)
            return data
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return []
            if attempt == MAX_RETRIES - 1:
                raise
        time.sleep(REQUEST_PAUSE_S * 2 ** (attempt + 1))


def list_race_sessions(season):
    sessions = fetch_json("sessions", {"year": season, "session_name": "Race"})
    sessions = [s for s in sessions if not s.get("is_cancelled")]
    sessions.sort(key=lambda s: s["date_start"])
    for round_number, session in enumerate(sessions, start=1):
        session["round"] = round_number
    return sessions


def download_race(session, cache_dir=CACHE_DIR):
    race_dir = cache_dir / str(session["session_key"])
    race_dir.mkdir(parents=True, exist_ok=True)
    (race_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    for endpoint in ENDPOINTS:
        path = race_dir / f"{endpoint}.json"
        if not path.exists():
            data = fetch_json(endpoint, {"session_key": session["session_key"]})
            path.write_text(json.dumps(data), encoding="utf-8")
    return race_dir


def download_seasons(seasons=SEASONS, cache_dir=CACHE_DIR):
    race_dirs = []
    for season in seasons:
        sessions = list_race_sessions(season)
        if not sessions:
            log.warning("No race sessions for %s", season)
        for session in sessions:
            try:
                race_dirs.append(download_race(session, cache_dir))
                log.info("Downloaded %s %s", season, session["location"])
            except Exception as error:
                log.warning("Failed %s %s: %s", season, session["location"], error)
    return race_dirs


# ------------------------------------------------- OpenF1 -> FastF1-like laps

def read_race(race_dir):
    race_dir = Path(race_dir)
    raw = {"session": json.loads((race_dir / "session.json").read_text(encoding="utf-8"))}
    for endpoint in ENDPOINTS:
        raw[endpoint] = pd.DataFrame(
            json.loads((race_dir / f"{endpoint}.json").read_text(encoding="utf-8"))
        )
    return raw


def seconds_since(dates, start):
    return (pd.to_datetime(dates, utc=True, format="ISO8601") - start).dt.total_seconds()


def track_status_periods(race_control, start):
    # Turn race control messages into (start_s, end_s, code) periods with
    # FastF1 TrackStatus codes. A period ends at the next track-wide
    # GREEN / CLEAR / CHEQUERED flag or when another neutralisation replaces it.
    columns = ["start_s", "end_s", "code"]
    if race_control.empty:
        return pd.DataFrame(columns=columns)
    messages = race_control.assign(t=seconds_since(race_control["date"], start)).sort_values("t")
    text = messages["message"].fillna("").str.upper()
    flag = messages["flag"].fillna("").str.upper()
    track_wide = messages["scope"].fillna("").str.upper().eq("TRACK")
    sectors = messages["sector"] if "sector" in messages else pd.Series(np.nan, index=messages.index)

    periods = []
    active = None  # (code, start_s)
    yellow_sectors = {}
    for t, message, flag_value, is_track, sector in zip(messages["t"], text, flag, track_wide, sectors):
        code = None
        if "VIRTUAL SAFETY CAR DEPLOYED" in message:
            code = STATUS_VSC
        elif "VIRTUAL SAFETY CAR ENDING" in message:
            code = STATUS_VSC_ENDING
        elif "SAFETY CAR DEPLOYED" in message:
            code = STATUS_SC
        elif flag_value == "RED" and is_track:
            code = STATUS_RED
        if code is not None:
            if active is not None:
                periods.append((active[1], t, active[0]))
            active = (code, t)
            continue
        if is_track and flag_value in ("GREEN", "CLEAR", "CHEQUERED") and active is not None:
            periods.append((active[1], t, active[0]))
            active = None
        # local yellows, tracked per sector until that sector is cleared
        if not is_track and pd.notna(sector):
            if flag_value in ("YELLOW", "DOUBLE YELLOW"):
                yellow_sectors.setdefault(sector, t)
            elif flag_value == "CLEAR" and sector in yellow_sectors:
                periods.append((yellow_sectors.pop(sector), t, STATUS_YELLOW))
    if active is not None:
        periods.append((active[1], np.inf, active[0]))
    for sector_start in yellow_sectors.values():
        periods.append((sector_start, np.inf, STATUS_YELLOW))
    return pd.DataFrame(periods, columns=columns)


def lap_track_status(lap_start, lap_end, periods):
    # FastF1-style string of every status seen during the lap, e.g. "1", "4", "46"
    status = []
    for start, end in zip(np.asarray(lap_start, dtype=float), np.asarray(lap_end, dtype=float)):
        if np.isnan(start) or np.isnan(end):
            status.append("1")
            continue
        overlaps = periods[(periods["start_s"] < end) & (periods["end_s"] > start)]
        codes = sorted(set(overlaps["code"]))
        status.append("".join(codes) if codes else "1")
    return status


def lap_rainfall(lap_start, lap_end, weather, start):
    # rain if any weather sample during the lap, or the last one before it, had rain
    lap_start = np.asarray(lap_start, dtype=float)
    lap_end = np.asarray(lap_end, dtype=float)
    if weather.empty or "rainfall" not in weather:
        return np.zeros(len(lap_start), dtype=bool)
    samples = weather.assign(t=seconds_since(weather["date"], start)).sort_values("t")
    times = samples["t"].to_numpy()
    rain = samples["rainfall"].fillna(0).astype(float).gt(0).to_numpy()
    rain_count = np.concatenate([[0], np.cumsum(rain)])
    unknown = np.isnan(lap_start) | np.isnan(lap_end)
    first = np.searchsorted(times, np.nan_to_num(lap_start), side="left")
    last = np.searchsorted(times, np.nan_to_num(lap_end), side="right")
    during = (rain_count[last] - rain_count[first]) > 0
    before = rain[np.clip(first - 1, 0, len(rain) - 1)] & (first > 0)
    return (during | before) & ~unknown


def expand_stints(stints, out_laps):
    # Compound and tyre age on every lap of each stint. In some races OpenF1
    # starts the new stint on the in-lap; a stint must start on its pit-out
    # lap, so such a start is moved one lap later.
    rows = []
    for row in stints.dropna(subset=["lap_start"]).sort_values(["driver_number", "lap_start"]).itertuples():
        lap_start = int(row.lap_start)
        lap_end = int(row.lap_end) if pd.notna(row.lap_end) else lap_start
        if (row.driver_number, lap_start) not in out_laps and (row.driver_number, lap_start + 1) in out_laps:
            lap_start += 1
            # the previous stint keeps its tyre through the in-lap
            if rows and rows[-1]["driver_number"] == row.driver_number:
                previous = dict(rows[-1], LapNumber=rows[-1]["LapNumber"] + 1,
                                TyreLife=rows[-1]["TyreLife"] + 1)
                rows.append(previous)
        for lap in range(lap_start, max(lap_end, lap_start) + 1):
            rows.append({
                "driver_number": row.driver_number,
                "LapNumber": lap,
                "Stint": row.stint_number,
                "Compound": row.compound,
                "TyreLife": row.tyre_age_at_start + lap - lap_start + 1,
                "FreshTyre": row.tyre_age_at_start == 0,
            })
    columns = ["driver_number", "LapNumber", "Stint", "Compound", "TyreLife", "FreshTyre"]
    expanded = pd.DataFrame(rows, columns=columns)
    return expanded.drop_duplicates(["driver_number", "LapNumber"], keep="last")


def openf1_to_laps(raw):
    # one row per driver per lap, with FastF1 column names
    start = pd.Timestamp(raw["session"]["date_start"])
    drivers = raw["drivers"].drop_duplicates("driver_number").set_index("driver_number")

    laps = raw["laps"].rename(columns={"lap_number": "LapNumber", "lap_duration": "LapTimeSeconds"})
    laps = laps[["driver_number", "LapNumber", "date_start", "LapTimeSeconds", "is_pit_out_lap"]].copy()
    laps["Driver"] = laps["driver_number"].map(drivers["name_acronym"])
    laps["Team"] = laps["driver_number"].map(drivers["team_name"])
    laps["LapStartSeconds"] = seconds_since(laps["date_start"], start)
    laps = laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    # a lap ends when the next one starts; the last lap uses its own duration
    next_start = laps.groupby("Driver")["LapStartSeconds"].shift(-1)
    laps["LapEndSeconds"] = next_start.fillna(laps["LapStartSeconds"] + laps["LapTimeSeconds"])
    laps["IsPitOutLap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)

    # The pit endpoint records entries on the in-lap, but it is empty for the
    # first 2023 races, so the lap before a pit-out lap also counts as in-lap
    pits = raw["pit"]
    pit_in = pd.DataFrame(columns=["driver_number", "LapNumber", "PitLaneSeconds"])
    if not pits.empty:
        pit_in = (
            pits.rename(columns={"lap_number": "LapNumber", "pit_duration": "PitLaneSeconds"})
            .groupby(["driver_number", "LapNumber"], as_index=False)["PitLaneSeconds"].max()
        )
    laps = laps.merge(pit_in, on=["driver_number", "LapNumber"], how="left", indicator=True)
    next_is_out = laps.groupby("Driver")["IsPitOutLap"].shift(-1, fill_value=False)
    next_is_next_lap = laps.groupby("Driver")["LapNumber"].shift(-1).eq(laps["LapNumber"] + 1)
    laps["IsPitInLap"] = laps.pop("_merge").eq("both") | (next_is_out & next_is_next_lap)

    out_laps = laps.loc[laps["IsPitOutLap"] & laps["LapNumber"].gt(1), ["driver_number", "LapNumber"]]
    stint_laps = expand_stints(raw["stints"], set(zip(out_laps["driver_number"], out_laps["LapNumber"])))
    laps = laps.merge(stint_laps, on=["driver_number", "LapNumber"], how="left")

    periods = track_status_periods(raw["race_control"], start)
    laps["TrackStatus"] = lap_track_status(laps["LapStartSeconds"], laps["LapEndSeconds"], periods)
    laps["Rainfall"] = lap_rainfall(laps["LapStartSeconds"], laps["LapEndSeconds"], raw["weather"], start)
    # position at the end of the lap: order of crossing the line on that lap
    laps["Position"] = laps.groupby("LapNumber")["LapEndSeconds"].rank(method="first")
    return laps.drop(columns=["date_start", "is_pit_out_lap"])


def openf1_results(raw):
    results = raw["session_result"]
    drivers = raw["drivers"].drop_duplicates("driver_number").set_index("driver_number")
    not_finished = results[["dnf", "dns", "dsq"]].fillna(False).astype(bool).any(axis=1)
    return pd.DataFrame({
        "Driver": results["driver_number"].map(drivers["name_acronym"]),
        "final_position": pd.to_numeric(results["position"], errors="coerce"),
        "dnf": not_finished,
    })


# ------------------------------------------------------- lap-level features

def parse_track_status(laps):
    # flags from FastF1 TrackStatus strings; SC/VSC "new" = neutralised on this
    # lap but not on the driver's previous lap
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    status = laps["TrackStatus"].astype("string").fillna("1")
    laps["is_sc"] = status.str.contains(STATUS_SC, regex=False)
    laps["is_vsc"] = status.str.contains(STATUS_VSC, regex=False) | status.str.contains(
        STATUS_VSC_ENDING, regex=False
    )
    laps["is_red"] = status.str.contains(STATUS_RED, regex=False)
    laps["is_yellow"] = status.str.contains(STATUS_YELLOW, regex=False)
    laps["track_status"] = np.select(
        [laps["is_red"], laps["is_sc"], laps["is_vsc"], laps["is_yellow"]],
        ["red", "sc", "vsc", "yellow"],
        default="green",
    )
    by_driver = laps.groupby("Driver")
    laps["sc_new"] = laps["is_sc"] & ~by_driver["is_sc"].shift(fill_value=False)
    laps["vsc_new"] = laps["is_vsc"] & ~by_driver["is_vsc"].shift(fill_value=False)
    # laps in a row under SC/VSC up to this one (1 = first neutralised lap)
    neutral = laps["is_sc"] | laps["is_vsc"]
    run_start = neutral & ~neutral.groupby(laps["Driver"]).shift(fill_value=False)
    run_id = run_start.groupby(laps["Driver"]).cumsum()
    laps["neutral_lap_count"] = neutral.astype(int).groupby([laps["Driver"], run_id]).cumsum().where(neutral, 0)
    return laps


def add_pit_targets(laps):
    # pitted_this_lap is a real strategy stop: the car came in at the end of
    # this lap, went back out on another set, and it was not a red-flag change
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    by_driver = laps.groupby("Driver")
    next_lap = by_driver["LapNumber"].shift(-1)
    next_stint = by_driver["Stint"].shift(-1)
    next_red = by_driver["is_red"].shift(-1, fill_value=False)

    laps["pit_in_raw"] = laps["IsPitInLap"].astype(bool)
    laps["retirement_pit"] = laps["pit_in_raw"] & next_lap.isna()
    # same stint, or a new stint that continues the same set (drive-through,
    # field led through the pit lane)
    same_set = next_stint.eq(laps["Stint"]) | (
        by_driver["Compound"].shift(-1).eq(laps["Compound"])
        & by_driver["TyreLife"].shift(-1).eq(laps["TyreLife"] + 1)
    )
    laps["no_tyre_change"] = laps["pit_in_raw"] & ~laps["retirement_pit"] & same_set
    laps["red_flag_stop"] = laps["pit_in_raw"] & (laps["is_red"] | next_red)
    laps["pitted_this_lap"] = (
        laps["pit_in_raw"] & ~laps["retirement_pit"] & ~laps["no_tyre_change"] & ~laps["red_flag_stop"]
    )
    laps["early_stop"] = laps["pitted_this_lap"] & laps["LapNumber"].le(EARLY_STOP_MAX_LAP)
    laps["next_compound"] = by_driver["Compound"].shift(-1).where(laps["pitted_this_lap"])
    return laps


def add_stint_features(laps):
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    laps["stint_lap"] = laps.groupby(["Driver", "Stint"]).cumcount() + 1
    # distinct dry compounds used so far, including the current set
    used = []
    for _, group in laps.groupby("Driver", sort=False):
        seen = set()
        for compound in group["Compound"]:
            if compound in DRY_COMPOUNDS:
                seen.add(compound)
            used.append(len(seen))
    laps["dry_compounds_used"] = used
    return laps


def add_gaps(laps):
    # race order at the start of each lap from the time each car starts it,
    # like add_gap_ahead in pace_model; lap 1 starts from the grid, so no gaps
    laps = laps.copy()
    ordered = laps.sort_values(["LapNumber", "LapStartSeconds"])
    by_lap = ordered.groupby("LapNumber")
    lap_one = ordered["LapNumber"].eq(1)
    laps["car_ahead"] = by_lap["Driver"].shift(1).mask(lap_one)
    laps["car_behind"] = by_lap["Driver"].shift(-1).mask(lap_one)
    laps["gap_ahead"] = by_lap["LapStartSeconds"].diff().mask(lap_one)
    laps["gap_behind"] = (-by_lap["LapStartSeconds"].diff(-1)).mask(lap_one)
    return laps


def add_rival_pitted(laps, lags=REACTION_LAGS):
    # Did the car directly ahead / behind at the start of lap N-k pit at the
    # end of lap N-k? Lag 1 is the classic undercut-cover signal.
    laps = laps.copy()
    pits = laps[["Driver", "LapNumber", "pitted_this_lap"]]
    for lag in lags:
        earlier = laps[["Driver", "LapNumber", "car_ahead", "car_behind"]].copy()
        earlier["rival_lap"] = earlier["LapNumber"]
        earlier["LapNumber"] += lag
        for side in ("ahead", "behind"):
            column = f"{side}_pitted_lag{lag}"
            rival_pits = pits.rename(columns={
                "Driver": f"car_{side}", "LapNumber": "rival_lap", "pitted_this_lap": column,
            })
            rival = earlier.merge(rival_pits, on=[f"car_{side}", "rival_lap"], how="left")
            laps = laps.merge(rival[["Driver", "LapNumber", column]], on=["Driver", "LapNumber"], how="left")
            laps[column] = laps[column].fillna(False).astype(bool)
    return laps


def add_teammate_pitted(laps):
    # this lap = double stack (only known after the fact); last lap = reaction
    laps = laps.copy()
    team_pits = laps.groupby(["Team", "LapNumber"])["pitted_this_lap"].transform("sum")
    laps["teammate_pitted_this_lap"] = (team_pits - laps["pitted_this_lap"]) > 0
    previous = laps[["Team", "LapNumber", "Driver", "pitted_this_lap"]].rename(
        columns={"Driver": "teammate", "pitted_this_lap": "teammate_pitted_last_lap"}
    )
    previous["LapNumber"] += 1
    paired = laps[["Driver", "Team", "LapNumber"]].merge(previous, on=["Team", "LapNumber"])
    paired = paired[paired["teammate"] != paired["Driver"]]
    last_lap = paired.groupby(["Driver", "LapNumber"])["teammate_pitted_last_lap"].any().reset_index()
    laps = laps.merge(last_lap, on=["Driver", "LapNumber"], how="left")
    laps["teammate_pitted_last_lap"] = laps["teammate_pitted_last_lap"].fillna(False).astype(bool)
    return laps


def stint_pace_drop(corrected):
    # rolling mean of the last clean laps minus its best value so far in the stint
    values = corrected.dropna()
    recent = values.rolling(PACE_WINDOW_LAPS).mean()
    return (recent - recent.cummin()).reindex(corrected.index).ffill().shift(1)


def add_pace_drop(laps, total_laps):
    # How much slower the recent clean laps are than the best part of this
    # stint, after removing a generic fuel effect. Clean = green or local
    # yellow, not an in/out lap, not lap 1. Only laps before this one are
    # used, so the value is known when the pit call for this lap is made.
    laps = laps.sort_values(["Driver", "LapNumber"]).copy()
    clean = (
        laps["track_status"].isin(["green", "yellow"])
        & ~laps["IsPitInLap"]
        & ~laps["IsPitOutLap"]
        & laps["LapNumber"].gt(1)
        & laps["LapTimeSeconds"].notna()
    )
    fuel = FUEL_EFFECT_RACE_S * (total_laps - laps["LapNumber"] + 1) / total_laps
    corrected = (laps["LapTimeSeconds"] - fuel).where(clean)
    laps["pace_drop_s"] = corrected.groupby([laps["Driver"], laps["Stint"]]).transform(stint_pace_drop)
    return laps


def build_race_laps(laps, results, meta):
    total_laps = int(laps["LapNumber"].max())
    laps = parse_track_status(laps)
    laps = add_pit_targets(laps)
    laps = add_stint_features(laps)
    laps = add_gaps(laps)
    laps = add_rival_pitted(laps)
    laps = add_teammate_pitted(laps)
    laps = add_pace_drop(laps, total_laps)
    laps = laps.merge(results, on="Driver", how="left")

    by_driver = laps.groupby("Driver")["pitted_this_lap"]
    laps["stops_so_far"] = by_driver.cumsum() - laps["pitted_this_lap"]
    laps["total_stops"] = by_driver.transform("sum")
    laps["season"] = meta["season"]
    laps["round"] = meta["round"]
    laps["event"] = meta["event"]
    laps["circuit"] = meta["circuit"]
    laps["total_laps"] = total_laps
    laps["laps_remaining"] = total_laps - laps["LapNumber"]
    laps["race_fraction"] = laps["LapNumber"] / total_laps
    laps["wet_lap"] = laps["Compound"].isin(WET_COMPOUNDS) | laps["Rainfall"]
    # light rain that never brought out intermediates does not change strategy
    laps["wet_race"] = laps["Compound"].isin(WET_COMPOUNDS).any()
    laps["rain_race"] = laps["Rainfall"].any()
    # crude per-race pit loss: median pit-lane time of green-flag stops
    green_stops = laps["pitted_this_lap"] & laps["track_status"].eq("green") & ~laps["early_stop"]
    lane_times = laps.loc[green_stops, "PitLaneSeconds"].dropna()
    laps["race_pit_lane_s"] = lane_times.median() if len(lane_times) else np.nan
    laps["usable_for_model"] = (
        ~laps["wet_race"]
        & laps["Compound"].isin(DRY_COMPOUNDS)
        & ~laps["is_red"]
        & ~(laps["pit_in_raw"] & ~laps["pitted_this_lap"])
        & ~laps["early_stop"]
        & laps["TyreLife"].notna()
    )
    return laps


# source column -> output column
LAP_COLUMNS = {
    "season": "season", "round": "round", "event": "event", "circuit": "circuit",
    "total_laps": "total_laps", "Driver": "driver", "Team": "team",
    "LapNumber": "lap_number", "laps_remaining": "laps_remaining",
    "race_fraction": "race_fraction", "Position": "position",
    "Compound": "compound", "TyreLife": "tyre_life", "Stint": "stint_number",
    "stint_lap": "stint_lap", "FreshTyre": "fresh_tyre", "LapTimeSeconds": "lap_time_s",
    "pitted_this_lap": "pitted_this_lap", "next_compound": "next_compound",
    "pit_in_raw": "pit_in_raw", "retirement_pit": "retirement_pit",
    "no_tyre_change": "no_tyre_change", "red_flag_stop": "red_flag_stop",
    "early_stop": "early_stop", "PitLaneSeconds": "pit_lane_s",
    "IsPitOutLap": "pit_out_lap", "TrackStatus": "track_status_raw",
    "track_status": "track_status", "sc_new": "sc_new", "vsc_new": "vsc_new",
    "neutral_lap_count": "neutral_lap_count",
    "car_ahead": "car_ahead", "car_behind": "car_behind",
    "gap_ahead": "gap_ahead", "gap_behind": "gap_behind",
    "ahead_pitted_lag1": "ahead_pitted_lag1", "ahead_pitted_lag2": "ahead_pitted_lag2",
    "behind_pitted_lag1": "behind_pitted_lag1", "behind_pitted_lag2": "behind_pitted_lag2",
    "teammate_pitted_this_lap": "teammate_pitted_this_lap",
    "teammate_pitted_last_lap": "teammate_pitted_last_lap",
    "dry_compounds_used": "dry_compounds_used", "stops_so_far": "stops_so_far",
    "total_stops": "total_stops", "pace_drop_s": "pace_drop_s",
    "Rainfall": "rainfall", "wet_lap": "wet_lap", "wet_race": "wet_race", "rain_race": "rain_race",
    "race_pit_lane_s": "race_pit_lane_s", "final_position": "final_position",
    "dnf": "dnf", "usable_for_model": "usable_for_model",
}

STOP_COLUMNS = [
    "season", "round", "event", "circuit", "total_laps", "driver", "team",
    "lap_number", "race_fraction", "laps_remaining", "position", "compound",
    "next_compound", "tyre_life", "stint_number", "stint_lap", "fresh_tyre",
    "track_status", "under_sc", "under_vsc", "sc_new", "vsc_new",
    "reaction_to_rival", "ahead_pitted_lag1", "behind_pitted_lag1",
    "teammate_pitted_this_lap", "teammate_pitted_last_lap",
    "gap_ahead", "gap_behind", "pit_lane_s", "circuit_pit_lane_s",
    "dry_compounds_used", "pace_drop_s", "stop_number", "total_stops",
    "final_position", "dnf", "wet_race", "pitted_this_lap", "retirement_pit",
    "no_tyre_change", "red_flag_stop", "early_stop",
]


def build_stops(laps):
    # one row per pit entry; pitted_this_lap marks the real strategy stops
    stops = laps[laps["pit_in_raw"]].copy()
    stops["reaction_to_rival"] = stops[
        ["ahead_pitted_lag1", "ahead_pitted_lag2", "behind_pitted_lag1", "behind_pitted_lag2"]
    ].any(axis=1)
    stops["under_sc"] = stops["track_status"].eq("sc")
    stops["under_vsc"] = stops["track_status"].eq("vsc")
    stops["stop_number"] = (stops["stops_so_far"] + 1).where(stops["pitted_this_lap"])
    return stops[STOP_COLUMNS].reset_index(drop=True)


def build_dataset(cache_dir=CACHE_DIR):
    all_laps = []
    for race_dir in sorted(Path(cache_dir).iterdir()):
        try:
            raw = read_race(race_dir)
            session = raw["session"]
            meta = {
                "season": session["year"],
                "round": session["round"],
                "event": f"{session['country_name']} {session['year']}",
                "circuit": session["circuit_short_name"],
            }
            race = build_race_laps(openf1_to_laps(raw), openf1_results(raw), meta)
            all_laps.append(race[list(LAP_COLUMNS)].rename(columns=LAP_COLUMNS))
            log.info("Built %s R%s %s: %d laps", meta["season"], meta["round"], meta["circuit"], len(race))
        except Exception as error:
            log.warning("Failed to build %s: %s", race_dir.name, error)
    laps = pd.concat(all_laps, ignore_index=True)
    # races without pit timing borrow the circuit's value from the other season
    circuit_lane = laps.groupby("circuit")["race_pit_lane_s"].transform("median")
    laps["circuit_pit_lane_s"] = circuit_lane.round(1)
    laps = laps.sort_values(["season", "round", "driver", "lap_number"]).reset_index(drop=True)
    return laps, build_stops(laps)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download_seasons()
    laps, stops = build_dataset()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    laps.to_csv(LAPS_PATH, index=False)
    stops.to_csv(STOPS_PATH, index=False)
    print(f"Lap rows: {len(laps)}, races: {laps.groupby(['season', 'round']).ngroups}")
    print(f"Pit entries: {len(stops)}, strategy stops: {int(stops['pitted_this_lap'].sum())}")


if __name__ == "__main__":
    main()
