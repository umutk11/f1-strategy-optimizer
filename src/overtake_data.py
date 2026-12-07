import numpy as np
import pandas as pd

from src.pit_data import DRY_COMPOUNDS, LAPS_PATH, PROCESSED_DIR


BATTLES_PATH = PROCESSED_DIR / "overtake_battles_2023_2024.csv.gz"
RACE_KEYS = ["season", "round"]

# widest start-of-lap gap kept as a battle, well past the point where the
# car ahead stops mattering, so the fade-out can be measured
BATTLE_GAP_S = 5.0
# laps started further than this behind the car ahead count as clean air
# when fitting each driver's expected pace
CLEAN_AIR_GAP_S = 3.0
SLOW_LAP_RATIO = 1.07
MIN_DRIVER_CLEAN_LAPS = 5
MIN_COMPOUND_CLEAN_LAPS = 10
# a lap this much slower than expected is a spin, damage or a failure, not a fight
INCIDENT_LOSS_S = 5.0
# DRS rule: gap at the detection point, and racing laps after the start or
# a restart before it is enabled (two laps until 2023, one from 2024)
DRS_GAP_S = 1.0
DRS_LOCKOUT_LAPS = {2023: 2}
DRS_LOCKOUT_LAPS_DEFAULT = 1
COMPOUND_HARDNESS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
NEUTRAL_STATUSES = ["sc", "vsc", "red"]


# ---------------------------------------------------------------- expected pace

def clean_air_laps(laps):
    # racing laps with nobody close ahead (or nobody ahead at all); local
    # yellows count as racing, as in pit_data.add_pace_drop
    laps = add_racing_lap_index(laps)
    gap = laps["gap_ahead"]
    clean = laps[
        laps["track_status"].isin(["green", "yellow"])
        & ~laps["pit_in_raw"] & ~laps["pit_out_lap"]
        & laps["racing_lap_index"].gt(1)
        & ~laps["wet_lap"]
        & laps["compound"].isin(DRY_COMPOUNDS)
        & laps["tyre_life"].notna()
        & laps["lap_time_s"].notna()
        & (gap.isna() | gap.gt(CLEAN_AIR_GAP_S))
    ]
    median = clean.groupby(RACE_KEYS)["lap_time_s"].transform("median")
    return clean[clean["lap_time_s"] <= median * SLOW_LAP_RATIO]


def fit_race_pace(clean):
    # lap_time = driver + compound + compound degradation x tyre_life + lap slope,
    # the same shape as pace_model.fit_pace_model but with the fuel slope fitted
    drivers = clean["driver"].value_counts()
    drivers = sorted(drivers[drivers >= MIN_DRIVER_CLEAN_LAPS].index)
    compounds = clean["compound"].value_counts()
    compounds = sorted(compounds[compounds >= MIN_COMPOUND_CLEAN_LAPS].index)
    clean = clean[clean["driver"].isin(drivers) & clean["compound"].isin(compounds)]
    if clean.empty:
        return None
    columns = [clean["driver"].eq(d) for d in drivers]
    columns += [clean["compound"].eq(c) for c in compounds[1:]]
    columns += [clean["compound"].eq(c) * clean["tyre_life"] for c in compounds]
    columns.append(clean["lap_number"])
    design = np.column_stack(columns).astype(float)
    coefficients, *_ = np.linalg.lstsq(design, clean["lap_time_s"].to_numpy(), rcond=None)
    n_d, n_c = len(drivers), len(compounds)
    return {
        "driver": dict(zip(drivers, coefficients[:n_d])),
        "compound": dict(zip(compounds, [0.0, *coefficients[n_d:n_d + n_c - 1]])),
        "degradation": dict(zip(compounds, coefficients[n_d + n_c - 1:n_d + 2 * n_c - 1])),
        "lap_slope": coefficients[-1],
    }


def predict_race_pace(fit, laps):
    if fit is None:
        return pd.Series(np.nan, index=laps.index)
    return (
        laps["driver"].map(fit["driver"])
        + laps["compound"].map(fit["compound"])
        + laps["compound"].map(fit["degradation"]) * laps["tyre_life"]
        + fit["lap_slope"] * laps["lap_number"]
    )


def add_expected_pace(laps):
    # Expected clean-air lap time of every lap, from a fit per race on clean
    # air laps only. A follower's battle laps (gap < CLEAN_AIR_GAP_S) are
    # never in the fit, so its outcome lap does not leak into its own pace.
    laps = laps.copy()
    clean = clean_air_laps(laps)
    laps["expected_lap_s"] = np.nan
    for key, race in laps.groupby(RACE_KEYS):
        race_clean = clean[(clean["season"] == key[0]) & (clean["round"] == key[1])]
        laps.loc[race.index, "expected_lap_s"] = predict_race_pace(fit_race_pace(race_clean), race)
    laps["time_lost_s"] = laps["lap_time_s"] - laps["expected_lap_s"]
    return laps


# ---------------------------------------------------------------- battles

def add_racing_lap_index(laps):
    # racing laps in a row since the start or the last SC/VSC/red lap
    # (1 = lap 1 or the restart lap, 0 = neutralised lap)
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"]).copy()
    racing = ~laps["track_status"].isin(NEUTRAL_STATUSES)
    run_start = racing & ~racing.groupby([laps[k] for k in RACE_KEYS + ["driver"]]).shift(fill_value=False)
    run_id = run_start.groupby([laps[k] for k in RACE_KEYS + ["driver"]]).cumsum()
    laps["racing_lap_index"] = racing.astype(int).groupby(
        [laps[k] for k in RACE_KEYS + ["driver"]] + [run_id]).cumsum().where(racing, 0)
    return laps


def drs_enabled(season, racing_lap_index):
    if np.ndim(season) == 0:
        # one battle (the simulator): np.vectorize per call was ~10% of a race
        return np.asarray(racing_lap_index) > DRS_LOCKOUT_LAPS.get(int(season), DRS_LOCKOUT_LAPS_DEFAULT)
    lockout = np.vectorize(lambda s: DRS_LOCKOUT_LAPS.get(int(s), DRS_LOCKOUT_LAPS_DEFAULT), otypes=[int])(season)
    return np.asarray(racing_lap_index) > lockout


def hardness(compound):
    return compound.map(COMPOUND_HARDNESS)


BATTLE_COLUMNS = [
    "season", "round", "race_id", "event", "circuit", "lap_number", "total_laps", "race_fraction",
    "driver", "team", "opponent", "opponent_team", "same_team", "position",
    "gap_s", "drs_enabled", "drs_available", "opponent_gap_s", "defender_drs_available",
    "compound", "opponent_compound", "compound_step",
    "tyre_life", "opponent_tyre_life", "tyre_age_diff",
    "expected_lap_s", "opponent_expected_lap_s", "pace_advantage_s",
    "lap_time_s", "opponent_lap_time_s", "time_lost_s", "gap_end_s",
    "track_status", "passed",
]


def battle_candidates(laps):
    # every car with a car ahead on the same lap, joined to that car's lap;
    # driver = follower (attacker), opponent = car ahead (defender)
    laps = add_racing_lap_index(laps)
    keys = RACE_KEYS + ["driver"]
    start_position = laps.groupby(keys)["position"].shift()
    laps = laps.assign(start_position=start_position)
    rival = laps[RACE_KEYS + [
        "driver", "lap_number", "team", "compound", "tyre_life", "expected_lap_s", "lap_time_s",
        "position", "pit_in_raw", "pit_out_lap", "wet_lap", "track_status", "gap_ahead",
    ]].add_prefix("opponent_").rename(columns={
        "opponent_season": "season", "opponent_round": "round",
        "opponent_driver": "car_ahead", "opponent_lap_number": "lap_number",
    })
    return laps[laps["car_ahead"].notna()].merge(rival, on=RACE_KEYS + ["car_ahead", "lap_number"])


def extract_battles(laps, max_gap=BATTLE_GAP_S):
    # One row per lap that a car starts within max_gap of the car directly
    # ahead on the same lap (lapped cars are never on the same lap, so
    # blue-flag pairs drop out). Both cars must be racing: no in/out laps, no
    # SC/VSC/red, no lap 1 or restart lap, dry tyres, no incident lap.
    # passed = the follower crossed the line ahead at the end of the lap.
    pairs = battle_candidates(laps)
    expected_known = pairs["expected_lap_s"].notna() & pairs["opponent_expected_lap_s"].notna()
    incident = (pairs["lap_time_s"] - pairs["expected_lap_s"] > INCIDENT_LOSS_S) | (
        pairs["opponent_lap_time_s"] - pairs["opponent_expected_lap_s"] > INCIDENT_LOSS_S)
    keep = (
        pairs["gap_ahead"].le(max_gap)
        & pairs["racing_lap_index"].gt(1)
        & ~pairs["track_status"].isin(NEUTRAL_STATUSES)
        & ~pairs["opponent_track_status"].isin(NEUTRAL_STATUSES)
        & ~(pairs["pit_in_raw"] | pairs["pit_out_lap"] | pairs["opponent_pit_in_raw"] | pairs["opponent_pit_out_lap"])
        & ~(pairs["wet_lap"] | pairs["opponent_wet_lap"])
        & pairs["compound"].isin(DRY_COMPOUNDS) & pairs["opponent_compound"].isin(DRY_COMPOUNDS)
        & pairs["lap_time_s"].notna() & pairs["opponent_lap_time_s"].notna()
        & pairs["position"].notna() & pairs["opponent_position"].notna()
        & expected_known & ~incident
    )
    b = pairs[keep].copy()
    # position is the order of crossing the line at the end of the lap
    b["passed"] = b["position"] < b["opponent_position"]
    b["race_id"] = b["season"].astype(str) + "-" + b["round"].astype(str).str.zfill(2)
    b["opponent"] = b["car_ahead"]
    b["same_team"] = b["team"].eq(b["opponent_team"])
    b["position"] = b["start_position"]
    b["gap_s"] = b["gap_ahead"]
    b["drs_enabled"] = drs_enabled(b["season"], b["racing_lap_index"])
    b["drs_available"] = b["drs_enabled"] & b["gap_s"].lt(DRS_GAP_S)
    # the defender's own gap to the car ahead of it: with DRS from that car it
    # is the middle of a DRS train
    b["opponent_gap_s"] = b["opponent_gap_ahead"]
    b["defender_drs_available"] = b["drs_enabled"] & b["opponent_gap_s"].lt(DRS_GAP_S)
    # positive = follower on the softer compound / the fresher set / the faster car
    b["compound_step"] = hardness(b["opponent_compound"]) - hardness(b["compound"])
    b["tyre_age_diff"] = b["opponent_tyre_life"] - b["tyre_life"]
    b["pace_advantage_s"] = b["opponent_expected_lap_s"] - b["expected_lap_s"]
    b["gap_end_s"] = b["gap_s"] + b["lap_time_s"] - b["opponent_lap_time_s"]
    return b[BATTLE_COLUMNS].sort_values(RACE_KEYS + ["lap_number", "position"]).reset_index(drop=True)


def build_battles(laps):
    return extract_battles(add_expected_pace(laps))


def main():
    laps = pd.read_csv(LAPS_PATH)
    battles = build_battles(laps)
    battles.to_csv(BATTLES_PATH, index=False)
    print(f"Battles: {len(battles)}, passes: {int(battles['passed'].sum())}, "
          f"races: {battles['race_id'].nunique()}")


if __name__ == "__main__":
    main()
