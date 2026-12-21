"""Realism scorecard: seeded green races against the real Monza 2024 race.

Monza 2024 had no SC or VSC, so the races are run green (no sampled
periods) and every metric compares like with like. Each row has a
tolerance; a row marked as a known gap is a documented limitation (README,
Known limitations) that is outside its tolerance today.

    python -m src.realism [--races N]
"""

import argparse
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.race_simulator import (
    FRONT_CLOSE_LABEL,
    FRONT_POSITIONS,
    PROCESSED_LAPS_PATH,
    REAL_SC_STOPS_ON_CALL_LAP_PCT,
    REAL_STOPS_PER_SC,
    REAL_STOPS_UNDER_SC_PCT,
    REAL_STOPS_UNDER_VSC_PCT,
    RESULTS_PATH,
    build_setup,
    race_record,
    real_reference,
    simulate_race,
    run_validation,
    summarise,
)

REALISM_RACES = 40
SEED = 0
EARLY_PASS_KEY = "passes, laps 1-19"


@dataclass(frozen=True)
class Check:
    metric: str
    tolerance: float
    # a documented limitation, outside its tolerance today
    known_gap: bool = False


# Tolerances: about two simulated standard errors at 40 races plus what a
# single real race can tell apart (one race is one draw, not a mean). The
# stop rows use the real race's sampling error: the one-stop share of 19
# drivers has a binomial SE of 11 points, the first-stop median a bootstrap
# SE of 1.2 laps (tolerance 2 SE).
CHECKS = (
    Check("green lap median, s", 0.3),
    Check("green lap p10, s", 0.5),
    Check("green lap p90, s", 0.5),
    Check("HARD lap median, s", 0.3),
    Check("MEDIUM lap median, s", 0.3),
    Check("best lap per driver, median, s", 0.5),
    Check("lap 1 median, s", 1.5),
    Check("in-lap median, s", 1.0),
    Check("out-lap median, s", 1.5),
    Check("race time bias, lead-lap drivers, s", 5.0),
    Check("race time MAE, lead-lap drivers, s", 10.0),
    Check("winner time, s", 15.0),
    Check("P10 gap, s", 15.0),
    Check("Spearman vs official order", 0.15),
    Check("mean stops", 0.35),
    Check("passes per race", 10.0),
    Check("invalid strategies %", 0.0),
    Check("1-stop share %", 10.0),
    Check("first stop lap median", 2.5, known_gap=True),
    Check(EARLY_PASS_KEY, 3.0, known_gap=True),
    Check("front 6 laps within 1 s of the car ahead", 20.0, known_gap=True),
)


# SC/VSC behaviour, races with sampled periods, against the real 2023-24
# dry races of the pit model's check (Monza 2024 itself was green)
SC_CHECKS = (
    Check("stops under SC %, real SC mix", 3.0),
    Check("stops under VSC %", 3.0),
    Check("SC stops on the call lap %", 10.0),
    Check("stops per SC", 2.5),
)
REAL_SC = {
    "stops under SC %, real SC mix": REAL_STOPS_UNDER_SC_PCT,
    "stops under VSC %": REAL_STOPS_UNDER_VSC_PCT,
    "SC stops on the call lap %": REAL_SC_STOPS_ON_CALL_LAP_PCT,
    "stops per SC": REAL_STOPS_PER_SC,
}
SC_RACES = 60


def rows_of(checks, sim, observed):
    rows = []
    for check in checks:
        difference = sim[check.metric] - observed[check.metric]
        rows.append({
            "metric": check.metric, "real": observed[check.metric], "sim": sim[check.metric],
            "difference": difference, "tolerance": check.tolerance,
            "ok": bool(abs(difference) <= check.tolerance + 1e-9), "known_gap": check.known_gap,
        })
    return pd.DataFrame(rows).set_index("metric")


def lap_table(snapshots):
    # one row per car and completed lap: lap time, track status, pit flags
    snapshots = snapshots.sort_values(["scenario_id", "driver", "lap"])
    lap_time = snapshots.groupby(["scenario_id", "driver"])["total_time"].diff()
    lap_time = lap_time.fillna(snapshots["total_time"])
    running = snapshots["status"].eq("RUNNING") | (snapshots["lap"].eq(snapshots["lap"].max())
                                                   & lap_time.gt(0))
    return pd.DataFrame({
        "driver": snapshots["driver"], "scenario_id": snapshots["scenario_id"], "lap": snapshots["lap"],
        "lap_time": lap_time, "compound": snapshots["compound"],
        "green": snapshots["track_status"].eq("GREEN"),
        "pit_in": snapshots["pit_in"].astype(bool), "pit_out": snapshots["pit_out"].astype(bool),
    })[running]


def real_lap_table(laps):
    laps = laps[laps["LapTimeSeconds"].notna()]
    return pd.DataFrame({
        "driver": laps["Driver"], "scenario_id": "real", "lap": laps["LapNumber"],
        "lap_time": laps["LapTimeSeconds"], "compound": laps["Compound"],
        "green": ~laps["IsSafetyCarLap"].astype(bool),
        "pit_in": laps["IsPitInLap"].astype(bool), "pit_out": laps["IsPitOutLap"].astype(bool),
    })


def lap_metrics(table):
    racing = table[table["green"] & (table["lap"] > 1)]
    clean = racing[~racing["pit_in"] & ~racing["pit_out"]]["lap_time"]
    by_compound = racing[~racing["pit_in"] & ~racing["pit_out"]].groupby("compound")["lap_time"].median()
    best = racing[~racing["pit_in"] & ~racing["pit_out"]].groupby(["scenario_id", "driver"])["lap_time"].min()
    return {
        "green lap median, s": clean.median(),
        "green lap p10, s": clean.quantile(0.1),
        "green lap p90, s": clean.quantile(0.9),
        "HARD lap median, s": by_compound.get("HARD", np.nan),
        "MEDIUM lap median, s": by_compound.get("MEDIUM", np.nan),
        "best lap per driver, median, s": best.median(),
        "lap 1 median, s": table.loc[table["lap"].eq(1) & table["green"], "lap_time"].median(),
        "in-lap median, s": racing.loc[racing["pit_in"], "lap_time"].median(),
        "out-lap median, s": racing.loc[racing["pit_out"], "lap_time"].median(),
    }


def time_errors(times, real_times):
    # per lead-lap driver: simulated median race time - real race time
    return np.array([times[d] - real_times[d] for d in real_times if d in times])


def race_metrics(summary):
    return {
        "winner time, s": summary["winner_time"],
        "P10 gap, s": summary["p10_gap"],
        "Spearman vs official order": summary["spearman"],
        "mean stops": summary["mean stops"],
        "passes per race": summary["passes per race"],
        "invalid strategies %": summary["invalid strategies %"],
        "1-stop share %": summary["1 stop %"],
        "first stop lap median": summary["first stop lap median"],
        EARLY_PASS_KEY: summary[EARLY_PASS_KEY],
        "front 6 laps within 1 s of the car ahead": summary[FRONT_CLOSE_LABEL],
    }


def simulate_green(setup, official, n_races=REALISM_RACES, seed=SEED):
    # (validation records, snapshots of every race)
    front = [d for d, position in official.items() if position <= FRONT_POSITIONS]
    records, snapshots = [], []
    for run in range(n_races):
        result = simulate_race(setup, np.random.default_rng(seed + run), scenario_id=f"sim_{run}",
                               neutralisations=[])
        records.append(race_record(result, official, front))
        snapshots.append(result.snapshots)
    return records, pd.concat(snapshots, ignore_index=True)


def scorecard(n_races=REALISM_RACES, seed=SEED, laps=None, results=None, setup=None):
    laps = pd.read_csv(PROCESSED_LAPS_PATH) if laps is None else laps
    results = pd.read_csv(RESULTS_PATH) if results is None else results
    setup = build_setup("monza", laps, results) if setup is None else setup
    drivers = setup.grid["Abbreviation"].tolist()
    official_position = results.set_index("Abbreviation")["Position"].astype(int)
    official = {d: official_position[d] for d in drivers}

    records, snapshots = simulate_green(setup, official, n_races, seed)
    summary, _ = summarise(records)
    sim_times = summary.pop("times")
    real = real_reference(laps, results, setup.circuit, drivers)
    real_times = real.pop("times")

    errors = time_errors(sim_times, real_times)
    sim = {**lap_metrics(lap_table(snapshots)), **race_metrics(summary),
           "race time bias, lead-lap drivers, s": float(errors.mean()),
           "race time MAE, lead-lap drivers, s": float(np.abs(errors).mean())}
    # the real race against itself: no race time error
    observed = {**lap_metrics(real_lap_table(laps[laps["Driver"].isin(drivers)])), **race_metrics(real),
                "race time bias, lead-lap drivers, s": 0.0, "race time MAE, lead-lap drivers, s": 0.0}
    return rows_of(CHECKS, sim, observed)


def sc_scorecard(n_races=SC_RACES, seed=SEED, setup=None):
    results = pd.read_csv(RESULTS_PATH)
    setup = build_setup("monza", results=results) if setup is None else setup
    official_position = results.set_index("Abbreviation")["Position"].astype(int)
    official = {d: official_position[d] for d in setup.grid["Abbreviation"]}
    summary, _ = run_validation(setup, official, n_races, seed)["all"]
    return rows_of(SC_CHECKS, summary, REAL_SC)


def main():
    parser = argparse.ArgumentParser(description="Realism scorecard against Monza 2024")
    parser.add_argument("--races", type=int, default=REALISM_RACES)
    args = parser.parse_args()
    started = time.perf_counter()
    card = scorecard(args.races)
    sc_card = sc_scorecard()
    print(f"Realism scorecard: {args.races} seeded green races vs Monza 2024, {SC_RACES} races with sampled "
          f"SC/VSC vs the 2023-24 dry races ({time.perf_counter() - started:.1f} s)\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(card.to_string())
        print()
        print(sc_card.to_string())
    card = pd.concat([card, sc_card])
    passed = card["ok"] & ~card["known_gap"]
    print(f"\n{int(passed.sum())}/{int((~card['known_gap']).sum())} checks in tolerance; "
          f"known gaps in tolerance: {int((card['ok'] & card['known_gap']).sum())}/{int(card['known_gap'].sum())}")


if __name__ == "__main__":
    main()
