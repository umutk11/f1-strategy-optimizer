"""Realism scorecard: seeded green races against the real Monza 2024 race.

Monza 2024 had no SC or VSC, so the races are run green (no sampled
periods) and every metric compares like with like. Each row has a
tolerance; a row marked as a known gap is a documented limitation (README,
Known limitations) that is outside its tolerance today.

Every row is the mean over several seeds (blocks of seeded races: seeds 0,
1000, 2000 and 3000 by default, as in docs/realism_gaps.md V9 section 10), so
one seed's noise does not decide a row near its tolerance; the tolerances are
the single-seed ones, so averaging only makes a check stricter.

    python -m src.realism [--races N] [--seeds 0 1000 2000 3000]
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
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
from src.overtake_data import add_expected_pace
from src.pit_data import LAPS_PATH
from src.traffic_geometry import geometric_pairs, race_summary

REALISM_RACES = 40
SEED = 0
# seed blocks of the scorecard, far enough apart that their races do not overlap
SEEDS = (0, 1000, 2000, 3000)
EARLY_PASS_KEY = "passes, laps 1-19"
MONZA_2024 = (2024, 16)
# informational rows (V10 §2-3 geometric traffic counts): no tolerance, not checks
GEOMETRY_METRICS = {
    "close_laps_per_car": "laps within 1 s of the car ahead per car (geometric)",
    "faster_follower_laps_per_car": "faster-follower laps within 3 s per car (geometric)",
}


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


def rows_of(checks, sims, observed):
    # sims: one metric dict per seed; a row scores the mean over the seeds,
    # "seed sd" is the spread between them (0 for a single seed)
    rows = []
    for check in checks:
        values = np.array([sim[check.metric] for sim in sims], dtype=float)
        sim = float(values.mean())
        difference = sim - observed[check.metric]
        rows.append({
            "metric": check.metric, "real": observed[check.metric], "sim": sim,
            "seed sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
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


def sim_geometry_laps(snapshots):
    # simulated races in the pit_data lap layout traffic_geometry counts on:
    # the car ahead is the car one position up at the timing line on the same
    # lap count (equal laps_down); one race per scenario
    s = snapshots[snapshots["status"].eq("RUNNING")].sort_values(["scenario_id", "lap", "position"])
    lap_time = snapshots.sort_values(["scenario_id", "driver", "lap"]).groupby(
        ["scenario_id", "driver"])["total_time"].diff().reindex(s.index)
    by_lap = s.groupby(["scenario_id", "lap"])
    same_lap = by_lap["laps_down"].shift().eq(s["laps_down"])
    return pd.DataFrame({
        "season": 0, "round": pd.factorize(s["scenario_id"])[0], "driver": s["driver"], "team": s["driver"],
        "lap_number": s["lap"], "position": s["position"], "compound": s["compound"],
        "tyre_life": s["tyre_age"], "lap_time_s": lap_time.where(s["lap"].gt(1), s["total_time"]),
        "pit_in_raw": s["pit_in"].astype(bool), "pit_out_lap": s["pit_out"].astype(bool), "wet_lap": False,
        "track_status": s["track_status"].astype(str).str.lower(),
        "car_ahead": by_lap["driver"].shift().where(same_lap),
        "gap_ahead": s["interval_to_ahead"].where(same_lap),
    }).reset_index(drop=True)


def geometry_metrics(laps):
    pairs = geometric_pairs(add_expected_pace(laps))
    summary = race_summary(pairs)
    return {label: summary[key] for key, label in GEOMETRY_METRICS.items()}


def real_geometry_metrics():
    laps = pd.read_csv(LAPS_PATH)
    return geometry_metrics(laps[laps["season"].eq(MONZA_2024[0]) & laps["round"].eq(MONZA_2024[1])])


def info_rows(sims, observed):
    rows = rows_of([Check(m, np.nan) for m in GEOMETRY_METRICS.values()], sims, observed)
    return rows.drop(columns=["tolerance", "ok", "known_gap"])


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


def seed_metrics(setup, official, real_times, n_races, seed):
    # the simulated side of every green row for one seed block
    records, snapshots = simulate_green(setup, official, n_races, seed)
    summary, _ = summarise(records)
    errors = time_errors(summary.pop("times"), real_times)
    return {**lap_metrics(lap_table(snapshots)), **race_metrics(summary),
            **geometry_metrics(sim_geometry_laps(snapshots)),
            "race time bias, lead-lap drivers, s": float(errors.mean()),
            "race time MAE, lead-lap drivers, s": float(np.abs(errors).mean())}


def default_workers(seeds):
    # one process per seed, at most half the logical CPUs (about the physical cores)
    return max(1, min(len(seeds), (os.cpu_count() or 1) // 2))


def map_seeds(function, seeds, *args, workers=None):
    # function(*args, seed) for every seed, in order; the seeds are independent,
    # so the result does not depend on the number of processes
    workers = default_workers(seeds) if workers is None else workers
    if workers <= 1 or len(seeds) <= 1:
        return [function(*args, seed) for seed in seeds]
    with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
        return list(pool.map(function, *([arg] * len(seeds) for arg in args), seeds))


def scorecard(n_races=REALISM_RACES, seeds=SEEDS, laps=None, results=None, setup=None, workers=None):
    laps = pd.read_csv(PROCESSED_LAPS_PATH) if laps is None else laps
    results = pd.read_csv(RESULTS_PATH) if results is None else results
    setup = build_setup("monza", laps, results) if setup is None else setup
    drivers = setup.grid["Abbreviation"].tolist()
    official_position = results.set_index("Abbreviation")["Position"].astype(int)
    official = {d: official_position[d] for d in drivers}

    real = real_reference(laps, results, setup.circuit, drivers)
    real_times = real.pop("times")
    sims = map_seeds(seed_metrics, seeds, setup, official, real_times, n_races, workers=workers)
    # the real race against itself: no race time error
    observed = {**lap_metrics(real_lap_table(laps[laps["Driver"].isin(drivers)])), **race_metrics(real),
                "race time bias, lead-lap drivers, s": 0.0, "race time MAE, lead-lap drivers, s": 0.0}
    card = rows_of(CHECKS, sims, observed)
    # informational only: kept beside the checks, never scored
    card.attrs["info"] = info_rows(sims, real_geometry_metrics())
    return card


def sc_seed_summary(setup, official, n_races, seed):
    return run_validation(setup, official, n_races, seed)["all"][0]


def sc_scorecard(n_races=SC_RACES, seeds=SEEDS, setup=None, workers=None):
    results = pd.read_csv(RESULTS_PATH)
    setup = build_setup("monza", results=results) if setup is None else setup
    official_position = results.set_index("Abbreviation")["Position"].astype(int)
    official = {d: official_position[d] for d in setup.grid["Abbreviation"]}
    sims = map_seeds(sc_seed_summary, seeds, setup, official, n_races, workers=workers)
    return rows_of(SC_CHECKS, sims, REAL_SC)


def main():
    parser = argparse.ArgumentParser(description="Realism scorecard against Monza 2024")
    parser.add_argument("--races", type=int, default=REALISM_RACES, help="green races per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="seed blocks; each row is the mean over them")
    parser.add_argument("--workers", type=int, default=None,
                        help="processes, one seed each (default: one per seed, at most half the CPUs)")
    args = parser.parse_args()
    started = time.perf_counter()
    card = scorecard(args.races, args.seeds, workers=args.workers)
    sc_card = sc_scorecard(seeds=args.seeds, workers=args.workers)
    print(f"Realism scorecard, mean of {len(args.seeds)} seeds ({', '.join(map(str, args.seeds))}): "
          f"{args.races} seeded green races per seed vs Monza 2024, {SC_RACES} races with sampled "
          f"SC/VSC per seed vs the 2023-24 dry races ({time.perf_counter() - started:.1f} s)\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(card.to_string())
        print("\nInformational (no tolerance):")
        print(card.attrs["info"].to_string())
        print()
        print(sc_card.to_string())
    card = pd.concat([card, sc_card])
    passed = card["ok"] & ~card["known_gap"]
    print(f"\n{int(passed.sum())}/{int((~card['known_gap']).sum())} checks in tolerance; "
          f"known gaps in tolerance: {int((card['ok'] & card['known_gap']).sum())}/{int(card['known_gap'].sum())}")


if __name__ == "__main__":
    main()
