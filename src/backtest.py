"""Backtest (Phase 11): the simulator and the Monte Carlo optimiser against past races.

For each race: the real pit strategies (from the lap data), the model's
recommended strategy for the target drivers (Phase 9 run), the finishing order
and race times of seeded simulations (every car on the pit model, and every car
forced onto its real strategy) against the official result, and the real
strategy of each target scored on the same seeds as the recommended one.

Run: python -m src.backtest [--races monza_2024 monza_2023] [--scenarios 100]
[--sim-races 100] [--seed 0] [--workers 8]. See docs/backtest.md.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing import prepare_laps, validate_laps
from src.models import FINISHED, OUTPUTS_DIR, PROCESSED_LAPS_PATH, REFERENCE_DIR, RESULTS_PATH, first_existing
from src.monte_carlo import run_monte_carlo
from src.optimizer import evaluate_strategy, paired, summarise
from src.pit_data import CACHE_DIR, fetch_json, openf1_to_laps, read_race
from src.race_simulator import build_setup, race_summary, real_reference, simulate_race, strategy_text
from src.strategy import as_stints, strategy_from_pit_log, validate_strategy
from src.strategy_generator import generate_strategies, setup_bounds, strategy_id


SEED = 0
# Monte Carlo scenarios of the optimiser run (the Phase 9 "quick" mode) and
# seeded races of each whole-field simulation
SCENARIOS = 100
SIM_RACES = 100
# Races: the circuits.json key, where the lap data comes from and the target
# drivers. Monza 2023 is the same circuit as the built-in case, so every
# circuit-level model (pit decision, stint limits, SC, follow model, overtake
# factor, pace variability scale) has its entry; only the lap data, the grid
# and the season (DRS lockout, circuit covariates) change.
RACES = {
    "monza_2024": {"circuit": "monza", "source": "fastf1", "targets": ["LEC"]},
    "monza_2023": {"circuit": "monza_2023", "source": "openf1", "session_key": 9157, "meeting_key": 1218,
                   "targets": ["VER", "SAI"]},
}


# ---------------------------------------------------------------- data

def starting_grid(race_dir, meeting_key):
    # {driver_number: grid slot} from OpenF1's starting_grid (cached next to
    # the race's other endpoints; downloaded once if missing)
    path = Path(race_dir) / "starting_grid.json"
    if not path.exists():
        rows = fetch_json("starting_grid", {"meeting_key": meeting_key})
        if not rows:
            # an empty answer would put every car in the pit lane; do not cache it
            raise RuntimeError(f"OpenF1 returned no starting grid for meeting {meeting_key}")
        path.write_text(json.dumps(rows), encoding="utf-8")
    grid = json.loads(path.read_text(encoding="utf-8"))
    return {int(row["driver_number"]): int(row["position"]) for row in grid}


def openf1_results(raw, grid):
    # FastF1-style results (Abbreviation, TeamName, GridPosition, Position,
    # Status); unclassified cars are placed after the classified ones (DNF by
    # laps completed, then DNS), as FastF1 does
    result = raw["session_result"].copy()
    drivers = raw["drivers"].drop_duplicates("driver_number").set_index("driver_number")
    total_laps = int(result["number_of_laps"].max())
    flags = result[["dnf", "dns", "dsq"]].fillna(False).astype(bool)
    status = np.select(
        [flags["dns"], flags["dnf"] | flags["dsq"], result["number_of_laps"].lt(total_laps)],
        ["Did not start", "Retired", "+1 Lap"],
        default="Finished",
    )
    results = pd.DataFrame({
        "Abbreviation": result["driver_number"].map(drivers["name_acronym"]),
        "TeamName": result["driver_number"].map(drivers["team_name"]),
        # 0 = pit-lane start (not on the starting grid)
        "GridPosition": result["driver_number"].map(grid).fillna(0).astype(float),
        "Position": pd.to_numeric(result["position"], errors="coerce"),
        "Status": status,
        "Laps": result["number_of_laps"],
        # official race time of a lead-lap finisher (time penalties included)
        "RaceTimeSeconds": pd.to_numeric(result["duration"], errors="coerce"),
    })
    order = results.assign(dns=flags["dns"].to_numpy()).sort_values(
        ["Position", "dns", "Laps"], ascending=[True, True, False], na_position="last")
    order["Position"] = range(1, len(order) + 1)
    return order.drop(columns="dns").reset_index(drop=True)


def time_penalties(race_control, drivers):
    # {driver: seconds} of the stewards' time penalties in the race control messages
    text = race_control["message"].fillna("").str.upper()
    found = text.str.extract(r"FIA STEWARDS: (\d+) SECOND TIME PENALTY FOR CAR (\d+)").dropna()
    penalties = {}
    for seconds, number in found.itertuples(index=False):
        driver = drivers.get(int(number))
        penalties[driver] = penalties.get(driver, 0) + int(seconds)
    return penalties


def fill_final_laps(laps, results, penalties):
    # OpenF1 leaves out the last lap of some lead-lap finishers (Monza 2023:
    # 7 cars, lap 51). It is rebuilt from the official race time less the
    # driver's time penalties and the laps before it, on the previous lap's tyre.
    rows = []
    for row in results.dropna(subset=["RaceTimeSeconds"]).itertuples():
        own = laps[laps["Driver"].eq(row.Abbreviation)].sort_values("LapNumber")
        if len(own) != row.Laps - 1 or own["LapNumber"].max() != row.Laps - 1:
            continue
        last = own.iloc[-1]
        lap_time = row.RaceTimeSeconds - penalties.get(row.Abbreviation, 0) - own["LapTimeSeconds"].sum()
        start = last["LapStartSeconds"] + last["LapTimeSeconds"]
        rows.append({**last.to_dict(), "LapNumber": row.Laps, "LapTimeSeconds": lap_time, "LapStartSeconds": start,
                     "LapEndSeconds": start + lap_time, "TyreLife": last["TyreLife"] + 1, "IsPitInLap": False,
                     "IsPitOutLap": False, "PitLaneSeconds": np.nan, "Position": np.nan})
    return pd.concat([laps, pd.DataFrame(rows, columns=laps.columns)], ignore_index=True) if rows else laps


def openf1_race(race_dir, grid):
    # laps and results of a cached OpenF1 race in the layout of the FastF1
    # Monza 2024 files, processed by data_processing.prepare_laps
    raw = read_race(race_dir)
    results = openf1_results(raw, grid)
    total_laps = int(results["Laps"].max())
    laps = openf1_to_laps(raw)
    # OpenF1 lists an untimed lap after the flag (and none for a DNS)
    laps = laps[laps["LapNumber"].le(total_laps) & laps["LapTimeSeconds"].notna()].copy()
    drivers = raw["drivers"].drop_duplicates("driver_number").set_index("driver_number")["name_acronym"].to_dict()
    laps = fill_final_laps(laps, results, time_penalties(raw["race_control"], drivers))
    seconds = lambda column: pd.to_timedelta(laps[column], unit="s").astype(str)
    laps["LapTime"] = seconds("LapTimeSeconds")
    laps["LapStartTime"] = seconds("LapStartSeconds")
    # the pit-lane times are not in the laps endpoint: mark the stop at the
    # line (prepare_laps only needs which laps they are)
    laps["PitInTime"] = laps["LapStartTime"].where(laps["IsPitInLap"])
    laps["PitOutTime"] = laps["LapStartTime"].where(laps["IsPitOutLap"])
    for column in ["Sector1Time", "Sector2Time", "Sector3Time"]:
        laps[column] = np.nan
    laps["IsAccurate"] = True
    laps = laps.drop(columns=["IsPitInLap", "IsPitOutLap"])
    processed = prepare_laps(laps, results)
    validate_laps(processed)
    return processed, results


def openf1_race_dir(session_key):
    # the tracked copy of the race's OpenF1 files, else the download cache
    return first_existing(REFERENCE_DIR / "openf1" / str(session_key), CACHE_DIR / str(session_key))


def load_race(name):
    race = RACES[name]
    if race["source"] == "fastf1":
        return pd.read_csv(PROCESSED_LAPS_PATH), pd.read_csv(RESULTS_PATH)
    race_dir = openf1_race_dir(race["session_key"])
    return openf1_race(race_dir, starting_grid(race_dir, race["meeting_key"]))


# ---------------------------------------------------------------- real strategies

def real_strategies(laps, drivers=None):
    # {driver: [Stint]} from the lap data: a stop at the end of every pit-in
    # lap, the next lap's compound and its tyre age (TyreLife - 1) at fitting
    strategies = {}
    for driver, group in laps.sort_values("LapNumber").groupby("Driver"):
        if drivers is not None and driver not in drivers:
            continue
        by_lap = group.set_index("LapNumber")
        stops = []
        for lap in by_lap.index[by_lap["IsPitInLap"].astype(bool)]:
            if lap + 1 in by_lap.index:
                after = by_lap.loc[lap + 1]
                stops.append({"driver": driver, "lap": int(lap), "new_compound": after["Compound"],
                              "new_tyre_age": int(after["TyreLife"]) - 1})
        first = by_lap.iloc[0]
        strategies[driver] = strategy_from_pit_log(driver, first["Compound"], int(by_lap.index.max()), stops,
                                                   int(first["TyreLife"]) - 1)
    return strategies


def modelled_strategy(stints, compounds):
    # The race's pace model only knows some compounds (Medium and Hard at
    # Monza); a stint on another one (STR's 2-lap Soft run at the end of Monza
    # 2024) is run on the softest known compound so the real strategy can be forced
    known = [c for c in ("SOFT", "MEDIUM", "HARD") if c in compounds]
    return [s._replace(compound=s.compound if s.compound in compounds else known[0]) for s in as_stints(stints)]


def strategy_key(stints):
    # "M-H_p15" for a strategy, as the candidate ids
    stints = as_stints(stints)
    return strategy_id([s.compound for s in stints], np.cumsum([s.laps for s in stints[:-1]]).tolist())


def in_candidate_set(stints, total_laps, bounds, start_age=0):
    # is the strategy one the optimiser could pick on a 1-lap grid (stint bounds, 1-3 stops)
    return strategy_key(stints) in {c.id for c in generate_strategies(total_laps, bounds, start_age, step=1)}


# ---------------------------------------------------------------- comparison helpers

def position_errors(simulated, official):
    # Spearman and mean |error| over the drivers in both ({driver: position})
    drivers = [d for d in simulated if d in official]
    sim = np.array([simulated[d] for d in drivers], dtype=float)
    real = np.array([official[d] for d in drivers], dtype=float)
    rho = float(np.corrcoef(pd.Series(sim).rank(), pd.Series(real).rank())[0, 1])
    return {"spearman": rho, "position_mae": float(np.abs(sim - real).mean()), "drivers": len(drivers)}


def time_errors(simulated, real):
    # mean bias and mean |error| of race times ({driver: seconds}) on the drivers in both
    drivers = [d for d in simulated if d in real]
    diff = np.array([simulated[d] - real[d] for d in drivers], dtype=float)
    return {"time_bias_s": float(diff.mean()), "time_mae_s": float(np.abs(diff).mean()), "drivers": len(drivers)}


def strategy_rank(score_value, table_scores):
    # 1-based rank of a score among the finalists' scores: 1 + the number of
    # strictly better scores, so a finalist scored against its own table keeps its rank
    return int(1 + np.sum(np.asarray(table_scores, dtype=float) < score_value))


def compare_strategy(real_rows, best_rows, objective="time", risk_weight=0.5):
    # the real strategy against the recommended one on the same seeds
    real_rows = real_rows.sort_values("seed").reset_index(drop=True)
    best_rows = best_rows.sort_values("seed").reset_index(drop=True)
    if real_rows["seed"].tolist() != best_rows["seed"].tolist():
        raise ValueError("the real and the recommended strategy must be scored on the same seeds")
    real, best = summarise(real_rows, risk_weight), summarise(best_rows, risk_weight)
    time_gap, time_se = paired(real_rows, best_rows, "race_time")
    position_gap, position_se = paired(real_rows, best_rows, "position")
    return {
        "score_real": real[f"score_{objective}"],
        "score_recommended": best[f"score_{objective}"],
        "score_gap": real[f"score_{objective}"] - best[f"score_{objective}"],
        "time_gap_s": time_gap,
        "time_gap_se_s": time_se,
        "position_gap": position_gap,
        "position_gap_se": position_se,
        "mean_race_time_real": real["mean_race_time"],
        "mean_race_time_recommended": best["mean_race_time"],
        "mean_position_real": real["mean_position"],
        "mean_position_recommended": best["mean_position"],
        "p_win_real": real["p_win"],
        "p_win_recommended": best["p_win"],
    }


# ---------------------------------------------------------------- whole-field simulations

def simulate_field(setup, official, n_races, seed, forced=None):
    # n green races (the backtested races had no SC/VSC); per race the order
    # metrics and per driver the position, race time and strategy
    races, drivers = [], []
    for run in range(n_races):
        result = simulate_race(setup, np.random.default_rng(seed + run), forced_strategies=forced,
                               scenario_id=f"backtest_{run}", neutralisations=[])
        races.append({"seed": seed + run, **race_summary(result.race, official)})
        for car in result.race.cars:
            if car.status != FINISHED:
                continue
            strategy = result.strategies.get(car.driver)
            drivers.append({"seed": seed + run, "driver": car.driver, "position": car.position,
                            "race_time": car.total_time if car.laps_down == 0 else np.nan,
                            "stops": car.pit_stops, "strategy": strategy_text(strategy) if strategy else ""})
    return pd.DataFrame(races), pd.DataFrame(drivers)


def field_summary(races, drivers, real, official):
    # one row: order and time errors of a set of simulated races vs the real race
    median_time = drivers.groupby("driver")["race_time"].median().dropna().to_dict()
    times = time_errors(median_time, real["times"])
    front = {d: t for d, t in median_time.items() if official.get(d, 99) <= 6}
    winners = races["winner"].value_counts(normalize=True)
    return {
        "races": len(races),
        "spearman": races["spearman"].mean(),
        "position_mae": races["position_mae"].mean(),
        "real_winner": real["winner"],
        "sim_winner": winners.index[0],
        "sim_winner_share": winners.iloc[0],
        "real_winner_share": winners.get(real["winner"], 0.0),
        "real_winner_time_s": real["winner_time"],
        "sim_winner_time_median_s": races["winner_time"].median(),
        "sim_winner_time_p10_s": races["winner_time"].quantile(0.1),
        "sim_winner_time_p90_s": races["winner_time"].quantile(0.9),
        "lead_lap_time_bias_s": times["time_bias_s"],
        "lead_lap_time_mae_s": times["time_mae_s"],
        "top6_time_bias_s": time_errors(front, real["times"])["time_bias_s"] if front else np.nan,
    }


def driver_table(name, official, real, strategies, free, forced):
    rows = []
    for driver, position in sorted(official.items(), key=lambda item: item[1]):
        row = {"race": name, "driver": driver, "official_position": position,
               "real_time_s": real["times"].get(driver, np.nan),
               "real_strategy": strategy_text(strategies[driver]) if driver in strategies else ""}
        for label, table in (("free", free), ("forced", forced)):
            own = table[table["driver"].eq(driver)]
            row[f"{label}_mean_position"] = own["position"].mean()
            row[f"{label}_median_position"] = own["position"].median()
            row[f"{label}_p_win"] = own["position"].eq(1).mean()
            row[f"{label}_median_time_s"] = own["race_time"].dropna().median()
            row[f"{label}_mean_stops"] = own["stops"].mean()
        row["free_top_strategy"] = free.loc[free["driver"].eq(driver), "strategy"].mode().iloc[0] \
            if (free["driver"] == driver).any() else ""
        rows.append(row)
    table = pd.DataFrame(rows)
    table["free_time_error_s"] = table["free_median_time_s"] - table["real_time_s"]
    table["forced_time_error_s"] = table["forced_median_time_s"] - table["real_time_s"]
    return table


# ---------------------------------------------------------------- one race

def backtest_race(name, n_scenarios=SCENARIOS, sim_races=SIM_RACES, seed=SEED, workers=1, log=print):
    started = time.perf_counter()
    spec = RACES[name]
    laps, results = load_race(name)
    setup = build_setup(spec["circuit"], laps, results)
    simulated = setup.grid["Abbreviation"].tolist()
    official_all = results.set_index("Abbreviation")["Position"].astype(int)
    classified = set(results.loc[results["Status"].ne("Retired") & results["Status"].ne("Did not start"),
                                 "Abbreviation"])
    official = {d: int(official_all[d]) for d in simulated if d in classified}
    started_cars = results[results["Abbreviation"].isin(laps.loc[laps["LapNumber"].eq(1), "Driver"])]
    real = real_reference(laps, started_cars, setup.circuit, simulated)
    strategies = real_strategies(laps, simulated)
    compounds = setup.pace_model.compound_offset
    forced = {d: modelled_strategy(s, compounds) for d, s in strategies.items() if d in official}
    log(f"{name}: {len(simulated)} simulated cars, real winner {real['winner']} in {real['winner_time']:.1f} s")

    free_races, free_drivers = simulate_field(setup, official, sim_races, seed)
    forced_races, forced_drivers = simulate_field(setup, official, sim_races, seed, forced)
    summary = pd.DataFrame([
        {"race": name, "mode": "free", **field_summary(free_races, free_drivers, real, official)},
        {"race": name, "mode": "forced_real", **field_summary(forced_races, forced_drivers, real, official)},
    ])
    drivers = driver_table(name, official, real, strategies, free_drivers, forced_drivers)
    log(f"{name}: whole-field simulations done ({time.perf_counter() - started:.0f} s)")

    total_laps = setup.circuit["total_laps"]
    bounds = setup_bounds(setup)
    strategy_rows, finalist_tables = [], []
    for driver in spec["targets"]:
        mc = run_monte_carlo(driver, circuit=spec["circuit"], n_scenarios=n_scenarios, seed=seed, workers=workers,
                             progress=False, setup=setup, log=lambda message: None)
        table, scenarios = mc.table, mc.scenarios
        best = table.iloc[0]
        stints = strategies[driver]
        seeds = list(range(seed, seed + n_scenarios))
        real_rows = evaluate_strategy(setup, driver, modelled_strategy(stints, compounds), seeds)
        best_rows = scenarios[scenarios["id"].eq(best["id"])]
        comparison = compare_strategy(real_rows, best_rows)
        green = real_rows["kind"].eq("green").to_numpy()
        green_gap = paired(real_rows[green], best_rows.sort_values("seed")[green], "race_time")
        real_id = strategy_key(stints)
        strategy_rows.append({
            "race": name, "driver": driver, "official_position": official.get(driver),
            "real_strategy": strategy_text(stints), "real_id": real_id,
            "real_strategy_valid": not validate_strategy(stints, total_laps,
                                                         setup.pit_model["constraints"]["max_stint_laps"]),
            "real_in_candidate_set": in_candidate_set(stints, total_laps, bounds, stints[0].start_age),
            "recommended_id": best["id"], "recommended_strategy": best["strategy"],
            "real_rank_among_finalists": strategy_rank(comparison["score_real"], table["score"]),
            "finalists": len(table),
            "real_is_finalist": real_id in set(table["id"]),
            **comparison,
            "green_scenarios": int(green.sum()),
            "green_time_gap_s": green_gap[0],
            "green_time_gap_se_s": green_gap[1],
            "real_race_time_s": real["times"].get(driver, np.nan),
            "scenarios": n_scenarios,
            "mc_races": mc.races,
            "mc_elapsed_s": mc.elapsed,
        })
        real_summary = summarise(real_rows)
        finalist_tables.append(pd.concat([
            table.assign(race=name, driver=driver, real=False),
            pd.DataFrame([{"id": f"real {real_id}", "stops": len(stints) - 1, "strategy": strategy_text(stints),
                           **real_summary, "score": real_summary["score_time"], "race": name, "driver": driver,
                           "real": True}]),
        ], ignore_index=True))
        log(f"{name} {driver}: recommended {best['id']}, real {real_id} "
            f"({comparison['time_gap_s']:+.1f} s, SE {comparison['time_gap_se_s']:.1f}); {mc.races} races in "
            f"{mc.elapsed:.0f} s")

    elapsed = time.perf_counter() - started
    summary["elapsed_s"] = elapsed
    return {"summary": summary, "drivers": drivers, "strategies": pd.DataFrame(strategy_rows),
            "finalists": pd.concat(finalist_tables, ignore_index=True), "elapsed": elapsed}


def run_backtest(races=tuple(RACES), n_scenarios=SCENARIOS, sim_races=SIM_RACES, seed=SEED, workers=1, log=print):
    parts = [backtest_race(name, n_scenarios, sim_races, seed, workers, log) for name in races]
    return {key: pd.concat([p[key] for p in parts], ignore_index=True)
            for key in ("summary", "drivers", "strategies", "finalists")}


def save_backtest(result, out_dir=OUTPUTS_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: out_dir / f"backtest_{key}.csv" for key in result}
    for key, path in paths.items():
        result[key].to_csv(path, index=False)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Backtest the simulator and the optimiser on past races")
    parser.add_argument("--races", nargs="+", choices=list(RACES), default=list(RACES))
    parser.add_argument("--scenarios", type=int, default=SCENARIOS, help="Monte Carlo scenarios per target driver")
    parser.add_argument("--sim-races", type=int, default=SIM_RACES, help="seeded races per whole-field simulation")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    started = time.perf_counter()
    result = run_backtest(args.races, args.scenarios, args.sim_races, args.seed, args.workers)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 2):
        print("\nFinishing order and race time (green races; free = every car on the pit model, "
              "forced_real = every car on its real strategy):")
        print(result["summary"].drop(columns="elapsed_s").to_string(index=False))
        print("\nPer driver:")
        print(result["drivers"][["race", "driver", "official_position", "real_strategy", "free_mean_position",
                                 "forced_mean_position", "free_time_error_s", "forced_time_error_s",
                                 "free_top_strategy"]].to_string(index=False))
        print("\nReal strategy vs the recommended one (same seeds, sampled SC/VSC):")
        print(result["strategies"][["race", "driver", "real_strategy", "recommended_id", "real_rank_among_finalists",
                                    "finalists", "score_gap", "time_gap_s", "time_gap_se_s", "position_gap",
                                    "position_gap_se", "green_time_gap_s", "green_time_gap_se_s",
                                    "real_in_candidate_set"]].to_string(index=False))
    for path in save_backtest(result).values():
        print(f"Saved {path.relative_to(OUTPUTS_DIR.parent)}")
    print(f"Backtest done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
