"""How lap 1 reorders the grid, in the real races and under the start model.

For every dry 2023-24 race with a green lap 1: grid slot (OpenF1
starting_grid), position at the end of lap 1 and race pace (median clean
green lap) per driver. Three pooled statistics describe the reordering:

- beta: slope of the places gained on lap 1 on the places the grid has the
  driver out of pace order (0 = lap 1 keeps the grid, 1 = it sorts by pace);
- the mean absolute change of place on lap 1;
- the share of neighbours after lap 1 where the car behind is more than
  0.3 s/lap faster (what the first laps then have to sort out).

The simulator's start model orders lap 1 by grid slot x grid_slot_s + pace +
Normal(0, noise_std) (race_simulator.raw_lap_time). Applied to the real
grids and paces it is checked against the real statistics
(tests/test_start_order.py).

    python -m src.start_order    # rebuilds data/reference/lap1_order_2023_2024.csv (needs data/cache/openf1)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pit_data import LAPS_PATH

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "openf1"
ORDER_PATH = ROOT / "data" / "reference" / "lap1_order_2023_2024.csv"
MISORDER_PACE_S = 0.3
# a driver this far off the race's median pace had damage or a problem
PACE_OUTLIER_S = 3.0


def lap1_order(laps, cache_dir=CACHE_DIR):
    rows = []
    for race_dir in sorted(Path(cache_dir).iterdir()):
        grid_path = race_dir / "starting_grid.json"
        if not grid_path.exists():
            continue
        session = json.loads((race_dir / "session.json").read_text(encoding="utf-8"))
        acronym = {d["driver_number"]: d["name_acronym"]
                   for d in json.loads((race_dir / "drivers.json").read_text(encoding="utf-8"))}
        grid = {acronym.get(row["driver_number"]): row["position"]
                for row in json.loads(grid_path.read_text(encoding="utf-8"))}
        race = laps[laps["season"].eq(session["year"]) & laps["round"].eq(session["round"])]
        if race.empty:
            continue
        clean = race[race["lap_number"].gt(1) & race["track_status"].eq("green")
                     & ~race["pitted_this_lap"].astype(bool) & ~race["pit_out_lap"].astype(bool)]
        pace = clean.groupby("driver")["lap_time_s"].median()
        first = race[race["lap_number"].eq(1)].set_index("driver")
        if not first["track_status"].eq("green").all():
            continue
        for driver, lap in first.iterrows():
            if driver in grid and driver in pace.index and not np.isnan(lap["position"]):
                rows.append({"race_id": f"{session['year']}-{session['round']:02d}",
                             "circuit": session["circuit_short_name"], "driver": driver, "grid": grid[driver],
                             "lap1_position": int(lap["position"]), "pace_s": round(float(pace[driver]), 3)})
    table = pd.DataFrame(rows)
    off = (table["pace_s"] - table.groupby("race_id")["pace_s"].transform("median")).abs()
    return table[off < PACE_OUTLIER_S].reset_index(drop=True)


def reorder_stats(table, order_column):
    # (beta, mean |change of place|, misordered neighbours) pooled over races
    x, y, change, misordered = [], [], [], []
    for _, race in table.groupby("race_id"):
        grid, pace, after = race["grid"].rank(), race["pace_s"].rank(), race[order_column].rank()
        x.append(grid - pace)
        y.append(grid - after)
        change.append((grid - after).abs())
        ordered = race.sort_values(order_column)["pace_s"].to_numpy()
        misordered.append(np.mean(ordered[1:] < ordered[:-1] - MISORDER_PACE_S))
    x, y = pd.concat(x), pd.concat(y)
    return {"beta": float((x * y).sum() / (x * x).sum()), "mean_change": float(pd.concat(change).mean()),
            "misordered": float(np.mean(misordered))}


def start_model_order(table, start_model, rng):
    # lap-1 order under the start model: the same terms as raw_lap_time on
    # lap 1 (the race-wide loss and the shared lap terms cancel in the order)
    pace = table["pace_s"] - table.groupby("race_id")["pace_s"].transform("median")
    time = (start_model.grid_slot_s * (table["grid"] - 1) + pace
            + rng.normal(0.0, start_model.noise_std, len(table)))
    return time.groupby(table["race_id"]).rank(method="first")


def simulated_stats(table, start_model, rng, draws=30):
    stats = [reorder_stats(table.assign(simulated=start_model_order(table, start_model, rng)), "simulated")
             for _ in range(draws)]
    return {key: float(np.mean([s[key] for s in stats])) for key in stats[0]}


def race_bootstrap(table, rng, draws=2000):
    # race-cluster bootstrap of the real statistics: {stat: (p10, p90)}
    races = {race_id: race for race_id, race in table.groupby("race_id")}
    ids = list(races)
    samples = []
    for draw in range(draws):
        picked = rng.choice(ids, len(ids))
        sample = pd.concat([races[r].assign(race_id=f"{r}#{i}") for i, r in enumerate(picked)])
        samples.append(reorder_stats(sample, "lap1_position"))
    return {key: tuple(np.quantile([s[key] for s in samples], [0.1, 0.9])) for key in samples[0]}


def main():
    from src.race_simulator import build_setup

    table = lap1_order(pd.read_csv(LAPS_PATH))
    ORDER_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(ORDER_PATH, index=False)
    start_model = build_setup("monza").start_model
    rng = np.random.default_rng(0)
    real = reorder_stats(table, "lap1_position")
    interval = race_bootstrap(table, rng, 500)
    simulated = simulated_stats(table, start_model, rng)
    print(f"{table['race_id'].nunique()} races, {len(table)} drivers; start model {start_model}")
    for key in real:
        print(f"{key:<13} real {real[key]:.3f} (80% {interval[key][0]:.3f}-{interval[key][1]:.3f})  "
              f"start model {simulated[key]:.3f}")


if __name__ == "__main__":
    main()
