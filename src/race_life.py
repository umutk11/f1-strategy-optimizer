"""Each race's own tyre life, for replaying it (config/race_tyre_life.json).

The pit decision model scales every car's target stint by one factor per
race (pit_decision.fit_race_life: log factor ~ Normal(0, sd)). A forecast
has to draw it. A replay knows the race: its green-flag stops give the
factor's posterior, a normal with the shrunk mean of race_life_offsets and
the variance left after the race's stops (normal-normal update). The
simulator draws the factor from this posterior when the setup has it, so the
rivals stop as early or as late as the race's teams did, just as the pace
model uses the race's own lap times.

    python -m src.race_life    # rewrites config/race_tyre_life.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pit_decision import LAPS_PATH, green_stops, load_model, log_life_ratio, model_laps

ROOT = Path(__file__).resolve().parents[1]
RACE_LIFE_PATH = ROOT / "config" / "race_tyre_life.json"


def race_life_posteriors(laps, model):
    # {race_id: {circuit, season, stops, log_mean, sd}} from model_laps rows
    life = model["race_life"]
    stops = green_stops(laps)
    ratio = pd.Series(log_life_ratio(stops, model["target_stint_laps"]), index=stops.index)
    races = {}
    for race_id, race in stops.groupby("race_id"):
        n = len(race)
        if life["sd"] == 0:
            log_mean, sd = 0.0, 0.0
        else:
            # the same shrinkage as race_life_offsets, and its posterior sd
            weight = n / (n + life["noise_var"] / life["sd"] ** 2)
            log_mean = float(ratio[race.index].mean() * weight)
            sd = float(np.sqrt(1.0 / (n / life["noise_var"] + 1.0 / life["sd"] ** 2)))
        races[race_id] = {"circuit": race["circuit"].iloc[0], "season": int(race["season"].iloc[0]), "stops": n,
                          "log_mean": round(log_mean, 4), "sd": round(sd, 4)}
    return races


def load_race_life(path=RACE_LIFE_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))["races"]


def race_life_of(circuit, races=None):
    # the posterior of a circuit config's race (pit_model_circuit, season); None
    # when the race is not in the pit dataset
    races = load_race_life() if races is None else races
    for entry in races.values():
        if entry["circuit"] == circuit["pit_model_circuit"] and entry["season"] == circuit["season"]:
            return {"log_mean": entry["log_mean"], "sd": entry["sd"]}
    return None


def sample_life_factor(race_life, rng):
    # one draw, as pit_decision.sample_race_life_factor
    return float(np.exp(rng.normal(race_life["log_mean"], race_life["sd"])))


def main():
    model = load_model()
    races = race_life_posteriors(model_laps(pd.read_csv(LAPS_PATH)), model)
    RACE_LIFE_PATH.write_text(json.dumps({
        "description": "Each race's tyre life factor, posterior from its green-flag stops (src/race_life.py): "
                       "log factor ~ Normal(log_mean, sd), prior Normal(0, race_life.sd) of the pit decision model",
        "prior": model["race_life"],
        "races": races,
    }, indent=2) + "\n", encoding="utf-8")
    for race_id, entry in sorted(races.items(), key=lambda item: item[1]["log_mean"]):
        print(f"{race_id} {entry['circuit']:<20} {entry['stops']:>3} stops  factor {np.exp(entry['log_mean']):.3f} "
              f"(sd {entry['sd']:.3f})")


if __name__ == "__main__":
    main()
