"""Per-driver traits beyond the car (V12), from config/driver_traits.json.

Research-based priors (docs/driver_research_2024.md) combined with the
2023-24 data estimates where the audit finds a signal
(docs/driver_traits_audit.md), each kept inside the audit's plausible range.
The simulator applies them, for every car alike, when DRIVER_TRAITS is on:

- start_s: added to the lap-1 time (race_simulator.raw_lap_time);
- degradation_multiplier: on the compound's degradation slope, centred on
  the race's mean tyre life so the driver's race pace level is unchanged;
- attack / defence: the driver's own parts in the overtaking ratings
  (config/driver_profiles.json path, battle_ratings);
- consistency_multiplier: on driver_scale (the lap-noise spread);
- follow_loss_s: added to a held-up lap (<= held_up_gap_s behind, not passed);
- error_multiplier: on the base rate of big-loss laps (a mistake costing
  a lap-time loss drawn from the measured big-loss laps);
- stint_length_multiplier (V13): on the pit model's target tyre life of the
  driver's own model-driven stops (race_simulator.pit_features), so a tyre
  saver runs longer stints; a target's forced or reactive plan is not moved.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAITS_PATH = ROOT / "config" / "driver_traits.json"
# one switch for every trait; False reproduces the simulator without them
DRIVER_TRAITS = True

NEUTRAL = {"start_s": 0.0, "degradation_multiplier": 1.0, "attack": 0.0, "defence": 0.0,
           "consistency_multiplier": 1.0, "follow_loss_s": 0.0, "error_multiplier": 1.0,
           "stint_length_multiplier": 1.0}


@lru_cache(maxsize=None)
def _read(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_driver_traits(path=TRAITS_PATH, grid=None):
    # {"drivers": {driver: {trait: value}}, "errors": {...}, "held_up_gap_s": float}
    # grid: the drivers of the simulated race (None = every config driver).
    # The field means below are over that grid (a config driver without a
    # simulated car, TSU at Monza 2024, would shift them otherwise); a grid
    # driver missing from the config counts as neutral.
    raw = _read(str(path))
    drivers = {d: {name: float(t["value"]) for name, t in traits.items()} for d, traits in raw["drivers"].items()}
    field = list(drivers) if grid is None else list(grid)

    def field_mean(name):
        return float(np.mean([drivers.get(d, NEUTRAL).get(name, NEUTRAL[name]) for d in field]))

    # stint length: re-centred on the grid, so the field's stop timing is kept
    stint_mean = field_mean("stint_length_multiplier")
    drivers = {d: {**t, "stint_length_multiplier": t["stint_length_multiplier"] / stint_mean}
               if "stint_length_multiplier" in t else t for d, t in drivers.items()}
    base = float(raw["errors"]["base_per_lap"])
    quantiles = np.asarray(raw["errors"]["loss_quantiles_s"], dtype=float)
    # the field's mean mistake cost per lap: taken off every eligible lap, so
    # the race's fitted pace level (a race with no big-loss laps at Monza
    # 2024) is kept and only the drivers' differences and the spread remain
    mean_loss = float(np.mean((quantiles[1:] + quantiles[:-1]) / 2))
    return {
        "drivers": drivers,
        "errors": {"base_per_lap": base, "loss_quantiles_s": tuple(quantiles.tolist()),
                   "field_cost_s": base * field_mean("error_multiplier") * mean_loss},
        "held_up_gap_s": float(raw["held_up_gap_s"]),
    }


def trait(traits, driver, name):
    # the driver's value (neutral when traits are off or the driver is unknown)
    if traits is None:
        return NEUTRAL[name]
    return traits["drivers"].get(driver, NEUTRAL).get(name, NEUTRAL[name])


def with_trait_profiles(profiles, traits):
    # driver_profiles with the traits' own attack / defence parts on top of
    # the car ratings (between team-mates battle_ratings uses the own parts)
    if traits is None:
        return profiles
    drivers = {}
    for driver, profile in profiles["drivers"].items():
        attack, defence = trait(traits, driver, "attack"), trait(traits, driver, "defence")
        drivers[driver] = {**profile, "driver_attack": attack, "driver_defence": defence,
                           "attack_rating": profile["car_attack"] + attack,
                           "defence_rating": profile["car_defence"] + defence}
    return {**profiles, "drivers": drivers}


def stint_length_factors(traits, drivers):
    # the drivers' factors on the pit model's target_laps (1 when traits are off)
    return np.array([trait(traits, driver, "stint_length_multiplier") for driver in drivers])


def trait_scales(scales, traits):
    return {d: s * trait(traits, d, "consistency_multiplier") for d, s in scales.items()}


def error_draws(traits, rng, drivers, total_laps):
    # {driver: (2, total_laps) uniforms}: row 0 decides a mistake on the lap,
    # row 1 its size; drawn up front from child streams (spawning does not
    # advance rng), so they do not depend on how the race goes
    if traits is None:
        return {}
    return {driver: child.random((2, total_laps)) for driver, child in zip(drivers, rng.spawn(len(drivers)))}


def error_loss(traits, driver, draws, lap_number):
    # the lap-time change on an eligible lap: the mistake's loss (if any)
    # minus the field's mean cost per lap
    errors = traits["errors"]
    if draws[0, lap_number - 1] >= errors["base_per_lap"] * trait(traits, driver, "error_multiplier"):
        return -errors["field_cost_s"]
    quantiles = errors["loss_quantiles_s"]
    loss = float(np.interp(draws[1, lap_number - 1], np.linspace(0.0, 1.0, len(quantiles)), quantiles))
    return loss - errors["field_cost_s"]
