"""Driver character as it shows in simulated races (V13).

The V12 traits (src.driver_traits) are inputs; this module measures what
they do on track. The same seeds are raced twice, traits on and traits off
(green Monza races, as the realism scorecard), and each driver's signature
is summed per race:

- lap-1 places gained (grid rank minus position after lap 1);
- clean-air degradation slope (s per lap of tyre age, within a stint, on
  the lap time without the traffic part; it holds the fuel burn, which is
  the same in both arms);
- lap-time spread (residual sd around that within-stint line);
- mistakes per race (a clean-air lap more than MISTAKE_S above the line);
  its effect is taken against the field's, since races without the traits
  have no mistakes;
- attack: passes made / battles within BATTLE_GAP_S, and the pass
  probability the attack trait added in those battles (the overtake model is
  a logit with the ratings as an offset, so each logged battle's probability
  without the trait follows exactly; no race-path noise);
- defence: passes conceded / battles, and the concede probability the
  defence trait added;
- traffic: time lost on a held-up lap (<= held_up_gap_s behind, not passed);
- stint length: the lap of the first stop and the set's age at a stop (every
  car is model-driven here, so the stint-length trait moves them all).

The effect of a trait is the traits-on minus traits-off signature on the
same seeds, with a bootstrap SE over seeds; the expected effect is what the
trait value alone predicts (e.g. start_s / 0.61 s per place). A trait is
visible when |effect| >= 2 SE, and it moves the right way when the effect
has the expected sign.

    python -m src.driver_character [--races 300] [--seed 0] [--workers 4]
"""

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import driver_traits as traits_module
from src.driver_profiles import battle_ratings, load_driver_profiles
from src.race_simulator import build_setup, simulate_race

ROOT = Path(__file__).resolve().parents[1]
CHARACTER_PATH = ROOT / "outputs" / "driver_character.csv"
RACES = 300
BOOTSTRAP = 400
# a clean-air lap this far above the driver's within-stint line is a mistake
# (the smallest measured big-loss lap is 5.07 s; lap noise rarely reaches 3 s)
MISTAKE_S = 3.0
# a battle: the attacker within this gap of the car ahead (DRS range)
BATTLE_GAP_S = 1.0
# start model calibration (config/driver_traits.json units): 1 place = 0.61 s
SECONDS_PER_PLACE = 0.61
MIN_STINT_LAPS = 4

# per driver and race, the sums every signature is built from
SUM_COLUMNS = ["races", "places_gained", "sxy", "sxx", "ss_res", "dof", "mistakes", "laps",
               "attacks", "passes", "attack_lift", "attack_pq", "defences", "conceded", "defence_lift", "defence_pq",
               "held_laps", "held_loss", "first_stop_sum", "first_stops", "stop_life_sum", "stops"]

# metric -> (trait, label, unit)
METRICS = {
    "lap1_places": ("start_s", "lap-1 places gained", "places"),
    "deg_slope": ("degradation_multiplier", "clean-air degradation", "s/lap"),
    "lap_sd": ("consistency_multiplier", "lap-time spread", "s"),
    "mistakes": ("error_multiplier", "mistakes per race vs the field", "per race"),
    "pass_rate": ("attack", "passes made per battle", "share"),
    "pass_lift": ("attack", "pass probability added by the trait", "share"),
    "concede_rate": ("defence", "passes conceded per battle", "share"),
    "concede_lift": ("defence", "concede probability added by the trait", "share"),
    "traffic_loss": ("follow_loss_s", "time lost per held-up lap", "s"),
    "first_stop_lap": ("stint_length_multiplier", "lap of the first stop", "lap"),
    "stop_tyre_life": ("stint_length_multiplier", "set age at a stop", "laps"),
}

# effects measured against the field's mean effect
RELATIVE_METRICS = ("mistakes",)

# plain words for a research rating (config/driver_traits.json "research")
WORDS = {
    "start_s": ("strong starts, gains places on lap 1", "slow starts, loses places on lap 1"),
    "degradation_multiplier": ("easy on its tyres", "hard on its tyres"),
    "attack": ("a strong overtaker", "a hesitant overtaker"),
    "defence": ("hard to pass", "soft in defence"),
    "consistency_multiplier": ("very consistent lap times", "erratic lap times"),
    "follow_loss_s": ("keeps its pace in traffic", "loses time in traffic"),
    "error_multiplier": ("rarely makes mistakes", "mistake-prone"),
    "stint_length_multiplier": ("stretches its stints", "stops early"),
}
TRAIT_LABELS = {
    "start_s": "start", "degradation_multiplier": "tyre wear", "attack": "attack", "defence": "defence",
    "consistency_multiplier": "consistency", "follow_loss_s": "traffic", "error_multiplier": "mistakes",
    "stint_length_multiplier": "stint length",
}


# ---------------------------------------------------------------- plain words

def rating_side(research):
    # +1 strength, -1 weakness, 0 neutral, from a rating like "strong M"
    rating = str(research).split(" ")[0]
    if rating in ("strong", "average-strong"):
        return 1
    if rating in ("weak", "weak-average"):
        return -1
    return 0


def plain_words(raw_traits, driver):
    # (strengths, weaknesses): plain phrases from the research ratings of
    # config/driver_traits.json, strongest confidence first
    order = {"H": 0, "M": 1, "L": 2}
    strengths, weaknesses = [], []
    traits = raw_traits["drivers"].get(driver, {})
    for name, entry in sorted(traits.items(), key=lambda item: order.get(str(item[1].get("research", " L")).split(" ")[-1], 3)):
        side = rating_side(entry.get("research", "average"))
        if side > 0:
            strengths.append(WORDS[name][0])
        elif side < 0:
            weaknesses.append(WORDS[name][1])
    return strengths, weaknesses


def read_raw_traits(path=traits_module.TRAITS_PATH):
    return traits_module._read(str(path))


# ---------------------------------------------------------------- one race

def clean_laps(snapshots):
    # green racing laps (lap >= 2, previous lap green too, no pit in/out on
    # the lap or an in-lap the lap before) with lap_s and clean_s (lap_s
    # minus the traffic part) and the stint number
    s = snapshots.sort_values(["driver", "lap"]).copy()
    s = s[s["status"].ne("RETIRED")]
    by = s.groupby("driver")
    s["lap_s"] = by["total_time"].diff()
    s["stint"] = by["pit_in"].transform(lambda p: p.astype(int).cumsum().shift(fill_value=0))
    prev_green = by["track_status"].shift().eq("GREEN")
    prev_in = by["pit_in"].shift(fill_value=False).astype(bool)
    keep = (s["lap"].ge(2) & s["track_status"].eq("GREEN") & prev_green & ~prev_in
            & ~s["pit_in"].astype(bool) & ~s["pit_out"].astype(bool) & s["lap_s"].gt(0))
    # a car that has taken the flag keeps a row per lap with no time added
    s = s[keep].copy()
    s["clean_s"] = s["lap_s"] - s["traffic_penalty"]
    return s[["driver", "lap", "stint", "tyre_age", "lap_s", "clean_s", "traffic_penalty"]]


def stint_fit(laps):
    # within-stint OLS of clean_s on tyre_age (stints of MIN_STINT_LAPS or
    # more); returns (laps with dx, dy and residual, mask of mistakes). A lap
    # more than MISTAKE_S above the line is a mistake, and the line is
    # refitted without it
    keys = [laps["driver"], laps["stint"]]
    laps = laps[laps.groupby(keys)["lap"].transform("size").ge(MIN_STINT_LAPS)].copy()
    keys = [laps["driver"], laps["stint"]]
    x, y = laps["tyre_age"].astype(float), laps["clean_s"].astype(float)
    mistake = pd.Series(False, index=laps.index)
    for _ in range(2):
        w = (~mistake).astype(float)

        def total(values):
            return (values * w).groupby(keys).transform("sum")

        dx = x - total(x) / total(1.0 + 0 * x)
        dy = y - total(y) / total(1.0 + 0 * x)
        xx = total(dx**2)
        slope = (total(dx * dy) / xx.where(xx > 0)).fillna(0.0)
        laps["dx"], laps["dy"], laps["residual"] = dx, dy, dy - slope * dx
        mistake = laps["residual"].gt(MISTAKE_S)
    return laps, mistake


def stop_sums(snapshots):
    # per driver: (first stop lap, number of first stops, sum of the set's
    # age at its stops, number of stops); a snapshot of the stop lap already
    # shows the new set, so the old set's age is the previous lap's + 1
    s = snapshots.sort_values(["driver", "lap"])
    age_before = s.groupby("driver")["tyre_age"].shift().add(1)
    stops = s[s["pit_in"].astype(bool) & age_before.notna()].assign(life=age_before)
    by = stops.groupby("driver")
    return pd.DataFrame({"first_stop_sum": by["lap"].min(), "first_stops": 1.0,
                         "stop_life_sum": by["life"].sum(), "stops": by.size()})


def race_sums(result, grid_rank, held_up_gap_s=1.5, shifts=None):
    # one race's SUM_COLUMNS per driver (index: driver); shifts: rating_shifts
    # of the race's setup (None = no trait in the ratings)
    drivers = sorted(grid_rank)
    out = pd.DataFrame(0.0, index=drivers, columns=SUM_COLUMNS)
    out["races"] = 1.0
    snapshots = result.snapshots
    lap1 = snapshots[snapshots["lap"].eq(1)].set_index("driver")["position"]
    out["places_gained"] = pd.Series(grid_rank) - lap1.reindex(drivers)
    laps, mistake = stint_fit(clean_laps(snapshots))
    fit = laps[~mistake]
    fit = fit.assign(sxy=fit["dx"] * fit["dy"], sxx=fit["dx"] ** 2, ss_res=fit["residual"] ** 2)
    groups = fit.groupby("driver")
    out[["sxy", "sxx", "ss_res"]] = groups[["sxy", "sxx", "ss_res"]].sum()
    # two parameters per stint
    out["dof"] = groups.size() - 2 * groups["stint"].nunique()
    out["mistakes"] = laps[mistake].groupby("driver").size()
    out["laps"] = laps.groupby("driver").size()
    stops = stop_sums(snapshots)
    out[list(stops.columns)] = stops.reindex(drivers)

    log = result.overtake_log
    if len(log):
        battles = log[log["gap"].le(BATTLE_GAP_S)].assign(pq=lambda f: f["probability"] * (1 - f["probability"]))
        battles = battles.assign(**trait_lifts(battles, shifts))
        attack = battles.groupby("attacker")
        out["attacks"], out["passes"] = attack.size(), attack["success"].sum()
        out["attack_lift"], out["attack_pq"] = attack["attack_lift"].sum(), attack["pq"].sum()
        defence = battles.groupby("defender")
        out["defences"], out["conceded"] = defence.size(), defence["success"].sum()
        out["defence_lift"], out["defence_pq"] = defence["defence_lift"].sum(), defence["pq"].sum()
        held = log[log["gap"].le(held_up_gap_s) & ~log["success"].astype(bool)]
        # a mistake on a held-up lap is not the traffic's loss
        flagged = pd.MultiIndex.from_frame(laps.loc[mistake, ["lap", "driver"]])
        held = held[~pd.MultiIndex.from_arrays([held["lap"], held["attacker"]]).isin(flagged)]
        penalty = snapshots.set_index(["lap", "driver"])["traffic_penalty"]
        loss = penalty.reindex(pd.MultiIndex.from_arrays([held["lap"], held["attacker"]])).to_numpy(float)
        held = held.assign(loss=loss).dropna(subset=["loss"])
        out["held_laps"] = held.groupby("attacker").size()
        out["held_loss"] = held.groupby("attacker")["loss"].sum()
    return out.fillna(0.0).astype(float)


def rating_shifts(setup):
    # (attacker, defender) -> (attack, defence) logit the traits add in that
    # battle (team-mates: own parts only), None when the traits are off
    if setup.driver_traits is None:
        return None
    base = load_driver_profiles()

    def shift(attacker, defender):
        on = battle_ratings(setup.driver_profiles, attacker, defender)
        off = battle_ratings(base, attacker, defender)
        return on[0] - off[0], on[1] - off[1]

    return shift


def trait_lifts(battles, shifts):
    # per battle, the pass probability the attacker's attack trait added and
    # the one the defender's defence trait added (negative: a harder pass);
    # the overtake model is a logit with the ratings as an offset, so the
    # probability without a trait is the logged one with its part taken off
    if shifts is None or not len(battles):
        return {"attack_lift": 0.0, "defence_lift": 0.0}
    pairs = [shifts(a, d) for a, d in zip(battles["attacker"], battles["defender"])]
    attack = np.array([p[0] for p in pairs])
    defence = np.array([p[1] for p in pairs])
    p = battles["probability"].clip(1e-6, 1 - 1e-6).to_numpy(float)
    logit = np.log(p / (1 - p))
    return {"attack_lift": p - 1 / (1 + np.exp(-(logit - attack))),
            "defence_lift": p - 1 / (1 + np.exp(-(logit + defence)))}


def grid_ranks(setup):
    grid = setup.grid
    return dict(zip(grid["Abbreviation"], grid["GridPosition"].rank(method="first").astype(int)))


# ---------------------------------------------------------------- many races

def build_setups():
    # (traits on, traits off) setups of the Monza replay
    previous = traits_module.DRIVER_TRAITS
    try:
        traits_module.DRIVER_TRAITS = True
        on = build_setup("monza")
        traits_module.DRIVER_TRAITS = False
        off = build_setup("monza")
    finally:
        traits_module.DRIVER_TRAITS = previous
    return on, off


def run_sums(setup, seeds):
    # (seeds, drivers, SUM_COLUMNS) array and the driver order; green races
    ranks = grid_ranks(setup)
    gap = setup.driver_traits["held_up_gap_s"] if setup.driver_traits else 1.5
    shifts = rating_shifts(setup)
    frames = [race_sums(simulate_race(setup, np.random.default_rng(seed), neutralisations=[]), ranks, gap, shifts)
              for seed in seeds]
    drivers = list(frames[0].index)
    return np.stack([f.loc[drivers, SUM_COLUMNS].to_numpy() for f in frames]), drivers


def metrics(totals):
    # {metric: array over drivers} from summed SUM_COLUMNS (last axis)
    c = {name: totals[..., i] for i, name in enumerate(SUM_COLUMNS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "lap1_places": c["places_gained"] / c["races"],
            "deg_slope": c["sxy"] / c["sxx"],
            "lap_sd": np.sqrt(c["ss_res"] / c["dof"]),
            "mistakes": c["mistakes"] / c["races"],
            "pass_rate": c["passes"] / c["attacks"],
            "pass_lift": c["attack_lift"] / c["attacks"],
            "concede_rate": c["conceded"] / c["defences"],
            "concede_lift": c["defence_lift"] / c["defences"],
            "traffic_loss": c["held_loss"] / c["held_laps"],
            "first_stop_lap": c["first_stop_sum"] / c["first_stops"],
            "stop_tyre_life": c["stop_life_sum"] / c["stops"],
        }


def bootstrap_effects(on, off, n=BOOTSTRAP, seed=0):
    # {metric: (effect, se)} over drivers; on / off: (seeds, drivers, cols)
    # from the same seeds, resampled together (paired)
    seeds = on.shape[0]
    weights = np.random.default_rng(seed).multinomial(seeds, np.full(seeds, 1 / seeds), size=n).astype(float)
    on_b = np.einsum("bs,sdc->bdc", weights, on)
    off_b = np.einsum("bs,sdc->bdc", weights, off)
    point_on, point_off = metrics(on.sum(axis=0)), metrics(off.sum(axis=0))
    boot_on, boot_off = metrics(on_b), metrics(off_b)
    with warnings.catch_warnings():
        # a driver with no battle of a kind has an all-NaN column
        warnings.simplefilter("ignore", RuntimeWarning)
        return {m: (point_on[m] - point_off[m], np.nanstd(boot_on[m] - boot_off[m], axis=0, ddof=1),
                    point_on[m], point_off[m])
                for m in METRICS}


def expected_effects(traits, drivers, off_totals):
    # {metric: array}: the effect the trait value alone predicts, in the
    # metric's unit, using the traits-off race as the base
    c = {name: off_totals[..., i] for i, name in enumerate(SUM_COLUMNS)}
    value = {name: np.array([traits_module.trait(traits, d, name) for d in drivers])
             for name in traits_module.NEUTRAL}
    base = metrics(off_totals)
    errors = traits["errors"]
    rate = errors["base_per_lap"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "lap1_places": -value["start_s"] / SECONDS_PER_PLACE,
            # the multiplier is on the compound slope; the mean of the two
            # race compounds' slopes stands in for the driver's stint mix
            "deg_slope": (value["degradation_multiplier"] - 1) * errors.get("mean_rate", np.nan),
            "lap_sd": (value["consistency_multiplier"] - 1) * base["lap_sd"],
            "mistakes": rate * value["error_multiplier"] * c["laps"] / c["races"],
            "pass_rate": value["attack"] * c["attack_pq"] / c["attacks"],
            "pass_lift": value["attack"] * c["attack_pq"] / c["attacks"],
            "concede_rate": -value["defence"] * c["defence_pq"] / c["defences"],
            "concede_lift": -value["defence"] * c["defence_pq"] / c["defences"],
            "traffic_loss": value["follow_loss_s"],
            # the factor is on the target tyre life, so at most the same
            # share of the stint (the hazard also reads rivals, pace and SC)
            "first_stop_lap": (value["stint_length_multiplier"] - 1) * base["first_stop_lap"],
            "stop_tyre_life": (value["stint_length_multiplier"] - 1) * base["stop_tyre_life"],
        }


def is_neutral(traits, driver, name):
    return traits_module.trait(traits, driver, name) == traits_module.NEUTRAL[name]


def character_table(on, off, drivers, traits, raw_traits, mean_rate):
    # long table: one row per driver and metric
    effects = bootstrap_effects(on, off)
    traits = {**traits, "errors": {**traits["errors"], "mean_rate": mean_rate}}
    expected = expected_effects(traits, drivers, off.sum(axis=0))
    # a race without traits has no mistakes at all, so every driver gains
    # some; the trait is the difference to the field (the simulator takes
    # the field's mean mistake cost off every lap for the same reason)
    for metric in RELATIVE_METRICS:
        effect, se, value_on, value_off = effects[metric]
        effects[metric] = (effect - np.nanmean(effect), se, value_on, value_off)
        expected[metric] = expected[metric] - np.nanmean(expected[metric])
    rows = []
    for metric, (trait_name, label, unit) in METRICS.items():
        effect, se, value_on, value_off = effects[metric]
        field = np.nanmean(value_on)
        for i, driver in enumerate(drivers):
            entry = raw_traits["drivers"].get(driver, {}).get(trait_name, {})
            z = effect[i] / se[i] if se[i] > 0 else np.nan
            rows.append({
                "driver": driver, "metric": metric, "label": label, "unit": unit, "trait": trait_name,
                "trait_value": traits_module.trait(traits, driver, trait_name),
                "basis": entry.get("basis", ""), "research": entry.get("research", ""),
                "traits_on": value_on[i], "traits_off": value_off[i], "vs_field": value_on[i] - field,
                "effect": effect[i], "se": se[i], "z": z, "expected": expected[metric][i],
                "visible": bool(abs(z) >= 2) if np.isfinite(z) else False, "races": on.shape[0],
                # a neutral trait value has no expected direction (the
                # field-centred mistakes expectation is never exactly 0)
                "neutral": is_neutral(traits, driver, trait_name),
                "direction_ok": None if is_neutral(traits, driver, trait_name)
                else bool(np.sign(effect[i]) == np.sign(expected[metric][i])),
            })
    return pd.DataFrame(rows)


def direction_summary(table):
    # per metric: drivers with a non-zero expected effect, how many are
    # visible, how many of those move the expected way, and the correlation
    # of effect with expected over the drivers
    rows = []
    for metric, group in table.groupby("metric", sort=False):
        moving = group[~group["neutral"].astype(bool)] if "neutral" in group else group[group["expected"].ne(0)]
        visible = moving[moving["visible"]]
        corr = (float(np.corrcoef(moving["effect"], moving["expected"])[0, 1])
                if len(moving) > 2 and moving["expected"].std() > 0 else np.nan)
        rows.append({"metric": metric, "trait": group["trait"].iloc[0], "drivers_with_trait": len(moving),
                     "visible": len(visible), "visible_right_way": int(visible["direction_ok"].sum()),
                     "corr_effect_expected": corr, "median_abs_z": float(moving["z"].abs().median())
                     if len(moving) else np.nan})
    return pd.DataFrame(rows)


def _chunk(arm, seeds):
    # worker: one arm ("on" / "off") over some seeds
    on, off = build_setups()
    return run_sums(on if arm == "on" else off, seeds)


def run_arms(races, seed=0, workers=1):
    # (on, off, drivers): both arms over the same seeds, in chunks over workers
    seeds = list(range(seed, seed + races))
    chunks = [seeds[i::max(workers, 1)] for i in range(max(workers, 1))]
    chunks = [c for c in chunks if c]
    jobs = [(arm, chunk) for arm in ("on", "off") for chunk in chunks]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_chunk, *zip(*jobs)))
    else:
        parts = [_chunk(arm, chunk) for arm, chunk in jobs]
    drivers = parts[0][1]
    assert all(p[1] == drivers for p in parts)
    half = len(chunks)
    # chunk order is the same in both arms, so seed i of on pairs with seed i of off
    return np.concatenate([p[0] for p in parts[:half]]), np.concatenate([p[0] for p in parts[half:]]), drivers


def compute(races=RACES, seed=0, workers=1):
    on, off, drivers = run_arms(races, seed, workers)
    on_setup, _ = build_setups()
    rates = on_setup.pace_model.degradation_rate
    mean_rate = float(np.mean(list(rates.values())))
    return character_table(on, off, drivers, on_setup.driver_traits, read_raw_traits(), mean_rate)


def load_character(path=CHARACTER_PATH):
    return pd.read_csv(path) if Path(path).exists() else None


def main():
    parser = argparse.ArgumentParser(description="Driver character in simulated Monza races, traits on vs off")
    parser.add_argument("--races", type=int, default=RACES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(CHARACTER_PATH))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    started = time.time()
    table = compute(args.races, args.seed, args.workers)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"{args.races} races x 2 arms in {time.time() - started:.0f} s -> {args.out}\n")
    print(direction_summary(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
