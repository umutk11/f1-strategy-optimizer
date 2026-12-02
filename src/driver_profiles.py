import json

import numpy as np
import pandas as pd

from src.overtake_data import BATTLES_PATH
from src.overtake_model import (
    CV_FOLDS,
    PRIOR_SD_TOLERANCE,
    cross_validated_predictions,
    load_overtake_model,
    model_battles,
    scores,
)
from src.pit_data import PROJECT_ROOT


PROFILES_PATH = PROJECT_ROOT / "config" / "driver_profiles.json"

RATING_PRIOR_SDS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
NEWTON_STEPS = 50
# a role needs the rating at least this many posterior sds away from 0
ROLE_Z = 1.0
# loose prior for the reputation check in main() only
DIAGNOSTIC_PRIOR_SD = 0.3
# teams that changed name between 2023 and 2024 count as one car lineage
TEAM_LINEAGE = {"AlphaTauri": "RB", "Alfa Romeo": "Kick Sauber"}


# ---------------------------------------------------------------- fit
# A rating is a shift on the pass log-odds of the base overtake model:
# logit = base logit + attack[attacker] - defence[defender]. The base logit
# (gap, DRS, pace advantage, tyre age, circuit) is a fixed offset, so the
# ratings only explain passes the car's pace and tyres do not.

def base_logits(battles, prior_sd):
    # out-of-fold base model logit per battle (whole races held out), so a
    # race's own result never shapes the offset its ratings are measured against
    p, fold_of = cross_validated_predictions(battles, prior_sd=prior_sd)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)), fold_of


def team_season(team, season):
    # a car is a team lineage in one season: car effects do not carry over
    return team.map(lambda name: TEAM_LINEAGE.get(name, name)) + " " + season.astype(str)


# who is rated in a battle: (attacker, defender) names per row
RATED = {
    "driver": lambda b: (b["driver"], b["opponent"]),
    "team": lambda b: (team_season(b["team"], b["season"]), team_season(b["opponent_team"], b["season"])),
}


def rating_design(attacker, defender, names):
    # +1 in the attacker's attack column, -1 in the defender's defence column
    attack = np.column_stack([attacker.eq(name) for name in names]).astype(float)
    defence = np.column_stack([defender.eq(name) for name in names]).astype(float)
    return np.hstack([attack, -defence])


def penalised_logistic(design, y, offset, prior_sd):
    # MAP logistic regression with a Normal(0, prior_sd) prior on every
    # coefficient and no intercept (the offset is already calibrated);
    # returns the coefficients and their posterior sds (Laplace approximation)
    precision = np.eye(design.shape[1]) / prior_sd**2
    weights = np.zeros(design.shape[1])
    for _ in range(NEWTON_STEPS):
        p = 1 / (1 + np.exp(-(offset + design @ weights)))
        gradient = design.T @ (y - p) - precision @ weights
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + precision
        step = np.linalg.solve(hessian, gradient)
        weights += step
        if np.abs(step).max() < 1e-8:
            break
    return weights, np.sqrt(np.diag(np.linalg.inv(hessian)))


SIDES = ("attack", "defence")


def fit_ratings(battles, offset, prior_sd, by="driver", sides=SIDES):
    # One attack and one defence rating per driver (or team-season car).
    # Team-mate battles are left out: team orders, not racecraft.
    # A side left out of `sides` has zero columns, so its ratings stay 0.
    keep = ~battles["same_team"].astype(bool).to_numpy()
    battles, offset = battles[keep], np.asarray(offset)[keep]
    attacker, defender = RATED[by](battles)
    names = sorted(set(attacker) | set(defender))
    design = rating_design(attacker, defender, names)
    n = len(names)
    for index, side in enumerate(SIDES):
        if side not in sides:
            design[:, index * n:(index + 1) * n] = 0
    weights, errors = penalised_logistic(design, battles["passed"].to_numpy(float), offset, prior_sd)
    passed = battles["passed"].to_numpy()
    return pd.DataFrame({
        "attack_rating": weights[:n], "attack_se": errors[:n],
        "defence_rating": weights[n:], "defence_se": errors[n:],
        "attack_battles": attacker.value_counts().reindex(names, fill_value=0).to_numpy(),
        "passes_made": pd.Series(passed, attacker.index).groupby(attacker).sum().reindex(names, fill_value=0).to_numpy(),
        "defence_battles": defender.value_counts().reindex(names, fill_value=0).to_numpy(),
        "passes_conceded": pd.Series(passed, defender.index).groupby(defender).sum().reindex(names, fill_value=0).to_numpy(),
    }, index=pd.Index(names, name=by))


def rating_offset(battles, ratings, by="driver"):
    # attack[attacker] - defence[defender] per battle; 0 for unknown names
    # and between identical cars
    attacker, defender = RATED[by](battles)
    attack = attacker.map(ratings["attack_rating"]).fillna(0.0)
    defence = defender.map(ratings["defence_rating"]).fillna(0.0)
    return np.where(attacker == defender, 0.0, attack - defence)


# ---------------------------------------------------------------- validation

def cross_validated_rating_logits(battles, offset, fold_of, plan):
    # plan: list of (by, prior_sd[, sides]), fitted in order, each on top of
    # the previous ones; ratings are fitted on the training races only
    logits = np.array(offset, dtype=float)
    for fold in np.unique(fold_of):
        train, test = fold_of != fold, fold_of == fold
        train_offset = np.array(offset)[train]
        for by, prior_sd, *sides in plan:
            ratings = fit_ratings(battles[train], train_offset, prior_sd, by, *sides)
            train_offset = train_offset + rating_offset(battles[train], ratings, by)
            logits[test] += rating_offset(battles[test], ratings, by)
    return logits


def probability(logits):
    return 1 / (1 + np.exp(-logits))


def choose_prior_sd(battles, offset, fold_of, by, base_plan=()):
    y = battles["passed"].to_numpy()
    table = {sd: scores(y, probability(cross_validated_rating_logits(
        battles, offset, fold_of, [*base_plan, (by, sd)]))) for sd in RATING_PRIOR_SDS}
    best = min(score["log_loss"] for score in table.values())
    chosen = min(sd for sd, score in table.items() if score["log_loss"] <= best + PRIOR_SD_TOLERANCE)
    return chosen, pd.DataFrame(table).T


# ---------------------------------------------------------------- roles

ROLES = ("Aggressive attacker", "Strong defender", "All-rounder", "Passive", "Balanced")


def role(attack, attack_se, defence, defence_se, z=ROLE_Z):
    # a label only where the shrunk rating is at least z posterior sds from 0
    strong_attack, strong_defence = attack >= z * attack_se, defence >= z * defence_se
    weak = attack <= -z * attack_se or defence <= -z * defence_se
    if strong_attack and strong_defence:
        return "All-rounder"
    if strong_attack:
        return "Aggressive attacker"
    if strong_defence:
        return "Strong defender"
    if weak:
        return "Passive"
    return "Balanced"


# ---------------------------------------------------------------- profiles

def latest_cars(battles):
    # each driver's team-season car in their last race of the data
    rows = pd.concat([
        pd.DataFrame({"name": name, "car": car, "order": battles["season"] * 100 + battles["round"]})
        for name, car in zip(RATED["driver"](battles), RATED["team"](battles))
    ])
    return rows.sort_values("order", kind="stable").groupby("name")["car"].last()


def fit_profiles(battles, offset, team_sd, driver_sd):
    # car (team-season) ratings first, then each driver's own part on top;
    # a driver's rating is their latest car's rating plus their own part
    cars = fit_ratings(battles, offset, team_sd, "team")
    own = fit_ratings(battles, offset + rating_offset(battles, cars, "team"), driver_sd, "driver")
    car_of = latest_cars(battles).reindex(own.index)
    profiles = own.rename(columns={"attack_rating": "driver_attack", "defence_rating": "driver_defence",
                                   "attack_se": "driver_attack_se", "defence_se": "driver_defence_se"})
    profiles.insert(0, "car", car_of)
    car = cars.reindex(car_of)
    for side in SIDES:
        profiles[f"car_{side}"] = car[f"{side}_rating"].to_numpy()
        profiles[f"{side}_rating"] = profiles[f"car_{side}"] + profiles[f"driver_{side}"]
        # car and driver parts treated as independent
        profiles[f"{side}_se"] = np.hypot(car[f"{side}_se"].to_numpy(), profiles[f"driver_{side}_se"])
    profiles["role"] = [role(*row) for row in profiles[["attack_rating", "attack_se",
                                                         "defence_rating", "defence_se"]].to_numpy()]
    return cars, profiles


DRIVER_FIELDS = ["car", "attack_rating", "attack_se", "defence_rating", "defence_se",
                 "car_attack", "car_defence", "driver_attack", "driver_defence",
                 "attack_battles", "passes_made", "defence_battles", "passes_conceded", "role"]
CAR_FIELDS = ["attack_rating", "attack_se", "defence_rating", "defence_se",
              "attack_battles", "passes_made", "defence_battles", "passes_conceded"]


def json_value(value):
    if isinstance(value, str):
        return value
    if float(value).is_integer() and not isinstance(value, float):
        return int(value)
    return round(float(value), 3)


def records(table, fields):
    return {name: {field: json_value(row[field]) for field in fields} for name, row in table.iterrows()}


def build_profiles(cars, profiles, metadata):
    return {**metadata, "cars": records(cars, CAR_FIELDS), "drivers": records(profiles, DRIVER_FIELDS)}


# ---------------------------------------------------------------- config

def save_profiles(profiles, path=PROFILES_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(profiles, file, indent=2)
        file.write("\n")


def load_driver_profiles(path=PROFILES_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def driver_ratings(profiles, driver):
    # (attack, defence) in logit units for overtake_probability's
    # attacker_rating / defender_rating; an unknown driver is average
    profile = profiles["drivers"].get(driver)
    if profile is None:
        return 0.0, 0.0
    return profile["attack_rating"], profile["defence_rating"]


def battle_ratings(profiles, attacker, defender):
    # (attacker_rating, defender_rating) for one battle; between team-mates
    # the identical car parts cancel and only the drivers' own parts remain
    a, d = profiles["drivers"].get(attacker), profiles["drivers"].get(defender)
    if a and d and a["car"] == d["car"]:
        return a["driver_attack"], d["driver_defence"]
    return driver_ratings(profiles, attacker)[0], driver_ratings(profiles, defender)[1]


def driver_role(profiles, driver):
    return profiles["drivers"].get(driver, {}).get("role", "Balanced")


# ---------------------------------------------------------------- report

def show(title, table, digits=3):
    print(f"\n### {title}\n")
    print(table.round(digits).to_string())


def main():
    battles = model_battles(pd.read_csv(BATTLES_PATH))
    base_model = load_overtake_model()
    circuit_sd = base_model["circuit_prior_sd"]
    offset, fold_of = base_logits(battles, circuit_sd)
    y = battles["passed"].to_numpy()
    rated = ~battles["same_team"].astype(bool).to_numpy()
    print(f"Battles: {len(battles)} ({rated.sum()} between different teams), passes {int(y.sum())}")

    driver_sd, driver_table = choose_prior_sd(battles, offset, fold_of, "driver")
    show("Driver rating prior sd (grouped CV, base logit as offset)", driver_table, 5)
    team_sd, team_table = choose_prior_sd(battles, offset, fold_of, "team")
    show("Team rating prior sd (grouped CV)", team_table, 5)
    both_sd, both_table = choose_prior_sd(battles, offset, fold_of, "driver", [("team", team_sd)])
    show(f"Driver prior sd on top of team ratings (team sd {team_sd})", both_table, 5)

    candidates = {
        "base": [],
        f"base + driver (sd {driver_sd})": [("driver", driver_sd)],
        f"base + team (sd {team_sd})": [("team", team_sd)],
        f"base + team + driver (sd {team_sd}, {both_sd})": [("team", team_sd), ("driver", both_sd)],
        "ablation: base + team attack only": [("team", team_sd, ("attack",))],
        "ablation: base + team defence only": [("team", team_sd, ("defence",))],
    }
    logits = {name: cross_validated_rating_logits(battles, offset, fold_of, plan)
              for name, plan in candidates.items()}
    show(f"Grouped {CV_FOLDS}-fold CV by race, all battles", pd.DataFrame(
        {name: scores(y, probability(logit)) for name, logit in logits.items()}).T, 5)
    show("Same, battles between different teams only", pd.DataFrame(
        {name: scores(y[rated], probability(logit[rated])) for name, logit in logits.items()}).T, 5)

    cars, profiles = fit_profiles(battles, offset, team_sd, both_sd)
    loose = fit_ratings(battles, offset + rating_offset(battles, cars, "team"), DIAGNOSTIC_PRIOR_SD)
    for side in SIDES:
        loose[f"{side}_z"] = loose[f"{side}_rating"] / loose[f"{side}_se"]
    show(f"Drivers' own parts with a loose prior sd {DIAGNOSTIC_PRIOR_SD} (diagnostic, not stored)",
         loose.sort_values("attack_z", ascending=False))
    show(f"Car (team-season) ratings, prior sd {team_sd}", cars.sort_values("attack_rating", ascending=False))
    show(f"Driver profiles: latest car + own part (prior sd {both_sd})",
         profiles[DRIVER_FIELDS].sort_values("attack_rating", ascending=False))

    final = f"base + team + driver (sd {team_sd}, {both_sd})"
    metadata = {
        "description": "Overtaking ratings in logit units for overtake_probability's attacker_rating and "
                       "defender_rating: rating = latest car (team-season) + driver's own part. "
                       "Fitted on top of the base overtake model's out-of-fold logit.",
        "data": {"seasons": sorted(int(x) for x in battles["season"].unique()),
                 "races": int(battles["race_id"].nunique()), "battles": len(battles),
                 "rated_battles": int(rated.sum()), "passes": int(y.sum())},
        "car_prior_sd": team_sd, "driver_prior_sd": both_sd, "role_z": ROLE_Z,
        "cv": {name: {k: round(float(v), 5) for k, v in scores(y, probability(logit)).items()}
               for name, logit in logits.items()},
        "model": final,
    }
    save_profiles(build_profiles(cars, profiles, metadata))
    return cars, profiles


if __name__ == "__main__":
    main()
