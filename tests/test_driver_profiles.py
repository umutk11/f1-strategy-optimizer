import numpy as np
import pandas as pd
import pytest

from src.driver_profiles import (
    ROLES,
    battle_ratings,
    build_profiles,
    driver_ratings,
    driver_role,
    fit_profiles,
    fit_ratings,
    load_driver_profiles,
    rating_offset,
    role,
    save_profiles,
)
from src.overtake_model import load_overtake_model, overtake_probability


# driver -> (team, true attack, true defence); ACE passes well, WALL defends
# well, NEW has almost no battles. Two drivers per team, identical cars.
DRIVERS = {
    "ACE": ("Red", 1.0, 0.0), "WALL": ("Red", 0.0, 1.0),
    "AVG1": ("Blue", 0.0, 0.0), "AVG2": ("Blue", 0.0, 0.0),
    "AVG3": ("Green", 0.0, 0.0), "AVG4": ("Green", 0.0, 0.0),
}


def synthetic_battles(rows=30_000, seed=3):
    rng = np.random.default_rng(seed)
    names = list(DRIVERS)
    attacker = rng.choice(names, rows)
    defender = rng.choice(names, rows)
    keep = attacker != defender
    attacker, defender = attacker[keep], defender[keep]
    # NEW appears in a handful of battles only, as attacker
    attacker[:5] = "NEW"
    teams = {**{name: team for name, (team, _, _) in DRIVERS.items()}, "NEW": "Grey"}
    attack = {**{name: a for name, (_, a, _) in DRIVERS.items()}, "NEW": 0.0}
    defence = {name: d for name, (_, _, d) in DRIVERS.items()}
    offset = rng.normal(-2.5, 1.0, len(attacker))
    logit = offset + np.vectorize(attack.get)(attacker) - np.vectorize(defence.get)(defender)
    battles = pd.DataFrame({
        "season": 2024, "round": rng.integers(1, 20, len(attacker)),
        "driver": attacker, "opponent": defender,
        "team": [teams[name] for name in attacker], "opponent_team": [teams[name] for name in defender],
        "passed": rng.random(len(attacker)) < 1 / (1 + np.exp(-logit)),
    })
    battles["same_team"] = battles["team"] == battles["opponent_team"]
    return battles, offset


@pytest.fixture(scope="module")
def data():
    return synthetic_battles()


def test_fit_recovers_planted_attacker_and_defender(data):
    battles, offset = data
    ratings = fit_ratings(battles, offset, prior_sd=1.0)
    assert ratings["attack_rating"].idxmax() == "ACE"
    assert ratings["defence_rating"].idxmax() == "WALL"
    assert ratings.loc["ACE", "attack_rating"] > 0.6
    assert ratings.loc["WALL", "defence_rating"] > 0.6
    # only attack - defence enters a battle, so ratings are relative: the
    # average drivers sit together, below the planted ones
    average = ratings.loc[["AVG1", "AVG2", "AVG3", "AVG4"]]
    spread = average[["attack_rating", "defence_rating"]].max() - average[["attack_rating", "defence_rating"]].min()
    assert (spread < 0.3).all()
    assert ratings.loc["ACE", "attack_rating"] - average["attack_rating"].mean() > 0.7


def test_shrinkage_pulls_low_data_driver_to_zero(data):
    battles, offset = data
    ratings = fit_ratings(battles, offset, prior_sd=0.5)
    assert ratings.loc["NEW", "attack_battles"] == 5
    assert abs(ratings.loc["NEW", "attack_rating"]) < 0.15
    # uncertainty stays near the prior sd without data
    assert ratings.loc["NEW", "attack_se"] > 2 * ratings.loc["ACE", "attack_se"]
    tight = fit_ratings(battles, offset, prior_sd=0.01)
    assert tight[["attack_rating", "defence_rating"]].abs().max().max() < 0.05


def test_team_mate_battles_are_not_rated(data):
    battles, offset = data
    same = battles[battles["same_team"]]
    ratings = fit_ratings(battles, offset, 1.0)
    assert ratings["attack_battles"].sum() == len(battles) - len(same) > 0
    cars = fit_ratings(battles, offset, 0.5, "team")
    assert (rating_offset(same, cars, "team") == 0).all()


def test_roles_need_evidence():
    assert role(0.4, 0.1, 0.0, 0.1) == "Aggressive attacker"
    assert role(0.0, 0.1, 0.4, 0.1) == "Strong defender"
    assert role(0.4, 0.1, 0.4, 0.1) == "All-rounder"
    assert role(-0.4, 0.1, 0.0, 0.1) == "Passive"
    assert role(0.4, 0.5, -0.4, 0.5) == "Balanced"


@pytest.fixture(scope="module")
def profiles(data):
    battles, offset = data
    cars, table = fit_profiles(battles, offset, team_sd=0.5, driver_sd=1.0)
    return build_profiles(cars, table, {"car_prior_sd": 0.5, "driver_prior_sd": 1.0})


def test_profiles_combine_car_and_driver(profiles):
    ace = profiles["drivers"]["ACE"]
    assert ace["car"] == "Red 2024"
    assert ace["role"] in ("Aggressive attacker", "All-rounder")
    assert profiles["drivers"]["WALL"]["role"] in ("Strong defender", "All-rounder")
    assert np.isclose(ace["attack_rating"], ace["car_attack"] + ace["driver_attack"], atol=2e-3)


def test_driver_ratings_and_unknown_driver(profiles):
    ace = profiles["drivers"]["ACE"]
    assert driver_ratings(profiles, "ACE") == (ace["attack_rating"], ace["defence_rating"])
    assert driver_ratings(profiles, "NOBODY") == (0.0, 0.0)
    assert driver_role(profiles, "NOBODY") == "Balanced"
    # team-mates share the car, so only their own parts are used
    wall = profiles["drivers"]["WALL"]
    assert battle_ratings(profiles, "ACE", "WALL") == (ace["driver_attack"], wall["driver_defence"])
    assert battle_ratings(profiles, "ACE", "AVG1") == (ace["attack_rating"],
                                                       profiles["drivers"]["AVG1"]["defence_rating"])


def test_json_round_trip(profiles, tmp_path):
    path = tmp_path / "driver_profiles.json"
    save_profiles(profiles, path)
    assert load_driver_profiles(path) == profiles


def test_ratings_move_the_pass_probability(profiles):
    model = load_overtake_model()
    battle = {"gap_s": 0.6, "pace_advantage_s": 0.5, "tyre_age_diff": 0, "drs_available": True}
    attack, _ = driver_ratings(profiles, "ACE")
    _, defence = driver_ratings(profiles, "WALL")
    base = overtake_probability(battle, model)
    assert overtake_probability({**battle, "attacker_rating": attack}, model) > base
    assert overtake_probability({**battle, "defender_rating": defence}, model) < base


def test_saved_profiles_cover_the_grid():
    profiles = load_driver_profiles()
    drivers = profiles["drivers"]
    assert {"VER", "HAM", "LEC", "NOR", "ALB"} <= set(drivers)
    assert all(d["role"] in ROLES for d in drivers.values())
    # rookies with few battles carry almost no driver-specific part
    for name in ("BEA", "DOO", "COL", "LAW"):
        assert abs(drivers[name]["driver_attack"]) < 0.05 and abs(drivers[name]["driver_defence"]) < 0.05
