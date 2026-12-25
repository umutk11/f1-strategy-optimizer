import numpy as np
import pytest

from src.driver_profiles import battle_ratings, load_driver_profiles
from src.driver_traits import (_read, TRAITS_PATH, error_draws, error_loss, load_driver_traits, trait, trait_scales,
                               with_trait_profiles)

# the audit's plausible ranges (docs/driver_traits_audit.md §4)
RANGES = {"start_s": (-0.4, 0.4), "degradation_multiplier": (0.92, 1.08), "attack": (-0.15, 0.15),
          "defence": (-0.2, 0.2), "consistency_multiplier": (0.9, 1.1), "follow_loss_s": (-0.03, 0.03),
          "error_multiplier": (0.7, 1.5)}
MONZA_2024 = {"VER", "PER", "NOR", "PIA", "LEC", "SAI", "HAM", "RUS", "ALO", "STR",
              "GAS", "OCO", "ALB", "COL", "TSU", "RIC", "HUL", "MAG", "BOT", "ZHO"}


@pytest.fixture(scope="module")
def traits():
    return load_driver_traits()


def test_every_monza_driver_has_every_trait_inside_the_audit_range_with_a_basis():
    raw = _read(str(TRAITS_PATH))["drivers"]
    assert set(raw) == MONZA_2024
    for driver, values in raw.items():
        assert set(values) == set(RANGES), driver
        for name, (low, high) in RANGES.items():
            assert low <= values[name]["value"] <= high, (driver, name)
            assert values[name]["basis"] in ("data", "research", "both"), (driver, name)


def test_traits_off_or_unknown_driver_is_neutral(traits):
    assert trait(None, "VER", "start_s") == 0.0
    assert trait(traits, "XXX", "error_multiplier") == 1.0
    profiles = load_driver_profiles()
    assert with_trait_profiles(profiles, None) is profiles
    assert trait_scales({"VER": 0.8}, None) == {"VER": 0.8}


def test_trait_profiles_put_the_own_parts_on_top_of_the_car(traits):
    profiles = with_trait_profiles(load_driver_profiles(), traits)
    ver = profiles["drivers"]["VER"]
    assert ver["attack_rating"] == pytest.approx(ver["car_attack"] + trait(traits, "VER", "attack"))
    assert ver["defence_rating"] == pytest.approx(ver["car_defence"] + trait(traits, "VER", "defence"))
    # team-mates: only the own parts
    assert battle_ratings(profiles, "NOR", "PIA") == (trait(traits, "NOR", "attack"), trait(traits, "PIA", "defence"))


def test_mistakes_are_rare_seeded_and_cost_the_measured_loss_net_of_the_field_mean(traits):
    draws = error_draws(traits, np.random.default_rng(3), ["PER", "PIA"], 53)
    again = error_draws(traits, np.random.default_rng(3), ["PER", "PIA"], 53)
    assert all(np.array_equal(draws[d], again[d]) for d in draws)
    cost = traits["errors"]["field_cost_s"]
    assert 0 < cost < 0.02
    # a draw below the rate is a mistake of 5-19 s, else only the field cost comes off
    mistake = np.array([[0.0] * 53, [0.5] * 53])
    assert 5.0 < error_loss(traits, "PER", mistake, 10) + cost < 19.0
    assert error_loss(traits, "PIA", np.ones((2, 53)) * 0.5, 10) == pytest.approx(-cost)
    # the error-prone driver's mistake rate is higher
    rate = traits["errors"]["base_per_lap"]
    edge = np.array([[rate * 1.1] * 53, [0.5] * 53])
    assert error_loss(traits, "PER", edge, 1) > 0 > error_loss(traits, "PIA", edge, 1)
