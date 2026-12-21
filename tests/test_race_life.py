import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.pit_decision import LAPS_PATH, load_model, model_laps
from src.race_life import (RACE_LIFE_PATH, load_race_life, race_life_of, race_life_posteriors,
                           sample_life_factor)
from src.race_simulator import build_setup, simulate_race

MODEL = {"race_life": {"sd": 0.3, "noise_var": 0.09},
         "target_stint_laps": {"global": {"SOFT": 10.0, "MEDIUM": 20.0, "HARD": 30.0}, "circuits": {}}}


def stops(lives, race_id="2024-01", circuit="X", compound="MEDIUM"):
    return pd.DataFrame({"race_id": race_id, "circuit": circuit, "season": 2024, "compound": compound,
                         "tyre_life": lives, "pitted_this_lap": True, "track_status": "green"})


def test_posterior_is_the_shrunk_mean_and_the_normal_update():
    # 4 stops at half the target: mean log ratio log(0.5), weight 4 / (4 + 0.09 / 0.09)
    entry = race_life_posteriors(stops([10.0] * 4), MODEL)["2024-01"]
    assert entry["log_mean"] == pytest.approx(np.log(0.5) * 0.8, abs=1e-4)
    assert entry["sd"] == pytest.approx(np.sqrt(1 / (4 / 0.09 + 1 / 0.09)), abs=1e-4)
    assert entry["stops"] == 4


def test_more_stops_pull_the_posterior_closer_to_the_race_and_narrow_it():
    few = race_life_posteriors(stops([10.0] * 2), MODEL)["2024-01"]
    many = race_life_posteriors(stops([10.0] * 20), MODEL)["2024-01"]
    assert many["log_mean"] < few["log_mean"] < 0
    assert many["sd"] < few["sd"]


def test_only_green_flag_stops_count():
    laps = pd.concat([stops([10.0, 10.0]), stops([40.0, 40.0]).assign(track_status="sc")])
    assert race_life_posteriors(laps, MODEL)["2024-01"]["stops"] == 2


def test_a_model_without_race_tyre_life_gives_the_prior():
    model = {**MODEL, "race_life": {"sd": 0.0, "noise_var": 0.0}}
    assert race_life_posteriors(stops([10.0] * 4), model)["2024-01"] == pytest.approx(
        {"circuit": "X", "season": 2024, "stops": 4, "log_mean": 0.0, "sd": 0.0})


def test_race_life_of_finds_the_circuit_seasons_race():
    races = {"2024-16": {"circuit": "Monza", "season": 2024, "stops": 30, "log_mean": -0.1, "sd": 0.05},
             "2023-14": {"circuit": "Monza", "season": 2023, "stops": 25, "log_mean": 0.1, "sd": 0.06}}
    assert race_life_of({"pit_model_circuit": "Monza", "season": 2023}, races) == {"log_mean": 0.1, "sd": 0.06}
    assert race_life_of({"pit_model_circuit": "Monza", "season": 2022}, races) is None


def test_the_life_factor_is_one_draw_from_the_posterior():
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    factor = sample_life_factor({"log_mean": -0.2, "sd": 0.1}, a)
    assert factor == pytest.approx(np.exp(b.normal(-0.2, 0.1)))
    assert a.random() == b.random()
    assert sample_life_factor({"log_mean": np.log(0.8), "sd": 0.0}, a) == pytest.approx(0.8)


def test_the_config_matches_the_pit_dataset_and_the_saved_model():
    saved = json.loads(RACE_LIFE_PATH.read_text(encoding="utf-8"))
    assert saved["prior"] == load_model()["race_life"]
    assert load_race_life() == race_life_posteriors(model_laps(pd.read_csv(LAPS_PATH)), load_model())


def test_monza_2024_wore_its_tyres_faster_than_2023():
    races = load_race_life()
    assert np.exp(races["2024-16"]["log_mean"]) == pytest.approx(0.872, abs=0.005)
    assert np.exp(races["2023-14"]["log_mean"]) == pytest.approx(1.075, abs=0.005)


@pytest.fixture(scope="module")
def monza_setup():
    return build_setup("monza")


def test_the_replay_setup_uses_the_races_own_tyre_life(monza_setup):
    assert monza_setup.race_life == race_life_of(monza_setup.circuit)
    assert build_setup("monza", race_life="prior").race_life is None


def first_stops(setup, seeds=range(6)):
    laps = []
    for seed in seeds:
        log = simulate_race(setup, np.random.default_rng(seed), neutralisations=[]).pit_log
        laps += log.groupby("driver")["lap"].min().tolist()
    return np.median(laps)


def test_a_shorter_race_tyre_life_brings_the_stops_forward(monza_setup):
    short = replace(monza_setup, race_life={"log_mean": np.log(0.7), "sd": 0.0})
    long = replace(monza_setup, race_life={"log_mean": np.log(1.3), "sd": 0.0})
    assert first_stops(short) < first_stops(long)
