import numpy as np
import pandas as pd
import pytest

from src import stint_length_audit as audit


def stop(race, team, driver, stint, compound, age, status="green", season=2024):
    return {"race_id": race, "season": season, "circuit": "X", "team": team, "driver": driver, "stint_number": stint,
            "compound": compound, "tyre_life": age, "pitted_this_lap": True, "track_status": status}


def test_pairs_need_the_same_race_team_stint_compound_and_green_stops():
    laps = pd.DataFrame([
        stop("r1", "T", "BBB", 1, "MEDIUM", 18), stop("r1", "T", "AAA", 1, "MEDIUM", 20),
        stop("r1", "T", "AAA", 2, "HARD", 25), stop("r1", "T", "BBB", 2, "MEDIUM", 25),  # other compound
        stop("r2", "T", "AAA", 1, "MEDIUM", 15), stop("r2", "T", "BBB", 1, "MEDIUM", 16, status="sc"),
        stop("r3", "T", "AAA", 1, "MEDIUM", 2), stop("r3", "T", "BBB", 1, "MEDIUM", 16),  # damage-age stop
    ])
    pairs = audit.team_mate_pairs(laps)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert (row["A"], row["B"], row["diff_laps"]) == ("AAA", "BBB", 2)
    assert row["diff"] == pytest.approx(np.log(20 / 18))


def test_fit_effects_recovers_a_driver_tendency_and_the_tests_see_it():
    rng = np.random.default_rng(0)
    rows = []
    for race in range(40):
        for team, (a, b) in enumerate((("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF"))):
            shift = 0.15 if a == "AAA" else 0.0
            rows.append({"race_id": f"r{race}", "season": 2023 + race % 2, "A": a, "B": b,
                         "diff": shift + rng.normal(0, 0.05)})
    pairs = pd.DataFrame(rows)
    drivers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    effects = audit.fit_effects(pairs, drivers, 1)
    assert effects["AAA"] - effects["BBB"] == pytest.approx(0.15, abs=0.03)
    assert audit.held_out_gain(pairs, drivers, 1)["5-fold"] < -50
    tau, upper = audit.couple_sd(pairs)
    assert 0.05 < tau <= upper
    assert audit.permutation_p(pairs, n=200)[0] < 0.05
