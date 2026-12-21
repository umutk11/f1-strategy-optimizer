"""Golden outputs of seeded races and a small Monte Carlo run (V4 runtime task).

The hashes were captured from the code before the runtime optimisation
(commits 06940b7 / 7b9d586, the same simulator). Any change to the simulator's results, including the order
of the random draws, changes them; a change of the models or of
config/*.json does too, and then the hashes are recaptured on purpose
(print the new values with `golden_race_hashes` / `golden_mc_hashes`).

Recaptured for V4 Task 3 (the pit model's inputs read pit_model_pit_lane_s,
24.6 s at Monza, in place of pit_loss_s 25.0 s): with pit_model_pit_lane_s
set to 25.0 the new code reproduced every earlier value; the values below
are from 24.6 s. Unchanged (no stop decision moved): (1, projection /
stay_out), (2, free), the 2023 race's (0, free) and (5, projection).

Since the race tyre life replay (src.race_life) these hashes are of the
prior mode (build_setup(..., race_life="prior")), which reproduced every one
of them unchanged; GOLDEN_REPLAY_RACES holds the default replay mode's races.

The hashes are bit-exact and were captured on Windows; on Linux (CI) the
float rounding of numpy's maths differs in the last bits and some of them
change, so these tests run on Windows only.
"""

import hashlib
import sys
from dataclasses import replace

import numpy as np
import pytest

from src import optimizer
from src.backtest import load_race
from src.monte_carlo import run_monte_carlo
from src.optimizer import run_strategy
from src.race_simulator import build_setup, simulate_race
from src.strategist import load_strategist
from src.strategy import Stint
from src.strategy_generator import Candidate, Reaction, generate_strategies

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="golden hashes are bit-exact Windows outputs")

PLAN = (Stint("MEDIUM", 25), Stint("HARD", 28))
POLICIES = {
    "free": None,
    # every projection rule on (rejoin projection, clear-air-later, undercut margin)
    "projection": Candidate("p", PLAN, Reaction(2, cover=0.0, neutralised=0.0, undercut_attempt=0.0,
                                                avoid_traffic=1.0)),
    "stay_out": Candidate("q", PLAN, Reaction(2, cover=0.0, undercut=0.0, stay_out=True, neutralised=0.0)),
}
# seed 0: SC, 1: green, 2: VSC only, 5: SC where the two policies differ
SEEDS = (0, 1, 2, 5)

# (seed, policy) -> sha256[:16] of the snapshots, pit log and overtake log
# (CSV text and dtypes, digest)
GOLDEN_RACES = {
    (0, "free"): ("6d0abb7fdb050b37", "7a26765b24371739", "a1543350d3184a81"),
    (0, "projection"): ("da49645bf9b6f100", "cc965b93876f881d", "24e1b99725f8518d"),
    (0, "stay_out"): ("da49645bf9b6f100", "cc965b93876f881d", "24e1b99725f8518d"),
    (1, "free"): ("bc0cadb0599b2fbf", "b4e1a059b76c2f1b", "a2c2d7711c4e0d44"),
    (1, "projection"): ("dd785d9330f227ba", "d190db64289e23dd", "5dc9f5d73089591d"),
    (1, "stay_out"): ("dd785d9330f227ba", "d190db64289e23dd", "5dc9f5d73089591d"),
    (2, "free"): ("cc06bc056856e1e8", "04b34889d3964ea1", "550199f2c1af2cd1"),
    (2, "projection"): ("d3093a073a9c1975", "c756b43fa3c86c1c", "a8c0ecc6636290e0"),
    (2, "stay_out"): ("d3093a073a9c1975", "c756b43fa3c86c1c", "a8c0ecc6636290e0"),
    (5, "free"): ("a4ffd9d5061fc581", "1d04d488212530b4", "8e156cf15da14753"),
    (5, "projection"): ("d8b138c5aac806cb", "65ce4f0bc290e9b4", "fe7a0bd9c0c03817"),
    (5, "stay_out"): ("d8b138c5aac806cb", "65ce4f0bc290e9b4", "fe7a0bd9c0c03817"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("e5c518f2388d16e1", "ef538e7d49058186", "6ca1a8a2bf6fc8db"),
    (0, "projection"): ("62ed84b37533d508", "ace15e437e7d28bc", "edf0cbcde27bea2b"),
    (0, "stay_out"): ("62ed84b37533d508", "ace15e437e7d28bc", "edf0cbcde27bea2b"),
    (1, "free"): ("0e980568a691e03b", "9aecbc357216e073", "a7fd846e1bea41ce"),
    (1, "projection"): ("4922f808e3f1963b", "605433101210a126", "6681d15c9e0855d2"),
    (1, "stay_out"): ("4922f808e3f1963b", "605433101210a126", "6681d15c9e0855d2"),
    (2, "free"): ("49a9ccdac8538a01", "79cbeea5a457c05c", "c043a2df9b0b47af"),
    (2, "projection"): ("22b9453b7fcab4a3", "6832c2cb3150e532", "4483f4dfd7b1efdc"),
    (2, "stay_out"): ("22b9453b7fcab4a3", "6832c2cb3150e532", "4483f4dfd7b1efdc"),
    (5, "free"): ("b2c76b3930ebec15", "408cf0f45128b2d4", "252b4866500064a0"),
    (5, "projection"): ("d8b138c5aac806cb", "65ce4f0bc290e9b4", "fe7a0bd9c0c03817"),
    (5, "stay_out"): ("d8b138c5aac806cb", "65ce4f0bc290e9b4", "fe7a0bd9c0c03817"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("948d54647dd7f1e2", "448a3686833956ec", "09c67c793e295c14"),
    ("strategist", 0, "projection"): ("6cb78aeeb0f8eb6e", "3ede994d2f4ea5e9", "673ac5a0d5d88e59"),
    ("strategist", 5, "free"): ("de6d0d7ea77d827d", "7ce93ac58e680c24", "d05b983e0f39dad5"),
    ("strategist", 5, "projection"): ("2dbc595632811813", "4de0c73437726200", "9bd1e01d1875e71d"),
    ("monza_2023", 0, "free"): ("6e78f93142704423", "6d71cd55bfd0b156", "c2bab500cf00dfb2"),
    ("monza_2023", 0, "projection"): ("0858e140ac7f3b75", "f80a27c7cd0192f5", "880e07d5d116f8e8"),
    ("monza_2023", 5, "free"): ("0082c23cd7c58962", "2cb006610bf3df83", "273fc47145dc8449"),
    ("monza_2023", 5, "projection"): ("c10236cd1a2fac3d", "7e9879c2a1fe6ea2", "eba54d0fab9ede78"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("5e5d3875172d1248", "31ddc1f727b10bb0", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4490.868508977909, "time_vs_field": -60.58127480087205, "position": 2,
     "traffic_s": 17.85, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.519770970622, "time_vs_field": -58.06408916306282, "position": 1,
     "traffic_s": 1.3409999999999997, "kind": "sc", "valid": True},
]


def digest(frame):
    # the CSV text (exact floats) and the column dtypes
    text = frame.to_csv(index=False) + repr(frame.dtypes.astype(str).tolist())
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def race_hashes(setup, seed, policy):
    result = simulate_race(setup, np.random.default_rng(seed),
                           forced_strategies=None if policy is None else {"LEC": policy})
    return digest(result.snapshots), digest(result.pit_log), digest(result.overtake_log)


def golden_race_hashes(setup):
    return {(seed, name): race_hashes(setup, seed, policy) for seed in SEEDS for name, policy in POLICIES.items()}


def golden_other_race_hashes(monza):
    setups = {"strategist": replace(monza, strategist={**load_strategist(), "strength": 1.0}),
              "monza_2023": build_setup("monza_2023", *load_race("monza_2023"), race_life="prior")}
    return {(race, seed, name): race_hashes(setup, seed, POLICIES[name])
            for race, setup in setups.items() for seed in (0, 5) for name in ("free", "projection")}


def three_candidates(total_laps, bounds, start_age=0, step=3):
    # a 1-, 2- and 3-stop candidate (as tests/test_monte_carlo.py)
    candidates = generate_strategies(total_laps, bounds, start_age, step=step)
    picked = []
    for stops in (1, 2, 3):
        options = [c for c in candidates if c.stops == stops]
        picked.append(min(options, key=lambda c: np.ptp([s.laps for s in c.stints])))
    return picked


def golden_mc_hashes(setup):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "generate_strategies", three_candidates)
        result = run_monte_carlo("LEC", mode="debug", seed=0, workers=1, progress=False, setup=setup,
                                 log=lambda *_: None)
    rows = [run_strategy(setup, "LEC", POLICIES["projection"], seed) for seed in (3, 4)]
    return digest(result.table), digest(result.scenarios), result.races, rows


@pytest.fixture(scope="module")
def monza_setup():
    return build_setup("monza", race_life="prior")


def test_seeded_races_match_the_golden_outputs(monza_setup):
    assert golden_race_hashes(monza_setup) == GOLDEN_RACES


def test_replay_mode_races_match_the_golden_outputs():
    assert golden_race_hashes(build_setup("monza")) == GOLDEN_REPLAY_RACES


def test_strategist_and_monza_2023_races_match_the_golden_outputs(monza_setup):
    assert golden_other_race_hashes(monza_setup) == GOLDEN_OTHER_RACES


def test_small_monte_carlo_run_matches_the_golden_table(monza_setup):
    table, scenarios, races, rows = golden_mc_hashes(monza_setup)
    assert (table, scenarios, races) == GOLDEN_MC
    assert rows == GOLDEN_STRATEGY_ROWS
