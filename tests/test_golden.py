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

Recaptured for V8 (every hash, prior and replay mode alike): the follow model
fits a pooled slipstream level in place of the reference it used to drop
(overtake_model.choose_shoulder_term, docs/realism_gaps.md V8), and the pit
decision model is refitted because its rejoin traffic terms are computed
with the follow model. The change is to the race physics, not gated by the
replay setting. With the earlier config/overtake_model.json and
config/pit_decision_model.json the new code reproduces every earlier hash
(the pit model refit with the old follow model reproduces its saved
coefficients to the 4th decimal).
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
    (0, "free"): ("7644e9883cbe3e65", "98e10f1b8f5a80c4", "dd05f8fe22f875e3"),
    (0, "projection"): ("3f75337af137e002", "519a1257c2d4a499", "c07eb51286137848"),
    (0, "stay_out"): ("3f75337af137e002", "519a1257c2d4a499", "c07eb51286137848"),
    (1, "free"): ("d6e52092204634b7", "c557923193fa6754", "9389c05fb6a44be9"),
    (1, "projection"): ("4805dae181b0c329", "988abbb7b3177224", "8314d442a42b736a"),
    (1, "stay_out"): ("4805dae181b0c329", "988abbb7b3177224", "8314d442a42b736a"),
    (2, "free"): ("35d04b268a88b9ac", "a088256959d34f91", "fb38c7066e4c99be"),
    (2, "projection"): ("933f9e8977de7b6c", "da18f945579c208a", "a76daf5250d0ca7d"),
    (2, "stay_out"): ("933f9e8977de7b6c", "da18f945579c208a", "a76daf5250d0ca7d"),
    (5, "free"): ("d256989e602ae6ec", "30af9a371c7fabb8", "6435c6ffa320193c"),
    (5, "projection"): ("f29a0016040b0e0b", "a43c7189cac25e9c", "098e4ee6c01ada2c"),
    (5, "stay_out"): ("f29a0016040b0e0b", "a43c7189cac25e9c", "098e4ee6c01ada2c"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("0f0de567eb916451", "a41df408582d657f", "9928edef55b3a480"),
    (0, "projection"): ("f087932e2ee38546", "aa52116c5cc75fb5", "cf86e8452b657c18"),
    (0, "stay_out"): ("f087932e2ee38546", "aa52116c5cc75fb5", "cf86e8452b657c18"),
    (1, "free"): ("ee66e6dfae06a150", "23d9efc8d69bb4fa", "df373db46ff28b0a"),
    (1, "projection"): ("740c0cb5330916f2", "02671fbbb2be5351", "b6e3e154f26a947b"),
    (1, "stay_out"): ("740c0cb5330916f2", "02671fbbb2be5351", "b6e3e154f26a947b"),
    (2, "free"): ("4f39fdedab11bbfc", "ec6f8567e5789987", "ba1ddc0c5f253c4a"),
    (2, "projection"): ("e88b8a266c05f0f5", "93e739859dd2b821", "7197f991bcb2e08d"),
    (2, "stay_out"): ("e88b8a266c05f0f5", "93e739859dd2b821", "7197f991bcb2e08d"),
    (5, "free"): ("d256989e602ae6ec", "30af9a371c7fabb8", "6435c6ffa320193c"),
    (5, "projection"): ("f29a0016040b0e0b", "a43c7189cac25e9c", "098e4ee6c01ada2c"),
    (5, "stay_out"): ("f29a0016040b0e0b", "a43c7189cac25e9c", "098e4ee6c01ada2c"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("4548cc184de6df4b", "a9964a29efb4eb40", "ca1a39ed1418607c"),
    ("strategist", 0, "projection"): ("0bbb93b4cd569c19", "d4d79ab680abb2df", "dfdeb3a684b7c0b2"),
    ("strategist", 5, "free"): ("6ce02e993834ec6b", "36403f88dd580bc8", "cda2c1eb762e9734"),
    ("strategist", 5, "projection"): ("843a4ade74484365", "af5ef4f47c14e995", "e4187a1bc22a8118"),
    ("monza_2023", 0, "free"): ("d7e8a2d6392e750b", "dfbb25436c7d0d9e", "7dacc7a218427dec"),
    ("monza_2023", 0, "projection"): ("35b8b426959ba49a", "a72efdea9a130874", "1c118d8c8b6c291a"),
    ("monza_2023", 5, "free"): ("864a4280dfd4c137", "454742d5f353e6f0", "4d478b91d37439d8"),
    ("monza_2023", 5, "projection"): ("d94458e443359e57", "2e601fb889b43698", "2bade2008a47fc2c"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("ec26d13ab8b1b795", "8e7f94d849aa9312", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4483.36423989599, "time_vs_field": -67.2266004625044, "position": 2,
     "traffic_s": 10.344, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4584.424342445176, "time_vs_field": -59.5214627766145, "position": 1,
     "traffic_s": 3.7939999999999996, "kind": "sc", "valid": True},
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
