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
Recaptured for V12 (every hash): the per-driver traits (src.driver_traits,
config/driver_traits.json) change every race. With DRIVER_TRAITS = False the
V12 code reproduces every earlier hash.
Recaptured for V13 stint length (the hashes whose stops moved): the drivers'
stint_length_multiplier on the pit model's target tyre life. With the factor
set to 1 the new code reproduces every earlier hash; the unchanged ones are
races where no pit draw fell between the old and the new probability.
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
    (0, "free"): ("e3114413739f8abd", "1b16b88a5d75c176", "7c9577c44a9477a5"),
    (0, "projection"): ("f87774b318fecba2", "213beb6f62b17f41", "c2b958a55ce24d25"),
    (0, "stay_out"): ("f87774b318fecba2", "213beb6f62b17f41", "c2b958a55ce24d25"),
    (1, "free"): ("0e2449c10201de1e", "3ad005b11eb50695", "e6075b627feecf8a"),
    (1, "projection"): ("02fd660246484f3d", "a2d3d5ac8cb23b33", "3d9bfaaee7c748d7"),
    (1, "stay_out"): ("02fd660246484f3d", "a2d3d5ac8cb23b33", "3d9bfaaee7c748d7"),
    (2, "free"): ("9a9d2a280c99e2f5", "0f86dc797413346e", "8be67fe7200f6be0"),
    (2, "projection"): ("613f2aafe2029609", "ca374448d8ddec5e", "368f92e98eb9fd16"),
    (2, "stay_out"): ("613f2aafe2029609", "ca374448d8ddec5e", "368f92e98eb9fd16"),
    (5, "free"): ("df7edd71ea230df9", "95ddc839f20ae4de", "9eb3f745947b825c"),
    (5, "projection"): ("5065c6b0773b6f92", "4022807f23885c45", "33a86693aaf9b0f2"),
    (5, "stay_out"): ("9f163ea4d5c30f51", "f3933f92c6161480", "75aa4f241f547caa"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("aa6d01ab150c7d5d", "77965f469d010256", "d1e10d6d1f28d082"),
    (0, "projection"): ("7641d61cc3366fdd", "b8494c761738c357", "0c615d184f43c282"),
    (0, "stay_out"): ("7641d61cc3366fdd", "b8494c761738c357", "0c615d184f43c282"),
    (1, "free"): ("fd087b7a7bd387cb", "c5640bcd69e6fac9", "842d49f29dd6134e"),
    (1, "projection"): ("6fb9c40adcaa5cac", "c47d8056907c35ce", "19eed10e39692bd4"),
    (1, "stay_out"): ("6fb9c40adcaa5cac", "c47d8056907c35ce", "19eed10e39692bd4"),
    (2, "free"): ("4ca8869c3c0138e1", "8b610827f4ce821f", "de79eeaa188e2152"),
    (2, "projection"): ("03cbffe9e7bb5ac8", "80f82e9b92d4fb24", "f98c431af2e5a72c"),
    (2, "stay_out"): ("03cbffe9e7bb5ac8", "80f82e9b92d4fb24", "f98c431af2e5a72c"),
    (5, "free"): ("b1dd505a3992d372", "05d9cea38661300f", "1cee57fb38ad8bbb"),
    (5, "projection"): ("f1df138135557701", "996935195ccfb838", "06798d11eb7b1a5f"),
    (5, "stay_out"): ("a6973ad5a0f19e67", "d1af2b0c85904133", "50ea2d4423479c74"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("d1f4a501fd48582c", "ddef6b02733f4ae7", "e190158e46f4dd5c"),
    ("strategist", 0, "projection"): ("7c675985f84305bb", "1cf75e518bd7ba96", "460a287f240682f1"),
    ("strategist", 5, "free"): ("f554831fd08c90a0", "ade5d94ba7173a28", "c78ae6280495281d"),
    ("strategist", 5, "projection"): ("a5c1457332ec0509", "ae827d0ef13b0534", "4bcae74bf33a59ad"),
    ("monza_2023", 0, "free"): ("a05fc81faef0db98", "3a9925c3ad372a3f", "82544360db637f19"),
    ("monza_2023", 0, "projection"): ("5782fed55483bd8b", "d37d3ac72ef16b5f", "026571fd1555ed8a"),
    ("monza_2023", 5, "free"): ("d5d2fed3803d0d40", "7daf19c66c1609ae", "7e28e8c771fef787"),
    ("monza_2023", 5, "projection"): ("c792f759eaffe418", "27b7de00d68f7f9c", "a82639b8a7aa9955"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("7eab3b5416799c05", "a914d015c3b19130", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.453925298817, "time_vs_field": -76.10633818499355, "position": 2,
     "traffic_s": 8.221, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.728828546224, "time_vs_field": -61.48723693615739, "position": 1,
     "traffic_s": 5.408, "kind": "sc", "valid": True},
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
