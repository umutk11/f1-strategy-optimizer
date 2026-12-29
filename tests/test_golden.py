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
Recaptured after the held-up fix (every hash): a held-up car keeps its whole
mistake and degradation trait (both were taken for lap noise and scaled by
the follow model), and the trait field means are over the simulated grid
(19 drivers at Monza 2024, not the 20 of the config). With DRIVER_TRAITS =
False none of these changes applies.
Recaptured for V13 (every hash): the pit decision model is fitted to
convergence (Newton's method in fit_pit_model; lbfgs had stopped early) and
refitted (docs/realism_gaps.md V13 §1). With the V12
config/pit_decision_model.json the code reproduces every earlier hash.
Recaptured for V13 (every hash): the pass model's drs_laps term (laps in a
row within 1 s of the same car, calibrated by indirect inference with the
pass counts held near main's) and the pit decision model refitted on the
rejoin projection it changes (docs/realism_gaps.md V13 §1). With the
previous config/overtake_model.json, config/pit_decision_model.json and
config/circuits.json the code reproduces every earlier hash.

Recaptured for V13 §2 (every hash): the pass model gains a pace x gap term
(pooled fit) and a low-pace term set by indirect inference, and the pit
decision model is refitted on the projection that uses it
(docs/realism_gaps.md V13 §2). With the earlier config/overtake_model.json
and config/pit_decision_model.json the code reproduces every earlier hash.

Recaptured for V14 §1 (every hash): the simulator's pass draw reads its true
pace advantage on the measured scale the pass model is fitted on, with its
own logit shift ("true_pace" in config/overtake_model.json,
overtake_model.measured_pace_advantage; docs/realism_gaps.md V14 §1). The
pit decision model is unchanged (its inputs do not use the draw). With the
V13 config/overtake_model.json the code reproduces every earlier hash.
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
    (0, "free"): ("67b8b3c3f9a32bbb", "c76cfd1bc2e91892", "7ba26f9609ed321c"),
    (0, "projection"): ("44461e7a31af5f36", "5834bd0c31474048", "34aec2e5a1a0492b"),
    (0, "stay_out"): ("44461e7a31af5f36", "5834bd0c31474048", "34aec2e5a1a0492b"),
    (1, "free"): ("67bf48c70948b591", "a8b2156fdb6cf42f", "df3f13d697f024f4"),
    (1, "projection"): ("740e242c747f47cb", "446fb9b2008addd9", "8688b1bc9edc380c"),
    (1, "stay_out"): ("740e242c747f47cb", "446fb9b2008addd9", "8688b1bc9edc380c"),
    (2, "free"): ("bc11a99a6f1dc629", "0a9d1281ca38c7e6", "303bfdbfaa08e59a"),
    (2, "projection"): ("e4c0c253bc15082a", "8468bc52b946c84c", "7362be6c43913058"),
    (2, "stay_out"): ("e4c0c253bc15082a", "8468bc52b946c84c", "7362be6c43913058"),
    (5, "free"): ("b766aa4b9f7e9d63", "d76fae8cc01b6168", "333656bec77c679d"),
    (5, "projection"): ("e58544beab8e47c5", "9a2e1a173871ddb3", "27d7b517e9c4c6b4"),
    (5, "stay_out"): ("e58544beab8e47c5", "9a2e1a173871ddb3", "27d7b517e9c4c6b4"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("aefb395d9a6765e7", "0d338ac698295d0c", "9e5001e12f70684b"),
    (0, "projection"): ("02f4d5378a2f482a", "e2352e03d4e63d57", "7643a0f3c24603d3"),
    (0, "stay_out"): ("02f4d5378a2f482a", "e2352e03d4e63d57", "7643a0f3c24603d3"),
    (1, "free"): ("8a288497f2590ad9", "2fc4916684051299", "087b03a7386e60b2"),
    (1, "projection"): ("e3ae7c8199f51dff", "5eae1737b1eda6d4", "f52808da25f4c14d"),
    (1, "stay_out"): ("69ae82766547b68a", "cf59350845c481f0", "10f186ffe58312d2"),
    (2, "free"): ("54058ffbd2c545d5", "af970721874371c7", "3d99d82b8639c076"),
    (2, "projection"): ("1d8acdb63313b2c7", "140d724b08f93ed5", "8ec19d052889f9d8"),
    (2, "stay_out"): ("1d8acdb63313b2c7", "140d724b08f93ed5", "8ec19d052889f9d8"),
    (5, "free"): ("b766aa4b9f7e9d63", "d76fae8cc01b6168", "333656bec77c679d"),
    (5, "projection"): ("e58544beab8e47c5", "9a2e1a173871ddb3", "27d7b517e9c4c6b4"),
    (5, "stay_out"): ("e58544beab8e47c5", "9a2e1a173871ddb3", "27d7b517e9c4c6b4"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("e23ab010c91da88d", "b5d541e0e7113fa3", "229e4dedf2c65a15"),
    ("strategist", 0, "projection"): ("fd5f663efa220902", "2b2d80a588826857", "895f6ee5b6282235"),
    ("strategist", 5, "free"): ("534b01a30197d5d4", "693e28bdd7281c1f", "dce7888a7b7a088a"),
    ("strategist", 5, "projection"): ("741fbb5a8626ec89", "81116cc6121aca28", "6c2aa18209dbabfe"),
    ("monza_2023", 0, "free"): ("c4e29ac7477df6ee", "ad146cdfe3c40c52", "f5cc164442c003b3"),
    ("monza_2023", 0, "projection"): ("a3a5bfe465ece56a", "83b3ba77baa1ee9c", "b1d5d5e7d61ec9ab"),
    ("monza_2023", 5, "free"): ("8b8c1e2f6259c315", "873393b2483f9e88", "1583c6d76e2bde7e"),
    ("monza_2023", 5, "projection"): ("478927d9bf05e20f", "db685837339e9394", "0c9d5bc71e1907b6"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("38e0379c2b522b7c", "2e558adf78fc1348", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.345760482645, "time_vs_field": -76.23156497573473, "position": 2,
     "traffic_s": 8.109, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.656295949459, "time_vs_field": -58.17524572507682, "position": 1,
     "traffic_s": 5.335999999999999, "kind": "sc", "valid": True},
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
