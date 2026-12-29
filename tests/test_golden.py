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

Recaptured for V14 §2 (every hash): the pass model gains a fitted
saturating pace term (pace_high, the pace advantage above 1 s/lap), the
simulator's rejoin projection reads its pass rule on the measured pace
scale as the pass draw does ("rejoin_projection" in "true_pace",
rejoin.scalar_rules), and the pit decision model is refitted on the
projection the new pass model changes (docs/realism_gaps.md V14 §2). With
the V14 §1 config/overtake_model.json, config/circuits.json and
config/pit_decision_model.json the code reproduces every earlier hash.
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
    (0, "free"): ("bdb1ebeb6a03a20e", "c6d75b0cda260209", "05326b56d301718b"),
    (0, "projection"): ("2aadef12233584cf", "c94b86f3f1828479", "fdcdd57a57e2a66a"),
    (0, "stay_out"): ("2aadef12233584cf", "c94b86f3f1828479", "fdcdd57a57e2a66a"),
    (1, "free"): ("16fdbd0ac944c038", "a2e75ea45a717ca5", "238f7da3183dad69"),
    (1, "projection"): ("5094ace4543508e7", "7b347fd35d07bab3", "576eb36185de4066"),
    (1, "stay_out"): ("5094ace4543508e7", "7b347fd35d07bab3", "576eb36185de4066"),
    (2, "free"): ("3d42a686e05e0a69", "93101452b388ff6a", "4956dcef1ecba31b"),
    (2, "projection"): ("708e12cc860f93aa", "62e8e7c54b0d2ee5", "502fa3ea7211c080"),
    (2, "stay_out"): ("708e12cc860f93aa", "62e8e7c54b0d2ee5", "502fa3ea7211c080"),
    (5, "free"): ("f7efad0630704ea2", "e19cc4d7b46da74a", "95b9d546492871b1"),
    (5, "projection"): ("74204928fdd1cdd3", "ba1309cee65ecfa5", "f3eeb594badd61b8"),
    (5, "stay_out"): ("74204928fdd1cdd3", "ba1309cee65ecfa5", "f3eeb594badd61b8"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("36e439e02d562994", "971a6dcc628efc7f", "96005e932aa3519f"),
    (0, "projection"): ("a37a747705c9944b", "a9e6567b684fb793", "da8623a940ce7fe0"),
    (0, "stay_out"): ("a37a747705c9944b", "a9e6567b684fb793", "da8623a940ce7fe0"),
    (1, "free"): ("b95d443dee537513", "9b1c78f91cdd8696", "ad012e751cb46e14"),
    (1, "projection"): ("61ac9d1c2bdc8dd7", "1bbc31b961d27ec1", "7808dfb56abdb5fc"),
    (1, "stay_out"): ("61ac9d1c2bdc8dd7", "1bbc31b961d27ec1", "7808dfb56abdb5fc"),
    (2, "free"): ("dbdbb1ddd33491e3", "8883b9037e640083", "d52e8fc56ba5a649"),
    (2, "projection"): ("6ece14c072eba189", "140d724b08f93ed5", "19639fdd1a899d4f"),
    (2, "stay_out"): ("6ece14c072eba189", "140d724b08f93ed5", "19639fdd1a899d4f"),
    (5, "free"): ("f7efad0630704ea2", "e19cc4d7b46da74a", "95b9d546492871b1"),
    (5, "projection"): ("74204928fdd1cdd3", "ba1309cee65ecfa5", "f3eeb594badd61b8"),
    (5, "stay_out"): ("74204928fdd1cdd3", "ba1309cee65ecfa5", "f3eeb594badd61b8"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("ebcd3a5ac414b7b4", "f51ae348f42b1594", "2cfee189858ae85c"),
    ("strategist", 0, "projection"): ("0c5ec3b6897d3b2c", "3452b5bb4a9b9ba0", "d9027bf00668aa3f"),
    ("strategist", 5, "free"): ("53b10f6bd27bfaaa", "c48bb5a4e4ea5b66", "31fadaeb9854065b"),
    ("strategist", 5, "projection"): ("71bc9c332ccf6153", "63128a8226248288", "4af4dd707cee8aae"),
    ("monza_2023", 0, "free"): ("a24301d799dc7451", "38e93e65a2a97879", "cefbf7958b574407"),
    ("monza_2023", 0, "projection"): ("b713c488bbd53a9a", "ed093543b0a057c6", "3c6179ae0b7fd488"),
    ("monza_2023", 5, "free"): ("4cc32f77fac58edd", "54c092bf52cffefc", "fa745b33e4f5fe58"),
    ("monza_2023", 5, "projection"): ("53e82d26cd82eaac", "32e5d052d5da6a14", "0aa9766345f3b390"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("51006e4f94bb4d79", "a6dcf133cb6557c9", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.131442974205, "time_vs_field": -76.85410841327575, "position": 2,
     "traffic_s": 7.896000000000001, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.656295949459, "time_vs_field": -57.63163048848401, "position": 1,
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
