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
    (0, "free"): ("6de262cca122aee3", "c76cfd1bc2e91892", "6ee00d2235fa2194"),
    (0, "projection"): ("d88776ffed15f0f8", "a400f9f1ec78c809", "f5fa7383f2063cad"),
    (0, "stay_out"): ("d88776ffed15f0f8", "a400f9f1ec78c809", "f5fa7383f2063cad"),
    (1, "free"): ("9f41d07a0105077f", "cf038b9f92634fba", "2bb96086c81925a3"),
    (1, "projection"): ("2588feec2eb844af", "879ecfa28afeba51", "97e9ebefe12e28a5"),
    (1, "stay_out"): ("2588feec2eb844af", "879ecfa28afeba51", "97e9ebefe12e28a5"),
    (2, "free"): ("a3ae2a7cdac08ddb", "87d5f8f02a4dd0a7", "ba2c6d455405e86f"),
    (2, "projection"): ("dff5b514eeba36a8", "df68fb4ad5a28225", "dc46272253fb5f65"),
    (2, "stay_out"): ("dff5b514eeba36a8", "df68fb4ad5a28225", "dc46272253fb5f65"),
    (5, "free"): ("b969c70fbb2cb820", "197074c75c562959", "e509b97fd7183e75"),
    (5, "projection"): ("2278637873312dde", "ea5a9b5805dd5253", "a9592afce459457c"),
    (5, "stay_out"): ("df6b815dbb0f02b7", "502c27f24fc783f5", "9b644e09e88112ce"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("a92df4b2ea9cf8ca", "f4beefeabfede087", "5f7f1231ae48cdc6"),
    (0, "projection"): ("b18c3ce07e5d766e", "0b33605443be5795", "60905722ac370f4b"),
    (0, "stay_out"): ("b18c3ce07e5d766e", "0b33605443be5795", "60905722ac370f4b"),
    (1, "free"): ("2464a74df338ed88", "e95e7f3741a8f6fd", "a74afa3be83b0619"),
    (1, "projection"): ("6887391d40f7cd5f", "ad24c2fdb873f1d3", "d4cf2a4b8709ff18"),
    (1, "stay_out"): ("6887391d40f7cd5f", "ad24c2fdb873f1d3", "d4cf2a4b8709ff18"),
    (2, "free"): ("3fa2904222437237", "31aad65790da01c2", "460c4e2c58bea2df"),
    (2, "projection"): ("aa426aa2ed0feb3a", "5ec965decb86e8e6", "d35180d8cb328f4c"),
    (2, "stay_out"): ("aa426aa2ed0feb3a", "5ec965decb86e8e6", "d35180d8cb328f4c"),
    (5, "free"): ("b969c70fbb2cb820", "197074c75c562959", "e509b97fd7183e75"),
    (5, "projection"): ("2278637873312dde", "ea5a9b5805dd5253", "a9592afce459457c"),
    (5, "stay_out"): ("df6b815dbb0f02b7", "502c27f24fc783f5", "9b644e09e88112ce"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("0f5ec73129629aa9", "e2ec09fd40eda0cd", "b21f34ceb452d503"),
    ("strategist", 0, "projection"): ("f8e47d0665b73232", "f506728ff7cd1f38", "a59a64caaaeeb398"),
    ("strategist", 5, "free"): ("a51a4f5e0134b768", "388b044fe04c7925", "0444569a0d1363cd"),
    ("strategist", 5, "projection"): ("4cd4706dd86335c2", "3bbd3328149fbbec", "ae94e5845822d2bc"),
    ("monza_2023", 0, "free"): ("22db35a31e0bbd9a", "3d3b7008d61052ad", "1e700185e7e837cd"),
    ("monza_2023", 0, "projection"): ("a3a5bfe465ece56a", "83b3ba77baa1ee9c", "1860c150dec9bcec"),
    ("monza_2023", 5, "free"): ("d516b22fac801e66", "1bb74d2234ffacab", "1321e000f4d8c58d"),
    ("monza_2023", 5, "projection"): ("0cea395f19f7d374", "39d68522f294095e", "2cb71d3c5a5ccf06"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("1ccbfe7cdc6d66b2", "069b197a84977d26", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.345760482645, "time_vs_field": -76.23156497573473, "position": 2,
     "traffic_s": 8.109, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.656295949459, "time_vs_field": -60.77435108717236, "position": 1,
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
