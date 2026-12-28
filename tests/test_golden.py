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
    (0, "free"): ("79c578b4a6b71f5f", "1f96da58770f2a77", "82a0996fd42cce8a"),
    (0, "projection"): ("5696bf71b95edae3", "0f289bdc41001f75", "a871b4db0a4279bd"),
    (0, "stay_out"): ("5696bf71b95edae3", "0f289bdc41001f75", "a871b4db0a4279bd"),
    (1, "free"): ("9f41d07a0105077f", "cf038b9f92634fba", "a0da2ab247e71fb5"),
    (1, "projection"): ("2588feec2eb844af", "879ecfa28afeba51", "48417c9452f985a7"),
    (1, "stay_out"): ("2588feec2eb844af", "879ecfa28afeba51", "48417c9452f985a7"),
    (2, "free"): ("c1d24a6c7462ca9a", "cdb02e92a3e34633", "7040e77e40157b62"),
    (2, "projection"): ("42c41648ded5c5eb", "ad4afd1d2a57c38e", "04a70fdcd8dc0ebb"),
    (2, "stay_out"): ("42c41648ded5c5eb", "ad4afd1d2a57c38e", "04a70fdcd8dc0ebb"),
    (5, "free"): ("92f29b154776d3d0", "d32db0b420a5ab16", "0ee4a4ecf4e5b07f"),
    (5, "projection"): ("57e1dd3fc932242e", "a8a4235284ba1e00", "fdb75b007168e625"),
    (5, "stay_out"): ("148b4c76811e7213", "eccde987921195e7", "4432eb8ea10eb198"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("5b4cc018b13199ad", "47d74b39b9914877", "5c067e182141a9ab"),
    (0, "projection"): ("d50c86d6c5c75e8a", "9e63fc8fb1583280", "8a84ad1d32fddedb"),
    (0, "stay_out"): ("d50c86d6c5c75e8a", "9e63fc8fb1583280", "8a84ad1d32fddedb"),
    (1, "free"): ("2464a74df338ed88", "e95e7f3741a8f6fd", "60d6c144509b9b1c"),
    (1, "projection"): ("613312add0dc6efd", "b4bcacc8802f6e83", "f8421ae6150b6dac"),
    (1, "stay_out"): ("613312add0dc6efd", "b4bcacc8802f6e83", "f8421ae6150b6dac"),
    (2, "free"): ("6bfd4a37e5069824", "cde2c33faba8e7ea", "01086a8be1d7adc8"),
    (2, "projection"): ("fc15d724463b5823", "d8eb475b31b3cdf3", "642ed2b984c4181a"),
    (2, "stay_out"): ("fc15d724463b5823", "d8eb475b31b3cdf3", "642ed2b984c4181a"),
    (5, "free"): ("1155360a797b0f61", "9b382bc24efc385a", "fe476de0a32cb6af"),
    (5, "projection"): ("c1a8ba6a0f981d56", "424337efe670fe6e", "9a474b37822e6fdc"),
    (5, "stay_out"): ("94f400d5fd9140d1", "112195a71d74226a", "46a549e460f79f03"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("676ea2be9852524a", "b4193c493a7b3cf2", "1cdf5640c0e16658"),
    ("strategist", 0, "projection"): ("426d0f3e758014d8", "2dfe383879b71ec0", "75e3ce5c87203e0b"),
    ("strategist", 5, "free"): ("7f729865ff64ddf0", "debb5006863f974c", "c3cbf9f8730277ca"),
    ("strategist", 5, "projection"): ("51ead75199623bc9", "a865aaa804e301e0", "b4b9bcc57cc82db9"),
    ("monza_2023", 0, "free"): ("f327b634b11b5306", "26c930fce644907f", "85a59669c3eb51c4"),
    ("monza_2023", 0, "projection"): ("0d27f8d0431f1002", "d9be74a4f046d3be", "7581d352a46d9d80"),
    ("monza_2023", 5, "free"): ("a2408ffa16dfa827", "614a0ba2ec7ae480", "bc90a0b711840c68"),
    ("monza_2023", 5, "projection"): ("c1de2a7dd84ece6b", "d0cdbd3c020cce28", "4a869198dc203ec5"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("26543889fd7237ac", "75b7f4525e766531", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.345760482645, "time_vs_field": -76.3391106984609, "position": 2,
     "traffic_s": 8.109, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.656295949459, "time_vs_field": -60.31167024892784, "position": 1,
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
