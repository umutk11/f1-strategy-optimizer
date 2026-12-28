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
    (0, "free"): ("3393636a51c822bb", "115ea0c9fab9d95a", "93275e8b380df3af"),
    (0, "projection"): ("54cf5c563e0be7f8", "facc0cf6735f46ed", "a6abf4dcc60c4b3e"),
    (0, "stay_out"): ("54cf5c563e0be7f8", "facc0cf6735f46ed", "a6abf4dcc60c4b3e"),
    (1, "free"): ("41e2252bb0f21915", "3d64769c87e187f3", "ace356b64a47b6f4"),
    (1, "projection"): ("2ba899b9440bd35b", "89ddefdd1da91c7e", "23174917d914609d"),
    (1, "stay_out"): ("2ba899b9440bd35b", "89ddefdd1da91c7e", "23174917d914609d"),
    (2, "free"): ("2f19bb052ae747f3", "8020d083bfb18002", "17ce1066af44e23a"),
    (2, "projection"): ("98c497fa3878c1c6", "013066708ba8d8e2", "0b4bb1c5abe11c81"),
    (2, "stay_out"): ("98c497fa3878c1c6", "013066708ba8d8e2", "0b4bb1c5abe11c81"),
    (5, "free"): ("ceaf384f964e7252", "f88bf5f4aca202b9", "e3b4fb4df373ee4d"),
    (5, "projection"): ("9b8b75a9c1e08538", "85bc252c8f98ee75", "80eae5a77e2573b5"),
    (5, "stay_out"): ("872614f6fbd4e453", "04e495d11099f20e", "4c070a01776457ee"),
}
# GOLDEN_RACES' races in the default replay mode (Monza 2024's own tyre life)
GOLDEN_REPLAY_RACES = {
    (0, "free"): ("ee7e1515f76f8131", "c9a306c1a898d535", "7617d23851aac661"),
    (0, "projection"): ("0921e361e9b15b4c", "ec93a778bba4ad8b", "d9cc4f87e980634b"),
    (0, "stay_out"): ("0921e361e9b15b4c", "ec93a778bba4ad8b", "d9cc4f87e980634b"),
    (1, "free"): ("fcc4c1a1ec39424a", "dacd7b9c8e4752c2", "4b9a918a42723932"),
    (1, "projection"): ("3e871791db902cc4", "2c6af1dcc4259cca", "a11446e616181207"),
    (1, "stay_out"): ("3e871791db902cc4", "2c6af1dcc4259cca", "a11446e616181207"),
    (2, "free"): ("a297ac910745c25e", "96c4b6393a2b22dc", "ed43706f1a7d20d7"),
    (2, "projection"): ("e0c64c4ffcac003c", "ab23fbceb2c35cdc", "8eb1b0339dc3b681"),
    (2, "stay_out"): ("e0c64c4ffcac003c", "ab23fbceb2c35cdc", "8eb1b0339dc3b681"),
    (5, "free"): ("b5c880ca38827387", "4eb315719d35392d", "130be0d8f196feb3"),
    (5, "projection"): ("5f52625b79601570", "b9b607e57ac55440", "2345b48761fb19bd"),
    (5, "stay_out"): ("404ef1d8b2aef4d1", "2fc485e9c51bbbd4", "bcdd173ade7b64d2"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("c5cf1957c8872fe8", "73e56c5569d5c667", "30e3d87664b0e15b"),
    ("strategist", 0, "projection"): ("8f811291b141cf70", "2586f035d0c91f4e", "7fbdb5bb7469cde8"),
    ("strategist", 5, "free"): ("183719b1760af3d8", "63944b17d669d265", "06f4a4d2c1f41ac7"),
    ("strategist", 5, "projection"): ("e77c9327ade0f6e8", "09f6edc8c579c885", "d843a41c5c5f5724"),
    ("monza_2023", 0, "free"): ("22db35a31e0bbd9a", "3d3b7008d61052ad", "c8a9dcf2c9a03106"),
    ("monza_2023", 0, "projection"): ("714b88773d38dbac", "693ce72efb35fe4f", "3eca4d106d8f914d"),
    ("monza_2023", 5, "free"): ("c1b9e00f45b33782", "01eb41d95f32ea03", "fa6f481aa8562116"),
    ("monza_2023", 5, "projection"): ("b1ebb0a07982a423", "5c48b54d386cd8ae", "45d28b8f3550d3cc"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("c6e9435e9d4ac6d6", "961a761bbfe3eb28", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4480.345760482645, "time_vs_field": -76.19826786105114, "position": 2,
     "traffic_s": 8.109, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.656295949459, "time_vs_field": -61.4643105370742, "position": 1,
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
