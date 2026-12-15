"""Golden outputs of seeded races and a small Monte Carlo run (V4 runtime task).

The hashes were captured from the code before the runtime optimisation
(commits 06940b7 / 7b9d586, the same simulator). Any change to the simulator's results, including the order
of the random draws, changes them; a change of the models or of
config/*.json does too, and then the hashes are recaptured on purpose
(print the new values with `golden_race_hashes` / `golden_mc_hashes`).
"""

import hashlib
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
    (0, "free"): ("236574ec83ae87f2", "3237c033ee4b06e8", "6f61c4af88a5a565"),
    (0, "projection"): ("0c472f3f5f61db44", "19b7e8e9dcae767a", "53563d74b437649d"),
    (0, "stay_out"): ("0c472f3f5f61db44", "19b7e8e9dcae767a", "53563d74b437649d"),
    (1, "free"): ("3d01f488851fcebc", "470b05c01f063616", "74164b61233f5efb"),
    (1, "projection"): ("dd785d9330f227ba", "d190db64289e23dd", "5dc9f5d73089591d"),
    (1, "stay_out"): ("dd785d9330f227ba", "d190db64289e23dd", "5dc9f5d73089591d"),
    (2, "free"): ("cc06bc056856e1e8", "04b34889d3964ea1", "550199f2c1af2cd1"),
    (2, "projection"): ("b01122612685e73a", "4e0335ba2fc6582a", "deab515f001d545a"),
    (2, "stay_out"): ("b01122612685e73a", "4e0335ba2fc6582a", "deab515f001d545a"),
    (5, "free"): ("b744f563f25fa7c2", "409c381ef973cb6c", "c662e96d13b6a71b"),
    (5, "projection"): ("be1354bd03c43338", "f447ab53dcd50b0c", "55728b3a5e909491"),
    (5, "stay_out"): ("e9f7f0157f33de29", "381ba2ab6bc7e11b", "8d00d0bfeecdd533"),
}
# the same with the strategist layer on (config/strategist.json at strength 1)
# and on the 2023 Monza race (src.backtest), seeds 0 and 5, free / projection
GOLDEN_OTHER_RACES = {
    ("strategist", 0, "free"): ("6289e89072036c00", "7fe7dcf907876bbe", "d1f608ea56814566"),
    ("strategist", 0, "projection"): ("fee41118320a5d6a", "81d596f5d7c1b89b", "f70c24a252d79212"),
    ("strategist", 5, "free"): ("4722949e064846d7", "9ccf73e44f0fe1da", "a6ca6965df81afd3"),
    ("strategist", 5, "projection"): ("215f3fcac36f7b7b", "9fa5e581e4020b55", "d0339962b35fa003"),
    ("monza_2023", 0, "free"): ("6e78f93142704423", "6d71cd55bfd0b156", "c2bab500cf00dfb2"),
    ("monza_2023", 0, "projection"): ("a4d188f65b43e659", "a50300ba3943f4d0", "7119c74f970f220b"),
    ("monza_2023", 5, "free"): ("cadc72426c89867c", "0cb85d735acf12c8", "e22b6fd16c35330d"),
    ("monza_2023", 5, "projection"): ("c10236cd1a2fac3d", "7e9879c2a1fe6ea2", "eba54d0fab9ede78"),
}
# monte_carlo debug run of three_candidates, seed 0: table, scenarios, races
GOLDEN_MC = ("c91c553e2ab26d7e", "22371d32bed26aef", 30)
# optimizer.run_strategy of the projection policy on seeds 3 and 4 (exact floats)
GOLDEN_STRATEGY_ROWS = [
    {"seed": 3, "race_time": 4490.868508977909, "time_vs_field": -60.58127480087205, "position": 2,
     "traffic_s": 17.85, "kind": "green", "valid": True},
    {"seed": 4, "race_time": 4581.519770970622, "time_vs_field": -58.62446561615525, "position": 1,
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
              "monza_2023": build_setup("monza_2023", *load_race("monza_2023"))}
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
    return build_setup("monza")


def test_seeded_races_match_the_golden_outputs(monza_setup):
    assert golden_race_hashes(monza_setup) == GOLDEN_RACES


def test_strategist_and_monza_2023_races_match_the_golden_outputs(monza_setup):
    assert golden_other_race_hashes(monza_setup) == GOLDEN_OTHER_RACES


def test_small_monte_carlo_run_matches_the_golden_table(monza_setup):
    table, scenarios, races, rows = golden_mc_hashes(monza_setup)
    assert (table, scenarios, races) == GOLDEN_MC
    assert rows == GOLDEN_STRATEGY_ROWS
