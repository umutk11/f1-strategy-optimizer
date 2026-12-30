import math

import pytest

import src.race_simulator as race_simulator
from src.dashboard import strategy_candidate
from src.optimizer import run_strategy
from src.race_simulator import build_setup
from src.rival_response import (MODES, RIVAL_SEED_OFFSET, RivalRules, rival_row, run_jobs, simulate_with_rivals,
                                summary_rows)

DRIVER = "LEC"
SEEDS = range(RIVAL_SEED_OFFSET, RIVAL_SEED_OFFSET + 40)


@pytest.fixture(scope="module")
def setup():
    return build_setup()


def stop_laps(result, driver):
    return list(next(car for car in result.race.cars if car.driver == driver).pit_laps)


def first_event(setup, plan, mode, rule):
    # (seed, result, event) of the first race in SEEDS where `rule` fires
    candidate = strategy_candidate(setup, DRIVER, plan)
    for seed in SEEDS:
        result, events = simulate_with_rivals(setup, seed, DRIVER, candidate, MODES[mode])
        for event in events:
            if event[2] == rule:
                return seed, result, event
    pytest.skip(f"no {rule} in {len(SEEDS)} races")


@pytest.mark.parametrize("plan", ["M-H_p26~w0n0", "M-H_p20"])
def test_without_rules_the_race_is_the_default_model(setup, plan):
    candidate = strategy_candidate(setup, DRIVER, plan)
    for seed in list(SEEDS)[:3]:
        default = run_strategy(setup, DRIVER, candidate, seed)
        row = rival_row(setup, DRIVER, candidate, seed, None)
        assert {key: row[key] for key in default} == default
        assert row["cover"] == row["overcut_hold"] == row["undercut"] == 0


def test_rules_that_never_fire_draw_nothing(setup):
    # the rule machinery reads the state only: thresholds no projection
    # reaches give the default model's race (common random numbers)
    candidate = strategy_candidate(setup, DRIVER, "M-H_p16")
    never = RivalRules(cover=math.inf, overcut=math.inf, undercut=math.inf)
    for seed in list(SEEDS)[:3]:
        assert rival_row(setup, DRIVER, candidate, seed, never) == rival_row(setup, DRIVER, candidate, seed, None)


def test_a_cover_is_the_lap_after_the_target_and_keeps_the_seed(setup):
    seed, result, (lap, rival, _) = first_event(setup, "M-H_p16", "cover", "cover")
    assert lap - 1 in stop_laps(result, DRIVER)
    assert lap in stop_laps(result, rival)
    # without the rule that rival did not stop on that lap; the seed's SC/VSC
    # periods are the same in both modes
    default, events = simulate_with_rivals(setup, seed, DRIVER, strategy_candidate(setup, DRIVER, "M-H_p16"))
    assert events == []
    assert lap not in stop_laps(default, rival)
    assert default.neutralisations == result.neutralisations


def test_an_undercut_is_made_from_behind_before_the_target_stops(setup):
    seed, result, (lap, rival, _) = first_event(setup, "M-H_p26", "reactive", "undercut")
    assert lap in stop_laps(result, rival)
    assert all(stop >= lap for stop in stop_laps(result, DRIVER))
    snapshots = result.snapshots
    order = snapshots[snapshots["lap"] == lap - 1].drop_duplicates("driver", keep="last").set_index("driver")
    assert order.loc[rival, "position"] > order.loc[DRIVER, "position"]


def test_rules_only_move_the_named_rivals(setup):
    candidate = strategy_candidate(setup, DRIVER, "M-H_p16")
    rules = MODES["aggressive"]._replace(drivers=("NOR",))
    for seed in list(SEEDS)[:10]:
        _, events = simulate_with_rivals(setup, seed, DRIVER, candidate, rules)
        assert {rival for _, rival, _ in events} <= {"NOR"}


def test_the_default_model_does_not_use_the_rival_layer():
    assert "rival_response" not in race_simulator.__dict__
    assert not any("rival" in name for name in vars(build_setup()))


def test_summary_pairs_each_mode_with_the_data_model(setup):
    seeds = list(SEEDS)[:2]
    plans = ["M-H_p26~w0n0", "M-H_p20"]
    rows = run_jobs(setup, DRIVER, [(plan, mode, seeds) for plan in plans for mode in ("data", "reactive")],
                    workers=1, log=None)
    table = summary_rows(setup, DRIVER, "plans", rows, plans[0])
    data = table[table["mode"] == "data"]
    assert (data["vs_data_s"] == 0).all()
    assert table.loc[table["id"] == plans[0], "gap_to_reference_s"].eq(0).all()
    assert sorted(table.groupby("mode")["rank_in_mode"].apply(sorted).iloc[0]) == [1, 2]
