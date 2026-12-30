import numpy as np
import pytest

from src import optimizer
from src.live_strategy import (
    LiveScenario,
    ShiftedDeviation,
    continuation,
    live_candidates,
    live_group,
    plan_from_id,
    reoptimise,
    rival_stints,
    scenario_periods,
)
from src.pace_variability import PaceDeviation
from src.race_simulator import build_setup
from src.strategy import pit_laps, validate_strategy
from src.strategy_generator import POLICY_GRID, generate_policies, make_candidate, sc_stop_min_laps, setup_bounds

DRIVER = "LEC"
PLAN_ID = "M-H_p26~w0n0"


@pytest.fixture(scope="module")
def setup():
    return build_setup("monza")


@pytest.fixture(scope="module")
def plan(setup):
    return plan_from_id(PLAN_ID, setup, DRIVER)


def fixed(setup, compounds, laps):
    return make_candidate(compounds, laps, setup.circuit["total_laps"], setup.start_tyre_age[DRIVER])


def without_pit_laps(row):
    return {k: v for k, v in row.items() if k != "pit_laps"}


def test_plan_from_id_round_trips(setup, plan):
    assert plan.id == PLAN_ID
    assert pit_laps(plan.stints) == [26]
    assert plan.reaction.neutralised == 0.0
    assert plan_from_id("M-H-H_p18-36", setup, DRIVER).id == "M-H-H_p18-36"


@pytest.mark.parametrize("seed", [3, 8])
def test_lap_zero_rows_equal_the_optimiser(setup, plan, seed):
    # re-optimising from lap 0 with no event races exactly the optimiser's
    # races: same rows for fixed plans and reactive policies
    batch = [fixed(setup, ("MEDIUM", "HARD"), (lap,)) for lap in (20, 26)]
    batch += [fixed(setup, ("MEDIUM", "HARD", "HARD"), (18, 36))]
    batch += generate_policies(batch[:1], POLICY_GRID[:3]) + [plan]
    scenario = LiveScenario(DRIVER, 0, plan)

    live = live_group(setup, scenario, seed, batch)

    assert [without_pit_laps(r) for r in live] == optimizer.evaluate_group(setup, DRIVER, batch, seed)


def test_candidates_keep_what_has_happened(setup, plan):
    # SC on lap 30 after the plan's stop on lap 26 (Medium -> Hard)
    scenario = LiveScenario(DRIVER, 30, plan, "sc")
    bounds = setup_bounds(setup)
    total = setup.circuit["total_laps"]
    max_age = {c: high for c, (_, high) in bounds.items()}

    candidates = live_candidates(setup, scenario)

    assert candidates and len({c.id for c in candidates}) == len(candidates)
    assert "M-H_p26" in {c.id for c in candidates}  # no further stop
    for c in candidates:
        laps = pit_laps(c.stints)
        assert laps[0] == 26 and all(lap >= 30 for lap in laps[1:]), c.id
        assert c.compounds[:2] == ("MEDIUM", "HARD"), c.id
        assert not validate_strategy(c.stints, total, max_age), c.id
        assert c.stops <= 3
        if len(laps) > 1:
            assert laps[1] - 26 >= sc_stop_min_laps()


def test_candidates_before_the_first_stop_cut_the_stint_short(setup, plan):
    scenario = LiveScenario(DRIVER, 15, plan, "sc")

    candidates = live_candidates(setup, scenario)

    first = {pit_laps(c.stints)[0] for c in candidates}
    assert min(first) == 15 and all(c.compounds[0] == "MEDIUM" for c in candidates)
    # the two-compound rule: a Medium-only plan is never offered
    assert all("HARD" in c.compounds for c in candidates)


def test_scenario_periods(setup, plan):
    sc = scenario_periods(setup, LiveScenario(DRIVER, 20, plan, "sc", sc_laps=4), 5)
    assert (sc[0].kind, sc[0].start_lap, sc[0].laps) == ("sc", 20, 4)
    assert all(p.start_lap >= sc[0].restart_lap for p in sc[1:])
    drawn = scenario_periods(setup, LiveScenario(DRIVER, 20, plan, "vsc"), 5)
    assert drawn[0].kind == "vsc" and drawn[0].laps >= 1
    for seed in range(10):
        assert all(p.start_lap > 20 for p in scenario_periods(setup, LiveScenario(DRIVER, 20, plan, "pace"), seed))
    assert scenario_periods(setup, LiveScenario(DRIVER, 0, plan), 5) is None


def test_live_rows_keep_the_history_and_are_paired(setup, plan):
    # every candidate makes the plan's lap-26 stop, then its own; a
    # candidate's row is the same raced alone or with the others (common
    # random numbers: the shared laps change nothing)
    scenario = LiveScenario(DRIVER, 30, plan, "sc", sc_laps=4)
    candidates = live_candidates(setup, scenario)[:12] + [plan]

    together = live_group(setup, scenario, 4, candidates)

    for candidate, row in zip(candidates, together):
        assert row["pit_laps"].split("-")[0] == "26", candidate.id
        assert row == live_group(setup, scenario, 4, [candidate])[0], candidate.id
    assert together[-1]["pit_laps"] == "26"  # the plan's SC rule has no stop left to move


def test_pace_event_slows_only_the_laps_after_the_decision():
    base = PaceDeviation(noise=np.zeros(53), degradation_slope=0.0)
    shifted = ShiftedDeviation(base, 20, 0.5, 0.1)
    assert shifted.at(20, 10) == 0.0
    assert shifted.at(21, 10) == pytest.approx(1.5)


def test_pace_event_costs_the_target_time(setup, plan):
    candidate = fixed(setup, ("MEDIUM", "HARD"), (26,))
    normal = live_group(setup, LiveScenario(DRIVER, 20, plan, "none"), 2, [candidate])[0]
    slow = live_group(setup, LiveScenario(DRIVER, 20, plan, "pace", pace_delta=1.0), 2, [candidate])[0]
    # 33 laps at +1 s, give or take the traffic it changes
    assert 20 < slow["race_time"] - normal["race_time"] < 45


def test_rival_event(setup, plan):
    scenario = LiveScenario(DRIVER, 18, plan, "rival", rival="PIA")
    stints = rival_stints(setup, scenario)
    assert pit_laps(stints) == [18] and stints[1].compound == "HARD"
    with pytest.raises(ValueError, match="another compound"):
        rival_stints(setup, LiveScenario(DRIVER, 18, plan, "rival", rival="PIA", rival_compound=stints[0].compound))
    with pytest.raises(ValueError, match="needs a rival"):
        LiveScenario(DRIVER, 18, plan, "rival")
    row = live_group(setup, scenario, 1, [plan])[0]
    assert row["valid"] and row["pit_laps"]


def small_search(setup, scenario, candidates):
    return reoptimise(setup, scenario, n_scenarios=6, seed=0, log=lambda *_: None, fresh_scenarios=6,
                      policy_grid=None, candidates=candidates, stages=(3,), sequential=False)


def test_pre_race_rule_already_makes_the_sc_call(setup, plan):
    # SC on lap 20: the plan's SC rule stops on lap 20, which is what a fixed
    # stop on lap 20 does; the tie keeps the pre-race plan
    scenario = LiveScenario(DRIVER, 20, plan, "sc", sc_laps=4)
    candidates = [fixed(setup, ("MEDIUM", "HARD"), (lap,)) for lap in (20, 26)]

    result = small_search(setup, scenario, candidates)

    assert result.best_id == PLAN_ID
    assert result.gain_s == 0.0 and result.plan_stop_share == 1.0
    assert "keeps the pre-race plan" in result.explanation


def test_reoptimising_changes_the_call_when_the_tyre_falls_away(setup):
    # a fixed one-stop on lap 26 and a Medium that degrades 0.3 s per lap of
    # tyre life more than expected from lap 12: stopping now beats running on
    plan = fixed(setup, ("MEDIUM", "HARD"), (26,))
    scenario = LiveScenario(DRIVER, 12, plan, "pace", degradation_delta=0.3)
    candidates = [fixed(setup, ("MEDIUM", "HARD"), (lap,)) for lap in (12, 26)]
    candidates.append(fixed(setup, ("MEDIUM", "HARD", "HARD"), (12, 33)))

    result = small_search(setup, scenario, candidates)

    assert result.best_id != plan.id
    assert result.gain_s > 3 * result.gain_se_s > 0
    assert result.best_stop_share == 1.0 and result.plan_stop_share == 0.0
    assert continuation(next(c for c in candidates if c.id == result.best_id), 12).startswith("stops lap 12")
    assert result.table["pre_race_plan"].sum() == 1


@pytest.mark.parametrize("plan_id", ["M-H", "M-H_p60", "M-H_p26-30", "M-H-S_p20", "S-S_p20", "M-M_p26", "M-H_p1",
                                     "X-H_p26", "M-H_pab", "M-H_p30-20"])
def test_plan_from_id_refuses_malformed_or_illegal_plans(setup, plan_id):
    # the dashboard's free-text pre-race plan: a wrong id is a readable
    # ValueError, never a plan that skips a stint, covers the wrong number of
    # laps or breaks the two-compound rule or the max set age
    with pytest.raises(ValueError):
        plan_from_id(plan_id, setup, DRIVER)


def test_plan_from_id_reads_lower_case_ids(setup):
    assert plan_from_id(" m-h_p26~w0n0 ", setup, DRIVER).id == PLAN_ID


def test_scenarios_that_cannot_happen_are_refused(setup, plan):
    total = setup.circuit["total_laps"]
    with pytest.raises(ValueError, match="another car"):
        LiveScenario(DRIVER, 18, plan, "rival", rival=DRIVER)
    with pytest.raises(ValueError, match="at least 1 lap"):
        LiveScenario(DRIVER, 18, plan, "sc", sc_laps=0)
    with pytest.raises(ValueError, match="before the last lap"):
        live_candidates(setup, LiveScenario(DRIVER, total, plan, "sc"))
    with pytest.raises(ValueError, match="not on the grid"):
        rival_stints(setup, LiveScenario(DRIVER, 18, plan, "rival", rival="XXX"))
    # a tyre the pace model does not know (Soft at Monza) was a KeyError in the race
    with pytest.raises(ValueError, match="pace model knows"):
        live_group(setup, LiveScenario(DRIVER, 18, plan, "rival", rival="PIA", rival_compound="SOFT"), 1, [plan])
