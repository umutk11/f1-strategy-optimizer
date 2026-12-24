import numpy as np
import pandas as pd
import pytest

import src.optimizer as optimizer
from src import pit_window
from src.dashboard import strategy_candidate
from src.optimizer import Evaluations
from src.pit_window import (
    COLUMNS,
    SC_RULE,
    SERIES,
    SerialGroupRunner,
    Series,
    fresh_start,
    series_candidates,
    series_of_plan,
    series_summary,
    window_plans,
    window_table,
)
from src.sensitivity import ROBUSTNESS_SEED_OFFSET, SCENARIOS as ROBUSTNESS_SCENARIOS


@pytest.fixture(scope="module")
def monza_setup():
    from src.race_simulator import build_setup

    return build_setup("monza")


MONZA_BOUNDS = {"MEDIUM": (10, 26), "HARD": (13, 41)}


# ---------------------------------------------------------------- plans

def test_series_names_and_rules():
    assert Series(("MEDIUM", "HARD")).name == "M-H"
    assert Series(("HARD", "MEDIUM"), SC_RULE).name == "H-M + SC rule"
    assert Series(("MEDIUM", "HARD")).rules == "fixed"
    assert Series(("MEDIUM", "HARD"), SC_RULE).rules == "w0n0"


def test_series_candidates_cover_every_lap_within_the_stint_bounds(monza_setup):
    medium_hard = series_candidates(monza_setup, "LEC", SERIES[0], MONZA_BOUNDS)
    # the Hard set lasts at most 41 laps of 53, the Medium at most 26
    assert [c.pit_laps[0] for c in medium_hard] == list(range(12, 27))
    assert medium_hard[0].id == "M-H_p12" and medium_hard[0].reaction is None
    hard_medium = series_candidates(monza_setup, "LEC", SERIES[3], MONZA_BOUNDS)
    assert [c.pit_laps[0] for c in hard_medium] == list(range(27, 42))
    assert hard_medium[0].id == "H-M_p27~w0n0" and hard_medium[0].reaction == SC_RULE
    for candidate in medium_hard + hard_medium:
        assert sum(s.laps for s in candidate.stints) == monza_setup.circuit["total_laps"]


def test_series_candidates_match_the_dashboard_candidates(monza_setup):
    for candidate in series_candidates(monza_setup, "LEC", SERIES[1], MONZA_BOUNDS, laps={15, 26}):
        assert candidate == strategy_candidate(monza_setup, "LEC", candidate.id)


def test_laps_limit_the_plans_and_an_unknown_compound_gives_none(monza_setup):
    plans = window_plans(monza_setup, "LEC", bounds=MONZA_BOUNDS, laps={15, 30})
    assert sorted((s.name, c.pit_laps[0]) for s, c in plans) == [
        ("H-M", 30), ("H-M + SC rule", 30), ("M-H", 15), ("M-H + SC rule", 15)]
    assert series_candidates(monza_setup, "LEC", Series(("SOFT", "HARD")), MONZA_BOUNDS) == []


def test_fresh_seeds_start_past_the_robustness_check():
    assert fresh_start(0) >= ROBUSTNESS_SEED_OFFSET + ROBUSTNESS_SCENARIOS
    assert fresh_start(5) == fresh_start(0) + 5


def test_series_of_plan():
    assert series_of_plan("M-H_p26~w0n0") == "M-H + SC rule"
    assert series_of_plan("H-M_p30") == "H-M"
    assert series_of_plan("M-H_p25~w2c0u0.5n0") is None


# ---------------------------------------------------------------- the window (stub races)

def stub_group(setup, driver, strategies, seed, neutralisations=None):
    # a bowl around lap 24 plus luck common to every plan on the seed and a
    # little of each plan's own; the SC rule saves 1.5 s
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 30)
    rows = []
    for strategy in strategies:
        lap = strategy.pit_laps[0]
        own = np.random.default_rng([seed, lap, strategy.reaction is not None]).normal(0, 0.3)
        time = 4600 + 0.1 * (lap - 24) ** 2 + common + own - 1.5 * (strategy.reaction is not None)
        rows.append({"seed": seed, "race_time": time, "time_vs_field": time - 4600, "position": 2,
                     "traffic_s": 0.0, "kind": "sc" if seed % 2 else "green", "valid": True})
    return rows


@pytest.fixture(scope="module")
def stub_window(monza_setup):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "evaluate_group", stub_group)
        plans = window_plans(monza_setup, "LEC", series=SERIES[:2], bounds=MONZA_BOUNDS)
        evaluations = Evaluations(monza_setup, "LEC", runner=SerialGroupRunner(monza_setup, "LEC"))
        seeds = list(range(100, 140))
        evaluations.fill([c for _, c in plans], seeds)
        return window_table(plans, evaluations, seeds, "LEC", 100)


def test_window_table_gaps_are_paired_to_the_best_lap(stub_window):
    table = stub_window
    assert list(table.columns) == COLUMNS
    best = table.loc[table["delta_s"].idxmin()]
    assert (best["series"], best["pit_lap"], best["delta_s"], best["delta_se_s"]) == ("M-H + SC rule", 24, 0.0, 0.0)
    # the seed's common luck (SD 30 s) cancels in the pairing: SEs are of the 0.3 s own noise
    others = table[table["id"].ne(best["id"])]
    assert others["delta_se_s"].between(0.01, 0.2).all()
    fixed = table[table["series"].eq("M-H")].set_index("pit_lap")
    assert fixed.loc[24, "delta_s"] == pytest.approx(1.5, abs=0.2)
    assert fixed.loc[12, "delta_s"] == pytest.approx(1.5 + 14.4, abs=0.3)
    assert table["scenarios"].eq(40).all() and table["first_seed"].eq(100).all()
    assert table["sc_share"].eq(0.5).all()


def test_window_flags_noise_and_the_laps_past_the_race_data(stub_window):
    table = stub_window
    lead = table[table["series"].eq("M-H + SC rule")].set_index("pit_lap")
    assert lead.loc[24, "within_noise"] and not lead.loc[12, "within_noise"]
    # Medium: 21 laps is the oldest set of the race; Hard: 43
    assert not lead.loc[21, "extrapolated"] and lead.loc[22, "extrapolated"]
    assert not lead.loc[12, "extrapolated"]


def test_series_summary_and_texts(stub_window):
    summary = series_summary(stub_window).set_index("series")
    lead = summary.loc["M-H + SC rule"]
    assert lead["best_lap"] == 24 and lead["laps"] == 15
    # 0.1 (lap - 24)^2 <= 1 s: laps 21-26 (27 is past the Medium bound)
    assert (lead["flat_first"], lead["flat_last"]) == (21, 26)
    assert summary.loc["M-H", "flat_laps"] == 0
    lines = pit_window.window_text(stub_window, real=(15, "M-H"))
    assert lines[0].startswith("Best first stop: lap 24 (M-H + SC rule)")
    assert "laps 21-26 costs at most 1 s" in lines[1]
    assert [line.split(":")[0] for line in lines[2:]] == ["The real stop, lap 15 on M-H",
                                                          "The real stop, lap 15 on M-H + SC rule"]
    assert pit_window.real_text(stub_window, (15, "M-H"), {"M-H"})[0].startswith("The real stop, lap 15 on M-H:")
    assert pit_window.real_text(stub_window, (15, "M-H-H")) == []


def test_load_window_round_trips(stub_window, tmp_path):
    assert pit_window.load_window("LEC", tmp_path) is None
    stub_window.to_csv(pit_window.window_path("LEC", tmp_path), index=False)
    loaded = pit_window.load_window("LEC", tmp_path)
    pd.testing.assert_frame_equal(loaded, stub_window, check_dtype=False)


# ---------------------------------------------------------------- the window (real races)

def test_grouped_rows_equal_single_races(monza_setup):
    # racing a seed's laps together gives each plan's own race (common random numbers)
    plans = window_plans(monza_setup, "LEC", series=SERIES[:2], laps={15, 24})
    seeds = [fresh_start(0), fresh_start(0) + 1]
    evaluations = Evaluations(monza_setup, "LEC", runner=SerialGroupRunner(monza_setup, "LEC"))
    for _, candidate in plans:
        rows = evaluations.get(candidate, seeds).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, optimizer.evaluate_strategy(monza_setup, "LEC", candidate, seeds),
                                      check_dtype=False)


def test_pit_window_runs_on_fresh_seeds(monza_setup):
    reported = []
    table = pit_window.pit_window(monza_setup, "LEC", series=SERIES[:1], n_scenarios=2, laps={18, 20},
                                  log=lambda message: None, progress=lambda done, total: reported.append((done, total)))
    assert table["pit_lap"].tolist() == [18, 20]
    assert table["first_seed"].eq(fresh_start(0)).all() and table["scenarios"].eq(2).all()
    assert reported[-1] == (4, 4)
    with pytest.raises(ValueError):
        pit_window.pit_window(monza_setup, "LEC", series=(Series(("SOFT", "HARD")),), n_scenarios=1)


def test_real_and_recommended_stops():
    assert pit_window.real_first_stop("LEC") == (15, "M-H")
    table = pd.DataFrame({"rank": [2, 1], "id": ["M-H_p25", "M-H_p26~w0n0"]})
    assert pit_window.recommended_stop("LEC", table) == (26, "M-H_p26~w0n0")
