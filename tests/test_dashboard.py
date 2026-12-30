import copy
import io
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pandas.io.formats.style import Styler

import src.optimizer as optimizer
from src import dashboard
from src.monte_carlo import MonteCarloResult, run_monte_carlo
from src.race_simulator import simulate_race
from src.safety_car import MAX_HAZARD, Neutralisation
from src.strategy_generator import generate_strategies, make_candidate

DRY = {"SOFT", "MEDIUM", "HARD"}
SC_START, SC_LAPS = 20, 4   # the forced Safety Car: laps 20-23


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def monza_setup():
    from src.race_simulator import build_setup

    return build_setup("monza")


@pytest.fixture(scope="module")
def total_laps(monza_setup):
    return monza_setup.circuit["total_laps"]


@pytest.fixture(scope="module")
def natural_race(monza_setup):
    # seed 0 at Monza ends with lapped cars
    return simulate_race(monza_setup, np.random.default_rng(0))


@pytest.fixture(scope="module")
def sc_race(monza_setup):
    return simulate_race(monza_setup, np.random.default_rng(1),
                         neutralisations=[Neutralisation("sc", SC_START, SC_LAPS)])


def periods(setup, seed):
    return simulate_race(setup, np.random.default_rng(seed)).neutralisations


# ---------------------------------------------------------------- circuits, drivers, compounds

def test_circuits_include_monza():
    assert "monza" in dashboard.CIRCUITS


def test_drivers_are_the_grid_in_order(monza_setup):
    names = dashboard.drivers(monza_setup)

    assert len(names) == 19 == len(set(names))
    assert "LEC" in names
    assert set(names) == set(monza_setup.grid["Abbreviation"])
    # grid order: by grid slot, pit-lane starts (0) last
    slot = monza_setup.grid.set_index("Abbreviation")["GridPosition"]
    slots = [slot[d] if slot[d] > 0 else 99 for d in names]
    assert slots == sorted(slots)


def test_start_compounds_are_dry_compounds(monza_setup):
    compounds = dashboard.start_compounds(monza_setup)

    assert compounds
    assert set(compounds) <= DRY
    assert len(compounds) == len(set(compounds))
    # Monza's field starts on MEDIUM and HARD: both are offered
    assert set(monza_setup.start_compounds.values()) <= set(compounds)


# ---------------------------------------------------------------- with_sc_scale

def assert_same_race(a, b):
    pd.testing.assert_frame_equal(a.snapshots, b.snapshots)
    pd.testing.assert_frame_equal(a.pit_log, b.pit_log)
    assert a.neutralisations == b.neutralisations


@pytest.mark.parametrize("seed", [0, 6])
def test_sc_scale_one_gives_the_same_race(monza_setup, seed):
    scaled = dashboard.with_sc_scale(monza_setup, 1.0)

    assert_same_race(simulate_race(monza_setup, np.random.default_rng(seed)),
                     simulate_race(scaled, np.random.default_rng(seed)))


def test_sc_scale_zero_gives_green_races(monza_setup):
    scaled = dashboard.with_sc_scale(monza_setup, 0.0)
    # seeds 0, 2, 4, 6, 18 have SC or VSC periods at factor 1
    assert all(periods(monza_setup, s) for s in (0, 2, 4, 6, 18))

    for seed in (0, 2, 4, 6, 18):
        assert periods(scaled, seed) == []


def test_larger_sc_scale_gives_more_sc_races(monza_setup):
    def sc_races(setup):
        return sum(any(p.kind == "sc" for p in periods(setup, s)) for s in range(30))

    base = sc_races(monza_setup)
    more = sc_races(dashboard.with_sc_scale(monza_setup, 3.0))

    # 18 of 30 at factor 1; a 3x hazard puts an SC in nearly every race
    assert 10 <= base <= 25
    assert more > base and more >= 25


def test_sc_scale_does_not_mutate_the_input(monza_setup):
    before = copy.deepcopy(monza_setup.safety_car)

    scaled = dashboard.with_sc_scale(monza_setup, 2.5)
    dashboard.with_sc_scale(monza_setup, 0.0)

    assert monza_setup.safety_car == before
    assert scaled is not monza_setup
    assert scaled.safety_car is not monza_setup.safety_car
    for kind in ("sc", "vsc"):
        for key, p in before["hazard"][kind].items():
            assert scaled.safety_car["hazard"][kind][key] == pytest.approx(min(2.5 * p, MAX_HAZARD))


# ---------------------------------------------------------------- run_strategy_search

def even_candidate(candidates, stops, total):
    even = [total * (i + 1) / (stops + 1) for i in range(stops)]
    pool = [c for c in candidates if c.stops == stops]
    return min(pool, key=lambda c: (sum(abs(a - b) for a, b in zip(c.pit_laps, even)), c.id))


def tiny_candidates(total, bounds, start_age=0, step=3, **_):
    # a 1- and a 2-stop candidate for each of MEDIUM and HARD at the start
    candidates = generate_strategies(total, bounds, start_age, step=step)
    tiny = []
    for start in ("MEDIUM", "HARD"):
        pool = [c for c in candidates if c.compounds[0] == start]
        tiny += [even_candidate(pool, stops, total) for stops in (1, 2)]
    return tiny


@pytest.fixture(scope="module")
def search_runs(monza_setup):
    runs = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "generate_strategies", tiny_candidates)
        for start in ("MEDIUM", "HARD", None):
            runs[start] = dashboard.run_strategy_search(monza_setup, "LEC", 10, seed=0, start_compound=start,
                                                        workers=1, log=lambda *_: None)
    return runs


def candidate_ids(result):
    return set(result.table["id"])


@pytest.mark.parametrize("start", ["MEDIUM", "HARD"])
def test_search_keeps_only_the_start_compound(search_runs, start):
    result = search_runs[start]

    assert isinstance(result, MonteCarloResult)
    assert result.driver == "LEC" and result.n_scenarios == 10
    assert len(result.table) >= 1
    # Candidate ids start with the compound initials ("M-H_p27")
    assert all(i[0] == start[0] for i in result.table["id"])
    assert set(result.scenarios["id"]) == candidate_ids(result)


def test_search_without_a_start_compound_allows_both(search_runs):
    both = search_runs[None]

    assert {i[0] for i in both.table["id"]} == {"M", "H"}
    assert candidate_ids(search_runs["MEDIUM"]) | candidate_ids(search_runs["HARD"]) == candidate_ids(both)


def test_search_rows_match_between_runs(search_runs):
    # common random numbers: a candidate in two runs gets the same races
    medium, both = search_runs["MEDIUM"], search_runs[None]
    merged = medium.scenarios.merge(both.scenarios, on=["id", "seed"], suffixes=("_m", "_b"))

    assert len(merged) == len(medium.scenarios)
    assert (merged["race_time_m"] == merged["race_time_b"]).all()


# ---------------------------------------------------------------- card and top table (stubbed races)

STUB_LAPS = 30
STUB_BOUNDS = {"MEDIUM": (5, 20), "HARD": (6, 26)}
STUB_DRIVER = "AAA"


def fake_race(candidate, seed):
    cost = 10.0 * (candidate.stops - 1) + 0.5 * abs(candidate.pit_laps[0] - 15)
    noise = ((seed * 7 + sum(candidate.pit_laps)) % 5) - 2
    return {
        "seed": seed,
        "race_time": 5000.0 + cost + noise,
        "time_vs_field": cost + noise,
        "position": 1 + (seed + candidate.stops * 4 + sum(candidate.pit_laps)) % 14,
        "traffic_s": 1.0 + seed % 3,
        "kind": "sc" if seed % 4 == 0 else "green",
        "valid": True,
    }


def fake_evaluate(setup, driver, candidate, seeds, neutralisations=None):
    return pd.DataFrame([fake_race(candidate, s) for s in seeds])


@pytest.fixture(scope="module")
def stub_result():
    # a ranked Phase 9 result with many finalists, from stubbed races
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "evaluate_strategy", fake_evaluate)
        patch.setattr(optimizer, "setup_bounds", lambda setup: STUB_BOUNDS)
        setup = SimpleNamespace(circuit={"total_laps": STUB_LAPS}, start_tyre_age={STUB_DRIVER: 0})
        result = run_monte_carlo(STUB_DRIVER, n_scenarios=20, seed=0, risk_weight=0.0, workers=1, progress=False,
                                 setup=setup, log=lambda *_: None)
    assert len(result.table) > 5
    return result


CARD_KEYS = {"id", "strategy", "stops", "mean_race_time", "risk_time", "mean_position", "p_win", "p_podium",
             "p_top10", "explanation"}


def test_best_strategy_card_is_the_first_row(stub_result):
    card = dashboard.best_strategy_card(stub_result)
    best = stub_result.table.iloc[0]

    assert set(card) >= CARD_KEYS
    assert card["id"] == best["id"]
    assert str(card["strategy"]) == str(best["strategy"])
    assert int(card["stops"]) == int(best["stops"])
    for key in ("mean_race_time", "risk_time", "mean_position", "p_win", "p_podium", "p_top10"):
        assert float(card[key]) == pytest.approx(float(best[key])), key
    assert isinstance(card["explanation"], str) and card["explanation"].strip()


def test_top_table_is_the_first_five_in_score_order(stub_result):
    top = dashboard.top_table(stub_result)

    assert isinstance(top, pd.DataFrame)
    assert len(top) == 5
    text = top.astype(str).to_string()
    ids = stub_result.table["id"].tolist()
    positions = [text.find(i) for i in ids[:5]]
    assert all(p >= 0 for p in positions)
    assert positions == sorted(positions)
    assert ids[5] not in text


def ranked(gaps, ses):
    return pd.DataFrame({"rank": range(1, len(gaps) + 1), "id": [f"P{i}" for i in range(len(gaps))],
                         "time_gap": gaps, "time_gap_se": ses})


def test_near_tie_mask_is_the_band_or_the_noise():
    table = ranked([0.0, 0.3, 0.5, 0.9, 0.9, 2.0], [0.0, 0.1, 0.1, 0.5, 0.4, 0.3])
    # rank 1; within 0.5 s (x2); 0.9 s within 2 SE of 0.5; 0.9 s beyond 2 x 0.4; 2.0 s beyond both
    assert dashboard.near_tie_mask(table).tolist() == [True, True, True, True, False, False]
    assert dashboard.near_tie_mask(table, band_s=0.0, n_se=0.0).tolist() == [True] + [False] * 5


def test_near_tie_count_and_card(stub_result):
    table = stub_result.table.copy()
    table["time_gap"] = [0.0] + [0.2] * 3 + [5.0] * (len(table) - 4)
    table["time_gap_se"] = 0.1
    result = MonteCarloResult(**{**vars(stub_result), "table": table})

    assert dashboard.near_tie_count(result) == 3
    card = dashboard.best_strategy_card(result)
    assert card["near_ties"] == 3
    assert "3 other plans are within 0.5 s of this one" in card["explanation"]
    top = dashboard.top_table(result)
    assert top["Near tie"].tolist() == ["best", "\u2248 best", "\u2248 best", "\u2248 best", ""]

    table["time_gap"] = [0.0] + [5.0] * (len(table) - 1)
    alone = dashboard.best_strategy_card(MonteCarloResult(**{**vars(stub_result), "table": table}))
    assert alone["near_ties"] == 0 and "No other plan came within 0.5 s" in alone["explanation"]


def test_near_tie_text():
    assert dashboard.near_tie_text(0) == ""
    assert dashboard.near_tie_text(1).startswith("1 other plan is within 0.5 s")
    assert dashboard.near_tie_text(11).startswith("11 other plans are within 0.5 s")


def test_top_table_with_fewer_rows_and_a_smaller_top(stub_result):
    assert len(dashboard.top_table(stub_result, top=3)) == 3
    short = SimpleNamespace(**{**vars(stub_result), "table": stub_result.table.head(2)})
    short = MonteCarloResult(**vars(short))
    assert len(dashboard.top_table(short)) == 2


def test_top_table_shows_the_standard_error_and_race_count(stub_result):
    top = dashboard.top_table(stub_result)
    head = stub_result.table.head(5)

    assert {"± SE (s)", "Races"} <= set(top.columns)
    assert top["Races"].tolist() == head["scenarios"].tolist()
    assert top["± SE (s)"].tolist() == pytest.approx(head["time_gap_se"].round(1).tolist())
    # the uncertainty sits right after the gap it qualifies
    columns = top.columns.tolist()
    assert columns.index("± SE (s)") == columns.index("Time vs best (s)") + 1
    assert all("\u2192" in text or "->" not in text for text in top["Stints"])


def test_top_table_shows_pit_rules_only_for_reactive_policies(stub_result):
    fixed = stub_result.table.assign(reaction="fixed plan")
    reactive = fixed.copy()
    reactive.loc[reactive.index[1], "reaction"] = "stop on an SC/VSC call lap if the gain on the plan > 0 s"

    def top(table):
        return dashboard.top_table(MonteCarloResult(**{**vars(stub_result), "table": table}))

    assert "Pit rules" not in top(fixed).columns
    rules = top(reactive)["Pit rules"].tolist()
    assert rules[0] == "fixed plan" and rules[1].startswith("stop on an SC/VSC call lap")


def test_partial_plans_are_the_top_rows_on_fewer_races(stub_result):
    table = stub_result.table.copy()
    table["scenarios"] = stub_result.n_scenarios
    assert dashboard.partial_plans(MonteCarloResult(**{**vars(stub_result), "table": table})) == []

    table.loc[table.index[2], "scenarios"] = 10
    table.loc[table.index[7], "scenarios"] = 10   # outside the top 5
    partial = dashboard.partial_plans(MonteCarloResult(**{**vars(stub_result), "table": table}))
    assert partial == [table.iloc[2]["id"]]


def test_arrow_text():
    assert dashboard.arrow_text("M21 -> H32") == "M21 \u2192 H32"
    assert dashboard.arrow_text("M21(+1) -> H19 -> H13") == "M21(+1) \u2192 H19 \u2192 H13"
    assert dashboard.arrow_text("H53") == "H53"


@pytest.mark.parametrize("message, expected", [
    ("stage 2: 120/470 races, ETA 45 s", (120 / 470, "Stage 2: 120 of 470 races, about 45 s left")),
    ("sequential: 1360/1360 races in 66 s", (1.0, "Sequential: 1,360 of 1,360 races")),
    ("stage 1: 10/1360 races, ETA 1516 s", (10 / 1360, "Stage 1: 10 of 1,360 races, about 1,516 s left")),
])
def test_progress_update_of_a_progress_line(message, expected):
    fraction, text = dashboard.progress_update(message)

    assert fraction == pytest.approx(expected[0])
    assert text == expected[1]


@pytest.mark.parametrize("message", [
    "136 candidate strategies (by stops {1: 10, 2: 104, 3: 22}), stint bounds {}, pit-lap step 3",
    "search: 1360 races in 66 s (0.049 s per race)",
    "stage 1: 0/0 races",
    "",
])
def test_progress_update_ignores_other_lines(message):
    assert dashboard.progress_update(message) is None


def test_stint_segments_cover_the_race_in_order():
    segments = dashboard.stint_segments([("MEDIUM", 21), ("HARD", 32)], 53)

    assert [(s["compound"], s["start"], s["end"]) for s in segments] == [("MEDIUM", 1, 21), ("HARD", 22, 53)]
    assert sum(s["share"] for s in segments) == pytest.approx(1.0)
    assert segments[0]["start_age"] == 0


def test_stint_segments_keep_the_start_age_and_default_the_total():
    segments = dashboard.stint_segments([("HARD", 20, 3), ("MEDIUM", 20), ("SOFT", 10)])

    assert segments[0]["start_age"] == 3
    assert segments[-1]["end"] == 50
    assert segments[-1]["share"] == pytest.approx(0.2)


def test_stint_bar_html_writes_every_stint_and_pit_lap():
    bar = dashboard.stint_bar_html([("MEDIUM", 21), ("HARD", 29), ("SOFT", 3, 1)], 53)

    # each compound in its colour, and named in text too (not colour only)
    for compound in ("MEDIUM", "HARD", "SOFT"):
        assert dashboard.COMPOUND_COLOURS[compound] in bar
    assert "Medium" in bar and "Hard" in bar and "S3" in bar
    assert "pit lap 21" in bar and "pit lap 50" in bar
    assert "lap 1<" in bar and "lap 53<" in bar
    assert "role='img'" in bar
    assert "Medium laps 1 to 21; then Hard laps 22 to 50; then Soft (+1) laps 51 to 53" in bar


def test_stint_bar_html_hatches_the_laps_past_the_race_data():
    observed = {"MEDIUM": 21, "HARD": 43}
    plain = dashboard.stint_bar_html([("MEDIUM", 21), ("HARD", 32)], 53, observed)
    late = dashboard.stint_bar_html([("MEDIUM", 26), ("HARD", 27)], 53, observed)

    assert dashboard.EXTRAPOLATED_HATCH not in plain and "beyond the race data" not in plain
    assert late.count(dashboard.EXTRAPOLATED_HATCH) == 1
    # laps 22-26 of the Medium stint: from 21/26 of the segment on, named in text too
    assert f"left:{100 * 21 / 26:.2f}%" in late
    assert "Medium laps 1 to 26, laps 22 to 26 beyond the race data" in late
    assert "laps 22-26 beyond the race data (21-lap Medium stints at most)" in late
    # without observed lengths nothing is hatched
    assert dashboard.EXTRAPOLATED_HATCH not in dashboard.stint_bar_html([("MEDIUM", 26), ("HARD", 27)], 53)


def test_stint_bar_html_hatches_a_used_set_from_its_age():
    bar = dashboard.stint_bar_html([("MEDIUM", 20, 3), ("HARD", 33)], 53, {"MEDIUM": 21})
    # 3 laps old at the start: past 21 laps from its 19th lap (race lap 19)
    assert "laps 19-20 beyond the race data" in bar


def test_card_flags_a_stint_past_the_race_data(stub_result):
    table = stub_result.table.copy()
    table.loc[table.index[0], "strategy"] = "M26 -> H27"
    result = MonteCarloResult(**{**vars(stub_result), "table": table})

    card = dashboard.best_strategy_card(result, observed={"MEDIUM": 21, "HARD": 43})
    assert [s[1].compound for s in card["extrapolated"]] == ["MEDIUM"]
    assert card["extrapolation_note"] == ("Its Medium stint of 26 laps on the set is longer than any Medium stint "
                                          "in the race data (21): the tyre model is extrapolated there.")
    inside = dashboard.best_strategy_card(result, observed={"MEDIUM": 30, "HARD": 43})
    assert inside["extrapolated"] == [] and inside["extrapolation_note"] == ""


def test_style_timing_table_highlights_the_target_row(natural_race):
    table = dashboard.final_timing_table(natural_race)
    plain = dashboard.style_timing_table(table).to_html()
    marked = dashboard.style_timing_table(table, highlight="LEC").to_html()

    assert dashboard.HIGHLIGHT_ROW not in plain
    assert dashboard.HIGHLIGHT_ROW in marked
    lec = cell_backgrounds(marked).get("LEC")
    assert lec == {dashboard.HIGHLIGHT_ROW}
    # the strategy is shown with arrows; the table data keeps the plain text
    assert "\u2192" in marked and "->" in " ".join(table["Strategy"])


# ---------------------------------------------------------------- robustness

def sensitivity_summary(gaps, ses, ranks, best_stops=None, baseline_id="M-H_p20~w0n0"):
    names = ["baseline", "sc_x0", "sc_x2"][:len(gaps)]
    best_stops = best_stops or [1] * len(gaps)
    return pd.DataFrame({
        "perturbation": names, "label": [f"label {n}" for n in names], "scenarios": 30,
        "best_id": ["M-H_p26~w0n0"] * len(gaps), "best_strategy": ["M26 -> H27"] * len(gaps),
        "best_stops": best_stops, "baseline_id": baseline_id, "baseline_rank": ranks, "candidates": 9,
        "baseline_time_gap": gaps, "baseline_time_gap_se": ses,
        "summary": [f"line {n}" for n in names],
    })


def test_stored_sensitivity_loads_and_reads():
    stored = dashboard.load_sensitivity("LEC")
    assert stored is not None, "outputs/sensitivity_LEC.csv is part of the repository"
    assert len(dashboard.robustness_table(stored)) == len(stored)
    assert isinstance(dashboard.robustness_verdict(stored), str)
    assert isinstance(dashboard.robustness_figure(stored), go.Figure)


def test_load_sensitivity_without_a_file(tmp_path):
    assert dashboard.load_sensitivity("LEC", tmp_path) is None
    pd.DataFrame({"perturbation": ["baseline"]}).to_csv(dashboard.sensitivity_path("XYZ", tmp_path), index=False)
    assert dashboard.load_sensitivity("XYZ", tmp_path)["perturbation"].tolist() == ["baseline"]


def test_plan_stops_of_plan_ids():
    assert dashboard.plan_stops("M-H_p20~w0n0") == 1
    assert dashboard.plan_stops("M-H-H_p18-39") == 2
    assert dashboard.plan_stops("H-M-M-M_p18-30-42") == 3


def test_within_noise_is_the_best_or_two_standard_errors():
    summary = sensitivity_summary([0.0, 1.0, 1.3], [0.0, 0.5, 0.6], [1, 3, 4])
    assert dashboard.within_noise(summary).tolist() == [True, True, False]


@pytest.mark.parametrize("gaps, ses, ranks, stops, expected", [
    ([0.0, 0.5, 0.2], [0.0, 0.4, 0.3], [1, 2, 2], None,
     "A 1-stop plan is the best under all 3 assumptions; the recommended plan itself is the best or within "
     "noise of it under all 3."),
    ([1.3, 1.5, 2.7], [0.5, 0.4, 0.6], [3, 5, 3], [1, 1, 2],
     "A 1-stop plan is the best under 2 of 3 assumptions; the recommended plan itself trails the best by more "
     "than the noise under all 3."),
    ([0.0, 1.5, 0.2], [0.0, 0.4, 0.3], [1, 5, 2], None,
     "A 1-stop plan is the best under all 3 assumptions; the recommended plan itself is the best or within "
     "noise of it under 2 of 3."),
])
def test_robustness_verdict(gaps, ses, ranks, stops, expected):
    assert dashboard.robustness_verdict(sensitivity_summary(gaps, ses, ranks, stops)) == expected


def test_robustness_table_rows():
    table = dashboard.robustness_table(sensitivity_summary([0.0, 1.46], [0.0, 0.37], [1, 5]))

    assert table["Assumption"].tolist() == ["As modelled", "No Safety Car"]
    assert table.loc[1, "Best plan"] == "M26 \u2192 H27 (M-H_p26~w0n0)"
    assert table.loc[1, "Rank"] == "5 of 9"
    assert table.loc[1, "Gap to best (s)"] == pytest.approx(1.5)
    assert table.loc[1, "± SE (s)"] == pytest.approx(0.4)
    assert table["In words"].tolist() == ["line baseline", "line sc_x0"]


def test_robustness_figure_dots_whiskers_and_zero_in_view():
    summary = sensitivity_summary([0.0, 1.0, 3.0], [0.0, 0.5, 0.5], [1, 2, 4])
    figure = dashboard.robustness_figure(summary)
    dots = figure.data[0]

    assert list(dots.y) == ["As modelled", "No Safety Car", "Safety Car x2"]
    assert list(dots.x) == [0.0, 1.0, 3.0]
    assert list(dots.error_x.array) == [0.0, 1.0, 1.0]
    # open (white) dots within noise, filled beyond it
    assert list(dots.marker.color) == ["#FFFFFF", "#FFFFFF", dashboard.ACCENT]
    low, high = figure.layout.xaxis.range
    assert low < 0 < high and high > 4.0


def test_robustness_races_counts_plans_assumptions_and_scenarios(stub_result, monkeypatch):
    from src import sensitivity
    monkeypatch.setattr(sensitivity, "short_list", lambda setup, driver, table: ["a", "b", "c"])

    assert dashboard.robustness_races(None, "LEC", stub_result.table, n_scenarios=10) == 3 * 8 * 10
    assert dashboard.robustness_races(None, "LEC", stub_result.table) == 3 * 8 * dashboard.ROBUSTNESS_SCENARIOS


def test_run_robustness_passes_the_short_list_and_size(monkeypatch):
    from src import sensitivity
    calls = {}
    monkeypatch.setattr(sensitivity, "short_list", lambda setup, driver, table: ["rec", "other"])

    def fake_robustness(setup, driver, candidates, perturbations, n_scenarios, workers=1, seed=0, log=None,
                        fresh=False):
        calls.update(candidates=candidates, n=n_scenarios, workers=workers, perturbations=perturbations,
                     seed=seed, fresh=fresh)
        log("baseline: done")
        return "summary"

    monkeypatch.setattr(sensitivity, "robustness", fake_robustness)
    lines = []
    assert dashboard.run_robustness("setup", "LEC", "table", seed=12, workers=4, log=lines.append) == "summary"
    # the run's seed, on fresh races past the search
    assert calls["seed"] == 12 and calls["fresh"] is True
    assert calls["candidates"] == ["rec", "other"]
    assert calls["n"] == dashboard.ROBUSTNESS_SCENARIOS and calls["workers"] == 4
    assert calls["perturbations"] == sensitivity.PERTURBATIONS
    assert lines == ["baseline: done"]
    assert set(dashboard.ASSUMPTION_NAMES) == {p.name for p in sensitivity.PERTURBATIONS}


def test_stored_check_only_for_the_same_plan_at_1x(tmp_path):
    summary = sensitivity_summary([1.0], [0.5], [2])
    summary.to_csv(dashboard.sensitivity_path("LEC", tmp_path), index=False)

    assert dashboard.stored_check("LEC", "M-H_p20~w0n0", 1.0, tmp_path) is not None
    assert dashboard.stored_check("LEC", "M-H_p24", 1.0, tmp_path) is None
    assert dashboard.stored_check("LEC", "M-H_p20~w0n0", 1.5, tmp_path) is None
    assert dashboard.stored_check("VER", "M-H_p20~w0n0", 1.0, tmp_path) is None


def test_assumption_names_follow_the_run_sc_setting():
    summary = sensitivity_summary([0.0, 0.5, 1.0], [0.0, 0.4, 0.4], [1, 2, 2])

    assert dashboard.assumption_names(summary).tolist() == ["As modelled", "No Safety Car", "Safety Car x2"]
    names = dashboard.assumption_names(summary, 1.5).tolist()
    assert names == ["As modelled", "No Safety Car", "Safety Car x2 (of this run's 1.5x)"]
    assert dashboard.robustness_table(summary, 1.5)["Assumption"].tolist() == names
    assert list(dashboard.robustness_figure(summary, sc_factor=1.5).data[0].y) == names


def test_results_csv_round_trips(stub_result):
    data = dashboard.results_csv(stub_result)

    assert isinstance(data, bytes) and data
    frame = pd.read_csv(io.BytesIO(data))
    assert len(frame) == len(stub_result.table)
    assert frame["id"].tolist() == stub_result.table["id"].tolist()


# ---------------------------------------------------------------- replay and timing table

@pytest.fixture(scope="module")
def replay(monza_setup, total_laps):
    stints = make_candidate(("HARD", "MEDIUM"), (30,), total_laps).stints
    return stints, dashboard.replay_race(monza_setup, "LEC", stints, 0)


def test_replay_race_forces_the_driver_strategy(replay, monza_setup):
    stints, sim = replay

    assert [tuple(s) for s in sim.strategies["LEC"]] == [tuple(s) for s in stints]
    lec = sim.pit_log[sim.pit_log["driver"].eq("LEC")]
    assert lec["lap"].tolist() == [30]
    assert len(sim.race.cars) == 19


def test_replay_race_is_deterministic_per_seed(monza_setup, replay):
    stints, sim = replay
    again = dashboard.replay_race(monza_setup, "LEC", stints, 0)

    assert_same_race(sim, again)


TIMING_COLUMNS = ["Pos", "Driver", "Team", "Gap to leader", "Interval", "Compound", "Tyre age", "Stops", "Status"]


def test_final_timing_table_columns_and_positions(natural_race):
    table = dashboard.final_timing_table(natural_race)

    assert set(TIMING_COLUMNS) <= set(table.columns)
    assert len(table) == 19
    assert sorted(table["Pos"].astype(int)) == list(range(1, 20))
    assert table["Pos"].astype(int).tolist() == list(range(1, 20))
    assert set(table["Driver"]) == {car.driver for car in natural_race.race.cars}
    assert set(table["Compound"]) <= DRY
    # the classified order is the race's
    by_position = sorted(natural_race.race.cars, key=lambda c: c.position)
    assert table["Driver"].tolist() == [c.driver for c in by_position]


def test_final_timing_table_gap_formatting(natural_race):
    table = dashboard.final_timing_table(natural_race).reset_index(drop=True)
    cars = {c.driver: c for c in natural_race.race.cars}

    # the leader has no gap to itself, nor an interval
    assert table.loc[0, "Gap to leader"] == "LEADER"
    assert table.loc[0, "Interval"] == "LEADER"
    for _, row in table.iloc[1:].iterrows():
        car = cars[row["Driver"]]
        gap = str(row["Gap to leader"])
        if car.laps_down == 1:
            assert gap == "+1 LAP"
        elif car.laps_down > 1:
            assert gap == f"+{car.laps_down} LAPS"
        elif car.status == "FINISHED":
            assert re.fullmatch(r"\+\d+\.\d{3}", gap), gap
            assert float(gap) == pytest.approx(car.gap_to_leader, abs=5e-4)


def test_final_timing_table_shows_lapped_cars(natural_race):
    lapped = {c.driver for c in natural_race.race.cars if c.laps_down == 1}
    assert lapped, "seed 0 at Monza should have a car a lap down"

    table = dashboard.final_timing_table(natural_race)
    rows = table[table["Driver"].isin(lapped)]

    assert (rows["Gap to leader"] == "+1 LAP").all()


def test_final_timing_table_stops_and_tyres(replay):
    _, sim = replay
    table = dashboard.final_timing_table(sim).set_index("Driver")

    assert int(table.loc["LEC", "Stops"]) == 1
    assert table.loc["LEC", "Compound"] == "MEDIUM"
    assert int(table.loc["LEC", "Tyre age"]) >= sim.race.total_laps - 30 - 1


def cell_backgrounds(html):
    # {cell text: {background colours}} of the styled cells, from the CSS rules
    # ("#T_x_row0_col5 { background-color: #FFD12E; ... }") and their <td id=...>
    rules = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^}]*)\}", html):
        colour = re.search(r"background-color:\s*([^;]+)", body)
        if colour:
            for selector in selectors.split(","):
                rules[selector.strip().lstrip("#")] = colour.group(1).strip()
    found = {}
    for cell_id, text in re.findall(r'<td id="([^"]+)"[^>]*>([^<]*)</td>', html):
        if cell_id in rules:
            found.setdefault(text.strip(), set()).add(rules[cell_id])
    return found


def test_style_timing_table_colours_each_compound(natural_race):
    table = dashboard.final_timing_table(natural_race)
    styler = dashboard.style_timing_table(table)

    assert isinstance(styler, Styler)
    html = styler.to_html()
    assert "<table" in html
    colour_of = {}
    for compound, colour in cell_backgrounds(html).items():
        assert len(colour) == 1, f"{compound} has colours {colour}"
        colour_of[compound] = colour.pop()
    assert set(colour_of) == set(table["Compound"])
    present = set(table["Compound"])
    assert len(set(colour_of.values())) == len(present) >= 2


# ---------------------------------------------------------------- figures

def shaded_spans(fig):
    # (x0, x1) of every layout shape: add_vrect draws a rect shape
    spans = []
    for shape in fig.layout.shapes or ():
        if shape.x0 is not None and shape.x1 is not None:
            try:
                spans.append((float(shape.x0), float(shape.x1)))
            except (TypeError, ValueError):
                pass
    return spans


def covers_sc(fig):
    end = SC_START + SC_LAPS - 1
    return any(x0 <= SC_START and x1 >= end for x0, x1 in shaded_spans(fig))


FIGURES = {
    "gap": lambda sim: dashboard.gap_to_leader_figure(sim, "LEC"),
    "interval": lambda sim: dashboard.interval_figure(sim, "LEC"),
    "position": lambda sim: dashboard.position_figure(sim),
    "position_subset": lambda sim: dashboard.position_figure(sim, ["LEC", "NOR"]),
    "stints": lambda sim: dashboard.stint_timeline_figure(sim),
}


@pytest.mark.parametrize("name", FIGURES)
def test_figure_has_traces(natural_race, name):
    fig = FIGURES[name](natural_race)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1


@pytest.mark.parametrize("name", FIGURES)
def test_figure_shades_the_safety_car(sc_race, name):
    assert sc_race.neutralisations == [Neutralisation("sc", SC_START, SC_LAPS)]

    fig = FIGURES[name](sc_race)

    assert covers_sc(fig), shaded_spans(fig)


def test_green_race_figure_has_no_sc_shading(monza_setup):
    green = simulate_race(monza_setup, np.random.default_rng(1), neutralisations=[])

    assert not covers_sc(dashboard.gap_to_leader_figure(green, "LEC"))


def test_position_figure_subset_has_one_trace_per_driver(natural_race):
    fig = dashboard.position_figure(natural_race, ["LEC", "NOR"])
    names = {trace.name for trace in fig.data if trace.name}

    assert {"LEC", "NOR"} <= names
    assert not names & ({c.driver for c in natural_race.race.cars} - {"LEC", "NOR"})


def test_timing_csv_round_trips(natural_race):
    data = dashboard.timing_csv(natural_race)

    assert isinstance(data, bytes) and data
    frame = pd.read_csv(io.BytesIO(data))
    assert len(frame) >= 19
    assert "Driver" in frame.columns


def test_timing_csv_is_the_timing_table(natural_race):
    frame = pd.read_csv(io.BytesIO(dashboard.timing_csv(natural_race)))

    assert frame["Driver"].tolist() == dashboard.final_timing_table(natural_race)["Driver"].tolist()
    assert (frame["Gap to leader"] == "+1 LAP").any()


def test_final_timing_table_interval_of_the_first_lapped_car(natural_race):
    table = dashboard.final_timing_table(natural_race).reset_index(drop=True)
    cars = {c.driver: c for c in natural_race.race.cars}
    downs = [cars[d].laps_down for d in table["Driver"]]
    first = downs.index(1)

    # a lap behind the car ahead: the interval is a lap too; behind a lapped car it is seconds
    assert downs[first - 1] == 0
    assert table.loc[first, "Interval"] == "+1 LAP"
    if first + 1 < len(downs) and downs[first + 1] == 1 and cars[table.loc[first + 1, "Driver"]].status == "FINISHED":
        assert re.fullmatch(r"\+\d+\.\d{3}", table.loc[first + 1, "Interval"])


def test_final_timing_table_retired_car(monza_setup):
    sim = simulate_race(monza_setup, np.random.default_rng(2), retirements={"NOR": 10})
    table = dashboard.final_timing_table(sim).reset_index(drop=True)
    last = table.iloc[-1]

    assert last["Driver"] == "NOR"
    assert last["Status"] == "RETIRED"
    assert last["Gap to leader"] == "DNF"
    assert int(last["Pos"]) == 19
    html = dashboard.style_timing_table(table).to_html()
    assert dashboard.STATUS_COLOURS["RETIRED"] in html and dashboard.STATUS_COLOURS["FINISHED"] in html


# ---------------------------------------------------------------- runtime hint

def test_estimated_races_of_a_debug_run_is_every_candidate_on_every_race():
    assert dashboard.estimated_races(136, 10) == 1360
    assert dashboard.estimated_races(74, 5) == 370
    assert dashboard.estimated_races(1, 1) == 1


def test_estimated_races_follows_the_monza_stages():
    # 136 x 10, 47 x 20 (+15 refined and 60 policies x 30), 30 x 60, then
    # about 7 finalists per seed up to 300 and 5 past it, plus the best policy
    # and its base plan on up to 200 fresh seeds
    assert dashboard.estimated_races(136, 30) == 1360 + 47 * 20
    assert dashboard.STAGE_RACES_TO_30 == 1360 + 940 + 450 + 1800
    assert dashboard.estimated_races(136, 90) == 4550 + 30 * 60 + 180 == 6530
    assert dashboard.estimated_races(136, 100) == 6350 + 7 * 10 + 200 == 6620
    assert dashboard.estimated_races(136, 300) == 6350 + 7 * 210 + 400 == 8220
    assert dashboard.estimated_races(136, 1000) == 6350 + 7 * 210 + 5 * 700 + 400 == 11_720
    # in proportion to the candidates
    assert dashboard.estimated_races(68, 1000) == 11_720 // 2


def test_estimated_races_is_close_to_the_measured_monza_runs():
    # final V14 model, CLI runs of LEC (136 candidates), 2026-12-30
    measured = {10: 1360, 30: 2300, 90: 6530, 100: 6670, 1000: 11_600}
    for n, races in measured.items():
        assert dashboard.estimated_races(136, n) == pytest.approx(races, rel=0.02)


def test_estimated_races_grows_with_the_scenario_count():
    counts = [10, 11, 25, 30, 31, 50, 90, 91, 100, 200, 500, 1000]
    races = [dashboard.estimated_races(136, n) for n in counts]

    assert races == sorted(races) and len(set(races)) == len(races)


def test_estimated_runtime_serial_and_pool():
    per_race = dashboard.SECONDS_PER_RACE
    assert dashboard.estimated_runtime(1000) == pytest.approx(1000 * per_race[1])
    assert dashboard.estimated_runtime(1000, workers=1) == pytest.approx(1000 * per_race[1])
    assert dashboard.estimated_runtime(1000, workers=8) == pytest.approx(dashboard.POOL_START_S + 1000 * per_race[8])
    # throughput is flat from the saturation point up: 6, 8 and 16 workers are alike
    assert dashboard.estimated_runtime(1000, workers=16) == pytest.approx(dashboard.estimated_runtime(1000, 8))
    assert dashboard.estimated_runtime(1000, workers=6) == pytest.approx(dashboard.estimated_runtime(1000, 8))
    # fewer workers: slower than 8, faster than 1 on a big run
    four = dashboard.estimated_runtime(13_900, workers=4)
    assert dashboard.estimated_runtime(13_900, 8) < four < dashboard.estimated_runtime(13_900, 1)
    # the measured 8-worker runs (final V14 model: 10 / 30 / 90 / 100 / 1000
    # scenarios in 13 / 21 / 45 / 46 / 83 s) within 10%, and the one-process
    # 100-scenario run (6,670 races in 603 s)
    for races, seconds in ((1360, 13), (2300, 21), (6530, 45), (6670, 46), (11_600, 83)):
        assert dashboard.estimated_runtime(races, 8) == pytest.approx(seconds, rel=0.10)
    assert dashboard.estimated_runtime(6670, 1) == pytest.approx(603, rel=0.10)
    # a tiny run is quicker without the pool start
    assert dashboard.estimated_runtime(20, 1) < dashboard.estimated_runtime(20, 8)
    assert dashboard.estimated_runtime(0, 1) == 0.0


def test_candidate_count_at_monza(monza_setup):
    assert dashboard.candidate_count(monza_setup, "LEC", "MEDIUM") == 74
    assert dashboard.candidate_count(monza_setup, "LEC", "HARD") == 62
    assert dashboard.candidate_count(monza_setup, "LEC") == 136
    assert dashboard.candidate_count(monza_setup, "LEC", "SOFT") == 0


def test_sc_probability_scales_with_the_factor(monza_setup):
    zero = dashboard.sc_probability(dashboard.with_sc_scale(monza_setup, 0.0))
    assert zero == {"p_any_sc": 0.0, "p_any_vsc": 0.0, "p_any_neutralisation": 0.0}

    chances = [dashboard.sc_probability(dashboard.with_sc_scale(monza_setup, f)) for f in (0.0, 0.5, 1.0, 2.0, 3.0)]
    for key in ("p_any_sc", "p_any_neutralisation"):
        values = [c[key] for c in chances]
        assert values == sorted(values) and len(set(values)) == len(values), (key, values)
        assert all(0.0 <= v <= 1.0 for v in values)
    # factor 1 is the setup's own hazard
    assert chances[2] == dashboard.sc_probability(monza_setup)
    assert 0.3 < chances[2]["p_any_sc"] < 0.9


# ---------------------------------------------------------------- example races

def scenario_frame(rows, candidate_id="M-H_p27"):
    # rows: (seed, time_vs_field, kind); a second candidate shares the seeds
    frame = pd.DataFrame(rows, columns=["seed", "time_vs_field", "kind"]).assign(id=candidate_id)
    other = frame.assign(id="H-M_p26", time_vs_field=-frame["time_vs_field"])
    return SimpleNamespace(scenarios=pd.concat([frame, other], ignore_index=True))


def closest_unused(subset, used):
    # the seeds a medoid pick may return: closest to the subset median (of all
    # its rows or of the unused ones) among the seeds not used by a label
    free = subset[~subset["seed"].isin(used)]
    allowed = set()
    for median in (subset["time_vs_field"].median(), free["time_vs_field"].median()):
        distance = (free["time_vs_field"] - median).abs()
        allowed |= set(free.loc[distance.eq(distance.min()), "seed"])
    return allowed


def check_example_seeds(result, candidate_id="M-H_p27"):
    picks = dashboard.example_seeds(result, candidate_id)
    rows = result.scenarios[result.scenarios["id"].eq(candidate_id)]
    subsets = {"Typical race": rows, "Typical race with a Safety Car": rows[rows["kind"].eq("sc")],
               "Typical green race": rows[rows["kind"].eq("green")]}

    assert list(picks)[0] == "Typical race"
    assert set(picks) <= set(subsets)
    assert len(set(picks.values())) == len(picks), picks   # no race offered twice
    used = []
    for label in subsets:
        if label in picks:
            assert picks[label] in closest_unused(subsets[label], used), (label, picks)
            used.append(picks[label])
    return picks


def test_example_seeds_are_the_medoid_of_each_kind():
    # overall median 0.5 -> seed 4; SC races 1-3 -> seed 2; green races 4-8 -> seed 4 is taken
    result = scenario_frame([(1, -2.0, "sc"), (2, 0.1, "sc"), (3, 3.0, "sc"), (4, 0.5, "green"), (5, 1.4, "green"),
                             (6, -4.0, "green"), (7, 6.0, "green"), (8, 0.9, "green"), (9, -1.0, "vsc only")])

    picks = check_example_seeds(result)

    assert picks["Typical race"] == 4
    assert picks["Typical race with a Safety Car"] == 2
    assert picks.get("Typical green race") in (None, 8, 5)


def test_example_seeds_never_offer_the_same_race_twice():
    # the overall medoid (seed 10) is also the SC medoid
    result = scenario_frame([(10, 0.0, "sc"), (11, 0.4, "sc"), (12, -3.0, "sc"), (13, 5.0, "sc"), (14, -0.3, "green"),
                             (15, 2.0, "green"), (16, -6.0, "green")])

    picks = check_example_seeds(result)

    assert picks["Typical race"] == 10
    assert picks.get("Typical race with a Safety Car") != 10


def test_example_seeds_of_a_green_only_candidate():
    result = scenario_frame([(0, 1.0, "green"), (1, 2.0, "green"), (2, 3.0, "green")])

    picks = check_example_seeds(result)

    assert picks["Typical race"] == 1
    assert "Typical race with a Safety Car" not in picks


def test_example_seeds_of_a_real_search(search_runs):
    result = search_runs[None]

    for candidate_id in result.table["id"]:
        picks = check_example_seeds(result, candidate_id)
        assert set(picks.values()) <= set(result.scenarios["seed"])


# ---------------------------------------------------------------- plan ids and circuit

@pytest.mark.parametrize("driver", ["LEC", "ALO", "BOT"])
def test_strategy_stints_round_trip_every_candidate(monza_setup, total_laps, driver):
    start_age = monza_setup.start_tyre_age[driver]
    candidates = generate_strategies(total_laps, optimizer.setup_bounds(monza_setup), start_age)

    assert len(candidates) == 136
    for candidate in candidates:
        stints = dashboard.strategy_stints(monza_setup, driver, candidate.id)
        assert tuple(stints) == candidate.stints, candidate.id
        assert sum(s.laps for s in stints) == total_laps


def test_strategy_stints_carry_the_start_age(monza_setup, total_laps):
    assert monza_setup.start_tyre_age["ALO"] == 1 and monza_setup.start_tyre_age["LEC"] == 0

    alo = dashboard.strategy_stints(monza_setup, "ALO", "M-H-H_p18-36")
    lec = dashboard.strategy_stints(monza_setup, "LEC", "M-H-H_p18-36")

    assert [tuple(s) for s in alo] == [("MEDIUM", 18, 1), ("HARD", 18, 0), ("HARD", total_laps - 36, 0)]
    assert [s.start_age for s in lec] == [0, 0, 0]


def test_circuit_key_of_the_monza_setup(monza_setup):
    assert dashboard.circuit_key(monza_setup) == "monza"
    assert dashboard.circuit_key(monza_setup) in dashboard.CIRCUITS


# ---------------------------------------------------------------- optimizer candidate_filter (stubbed races)

@pytest.fixture
def stub_optimise(monkeypatch):
    monkeypatch.setattr(optimizer, "evaluate_strategy", fake_evaluate)
    monkeypatch.setattr(optimizer, "setup_bounds", lambda setup: STUB_BOUNDS)
    setup = SimpleNamespace(circuit={"total_laps": STUB_LAPS}, start_tyre_age={STUB_DRIVER: 0})

    def run(**kwargs):
        return optimizer.optimise(STUB_DRIVER, n_scenarios=20, seed=0, risk_weight=0.0, setup=setup,
                                  log=lambda *_: None, **kwargs)
    return run


def test_optimise_without_a_filter_is_the_same_as_none(stub_optimise):
    plain, plain_kind, plain_eval, _ = stub_optimise()
    none, none_kind, none_eval, _ = stub_optimise(candidate_filter=None)

    pd.testing.assert_frame_equal(plain, none)
    for kind in plain_kind:
        pd.testing.assert_frame_equal(plain_kind[kind], none_kind[kind])
    assert plain_eval.races == none_eval.races


def test_optimise_keeps_only_the_filtered_candidates(stub_optimise):
    table, _, _, _ = stub_optimise(candidate_filter=dashboard.candidate_filter("HARD"))

    assert len(table) >= 1
    assert all(i.startswith("H-") for i in table["id"])


def test_optimise_with_a_filter_that_keeps_nothing_raises(stub_optimise):
    with pytest.raises(ValueError):
        stub_optimise(candidate_filter=lambda candidate: False)
    with pytest.raises(ValueError):
        stub_optimise(candidate_filter=dashboard.candidate_filter("SOFT"))


# ---------------------------------------------------------------- pit window

def window_frame():
    # a small src.pit_window table: M-H on laps 20-24 both rules, best SC-rule lap 23
    rows = []
    for series, rules, saving in (("M-H", "fixed", 0.0), ("M-H + SC rule", "w0n0", 2.0)):
        for lap in range(20, 25):
            delta = 0.5 * (lap - 23) ** 2 + 2.0 - saving
            rows.append({"driver": "LEC", "series": series, "compounds": "M-H", "rules": rules,
                         "id": f"M-H_p{lap}" + ("~w0n0" if rules != "fixed" else ""), "pit_lap": lap,
                         "scenarios": 200, "first_seed": 12000, "mean_race_time": 4590.0 + delta, "delta_s": delta,
                         "delta_se_s": 0.0 if delta == 0 else 0.3, "within_noise": delta <= 0.6,
                         "extrapolated": lap > 21, "mean_position": 2.0, "sc_share": 0.5})
    return pd.DataFrame(rows)


def test_stored_window_only_at_1x(tmp_path):
    assert dashboard.stored_window("LEC", 1.0, tmp_path) is None
    window_frame().to_csv(tmp_path / "pit_window_LEC.csv", index=False)
    assert len(dashboard.stored_window("LEC", 1.0, tmp_path)) == 10
    assert dashboard.stored_window("LEC", 2.0, tmp_path) is None


def test_lap_runs():
    assert dashboard.lap_runs([14, 12, 13, 20]) == [(12, 14), (20, 20)]
    assert dashboard.lap_runs([]) == []


def test_window_rules_follow_the_recommendation():
    table = window_frame()
    assert dashboard.window_rules(table, "M-H_p26~w0n0") == "w0n0"
    assert dashboard.window_rules(table, "M-H_p24") == "fixed"
    # a plan with other rules: the best lap's
    assert dashboard.window_rules(table, "M-H_p25~w2c0u0.5n0") == "w0n0"


def test_pit_window_figure_band_lines_markers_and_shade():
    figure = dashboard.pit_window_figure(window_frame(), "M-H_p23~w0n0", real=(20, "Ferrari stopped"))
    lines = [t for t in figure.data if t.mode == "lines"]
    assert [t.name for t in lines] == ["M-H", "M-H + SC rule"]
    assert lines[1].line.color == dashboard.ACCENT and lines[0].line.color == dashboard.PIT_WINDOW_MUTED
    # one soft band, for the accent curve only
    bands = [t for t in figure.data if t.fill == "toself"]
    assert len(bands) == 1 and len(bands[0].x) == 10
    shapes = figure.layout.shapes
    vlines = sorted(s.x0 for s in shapes if s.type == "line")
    assert vlines == [20, 23]
    shades = [(s.x0, s.x1) for s in shapes if s.type == "rect"]
    assert shades == [(21.5, 24.5)]
    texts = [a.text for a in figure.layout.annotations]
    assert "recommended, lap 23" in texts and "Ferrari stopped, lap 20" in texts


def test_pit_window_lines():
    headline, details = dashboard.pit_window_lines(window_frame(), "M-H_p23~w0n0", real=(20, "M-H"))
    assert headline.startswith("With M-H + SC rule, stopping on any of laps 22-24 costs at most 1 s")
    assert details.startswith("Best first stop: lap 23 (M-H + SC rule)")
    # the real stop on the accent curve only
    assert "lap 20 on M-H + SC rule: +4.5 s (SE 0.3)" in details and "on M-H:" not in details


def test_pit_window_races_counts_plans_and_scenarios(monza_setup):
    from src import pit_window
    plans = pit_window.plan_count(monza_setup, "LEC")
    assert dashboard.pit_window_races(monza_setup, "LEC") == plans * dashboard.PIT_WINDOW_SCENARIOS
    assert dashboard.pit_window_races(monza_setup, "LEC", 10) == plans * 10


def test_pit_window_headline_is_of_the_recommended_plan_type():
    table = window_frame()
    # a fixed M-H plan: the fixed curve, whose laps are all over 1 s from the best
    headline, details = dashboard.pit_window_lines(table, "M-H_p24", real=(20, "M-H"))
    assert headline.startswith("Best first stop: lap 23 (M-H + SC rule)")
    # not repeated below the chart
    assert details.startswith("The real stop, lap 20 on M-H:")


# ---------------------------------------------------------------- drivers (V13)

def character_table(drivers=("LEC", "SAI", "NOR")):
    from src import driver_character
    rows = []
    for metric, (trait, label, unit) in driver_character.METRICS.items():
        for i, driver in enumerate(drivers):
            rows.append({"driver": driver, "metric": metric, "label": label, "unit": unit, "trait": trait,
                         "trait_value": 0.0, "basis": "research", "research": "average M",
                         "traits_on": 0.1 * (i + 1), "traits_off": 0.1 * i, "vs_field": 0.0,
                         "effect": 0.1, "se": 0.02 if i else 0.2, "z": 5.0 if i else 0.5,
                         "expected": 0.1 if i < 2 else 0.0, "visible": bool(i), "direction_ok": True,
                         "races": 300})
    return pd.DataFrame(rows)


def test_team_mate_is_the_other_car_of_the_team(monza_setup):
    assert dashboard.team_mate(monza_setup, "LEC") == "SAI"
    assert dashboard.team_mate(monza_setup, "NOR") == "PIA"
    assert dashboard.team_mate(monza_setup, "XXX") is None


def test_trait_values_in_their_units():
    assert dashboard.trait_value_text("start_s", -0.342) == "-0.342 s"
    assert dashboard.trait_value_text("degradation_multiplier", 0.96) == "×0.96"
    assert dashboard.trait_value_text("defence", 0.2) == "+0.200 logit"


def test_driver_card_has_words_and_every_trait():
    from src.driver_character import read_raw_traits
    raw = read_raw_traits()
    card = dashboard.driver_card(character_table(), raw, "SAI")
    traits = card["traits"]
    assert traits["Trait"].tolist() == [label for label, _ in dashboard.CHARACTER_TRAITS.values()]
    assert list(traits.columns) == ["Trait", "Value", "Basis", "Research", "In the races", "Shows"]
    assert set(traits["Basis"]) <= set(dashboard.BASIS_TEXT.values())
    assert set(traits["Shows"]) == {"yes"}
    assert card["strengths"]
    # without the stored table the card still shows the traits
    bare = dashboard.driver_card(None, raw, "NOR")
    assert set(bare["traits"]["In the races"]) == {"not measured"}
    assert any("lap 1" in w for w in bare["weaknesses"])


def test_shows_text_tells_noise_from_effect():
    row = {"expected": 0.1, "visible": False, "direction_ok": True}
    assert dashboard.shows_text(row) == "within noise"
    assert dashboard.shows_text({**row, "visible": True}) == "yes"
    assert dashboard.shows_text({**row, "visible": True, "direction_ok": False}) == "wrong way"
    assert dashboard.shows_text({**row, "expected": 0.0}) == "neutral"
    # a neutral trait value is neutral even with a field-centred expectation
    assert dashboard.shows_text({**row, "visible": True, "neutral": True}) == "neutral"
    assert dashboard.shows_text({**row, "visible": True, "neutral": False, "expected": 0.0}) == "yes"


def test_effect_text_in_plain_units():
    assert dashboard.effect_text({"metric": "lap1_places", "effect": -0.65, "se": 0.1}) == "-0.65 ± 0.10 places"
    assert dashboard.effect_text({"metric": "pass_lift", "effect": 0.004, "se": 0.0001}) == "+0.40 pp ± 0.01 pass chance per battle"


def test_comparison_html_has_a_strip_per_signature():
    page = dashboard.comparison_html(character_table(), "LEC", "SAI")
    assert page.count("role='img'") == len(dashboard.COMPARE_METRICS)
    assert "LEC" in page and "SAI" in page and dashboard.ACCENT in page
    # a driver missing from the table: nothing to draw
    assert "role='img'" not in dashboard.comparison_html(character_table(), "LEC", "VER")


# ---------------------------------------------------------------- live call (V14)

def live_result(best_is_plan=False, **extra):
    from src.live_strategy import LiveResult, LiveScenario

    plan = make_candidate(["MEDIUM", "HARD"], [26], 53, 0)
    scenario = LiveScenario(driver="LEC", at_lap=20, plan=plan, event="sc")
    ids = ["M-H_p20", plan.id, "M-H-M_p20-40", "M-S_p20", "H-M_p30", "M-H_p22", "M-H_p24", "M-H_p28", "M-H_p30"]
    if best_is_plan:
        ids[0], ids[1] = ids[1], ids[0]
    n = len(ids)
    table = pd.DataFrame({
        "rank": range(1, n + 1), "id": ids, "stops": 1,
        "from_lap": [f"stops lap {20 + i} -> Hard" for i in range(n)],
        "scenarios": 40, "mean_race_time": [4689.5961 + i for i in range(n)],
        "gain_vs_plan_s": [6.04 - i for i in range(n)], "gain_vs_plan_se_s": [1.234] * n,
        "mean_position": [1.666 + 0.1 * i for i in range(n)], "p_win": [0.5412 - 0.01 * i for i in range(n)],
        "p_podium": [0.9649] * n, "score": range(n), "pre_race_plan": [i == plan.id for i in ids],
    })
    gains = (0.0, 0.0, 0.0, 0.0) if best_is_plan else (5.43, 1.27, 0.456, 0.123)
    return LiveResult(scenario, table, ids[0], *gains, 40, 6.04, 1.23, 0.25, 1.0, 120, 4800, 16.0,
                      explanation="text", **extra)


def test_live_call_metrics_headline():
    metrics = dashboard.live_call_metrics(live_result())

    assert [label for label, _, _ in metrics] == ["Best plan from here", "Gain vs the pre-race plan",
                                                  "Position gain", "Plan stops on lap 20"]
    values = {label: value for label, value, _ in metrics}
    assert values["Best plan from here"] == "M-H_p20"
    assert values["Gain vs the pre-race plan"] == "+5.4 s ± 1.3"
    assert values["Position gain"] == "+0.46 ± 0.12"
    assert values["Plan stops on lap 20"] == "25%"
    helps = {label: text for label, _, text in metrics}
    # the best plan's continuation, the fresh-race count and the best plan's share are in the help
    assert "stops lap 20 -> Hard" in helps["Best plan from here"]
    assert "40 fresh races" in helps["Gain vs the pre-race plan"]
    assert "100%" in helps["Plan stops on lap 20"]


def test_live_call_metrics_when_the_plan_is_kept():
    metrics = dashboard.live_call_metrics(live_result(best_is_plan=True))

    best = metrics[0]
    assert best[1] == "M-H_p26"
    assert "kept" in best[2] and "stops lap 20 -> Hard" in best[2]
    assert metrics[1][1] == "+0.0 s ± 0.0"


def test_live_call_metrics_show_the_reaction_gain_when_measured():
    metrics = dashboard.live_call_metrics(live_result(reaction_gain_s=2.06, reaction_gain_se_s=0.44))

    assert metrics[-1][:2] == ("Plan's pit rules worth", "+2.1 s ± 0.4")
    assert len(dashboard.live_call_metrics(live_result())) == 4


def test_live_call_table_is_the_top_rows_with_readable_columns():
    result = live_result()
    shown = dashboard.live_call_table(result.table)

    assert len(shown) == 8
    assert shown.columns.tolist() == ["Rank", "Plan", "From the decision lap", "Gain vs plan (s)", "± SE (s)",
                                      "Mean finish", "Win %", "Podium %", "Mean race time (s)", "Races",
                                      "Pre-race plan"]
    assert shown["Plan"].tolist() == result.table["id"].head(8).tolist()
    assert shown.loc[0, "Gain vs plan (s)"] == pytest.approx(6.0)
    assert shown.loc[0, "± SE (s)"] == pytest.approx(1.2)
    assert shown.loc[0, "Win %"] == pytest.approx(54.1)
    assert shown.loc[0, "Mean finish"] == pytest.approx(1.67)
    assert shown["Pre-race plan"].tolist() == ["", "yes"] + [""] * 6
    assert len(dashboard.live_call_table(result.table, top=3)) == 3
    # missing optional columns are skipped
    assert "Races" not in dashboard.live_call_table(result.table.drop(columns=["scenarios"]))


def test_live_call_runtime_scales_with_workers():
    assert dashboard.live_call_runtime(40, 4) == pytest.approx(16.0)
    assert dashboard.live_call_runtime(40, 1) == pytest.approx(64.0)
    assert dashboard.live_call_runtime(40, 32) == dashboard.live_call_runtime(40, dashboard.SATURATION_WORKERS)


def test_live_plan_id_is_none_without_a_stored_run():
    assert dashboard.live_plan_id("NOBODY") is None


def test_live_rival_compounds_are_the_ones_the_pace_model_knows():
    from src.race_simulator import build_setup
    setup = build_setup("monza")
    compounds = dashboard.live_rival_compounds(setup)
    assert compounds[0] == "HARD" and set(compounds) == set(setup.pace_model.compound_offset)
