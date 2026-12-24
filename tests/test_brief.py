import shutil

import pandas as pd
import pytest

from src import brief, dashboard
from src.models import OUTPUTS_DIR
from src.monte_carlo import MonteCarloResult


def table(rows):
    base = {"stops": 1, "reaction": "fixed plan", "scenarios": 100, "mean_race_time": 4600.0, "risk_time": 20.0,
            "mean_position": 2.0, "p_win": 0.4, "p_podium": 0.9, "p_top10": 1.0, "time_gap": 0.0,
            "time_gap_se": 0.0, "mean_traffic_s": 9.0}
    return pd.DataFrame([{**base, "rank": i + 1, **row} for i, row in enumerate(rows)])


def result(rows, n=100, seed=0, races=0):
    return MonteCarloResult(driver="LEC", circuit="monza", n_scenarios=n, seed=seed, table=table(rows),
                            scenarios=pd.DataFrame(), races=races, elapsed=0.0)


TWO_PLANS = [
    {"id": "M-H_p20", "strategy": "M20 -> H33"},
    {"id": "H-M_p30", "strategy": "H30 -> M23", "time_gap": 3.2, "time_gap_se": 0.4},
]


def window():
    rows = [{"driver": "LEC", "series": "M-H", "compounds": "M-H", "rules": "fixed", "id": f"M-H_p{lap}",
             "pit_lap": lap, "scenarios": 50, "first_seed": 12000, "mean_race_time": 4600.0 + d, "delta_s": d,
             "delta_se_s": 0.3, "within_noise": d <= 0.6, "extrapolated": False, "mean_position": 2.0,
             "sc_share": 0.48}
            for lap, d in ((18, 2.0), (19, 0.5), (20, 0.0), (21, 0.8))]
    return pd.DataFrame(rows)


def test_stint_lines_say_laps_and_stops_in_words():
    assert brief.stint_lines("M20 -> H33") == [
        "1. Medium, laps 1-20 (20 laps), then pit at the end of lap 20.",
        "2. Hard, laps 21-53 (33 laps), to the flag.",
    ]
    assert brief.stint_lines("M15(+1) -> H38")[0] == \
        "1. Medium, laps 1-15 (15 laps, on a set with 1 lap on it), then pit at the end of lap 15."


def test_markdown_table_escapes_pipes():
    text = brief.markdown_table(pd.DataFrame({"a": ["x|y"], "b": [1]}))
    assert text.splitlines() == ["| a | b |", "|---|---|", "| x\\|y | 1 |"]


def test_brief_has_the_core_sections_and_numbers():
    text = brief.brief_markdown(result(TWO_PLANS, races=480), "Monza 2024", team="Ferrari", observed={},
                                sc_chance={"p_any_sc": 0.47, "p_any_vsc": 0.27})

    assert text.startswith("# Strategy brief: LEC (Ferrari), Monza 2024\n")
    assert "**M20 → H33**, 1 stop (plan M-H_p20)." in text
    assert "1. Medium, laps 1-20 (20 laps), then pit at the end of lap 20." in text
    assert "A fixed plan: the stops do not react to the race." in text
    assert "average finish P2.0, win 40%, podium 90%, top 10 100%" in text
    assert "The next plan, H30 → M23 (H-M_p30), is +3.2 s (SE 0.4 s)" in text
    assert "No other plan came within 0.5 s" in text
    assert "| 2 |  | H-M_p30 | H30 → M23 | 1 | +3.2 | 0.4 |" in text
    assert "a 47% chance of at least one Safety Car" in text
    assert "seeds 0-99; 480 races in the search." in text
    assert "## Caveats" in text and text.endswith("\n")


def test_optional_sections_are_left_out_when_missing():
    text = brief.brief_markdown(result(TWO_PLANS), "Monza 2024", observed={})

    for heading in ("## Robustness", "## When to stop", "**Caution.**"):
        assert heading not in text
    # no SC probability: the setting alone; no race total
    assert "- Safety Car likelihood 1.00x (1x is the rate" in text
    assert "seeds 0-99." in text


def test_single_plan_and_reactive_rules():
    rows = [{"id": "M-H_p26~w0n0", "strategy": "M26 -> H27",
             "reaction": "stop on an SC/VSC call lap if the gain on the plan > 0 s"}]
    text = brief.brief_markdown(result(rows), "Monza 2024", observed={"MEDIUM": 21})

    assert "It was the only plan left to compare." in text
    assert "The next plan" not in text
    assert "Pit rules: stop on an SC/VSC call lap if the gain on the plan > 0 s." in text
    assert "**Caution.** Its Medium stint of 26 laps" in text


def test_near_tie_is_said_as_a_group():
    rows = [TWO_PLANS[0], {**TWO_PLANS[1], "time_gap": 0.3, "time_gap_se": 0.4}]
    text = brief.brief_markdown(result(rows), "Monza 2024", observed={})

    assert "1 other plan is within 0.5 s of this one or inside the simulation's noise: a near tie; " \
           "treat the top of the table as a group." in text
    assert "| 2 | ≈ best |" in text


def test_robustness_and_window_sections():
    summary = pd.DataFrame({
        "perturbation": ["baseline", "sc_x0"], "label": ["the baseline assumptions", "no Safety Car or VSC"],
        "scenarios": [30, 30], "best_id": ["M-H_p20", "M-H_p18"], "best_strategy": ["M20 -> H33", "M18 -> H35"],
        "best_stops": [1, 1], "baseline_id": ["M-H_p20", "M-H_p20"], "baseline_rank": [1, 2],
        "candidates": [5, 5], "baseline_time_gap": [0.0, 0.4], "baseline_time_gap_se": [0.0, 0.3],
        "summary": ["", ""], "first_seed": [11000, 11000]})
    text = brief.brief_markdown(result(TWO_PLANS), "Monza 2024", observed={}, robustness=summary,
                                window=window(), real=(15, "M-H"), team="Ferrari")

    assert "## Robustness" in text
    assert dashboard.robustness_verdict(summary) in text
    assert "30 fresh races not used in the search per assumption" in text
    assert "| No Safety Car | M18 → H35 (M-H_p18) | 2 of 5 | +0.4 | 0.3 |" in text
    assert "## When to stop" in text
    assert "Best first stop: lap 20 (M-H)" in text
    assert "50 fresh races per first-stop lap" in text
    # lap 15 is not on the curve: the real stop is still named
    assert "Ferrari made the real first stop on lap 15 (M-H)." in text


def test_stored_result_reads_the_table(tmp_path):
    table(TWO_PLANS).iloc[::-1].to_csv(tmp_path / "mc_table_LEC_100.csv", index=False)
    stored = brief.stored_result("LEC", 100, directory=tmp_path)

    assert stored.n_scenarios == 100 and stored.table["id"].tolist() == ["M-H_p20", "H-M_p30"]
    assert brief.stored_result("LEC", 1000, directory=tmp_path) is None


@pytest.mark.skipif(not (OUTPUTS_DIR / "mc_table_LEC_1000.csv").exists(), reason="no stored LEC run")
def test_cli_writes_the_brief(tmp_path):
    # only the table: the stored check and window are not there, so their sections are left out
    shutil.copy(OUTPUTS_DIR / "mc_table_LEC_1000.csv", tmp_path)
    path = brief.main(["--driver", "LEC", "--outputs", str(tmp_path)])

    assert path == tmp_path / "brief_LEC.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Strategy brief: LEC (Ferrari), Monza 2024 (Italian Grand Prix)")
    assert "From 1000 simulated races per plan" in text
    assert "## Robustness" not in text and "## When to stop" not in text


def test_cli_without_a_stored_table_fails(tmp_path):
    with pytest.raises(SystemExit):
        brief.main(["--driver", "LEC", "--outputs", str(tmp_path)])
