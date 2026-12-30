import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.optimizer as optimizer
from src import brief, dashboard
from src.strategy_generator import generate_strategies

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
TIMEOUT = 120
# outputs/pit_window_LEC.csv is shown under a 1x run of LEC
STORED_WINDOW = int(dashboard.stored_window("LEC") is not None)


def even_candidate(candidates, stops, total):
    even = [total * (i + 1) / (stops + 1) for i in range(stops)]
    pool = [c for c in candidates if c.stops == stops]
    return min(pool, key=lambda c: (sum(abs(a - b) for a, b in zip(c.pit_laps, even)), c.id))


def tiny_candidates(total, bounds, start_age=0, step=3, **_):
    # a 1- and a 2-stop plan per start compound: a 10-race run is 40 real races
    candidates = generate_strategies(total, bounds, start_age, step=step)
    tiny = []
    for start in ("MEDIUM", "HARD"):
        pool = [c for c in candidates if c.compounds[0] == start]
        tiny += [even_candidate(pool, stops, total) for stops in (1, 2)]
    return tiny


def workers_input(at):
    # by label: the live call tab has number inputs of its own
    return next(n for n in at.number_input if n.label == "Parallel processes")


def strategy_frames(at):
    # the strategy tab's tables (the drivers tab has its trait card)
    return [frame for frame in at.dataframe if "Trait" not in frame.value.columns]


@pytest.fixture(scope="module")
def app():
    # the search's candidate list is the only stub: races, replay and charts are real
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optimizer, "generate_strategies", tiny_candidates)
        at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        first = {
            "exception": list(at.exception),
            "selectboxes": [s.label for s in at.selectbox],
            "sliders": [s.label for s in at.slider],
            "select_sliders": [s.label for s in at.select_slider],
            "buttons": [b.label for b in at.button],
            "segmented": [s.label for s in at.segmented_control],
            "info": [i.value for i in at.info],
            "plotly": len(at.get("plotly_chart")),
            "workers": workers_input(at).value,
        }
        at.select_slider[0].set_value(10)
        workers_input(at).set_value(1)   # one process: no pool start in the test
        at.segmented_control[0].set_value("Any")
        next(b for b in at.button if b.label == "Run simulation").click().run()
        yield first, at


def test_app_renders_without_an_exception(app):
    first, _ = app

    assert first["exception"] == []
    # nothing has run yet: a hint, no results
    assert first["info"] and first["plotly"] == 0


def test_app_has_the_input_widgets(app):
    first, _ = app

    assert {"Circuit", "Driver"} <= set(first["selectboxes"])
    assert "Starting tyre" in first["segmented"]
    assert "Safety Car likelihood" in first["sliders"]
    assert "Number of simulated races" in first["select_sliders"]
    assert "Run simulation" in first["buttons"]


def test_app_defaults(app):
    first, at = app

    assert first["workers"] == min(8, os.cpu_count() or 1)
    selectbox = {s.label: s.value for s in at.selectbox}
    assert selectbox["Circuit"] == "monza"
    assert selectbox["Driver"] == "LEC"
    assert at.slider[0].value == 1.0
    # the replay pickers appear after a run: a top-5 plan and a typical race
    assert selectbox["Plan"] in set(at.session_state["run"]["result"].table["id"])
    assert selectbox["Race"].startswith("Typical")


def test_run_shows_card_tables_charts_and_downloads(app):
    _, at = app

    assert not at.exception, [e.message for e in at.exception]
    assert not at.error
    subheaders = [s.value for s in at.subheader]
    assert any(s.startswith("Recommended plan for LEC") for s in subheaders)
    assert {"Top 5 plans", "How robust is this plan?", "A race with this plan", "Download"} <= set(subheaders)
    metrics = {m.label: m.value for m in at.metric}
    assert {"Pit stops", "Average finish", "Win", "Podium", "Top 10"} <= set(metrics)
    assert metrics["Average finish"].startswith("P")
    # the recommended plan's stint bar
    bars = [h.proto.body for h in at.get("html")]
    assert any("role='img'" in body and "pit lap" in body for body in bars), bars
    # the extrapolation note is shown exactly when a stint of the plan runs past the race data
    card = dashboard.best_strategy_card(at.session_state["run"]["result"])
    noted = any("the tyre model is extrapolated there" in c.value for c in at.caption)
    assert noted == bool(card["extrapolated"])
    # top-5 plans and the final classification; the stored LEC check is of
    # another plan than this tiny run's, so it is not shown
    assert len(strategy_frames(at)) == 2
    top, timing = (frame.value for frame in strategy_frames(at))
    assert any(b.label == "Test this run's plan" for b in at.button)
    assert 1 <= len(top) <= 4
    assert len(timing) == 19 and "Gap to leader" in timing.columns
    # gap, interval, positions, stints, and the stored LEC pit window when there is one
    assert "When to stop" in subheaders
    assert len(at.get("plotly_chart")) == 4 + STORED_WINDOW
    assert any(b.label == "Compute the pit window" for b in at.button) == (not STORED_WINDOW)
    # the brief next to the card, and the three CSVs
    assert len(at.get("download_button")) == 4


def test_brief_download_after_a_run(app):
    _, at = app
    labels = [b.proto.label for b in at.get("download_button")]

    assert labels[0] == "Download brief"
    run = at.session_state["run"]
    text = brief.brief_markdown(run["result"], dashboard.CIRCUITS["monza"], team="Ferrari")
    assert text.startswith("# Strategy brief: LEC (Ferrari), Monza 2024")
    assert dashboard.arrow_text(run["result"].table.iloc[0]["strategy"]) in text


def test_brief_preview_shows_the_downloaded_text(app):
    _, at = app
    # AppTest has no popover class: the block is found by its proto type
    preview = next(b for b in at.get("popover") if b.proto.popover.label == "Preview brief")
    shown = "".join(m.value for m in preview.markdown)
    run = at.session_state["run"]

    assert shown.startswith("# Strategy brief: LEC (Ferrari), Monza 2024")
    assert dashboard.arrow_text(run["result"].table.iloc[0]["strategy"]) in shown


def test_run_result_is_kept_in_session_state(app):
    _, at = app
    run = at.session_state["run"]

    assert run["settings"][:5] == ("monza", "LEC", None, 1.0, 10)
    assert run["result"].n_scenarios == 10
    assert run["result"].races == 40


def test_robustness_check_of_the_run(app):
    # the button races the run's own short list (2 races per assumption here)
    _, at = app
    assert at.session_state["run"].get("robustness") is None
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dashboard, "ROBUSTNESS_SCENARIOS", 2)
        next(b for b in at.button if b.label == "Test this run's plan").click().run()

    assert not at.exception, [e.message for e in at.exception]
    summary = at.session_state["run"]["robustness"]
    best = at.session_state["run"]["result"].table.iloc[0]["id"]
    assert len(summary) == len(dashboard.ASSUMPTION_NAMES)
    assert (summary["baseline_id"] == best).all() and (summary["scenarios"] == 2).all()
    # on fresh races past the search's seeds (the run's seed is 0)
    from src import sensitivity
    assert (summary["first_seed"] == sensitivity.fresh_start(0)).all()
    assert any("This run's plan" in c.value and "fresh races not used in the search" in c.value for c in at.caption)
    # the check's chart and rows, and the button is gone
    assert not any(b.label == "Test this run's plan" for b in at.button)
    assert len(at.get("plotly_chart")) == 5 + STORED_WINDOW
    assert len(strategy_frames(at)) == 3


def test_pit_window_of_the_run(app):
    # without a stored window the button races every first-stop lap (1 race each here)
    _, at = app
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dashboard, "stored_window", lambda driver, sc_factor=1.0: None)
        patch.setattr(dashboard, "PIT_WINDOW_SCENARIOS", 1)
        at.run()
        charts = len(at.get("plotly_chart"))
        next(b for b in at.button if b.label == "Compute the pit window").click().run()

        assert not at.exception, [e.message for e in at.exception]
        window = at.session_state["run"]["pit_window"]
        from src import pit_window
        assert window["scenarios"].eq(1).all() and window["first_seed"].eq(pit_window.fresh_start(0)).all()
        assert set(window["series"]) == {s.name for s in pit_window.SERIES}
        assert len(at.get("plotly_chart")) == charts + 1
        assert not any(b.label == "Compute the pit window" for b in at.button)
        assert any("fresh races per lap from this run" in c.value for c in at.caption)


def test_changed_settings_after_a_run_show_a_warning(app):
    # last in the module: it changes the shared app's settings
    _, at = app
    assert not at.warning

    at.slider[0].set_value(2.0).run()

    assert not at.exception
    assert at.warning, "no stale-settings warning after changing the Safety Car likelihood"
    assert "setting" in " ".join(w.value for w in at.warning).lower()
    # the old result is still shown until the next run
    assert any(s.value.startswith("Recommended plan for LEC") for s in at.subheader)
    assert at.session_state["run"]["settings"][3] == 1.0


def test_drivers_tab_shows_a_card_and_a_comparison(app):
    _, at = app

    assert [t.label for t in at.tabs] == ["Strategy", "Drivers", "Live call"]
    labels = [s.label for s in at.selectbox]
    assert "Show driver" in labels
    frames = [d.value for d in at.dataframe]
    card = next(f for f in frames if "Trait" in f.columns)
    assert card["Trait"].tolist()[0] == "Start"
    if dashboard.load_character() is not None:
        assert {"First driver", "Second driver"} <= set(labels)
        # the comparison defaults to the profiled driver and the team-mate
        values = {s.label: s.value for s in at.selectbox}
        assert (values["First driver"], values["Second driver"]) == ("LEC", "SAI")
    else:
        assert "Measure the drivers' character" in [b.label for b in at.button]


def test_live_call_tab_renders_without_running_the_search(app):
    _, at = app

    assert not at.exception
    assert "Event" in [s.label for s in at.selectbox]
    assert "Run live call" in [b.label for b in at.button]
    assert {"Decision lap", "Scenarios"} <= {n.label for n in at.number_input}
    assert at.session_state["live"] is None
    plan = next(t for t in at.text_input if t.label == "Pre-race plan")
    assert plan.value == (dashboard.live_plan_id("LEC") or "")
