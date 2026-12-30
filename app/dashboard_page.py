# The dashboard page (Phase 10), run by app/streamlit_app.py.
import os
import time

import streamlit as st

from src import brief, dashboard, pit_window
from src.race_simulator import build_setup
from src.strategy_generator import setup_bounds


SIMULATION_COUNTS = [10, 25, 50, 100, 200, 500, 1000]
DEFAULT_DRIVER = "LEC"
# measured: throughput is flat from about 6 processes up, so 8 is plenty
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
NEAR_TIE_HELP = (f"A plan is a near tie with the first when its average race time is within "
                 f"{dashboard.NEAR_TIE_S:.1f} s of it, or when the gap is within {dashboard.NEAR_TIE_SE:.0f} "
                 f"standard errors (paired over the same races), so the simulation cannot tell them apart.")
TYRE_LABELS = {"Any": None, "Medium": "MEDIUM", "Hard": "HARD", "Soft": "SOFT"}


@st.cache_resource(show_spinner="Loading the race model…")
def load_setup(circuit):
    return build_setup(circuit)


@st.cache_resource(show_spinner=False)
def load_bounds(circuit):
    return setup_bounds(load_setup(circuit))


@st.cache_data(show_spinner=False, max_entries=64)
def sc_chances(circuit, factor):
    return dashboard.sc_probability(dashboard.with_sc_scale(load_setup(circuit), factor))


@st.cache_data(show_spinner=False)
def real_stop(driver):
    # (first stop lap, compound order) of the driver's real race, or None
    return pit_window.real_first_stop(driver)


def duration_text(seconds):
    if seconds < 90:
        return f"about {max(5, round(seconds / 5) * 5):.0f} seconds"
    return f"about {seconds / 60:.0f} minutes"


def main():
    st.set_page_config(page_title="Pit strategy optimiser", page_icon=":material/sports_score:", layout="wide")

    if "run" not in st.session_state:
        st.session_state.run = None        # the last search: its settings and MonteCarloResult
        st.session_state.replays = {}      # (settings, plan, seed) -> SimulatedRace
    if "live" not in st.session_state:
        st.session_state.live = None       # the last live call: its inputs and LiveResult

    st.title("Pit strategy optimiser")
    st.markdown(
        "Pick a driver and the simulator races the Grand Prix hundreds of times, each time with different luck: "
        "Safety Cars, traffic, pit-stop times and pace. It tries every sensible pit-stop plan for your driver and "
        "shows which one gives the best result on average, and how a typical race with that plan plays out.",
        width=760,   # a readable line length on wide screens
    )

    # ---------------------------------------------------------------- sidebar: settings

    with st.sidebar:
        st.header("Race settings")
        circuit = st.selectbox("Circuit", list(dashboard.CIRCUITS), format_func=dashboard.CIRCUITS.get,
                               help="The race the simulator is fitted to. More circuits need their own lap data.")
        setup = load_setup(circuit)
        teams = dict(zip(setup.grid["Abbreviation"], setup.grid["TeamName"]))
        driver_options = dashboard.drivers(setup)
        driver = st.selectbox("Driver", driver_options,
                              index=driver_options.index(DEFAULT_DRIVER) if DEFAULT_DRIVER in driver_options else 0,
                              format_func=lambda d: f"{d} ({teams[d]})",
                              help="The car whose pit stops you plan. Listed in starting-grid order. "
                                   "Every other car follows its own pit-stop model.")
        tyre_options = ["Any"] + [label for label, c in TYRE_LABELS.items() if c in dashboard.start_compounds(setup)]
        tyre = st.segmented_control("Starting tyre", tyre_options, default="Any", required=True,
                                    help="Limit the plans to ones that start on this tyre. "
                                         "'Any' compares every starting tyre.")
        start_compound = TYRE_LABELS[tyre]

        sc_factor = st.slider("Safety Car likelihood", 0.0, 3.0, 1.0, 0.25, format="%.2fx",
                              help="1x is the rate seen in the 2023-2024 dry races. 0x means no Safety Car or "
                                   "Virtual Safety Car at all; 2x makes them twice as likely on every lap.")
        chances = sc_chances(circuit, sc_factor)
        st.caption(f"Chance of at least one Safety Car in the race: **{100 * chances['p_any_sc']:.0f}%** "
                   f"(Virtual Safety Car: {100 * chances['p_any_vsc']:.0f}%)")

        n_scenarios = st.select_slider("Number of simulated races", SIMULATION_COUNTS, value=100,
                                       help="More races give a more reliable answer but take longer. "
                                            "10 is a quick look; 1000 is the full study.")
        with st.expander("Advanced"):
            workers = st.number_input("Parallel processes", 1, os.cpu_count() or 1, DEFAULT_WORKERS,
                                      help="CPU cores used for the simulation. 1 runs in this process; "
                                           "beyond about 6 a run gets hardly any faster.")
            seed = st.number_input("Random seed", 0, 10**6, 0,
                                   help="The same seed and settings always give the same races.")
        n_candidates = dashboard.candidate_count(setup, driver, start_compound, load_bounds(circuit))
        races = dashboard.estimated_races(n_candidates, n_scenarios)
        st.caption(f"{n_candidates} pit-stop plans to compare, roughly {races:,} races to simulate: "
                   f"{duration_text(dashboard.estimated_runtime(races, workers))} (a rough guide).")
        run_clicked = st.button("Run simulation", type="primary", icon=":material/play_arrow:", width="stretch")

    settings = (circuit, driver, start_compound, sc_factor, n_scenarios, int(seed))
    strategy_tab, drivers_tab, live_tab = st.tabs(["Strategy", "Drivers", "Live call"])
    # the other tabs first: the strategy tab stops the script until a run exists
    with drivers_tab:
        drivers_section(setup, driver, int(workers))
    with live_tab:
        live_section(setup, teams, driver, sc_factor, int(workers), int(seed))
    with strategy_tab:
        strategy_section(setup, teams, settings, run_clicked, int(workers))


def strategy_section(setup, teams, settings, run_clicked, workers):
    circuit, driver, start_compound, sc_factor, n_scenarios, seed = settings

    # ---------------------------------------------------------------- run

    if run_clicked:
        sim_setup = dashboard.with_sc_scale(setup, sc_factor)
        with st.status(f"Simulating {driver}'s plans over {n_scenarios} races…", expanded=True) as status:
            started = time.perf_counter()
            bar = st.progress(0.0, text="Starting…")

            def log(message):
                # progress lines move the bar; the search's other notes are kept, small, below it
                update = dashboard.progress_update(message)
                if update is None:
                    status.caption(message)
                else:
                    bar.progress(*update)

            try:
                result = dashboard.run_strategy_search(sim_setup, driver, n_scenarios, seed=int(seed),
                                                       start_compound=start_compound, workers=int(workers),
                                                       log=log)
            except ValueError as error:
                status.update(label="The simulation could not run", state="error")
                st.error(str(error))
                st.stop()
            elapsed = time.perf_counter() - started
            bar.empty()
            status.update(label=f"Done: {result.races:,} races in {elapsed:.0f} s", state="complete", expanded=False)
        st.session_state.run = {"settings": settings, "setup": sim_setup, "result": result, "elapsed": elapsed}
        st.session_state.replays = {}

    run = st.session_state.run
    if run is None:
        st.info("Choose a driver and the settings on the left, then press **Run simulation**. "
                "A run with 10 races is enough to try the dashboard; the sidebar shows how long a run is "
                "expected to take.",
                icon=":material/flag:", width=760)
        st.stop()

    result = run["result"]
    if run["settings"] != settings:
        st.warning("The settings have changed since this run. Press **Run simulation** to update the results.",
                   icon=":material/sync_problem:")

    # ---------------------------------------------------------------- best strategy

    card = dashboard.best_strategy_card(result)
    best = result.table.iloc[0]
    own = run.get("robustness")
    run_sc = run["settings"][3]
    # a stored check only when it is of this very plan at the setting it was run at
    summary = own if own is not None else dashboard.stored_check(result.driver, card["id"], run_sc)
    window = run.get("pit_window")
    if window is None:
        window = dashboard.stored_window(result.driver, run_sc)
    if window is not None and window["driver"].iloc[0] != result.driver:
        window = None
    real = real_stop(result.driver)
    with st.container(border=True):
        st.subheader(f"Recommended plan for {result.driver}: {dashboard.arrow_text(card['strategy'])}")
        st.html(dashboard.stint_bar_html(dashboard.strategy_stints(run["setup"], result.driver, card["id"]),
                                         run["setup"].circuit["total_laps"], dashboard.fitted_race_tyre_life()))
        if card["extrapolation_note"]:
            # hatched on the bar: laps on a set older than any in the race data
            st.caption(f":material/info: {card['extrapolation_note']} Hatched on the bar.")
        if card["near_ties"]:
            st.badge(f"Near tie with {card['near_ties']} other plan{'s' if card['near_ties'] > 1 else ''}",
                     icon=":material/drag_handle:", color="violet", help=NEAR_TIE_HELP)
        reaction = best.get("reaction")
        if isinstance(reaction, str) and reaction != "fixed plan":
            rules = f"Pit rules: {reaction}. The bar shows the planned laps; the stops can move in a race."
        else:
            rules = "A fixed plan: the stops do not react."
        with st.container(horizontal=True):
            st.metric("Pit stops", card["stops"])
            st.metric("Average finish", f"P{card['mean_position']:.1f}")
            st.metric("Win", f"{100 * card['p_win']:.0f}%")
            st.metric("Podium", f"{100 * card['p_podium']:.0f}%")
            st.metric("Top 10", f"{100 * card['p_top10']:.0f}%")
            st.metric("Spread vs the field", f"{card['risk_time']:.1f} s",
                      help="How much the race time against the rest of the field varies from race to race. "
                           "Lower means a more predictable result.")
        st.markdown(card["explanation"])
        st.caption(f"Plan {card['id']}, based on {result.n_scenarios} simulated races. {rules}")
        brief_text = brief.brief_markdown(result, dashboard.CIRCUITS[run["settings"][0]], team=teams[result.driver],
                                          sc_factor=run_sc, sc_chance=sc_chances(run["settings"][0], run_sc),
                                          robustness=summary, window=window, real=real)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.download_button(
                "Download brief", brief_text,
                f"brief_{result.driver}_{result.n_scenarios}.md", "text/markdown", type="tertiary",
                icon=":material/description:", help="A one-page Markdown summary of this run to hand over.")
            with st.popover("Preview brief", type="tertiary", icon=":material/visibility:",
                            help="Read the brief here before downloading it."):
                st.markdown(brief_text)

    # ---------------------------------------------------------------- top 5

    st.subheader("Top 5 plans")
    partial = dashboard.partial_plans(result)
    st.caption("Ranked by average race time plus a small penalty for an unpredictable result. "
               "'Time vs best' is the average difference to the first plan over the same races, ± SE its "
               f"standard error. '≈ best' marks a near tie: within {dashboard.NEAR_TIE_S:.1f} s or two standard "
               "errors of the first plan."
               + (f" {len(partial)} of these plans left the search early as clearly beaten, so their figures "
                  f"come from fewer races (see Races)." if partial else ""))
    top = dashboard.top_table(result)
    st.dataframe(
        top, hide_index=True,
        # the mean race time stays in the CSV; on screen the gap to the best says the same
        column_order=[c for c in top.columns if c != "Mean race time (s)"],
        column_config={
            "Stints": st.column_config.TextColumn(width="small"),
            "Rank": st.column_config.NumberColumn(width=48),
            "Near tie": st.column_config.TextColumn(width=72, help=NEAR_TIE_HELP),
            "Stops": st.column_config.NumberColumn(width=56),
            "Pit rules": st.column_config.TextColumn(width="medium"),
            "Win %": st.column_config.NumberColumn(format="%.1f%%"),
            "Podium %": st.column_config.NumberColumn(format="%.1f%%"),
            "Top 10 %": st.column_config.NumberColumn(format="%.1f%%"),
            "Time vs best (s)": st.column_config.NumberColumn(format="%+.1f"),
            "± SE (s)": st.column_config.NumberColumn(format="%.1f"),
            "Spread (s)": st.column_config.NumberColumn(format="%.1f"),
            "Mean race time (s)": st.column_config.NumberColumn(format="%.1f"),
            "Mean finish": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    # ---------------------------------------------------------------- robustness

    st.subheader("How robust is this plan?")
    if summary is None:
        st.caption("Test this run's plan: it and the plans near the top are raced again on fresh races the "
                   "search did not use, with one assumption changed at a time.")
    else:
        st.markdown(dashboard.robustness_verdict(summary))
        others = summary["candidates"].iloc[0] - 1
        races = summary["scenarios"].iloc[0]
        if own is not None:
            source = f"This run's plan against {others} others near the top, {races} races per assumption"
        else:
            source = f"Stored check of this plan against {others} others near the top, {races} races per assumption"
        fresh = " on fresh races not used in the search" if "first_seed" in summary else ""
        st.caption(f"{source}{fresh}. One assumption changes at a time; every plan runs the same races.")
        st.plotly_chart(dashboard.robustness_figure(summary, sc_factor=run_sc), theme=None)
        st.caption("Dot: the plan's average time against the best plan under that assumption. Line: two standard "
                   "errors each way. Open dot: the best, or within noise of it.")
        with st.expander("Each assumption in words"):
            st.dataframe(dashboard.robustness_table(summary, sc_factor=run_sc), hide_index=True,
                         column_config={"Gap to best (s)": st.column_config.NumberColumn(format="%+.1f"),
                                        "± SE (s)": st.column_config.NumberColumn(format="%.1f"),
                                        "In words": st.column_config.TextColumn(width="large")})
    if own is None:
        check_races = dashboard.robustness_races(run["setup"], result.driver, result.table)
        with st.container(horizontal=True, vertical_alignment="center"):
            test_clicked = st.button("Test this run's plan", icon=":material/science:")
            st.caption(f"{len(dashboard.ASSUMPTION_NAMES)} assumptions, {dashboard.ROBUSTNESS_SCENARIOS} races "
                       f"each: {check_races:,} races, "
                       f"{duration_text(dashboard.estimated_runtime(check_races, workers))}.")
        if test_clicked:
            with st.status(f"Testing {card['id']} under {len(dashboard.ASSUMPTION_NAMES)} assumptions…",
                           expanded=True) as status:
                bar = st.progress(0.0, text="Starting…")
                done = []

                def log_check(message):
                    # one line per finished assumption
                    done.append(message)
                    total = len(dashboard.ASSUMPTION_NAMES)
                    bar.progress(min(len(done) / total, 1.0), text=f"{len(done)} of {total} assumptions done")

                started = time.perf_counter()
                run["robustness"] = dashboard.run_robustness(run["setup"], result.driver, result.table,
                                                             seed=run["settings"][5], workers=int(workers),
                                                             log=log_check)
                bar.empty()
                status.update(label=f"Done: {check_races:,} races in {time.perf_counter() - started:.0f} s",
                              state="complete", expanded=False)
            st.rerun()

    # ---------------------------------------------------------------- pit window

    st.subheader("When to stop")
    if window is None:
        st.caption("How much the first stop lap matters: every one-stop plan at every allowed lap, raced on the "
                   "same fresh races, so the differences between laps are measured precisely.")
        window_races = dashboard.pit_window_races(run["setup"], result.driver)
        with st.container(horizontal=True, vertical_alignment="center"):
            window_clicked = st.button("Compute the pit window", icon=":material/timeline:")
            st.caption(f"{window_races:,} races, "
                       f"{duration_text(dashboard.estimated_runtime(window_races, workers))}.")
        if window_clicked:
            with st.status(f"Racing every first-stop lap for {result.driver}…", expanded=True) as status:
                bar = st.progress(0.0, text="Starting…")
                started = time.perf_counter()

                def window_progress(done, total):
                    bar.progress(min(done / max(total, 1), 1.0), text=f"{done:,} of {total:,} races")

                run["pit_window"] = dashboard.run_pit_window(run["setup"], result.driver, seed=run["settings"][5],
                                                             workers=int(workers), progress=window_progress)
                bar.empty()
                status.update(label=f"Done: {window_races:,} races in {time.perf_counter() - started:.0f} s",
                              state="complete", expanded=False)
            st.rerun()
    else:
        headline, details = dashboard.pit_window_lines(window, card["id"], real)
        st.markdown(headline)
        marker = None if real is None else (real[0], f"{teams[result.driver]} stopped")
        st.plotly_chart(dashboard.pit_window_figure(window, card["id"], marker), theme=None)
        source = "this run" if run.get("pit_window") is not None else "a stored run"
        st.caption(f"Average race time against the best first-stop lap, {int(window['scenarios'].iloc[0])} fresh "
                   f"races per lap from {source}, every lap on the same races. Band: two standard errors of the "
                   f"paired gap. Dotted grey: the same plans with the other pit rules. Shaded: a stint longer "
                   f"than any on that tyre in the race data, where the tyre model is extrapolated. {details}")

    # ---------------------------------------------------------------- one race

    st.subheader("A race with this plan")
    plans = result.table["id"].head(5).tolist()
    plan_text = dict(zip(result.table["id"], result.table["strategy"]))
    with st.container(horizontal=True):
        plan = st.selectbox("Plan", plans, format_func=lambda p: f"{dashboard.arrow_text(plan_text[p])} ({p})",
                            help="Replay one of the top 5 plans.")
        examples = dashboard.example_seeds(result, plan)
        example = st.selectbox("Race", list(examples),
                               help="A typical race is the simulated race whose result is closest to the plan's "
                                    "average. The race is the same one the optimiser scored.")
    race_seed = examples[example]
    replay_key = (run["settings"], plan, race_seed)
    if replay_key not in st.session_state.replays:
        # the whole candidate: a reactive policy's stops react as in the search
        candidate = dashboard.strategy_candidate(run["setup"], result.driver, plan)
        st.session_state.replays[replay_key] = dashboard.replay_race(run["setup"], result.driver, candidate,
                                                                     race_seed)
    sim = st.session_state.replays[replay_key]

    periods = ", ".join(f"{'Safety Car' if p.kind == 'sc' else 'Virtual Safety Car'} on laps {p.start_lap}-{p.end_lap}"
                        for p in sim.neutralisations)
    st.caption(f"Simulated race {race_seed}. {periods + '.' if periods else 'No Safety Car in this race.'} "
               f"Shaded bands on the charts mark these laps.")

    with st.container(border=True):
        st.markdown("**Final classification**")
        st.caption("Compound and tyre age are for the set on the car at the flag. In the strategy, (+1) "
                   "marks a set that already had 1 lap on it when it was fitted.")
        st.dataframe(dashboard.style_timing_table(dashboard.final_timing_table(sim), highlight=result.driver),
                     hide_index=True, height="content")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(dashboard.gap_to_leader_figure(sim, result.driver), theme=None)
    with right:
        st.plotly_chart(dashboard.interval_figure(sim, result.driver), theme=None)
    st.plotly_chart(dashboard.position_figure(sim, highlight=result.driver), theme=None)
    st.plotly_chart(dashboard.stint_timeline_figure(sim), theme=None)

    # ---------------------------------------------------------------- downloads

    st.subheader("Download")
    with st.container(horizontal=True):
        st.download_button("Ranked plans (CSV)", dashboard.results_csv(result),
                           f"plans_{result.driver}_{result.n_scenarios}.csv", "text/csv", icon=":material/download:")
        st.download_button("Every simulated race (CSV)", dashboard.results_csv(result, "scenarios"),
                           f"races_{result.driver}_{result.n_scenarios}.csv", "text/csv", icon=":material/download:")
        st.download_button("This race's classification (CSV)", dashboard.timing_csv(sim),
                           f"classification_{result.driver}_race{race_seed}.csv", "text/csv",
                           icon=":material/download:")
    st.caption(f"Last run: {result.races:,} races in {run['elapsed']:.0f} s. This is a learning project, "
               f"not a forecast: the model is fitted to the 2024 race and its rivals follow fixed habits.")



# ---------------------------------------------------------------- drivers (V13)

@st.cache_data(show_spinner=False)
def raw_traits():
    from src.driver_character import read_raw_traits
    return read_raw_traits()


def bullet_text(items, empty):
    return "\n".join(f"- {item}" for item in items) if items else f"- {empty}"


def drivers_section(setup, driver, workers):
    teams = dict(zip(setup.grid["Abbreviation"], setup.grid["TeamName"]))
    options = dashboard.drivers(setup)
    table = dashboard.load_character()
    st.markdown("Every driver carries eight traits beyond the car: start, tyre wear, attack, defence, consistency, "
                "pace in traffic, mistakes and stint length. Each value comes from the 2023-24 data where it shows a signal and "
                "from web research on the 2024 season, inside the range the data allows. Below, what each driver "
                "is known for, and what the traits do when the race is simulated.", width=760)
    if table is None:
        from src.driver_character import RACES
        with st.container(horizontal=True, vertical_alignment="center"):
            clicked = st.button("Measure the drivers' character", icon=":material/person_search:")
            st.caption(f"{RACES} races with the traits and the same {RACES} without, "
                       f"{duration_text(dashboard.estimated_runtime(4 * RACES, workers))}.")
        if clicked:
            with st.spinner("Racing the grid with and without the traits…"):
                table = dashboard.run_character(workers=workers)
            st.rerun()

    with st.container(border=True):
        who = st.selectbox("Show driver", options, index=options.index(driver) if driver in options else 0,
                           format_func=lambda d: f"{d} ({teams[d]})", key="character_driver")
        card = dashboard.driver_card(table, raw_traits(), who)
        strong, weak = st.columns(2)
        with strong:
            st.markdown("**Known for**")
            st.markdown(bullet_text(card["strengths"], "no stand-out strength in the research"))
        with weak:
            st.markdown("**Weaker at**")
            st.markdown(bullet_text(card["weaknesses"], "no clear weakness in the research"))
        st.dataframe(card["traits"], hide_index=True, column_config={
            "Trait": st.column_config.TextColumn(width="small"),
            "Value": st.column_config.TextColumn(width="small"),
            "Research": st.column_config.TextColumn(help="Rating against the 2024 grid and its confidence "
                                                         "(H high, M medium, L low)."),
            "In the races": st.column_config.TextColumn(
                width="medium", help="What the trait changes, traits on minus off over the same simulated races, "
                                     "± its standard error."),
            "Shows": st.column_config.TextColumn(
                width="small", help="yes: at least two standard errors, the expected way; within noise: too small "
                                    "to tell apart from race-to-race luck; neutral: the trait is 0."),
        })
        if table is not None:
            st.caption(f"Traits on minus off over the same {int(table['races'].iloc[0])} simulated Monza races. "
                       "Attack and defence are read from the pass chance of every close battle: inside the range "
                       "the data allows they are too small to change the passes counted in a race beyond luck "
                       "(docs/driver_character.md).")

    if table is None:
        return
    st.markdown("**Compare two drivers**")
    mate = dashboard.team_mate(setup, who) or options[0]
    with st.container(horizontal=True):
        first = st.selectbox("First driver", options, index=options.index(who), key="compare_first")
        second = st.selectbox("Second driver", options, index=options.index(mate), key="compare_second")
    st.html(dashboard.comparison_html(table, first, second))
    st.caption("Each line is the whole grid in the simulated Monza races with the traits on, from lowest to highest; "
               "the grey ticks are the other drivers. The car counts too, so team-mates show the drivers' own "
               "differences best.")


# ---------------------------------------------------------------- live call (V14)

def live_section(setup, teams, driver, sc_factor, workers, seed):
    from src.live_strategy import LiveScenario, plan_from_id

    total = setup.circuit["total_laps"]
    st.markdown(f"A call during {driver}'s race: at the end of a lap something happens, and the simulator searches "
                "again for the best plan over the laps left, keeping the stops already made. The answer is compared "
                "with simply continuing the pre-race plan on fresh races. The car, Safety Car likelihood, processes "
                "and seed come from the sidebar.", width=760)
    stored = dashboard.live_plan_id(driver)
    with st.container(border=True):
        with st.container(horizontal=True):
            at_lap = st.number_input("Decision lap", 1, total - 1, min(20, total - 1), key="live_lap",
                                     help="The call is made at the end of this lap, before its pit stops.")
            event = st.selectbox("Event", list(dashboard.LIVE_EVENTS), format_func=dashboard.LIVE_EVENTS.get,
                                 key="live_event",
                                 help="Safety Car or Virtual Safety Car called on the decision lap (its length "
                                      "drawn per race), a rival stopping at the end of it, or a change of your "
                                      "own pace from the next lap.")
            n_scenarios = st.number_input("Scenarios", 10, 500, dashboard.LIVE_SCENARIOS, 10, key="live_scenarios",
                                          help="Races the search uses; as many fresh races check the answer.")
        rival, rival_compound, pace_delta, degradation_delta = None, "HARD", 0.0, 0.0
        if event == "rival":
            others = [d for d in dashboard.drivers(setup) if d != driver]
            with st.container(horizontal=True):
                rival = st.selectbox("Rival", others, format_func=lambda d: f"{d} ({teams[d]})", key="live_rival")
                rival_compound = st.selectbox("Rival's new tyre", dashboard.live_rival_compounds(setup),
                                              format_func=dashboard.COMPOUND_NAMES.get, key="live_rival_tyre",
                                              help="It must differ from the tyre the rival started on.")
        elif event == "pace":
            with st.container(horizontal=True):
                pace_delta = st.number_input("Pace change (s/lap)", -3.0, 3.0, 0.5, 0.1, key="live_pace",
                                             help="Added to every lap from the next one: positive is slower.")
                degradation_delta = st.number_input("Extra degradation (s/lap per tyre lap)", -0.2, 0.2, 0.0,
                                                    0.01, format="%.2f", key="live_degradation",
                                                    help="Added per lap of tyre life: positive wears faster.")
        plan_id = st.text_input("Pre-race plan", stored or "", key=f"live_plan_{driver}",
                                help="The plan the car started the race on, as an optimiser id (e.g. M-H_p26). "
                                     "Defaults to the stored pre-race run's best plan.")
        with st.container(horizontal=True, vertical_alignment="center"):
            clicked = st.button("Run live call", type="primary", icon=":material/bolt:", key="live_run")
            st.caption(f"{duration_text(dashboard.live_call_runtime(int(n_scenarios), workers))} with {workers} "
                       f"process{'es' if workers > 1 else ''} (a rough guide).")

    inputs = (driver, sc_factor, seed, int(at_lap), event, rival, rival_compound, pace_delta, degradation_delta,
              plan_id.strip(), int(n_scenarios))
    if clicked:
        sim_setup = dashboard.with_sc_scale(setup, sc_factor)
        try:
            if not plan_id.strip():
                raise ValueError("Enter the pre-race plan: no stored run of this driver to take it from.")
            scenario = LiveScenario(driver=driver, at_lap=int(at_lap), plan=plan_from_id(plan_id.strip(), sim_setup,
                                                                                          driver),
                                    event=event, rival=rival, rival_compound=rival_compound,
                                    pace_delta=float(pace_delta), degradation_delta=float(degradation_delta))
            with st.status(f"Searching {driver}'s plans from lap {int(at_lap)}…", expanded=True) as status:
                bar = st.progress(0.0, text="Starting…")

                def log(message):
                    update = dashboard.progress_update(message)
                    if update is None:
                        status.caption(message)
                    else:
                        bar.progress(*update)

                result = dashboard.run_live_call(sim_setup, scenario, int(n_scenarios), seed=seed, workers=workers,
                                                 log=log)
                bar.empty()
                status.update(label=f"Done: {result.races:,} races in {result.elapsed:.0f} s", state="complete",
                              expanded=False)
        except (ValueError, StopIteration) as error:
            st.error(f"The live call could not run: {error}")
            return
        st.session_state.live = {"inputs": inputs, "result": result}

    live = st.session_state.live
    if live is None:
        st.info("Set the decision lap and the event, then press **Run live call**.", icon=":material/bolt:",
                width=760)
        return
    result = live["result"]
    if live["inputs"] != inputs:
        st.warning("The inputs have changed since this call. Press **Run live call** to update it.",
                   icon=":material/sync_problem:")
    from src.live_strategy import event_text
    st.subheader(f"{result.scenario.driver}, lap {result.scenario.at_lap}: {event_text(result.scenario)}")
    with st.container(horizontal=True):
        for label, value, help_text in dashboard.live_call_metrics(result):
            st.metric(label, value, help=help_text)
    st.markdown(result.explanation)
    st.dataframe(dashboard.live_call_table(result.table), hide_index=True, column_config={
        "Rank": st.column_config.NumberColumn(width=48),
        "From the decision lap": st.column_config.TextColumn(width="large"),
        "Gain vs plan (s)": st.column_config.NumberColumn(format="%+.1f",
                                                          help="Race time saved against the pre-race plan over the "
                                                               "search's races (paired)."),
        "± SE (s)": st.column_config.NumberColumn(format="%.1f"),
        "Win %": st.column_config.NumberColumn(format="%.1f%%"),
        "Podium %": st.column_config.NumberColumn(format="%.1f%%"),
        "Mean finish": st.column_config.NumberColumn(format="%.2f"),
        "Mean race time (s)": st.column_config.NumberColumn(format="%.1f"),
    })
    st.caption(f"{result.candidates} plans searched, {result.races:,} races in {result.elapsed:.0f} s. The table's "
               "gains are on the search's races; the headline gain is on fresh races.")
