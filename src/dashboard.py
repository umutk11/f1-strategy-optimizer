import html
import json
import re
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.models import FINISHED, OUTPUTS_DIR, RETIRED, create_cars, format_gap
from src.monte_carlo import run_monte_carlo
from src.optimizer import TOP, plan_text
from src.pace_model import CIRCUITS_PATH
from src.race_simulator import simulate_race, strategy_text
from src.safety_car import KINDS, MAX_HAZARD, race_summary
from src.strategy import (
    as_stints,
    extrapolation_text,
    fitted_race_tyre_life,
    parse_strategy_text,
    stints_beyond_observed,
)
from src.strategy_generator import Candidate, generate_strategies, make_candidate, setup_bounds, split_policy_id


# Phase 10: pure helpers behind app/streamlit_app.py (the app only wires
# widgets to these), so the dashboard's numbers and tables are testable.

# circuits the app offers: key accepted by race_simulator.build_setup -> label
CIRCUITS = {"monza": "Monza 2024 (Italian Grand Prix)"}
COMPOUND_COLOURS = {"SOFT": "#DA291C", "MEDIUM": "#FFD12E", "HARD": "#F0F0EC"}
COMPOUND_TEXT = {"SOFT": "#FFFFFF", "MEDIUM": "#1E1E1E", "HARD": "#1E1E1E"}
COMPOUND_NAMES = {"SOFT": "Soft", "MEDIUM": "Medium", "HARD": "Hard"}
# the app's one accent (.streamlit/config.toml primaryColor): timing-screen purple
ACCENT = "#5B3CC4"
# a finished car is the normal case (quiet grey); a retirement stands out
STATUS_COLOURS = {FINISHED: "#6B6F78", RETIRED: "#B3261E"}
HIGHLIGHT_ROW = "#EFEBFA"   # the target driver's row: a tint of ACCENT
TEAM_COLOURS = {
    "Ferrari": "#E80020", "McLaren": "#FF8000", "Mercedes": "#27F4D2", "Red Bull Racing": "#3671C6",
    "Williams": "#64C4FF", "Haas F1 Team": "#B6BABD", "Aston Martin": "#229971", "RB": "#6692FF",
    "Alpine": "#0093CC", "Kick Sauber": "#52E252",
}
PERIOD_STYLE = {"sc": ("#F5B700", 0.30, "SC"), "vsc": ("#F5B700", 0.24, "VSC")}
TARGET_COLOUR = ACCENT
INK = "#1C1E24"   # the theme's text colour
# wall time per race on the development machine, final V14 model (LEC
# CLI runs on 2026-12-30, nothing else running): one process 0.074 s at 10
# scenarios and 0.090 s at 100 (the later stages race more reactive
# policies); a pool of 8 about 0.0068 s per race plus ~4 s to start the pool
# and its first chunk (measured 13 / 21 / 45 / 46 / 83 s for 1,360 / 2,300 /
# 6,530 / 6,670 / 11,600 races at 10 / 30 / 90 / 100 / 1000 scenarios).
# Throughput is flat from about 6 workers up (the V8 hardware ceiling), so
# more workers than that are no faster. A rough guide for the runtime hint
# only.
SECONDS_PER_RACE = {1: 0.088, 8: 0.0068}
POOL_START_S = 4.0
SATURATION_WORKERS = 6
# near tie: a plan whose paired time gap to rank 1 is within NEAR_TIE_S
# (practically the same race time) or within NEAR_TIE_SE paired standard
# errors (not told apart by the simulation) is shown as tied with it
NEAR_TIE_S = 0.5
NEAR_TIE_SE = 2.0
SC_DRAWS = 2000
TABLE_COLUMNS = {
    "rank": "Rank", "id": "Plan", "strategy": "Stints", "stops": "Stops", "mean_race_time": "Mean race time (s)",
    "time_gap": "Time vs best (s)", "mean_position": "Mean finish", "p_win": "Win %", "p_podium": "Podium %",
    "p_top10": "Top 10 %", "risk_time": "Spread (s)",
}
# shown when the run's table has them: the paired standard error of the time
# gap, the races a plan was scored on (a plan that left the search early has
# fewer) and a reactive policy's pit rules
OPTIONAL_COLUMNS = {"time_gap_se": "± SE (s)", "scenarios": "Races", "reaction": "Pit rules"}
# the robustness check (src.sensitivity): races per assumption when the app
# runs it, short names for the chart, and the noise band (paired SEs)
ROBUSTNESS_SCENARIOS = 30
# races of the Monza search's stages (136 candidates, final V14 model, CLI
# runs of LEC), for estimated_races: stage 1 136 x 10, stage 2 47 x 20, 15
# refined plans x 30, 60 reactive policies x 30 (42 + the V8 sweep's SC/VSC
# rule on the best base plan's other pit laps), stage 3 30 x 60, then the
# sequential finalists: about 7 per further seed up to 300 scenarios (12 at
# 100; on the 1000-scenario run stage 3 drops 3 plans at 60 and stage 4 races
# 1,590 in all) and 5 per seed past 300 (stage 5 keeps 5 finalists)
STAGE_RACES_TO_30 = 1360 + 940 + 450 + 60 * 30
STAGE_3_PLANS = 30
FINALISTS_TO_300 = 7
FINALISTS = 5
ROBUSTNESS_NOISE_SE = 2.0
ASSUMPTION_NAMES = {
    "baseline": "As modelled", "sc_x0": "No Safety Car", "sc_x2": "Safety Car x2",
    "pit_loss_-2s": "Pit loss \u22122 s", "pit_loss_+2s": "Pit loss +2 s", "deg_x0.8": "Tyre wear x0.8",
    "deg_x1.2": "Tyre wear x1.2", "life_prior": "Rivals' tyre life: prior",
}
PROGRESS_PATTERN = re.compile(r"^(?P<label>.*?):\s*(?P<done>\d+)/(?P<total>\d+) races(?:, ETA (?P<eta>\d+) s)?")


# ---------------------------------------------------------------- inputs

def drivers(setup):
    # simulated drivers in grid order (pit-lane starters last)
    return [car.driver for car in create_cars(setup.grid, setup.start_compounds)]


def start_compounds(setup):
    # dry compounds the race's pace model has data for (Medium and Hard at Monza 2024)
    return [c for c in ("SOFT", "MEDIUM", "HARD") if c in setup.pace_model.compound_offset]


def with_sc_scale(setup, factor):
    # A copy of setup with every SC and VSC call hazard times factor (capped
    # as in safety_car.circuit_sc_params). 1.0 gives the same hazards, so the
    # same races; 0 gives green races only. The input setup is not changed.
    factor = float(factor)
    if factor < 0:
        raise ValueError(f"the SC factor must be >= 0, got {factor}")
    if setup.safety_car is None:
        return replace(setup)
    params = setup.safety_car
    hazard = {kind: {b: min(p * factor, MAX_HAZARD) for b, p in params["hazard"][kind].items()} for kind in KINDS}
    return replace(setup, safety_car={**params, "hazard": hazard})


def sc_probability(setup, draws=SC_DRAWS, seed=0):
    # P(at least one SC / VSC / either) for one race at the setup's hazards
    if setup.safety_car is None:
        return {"p_any_sc": 0.0, "p_any_vsc": 0.0, "p_any_neutralisation": 0.0}
    summary = race_summary(setup.safety_car, setup.circuit["total_laps"], np.random.default_rng(seed), draws)
    return {key: summary[key] for key in ("p_any_sc", "p_any_vsc", "p_any_neutralisation")}


def first_compound_is(compound, candidate):
    return candidate.compounds[0] == compound


def candidate_filter(start_compound):
    # a picklable filter on the first stint's compound (None = every candidate)
    return None if start_compound is None else partial(first_compound_is, start_compound)


def candidate_count(setup, driver, start_compound=None, bounds=None):
    bounds = bounds or setup_bounds(setup)
    candidates = generate_strategies(setup.circuit["total_laps"], bounds, setup.start_tyre_age[driver])
    return sum(1 for c in candidates if start_compound is None or c.compounds[0] == start_compound)


def estimated_races(n_candidates, n_scenarios):
    # Races of a staged search (optimizer.search), scaled from the Monza run
    # of 136 candidates (STAGE_RACES_TO_30 and below), plus the best policy
    # and its base plan on up to 200 fresh seeds (optimizer.fresh_policy_gain).
    # Refined plans and policies run only past 30 scenarios. Exact at the
    # measured 1,360 / 2,300 / 6,530 races (10 / 30 / 90) and within ~1% of
    # 6,670 (100) and 11,600 (1000); for the runtime hint only (the sequential
    # stages keep more or fewer finalists by the field).
    n = int(n_scenarios)
    if n <= 10:
        return n_candidates * n
    if n <= 30:
        races = 1360 + 47 * (n - 10)
    elif n <= 90:
        races = STAGE_RACES_TO_30 + STAGE_3_PLANS * (n - 30) + 2 * min(n, 200)
    else:
        races = (STAGE_RACES_TO_30 + STAGE_3_PLANS * 60 + FINALISTS_TO_300 * (min(n, 300) - 90)
                 + FINALISTS * max(n - 300, 0) + 2 * min(n, 200))
    return int(round(races * n_candidates / 136))


def estimated_runtime(races, workers=1):
    # seconds, from the measured per-race times (pool start included)
    if workers <= 1:
        return races * SECONDS_PER_RACE[1]
    per_race = SECONDS_PER_RACE[8] * SATURATION_WORKERS / min(workers, SATURATION_WORKERS)
    return POOL_START_S + races * per_race


# ---------------------------------------------------------------- search

def circuit_key(setup):
    # the config/circuits.json key of the setup's circuit (RaceSetup keeps only its entry)
    with open(CIRCUITS_PATH, encoding="utf-8") as file:
        circuits = json.load(file)
    return next((key for key, entry in circuits.items() if entry == setup.circuit), "monza")


def run_strategy_search(setup, driver, n_scenarios, seed=0, start_compound=None, workers=1, log=None):
    # the Phase 9 run, limited to plans whose first stint is on start_compound
    return run_monte_carlo(driver, circuit=circuit_key(setup), n_scenarios=n_scenarios, seed=seed,
                           workers=workers, progress=log is not None, setup=setup,
                           log=log or (lambda message: None), candidate_filter=candidate_filter(start_compound))


def near_tie_mask(table, band_s=NEAR_TIE_S, n_se=NEAR_TIE_SE):
    # per row of a ranked table: rank 1, or a paired time gap to it within
    # band_s seconds or within n_se paired standard errors
    gap = table["time_gap"].abs()
    se = table["time_gap_se"].fillna(0.0) if "time_gap_se" in table else 0.0
    return (table["rank"].eq(table["rank"].min()) | (gap <= band_s) | (gap <= n_se * se)).reset_index(drop=True)


def near_tie_count(result):
    # other plans in a near tie with rank 1 (every finalist, not only the top 5)
    return int(near_tie_mask(result.table).sum()) - 1


def near_tie_text(count):
    if count <= 0:
        return ""
    return (f"{count} other plan{'s are' if count > 1 else ' is'} within {NEAR_TIE_S:.1f} s of this one or "
            f"inside the simulation's noise: a near tie")


def extrapolation_note(strategy, observed=None):
    # the dashboard's one-line caution when a stint runs past the race data, or ""
    text = extrapolation_text(parse_strategy_text(strategy), fitted_race_tyre_life() if observed is None else observed)
    return f"{text[0].upper()}{text[1:]}." if text else ""


def best_strategy_card(result, observed=None):
    best = result.table.iloc[0]
    ties = near_tie_count(result)
    if len(result.table) == 1:
        verdict = "It was the only plan left to compare."
    elif ties:
        verdict = f"{near_tie_text(ties)}, so treat the top of the table as a group."
    else:
        verdict = f"No other plan came within {NEAR_TIE_S:.1f} s of it or inside the simulation's noise."
    stops = int(best["stops"])
    explanation = (f"Across {result.n_scenarios} simulated races, {result.driver} on {plan_text(best)} "
                   f"({stops} stop{'s' if stops != 1 else ''}) had the best score: the lowest race time "
                   f"after a small penalty for an unpredictable result. Average finish P{best['mean_position']:.1f}, "
                   f"winning {100 * best['p_win']:.0f}% of the races. {verdict}")
    return {
        "id": best["id"],
        "strategy": best["strategy"],
        "stops": stops,
        "mean_race_time": float(best["mean_race_time"]),
        "risk_time": float(best["risk_time"]),
        "mean_position": float(best["mean_position"]),
        "p_win": float(best["p_win"]),
        "p_podium": float(best["p_podium"]),
        "p_top10": float(best["p_top10"]),
        "explanation": explanation,
        "near_ties": ties,
        # stints past the oldest set of their compound in the race data
        "extrapolated": stints_beyond_observed(parse_strategy_text(best["strategy"]),
                                               fitted_race_tyre_life() if observed is None else observed),
        "extrapolation_note": extrapolation_note(best["strategy"], observed),
    }


def top_table(result, top=TOP):
    head = result.table.head(top)
    columns = dict(TABLE_COLUMNS)
    for key, label in OPTIONAL_COLUMNS.items():
        if key in head:
            columns[key] = label
    # the pit rules only when a top plan is a reactive policy
    if "reaction" in head and not head["reaction"].fillna("fixed plan").ne("fixed plan").any():
        del columns["reaction"]
    table = head[list(columns)].rename(columns=columns)
    for column in ("Win %", "Podium %", "Top 10 %"):
        table[column] = (100 * table[column]).round(1)
    for column in ("Mean race time (s)", "Time vs best (s)", "Spread (s)", "± SE (s)"):
        if column in table:
            table[column] = table[column].round(1)
    table["Mean finish"] = table["Mean finish"].round(2)
    table["Stints"] = table["Stints"].map(arrow_text)
    if "time_gap" in head:
        tied = near_tie_mask(head)
        table.insert(1, "Near tie", ["best" if i == 0 else ("\u2248 best" if t else "") for i, t in enumerate(tied)])
    if "Pit rules" in table:
        table["Pit rules"] = table["Pit rules"].fillna("fixed plan")
    # the standard error and race count sit next to the numbers they qualify
    order = [c for c in ("Rank", "Near tie", "Plan", "Stints", "Pit rules", "Stops", "Time vs best (s)", "± SE (s)",
                         "Mean finish", "Win %", "Podium %", "Top 10 %", "Spread (s)", "Mean race time (s)",
                         "Races") if c in table]
    return table[order].reset_index(drop=True)


def partial_plans(result, top=TOP):
    # ids of the top plans scored on fewer races than the run (they left the
    # search early, so their figures are on their own, smaller sample)
    head = result.table.head(top)
    if "scenarios" not in head:
        return []
    return head.loc[head["scenarios"] < result.n_scenarios, "id"].tolist()


def arrow_text(strategy):
    # "M21 -> H32" as shown in the app: "M21 → H32"
    return str(strategy).replace(" -> ", " \u2192 ")


def progress_update(message):
    # (share done, readable text) of a "stage 2: 120/470 races, ETA 45 s"
    # progress line of the search, or None for any other log line
    match = PROGRESS_PATTERN.search(str(message))
    if not match or int(match["total"]) <= 0:
        return None
    done, total = int(match["done"]), int(match["total"])
    label = match["label"].strip()
    text = f"{label[:1].upper()}{label[1:]}: {done:,} of {total:,} races"
    if match["eta"] is not None:
        text += f", about {int(match['eta']):,} s left"
    return min(done / total, 1.0), text


# ---------------------------------------------------------------- stint bar

def stint_segments(stints, total_laps=None):
    # one dict per stint: compound, laps, first and last lap, start age and its share of the race
    stints = as_stints(stints)
    total = total_laps or sum(s.laps for s in stints)
    segments, start = [], 1
    for stint in stints:
        end = start + stint.laps - 1
        segments.append({"compound": stint.compound, "laps": stint.laps, "start": start, "end": end,
                         "start_age": stint.start_age, "share": stint.laps / total})
        start = end + 1
    return segments


# faint stripes over the laps of a set older than any set in the race data
EXTRAPOLATED_HATCH = "repeating-linear-gradient(135deg, rgba(28,30,36,.16) 0 2px, transparent 2px 7px)"


def stint_bar_html(stints, total_laps=None, observed=None):
    # The plan as one bar: a compound-coloured segment per stint, sized by its
    # laps, with the compound and laps written in it (not colour only) and the
    # pit laps under the joins. With observed (the oldest set per compound in
    # the race data), the laps of a stint past it are hatched and named in the
    # label. Inline styles: st.html keeps them.
    segments = stint_segments(stints, total_laps)
    observed = observed or {}
    parts, ticks, spoken = [], [], []
    for i, seg in enumerate(segments):
        name = COMPOUND_NAMES.get(seg["compound"], seg["compound"].title())
        used = f" (+{seg['start_age']})" if seg["start_age"] else ""
        background = COMPOUND_COLOURS.get(seg["compound"], "#C9CCD3")
        colour = COMPOUND_TEXT.get(seg["compound"], "#1E1E1E")
        wide = seg["share"] >= 0.18
        label = (f"<span><strong>{name}{used}</strong>&nbsp;&nbsp;{seg['laps']} laps</span>" if wide
                 else f"<span><strong>{name[0]}{seg['laps']}</strong></span>")
        limit = observed.get(seg["compound"])
        hatch, title, said = "", f"{name}{used}: laps {seg['start']}-{seg['end']}", ""
        if limit is not None and seg["start_age"] + seg["laps"] > limit:
            # the first race lap of the stint on a set older than `limit`
            first = seg["start"] + max(limit - seg["start_age"], 0)
            left = 100 * (first - seg["start"]) / seg["laps"]
            hatch = (f"<div style='position:absolute;top:0;bottom:0;left:{left:.2f}%;right:0;"
                     f"background:{EXTRAPOLATED_HATCH}'></div>")
            title += f"; laps {first}-{seg['end']} beyond the race data ({limit}-lap {name} stints at most)"
            said = f", laps {first} to {seg['end']} beyond the race data"
        parts.append(
            f"<div title='{title}' style='flex:{seg['laps']} 1 0;position:relative;"
            f"background:{background};color:{colour};padding:0 .75rem;display:flex;align-items:center;"
            f"white-space:nowrap;overflow:hidden;font-size:.9rem;"
            f"box-shadow:inset 0 0 0 1px rgba(28,30,36,.16)'>{hatch}"
            f"<span style='position:relative'>{label}</span></div>")
        spoken.append(f"{name}{used} laps {seg['start']} to {seg['end']}{said}")
        if i < len(segments) - 1:
            left = 100 * seg["end"] / segments[-1]["end"]
            ticks.append(f"<span style='position:absolute;left:{left:.2f}%;transform:translateX(-50%)'>"
                         f"pit lap {seg['end']}</span>")
    last = segments[-1]["end"] if segments else 0
    return (
        f"<div role='img' aria-label='{html.escape('; then '.join(spoken), quote=True)}' "
        f"style='font-family:inherit;margin:.25rem 0 .5rem'>"
        f"<div style='display:flex;gap:3px;height:2.5rem;border-radius:.4rem;overflow:hidden'>{''.join(parts)}</div>"
        f"<div style='position:relative;height:1.3rem;margin-top:.3rem;font-size:.78rem;color:#5F636D;"
        f"font-variant-numeric:tabular-nums'>"
        f"<span style='position:absolute;left:0'>lap 1</span>{''.join(ticks)}"
        f"<span style='position:absolute;right:0'>lap {last}</span></div></div>")


def strategy_candidate(setup, driver, candidate_id):
    # the Candidate of an id ("M-H_p23", or a reactive policy "M-H_p23~w4c0"),
    # as strategy_generator builds it
    names = {c[0]: c for c in ("SOFT", "MEDIUM", "HARD")}
    base, reaction = split_policy_id(candidate_id)
    compounds, laps = base.split("_p")
    candidate = make_candidate([names[c] for c in compounds.split("-")], [int(lap) for lap in laps.split("-")],
                               setup.circuit["total_laps"], setup.start_tyre_age[driver])
    return candidate._replace(id=candidate_id, reaction=reaction)


def strategy_stints(setup, driver, candidate_id):
    # the stints of a candidate id; a reactive policy gives its base plan's
    # (planned) stints, its reaction is in strategy_candidate
    return strategy_candidate(setup, driver, candidate_id).stints


def example_seeds(result, candidate_id):
    # {label: seed} of the candidate's scenario closest to its median time vs
    # the field, overall and per race kind (a typical race to replay); a seed
    # already picked for an earlier label is not offered again
    rows = result.scenarios[result.scenarios["id"].eq(candidate_id)]
    picks = {}
    for label, subset in (("Typical race", rows), ("Typical race with a Safety Car", rows[rows["kind"].eq("sc")]),
                          ("Typical green race", rows[rows["kind"].eq("green")])):
        if len(subset):
            distance = (subset["time_vs_field"] - subset["time_vs_field"].median()).abs()
            seed = int(subset.loc[distance.idxmin(), "seed"])
            if seed not in picks.values():
                picks[label] = seed
    return picks


def replay_race(setup, driver, strategy, seed):
    # One race with driver forced onto the strategy: stints, or a Candidate
    # (strategy_candidate). A reactive policy is passed whole, so its stops
    # react as in the search (same seed = same race as in the search).
    reactive = isinstance(strategy, Candidate) and strategy.reaction is not None
    forced = strategy if reactive else as_stints(strategy.stints if isinstance(strategy, Candidate) else strategy)
    return simulate_race(setup, np.random.default_rng(seed), forced_strategies={driver: forced},
                         scenario_id=f"dashboard_{seed}")


# ---------------------------------------------------------------- timing table

def final_timing_table(sim):
    rows, ahead = [], None
    for car in sim.race.cars:
        if ahead is None:
            interval = format_gap(0.0, 0, car.status)
        else:
            interval = format_gap(car.interval_to_ahead, max(car.laps_down - ahead.laps_down, 0), car.status)
        strategy = sim.strategies.get(car.driver)
        rows.append({
            "Pos": car.position,
            "Driver": car.driver,
            "Team": car.team,
            "Gap to leader": format_gap(car.gap_to_leader, car.laps_down, car.status),
            "Interval": interval,
            "Compound": car.compound,
            "Tyre age": car.tyre_age,
            "Stops": car.pit_stops,
            "Strategy": strategy_text(strategy) if strategy else "-",
            "Status": car.status,
        })
        ahead = car
    return pd.DataFrame(rows)


def compound_style(value):
    colour = COMPOUND_COLOURS.get(value)
    return f"background-color: {colour}; color: {COMPOUND_TEXT[value]}; font-weight: 600" if colour else ""


def status_style(value):
    colour = STATUS_COLOURS.get(value)
    if not colour:
        return ""
    return f"color: {colour}" + ("; font-weight: 600" if value != FINISHED else "")


def highlight_row(row, driver):
    # a tint over the driver's row (the compound cell keeps its tyre colour)
    if row.get("Driver") != driver:
        return [""] * len(row)
    return ["" if column == "Compound" else f"background-color: {HIGHLIGHT_ROW}; font-weight: 600"
            for column in row.index]


def style_timing_table(df, highlight=None):
    styler = df.style
    if highlight is not None:
        styler = styler.apply(highlight_row, axis=1, driver=highlight)
    styler = styler.map(compound_style, subset=["Compound"]).map(status_style, subset=["Status"])
    if "Strategy" in df:
        styler = styler.format(arrow_text, subset=["Strategy"])
    return styler.hide(axis="index")


# ---------------------------------------------------------------- charts

def driver_laps(sim, driver):
    return sim.snapshots[sim.snapshots["driver"].eq(driver)].sort_values("lap")


def mark_periods(figure, sim, layer="below"):
    # shaded bands over the SC and VSC laps (call lap to last lap)
    for period in sim.neutralisations:
        colour, opacity, label = PERIOD_STYLE[period.kind]
        figure.add_vrect(x0=period.start_lap - 0.5, x1=period.end_lap + 0.5, fillcolor=colour, opacity=opacity,
                         line_width=0, layer=layer, annotation_text=label, annotation_position="top left",
                         annotation_font_size=11, annotation_font_color="#6B5200")
    return figure


def base_layout(figure, title, y_title, height=380):
    figure.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15}},
        template="plotly_white", height=height, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        margin={"l": 60, "r": 20, "t": 56, "b": 46},
        hovermode="x unified", legend={"orientation": "h", "y": -0.18, "x": 0},
        font={"family": "Source Sans, Source Sans Pro, Segoe UI, Helvetica, Arial, sans-serif", "size": 12,
              "color": "#2B2D31"},
    )
    figure.update_xaxes(title_text="Lap", showgrid=False, zeroline=False)
    figure.update_yaxes(title_text=y_title, gridcolor="#ECECEC", zeroline=False)
    return figure


def gap_to_leader_figure(sim, driver):
    laps = driver_laps(sim, driver)
    figure = go.Figure(go.Scatter(x=laps["lap"], y=laps["gap_to_leader"], mode="lines", name=driver,
                                  line={"color": TARGET_COLOUR, "width": 2.5},
                                  hovertemplate="Lap %{x}: %{y:.1f} s behind the leader<extra></extra>"))
    pits = laps[laps["pit_in"]]
    figure.add_trace(go.Scatter(x=pits["lap"], y=pits["gap_to_leader"], mode="markers", name="Pit stop",
                                marker={"symbol": "triangle-down", "size": 11, "color": INK},
                                hovertemplate="Pit stop on lap %{x}<extra></extra>"))
    base_layout(figure, f"{driver}: gap to the leader", "Seconds behind the leader")
    figure.update_yaxes(rangemode="tozero")
    return mark_periods(figure, sim)


def interval_figure(sim, driver):
    laps = driver_laps(sim, driver)
    # a leading car has no car ahead (interval 0): break the line on those laps
    interval = laps["interval_to_ahead"].where(laps["position"].ne(1))
    figure = go.Figure(go.Scatter(x=laps["lap"], y=interval, mode="lines", name=driver,
                                  line={"color": TARGET_COLOUR, "width": 2.5},
                                  hovertemplate="Lap %{x}: %{y:.2f} s to the car ahead<extra></extra>"))
    leading = laps[laps["position"].eq(1)]
    if len(leading):
        figure.add_trace(go.Scatter(x=leading["lap"], y=[0.0] * len(leading), mode="markers", name="Leading",
                                    marker={"symbol": "line-ew-open", "size": 12, "color": "#1E7B3A",
                                            "line": {"width": 3}},
                                    hovertemplate="Lap %{x}: leading the race<extra></extra>"))
    figure.add_hline(y=1.0, line_dash="dot", line_color="#8A8D93",
                     annotation_text="1 s: DRS range", annotation_position="top right", annotation_font_size=11)
    base_layout(figure, f"{driver}: interval to the car ahead", "Seconds to the car ahead")
    figure.update_yaxes(rangemode="tozero")
    return mark_periods(figure, sim)


def position_figure(sim, drivers=None, highlight=None):
    # position per lap (P1 at the top) in team colours, the second driver of a
    # team dashed; highlight (the target driver) is drawn bold, the rest faded
    chosen = drivers or [car.driver for car in sim.race.cars]
    teams = {car.driver: car.team for car in sim.race.cars}
    seen, figure = set(), go.Figure()
    for driver in chosen:
        laps = driver_laps(sim, driver)
        team = teams.get(driver, "")
        bold = driver == highlight
        dash = "dash" if team in seen and not bold else "solid"
        seen.add(team)
        figure.add_trace(go.Scatter(x=laps["lap"], y=laps["position"], mode="lines", name=driver,
                                    line={"color": TEAM_COLOURS.get(team, "#8A8D93"), "width": 4 if bold else 1.6,
                                          "dash": dash},
                                    opacity=1.0 if bold or highlight is None else 0.45,
                                    hovertemplate=f"{driver} P%{{y}}<extra></extra>"))
    base_layout(figure, "Positions lap by lap", "Position", height=480)
    figure.update_yaxes(range=[len(sim.race.cars) + 0.5, 0.5], dtick=1)
    figure.update_layout(hovermode="closest", legend={"orientation": "v", "y": 1, "x": 1.01})
    return mark_periods(figure, sim)


def stint_rows(sim):
    # one row per stint and car: (driver, compound, first lap, last lap)
    log = sim.pit_log
    rows = []
    for car in sim.race.cars:
        start = 1
        stops = log[log["driver"].eq(car.driver)].sort_values("lap") if len(log) else log
        for stop in stops.itertuples(index=False):
            rows.append({"driver": car.driver, "compound": stop.old_compound, "start": start, "end": int(stop.lap)})
            start = int(stop.lap) + 1
        rows.append({"driver": car.driver, "compound": car.compound, "start": start, "end": car.lap})
    return pd.DataFrame(rows, columns=["driver", "compound", "start", "end"])


def stint_timeline_figure(sim):
    # a bar per car in finishing order, one segment per stint in its compound colour
    stints = stint_rows(sim)
    order = [car.driver for car in sim.race.cars]
    figure = go.Figure()
    for compound, colour in COMPOUND_COLOURS.items():
        part = stints[stints["compound"].eq(compound)]
        if not len(part):
            continue
        figure.add_trace(go.Bar(
            y=part["driver"], x=part["end"] - part["start"] + 1, base=part["start"] - 0.5, orientation="h",
            name=compound.title(), marker={"color": colour, "line": {"color": "rgba(28,30,36,0.35)", "width": 1}},
            customdata=np.column_stack([part["start"], part["end"]]),
            hovertemplate=f"%{{y}} {compound.title()}: laps %{{customdata[0]}}-%{{customdata[1]}}<extra></extra>"))
    base_layout(figure, "Tyre stints and pit stops", "", height=max(360, 26 * len(order) + 120))
    figure.update_yaxes(categoryorder="array", categoryarray=order[::-1], title_text=None, showgrid=False,
                        ticksuffix="  ")
    # the legend above the bars: below a tall chart it ends up far from them
    figure.update_layout(barmode="overlay", hovermode="closest", bargap=0.35,
                         legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 1, "xanchor": "right"})
    figure.update_xaxes(range=[0.5, sim.race.total_laps + 0.5])
    # over the bars, which would hide a band drawn below them
    return mark_periods(figure, sim, layer="above")


# ---------------------------------------------------------------- robustness

def sensitivity_path(driver, directory=OUTPUTS_DIR):
    return directory / f"sensitivity_{driver}.csv"


def load_sensitivity(driver, directory=OUTPUTS_DIR):
    # the precomputed src.sensitivity summary of a driver, or None
    path = sensitivity_path(driver, directory)
    return pd.read_csv(path) if path.exists() else None


def plan_stops(candidate_id):
    # stops of a plan id: "M-H_p20~w0n0" -> 1
    base, _ = split_policy_id(candidate_id)
    return len(base.split("_p")[0].split("-")) - 1


def within_noise(summary, noise_se=ROBUSTNESS_NOISE_SE):
    # per row: the recommendation is the best, or its gap is within noise_se paired SEs
    gap, se = summary["baseline_time_gap"], summary["baseline_time_gap_se"]
    return summary["baseline_rank"].eq(1) | (gap.abs() <= noise_se * se)


def robustness_verdict(summary):
    # one plain line over every assumption
    n = len(summary)
    close = int(within_noise(summary).sum())
    stops = plan_stops(summary["baseline_id"].iloc[0])
    same = int(summary["best_stops"].eq(stops).sum())
    kind = f"{stops}-stop" if stops else "no-stop"
    held = (f"A {kind} plan is the best under all {n} assumptions" if same == n
            else f"A {kind} plan is the best under {same} of {n} assumptions")
    if close == n:
        own = f"the recommended plan itself is the best or within noise of it under all {n}"
    elif close == 0:
        own = f"the recommended plan itself trails the best by more than the noise under all {n}"
    else:
        own = f"the recommended plan itself is the best or within noise of it under {close} of {n}"
    return f"{held}; {own}."


def assumption_names(summary, sc_factor=1.0):
    # short names of the summary's assumptions; the SC ones are factors on
    # the run's own SC setting, so a run at another setting says so
    names = summary["perturbation"].map(ASSUMPTION_NAMES).fillna(summary["label"])
    if float(sc_factor) != 1.0:
        names = names.where(~summary["perturbation"].eq("sc_x2"), f"Safety Car x2 (of this run's {sc_factor:g}x)")
    return names


def robustness_table(summary, sc_factor=1.0):
    # the summary as shown: one row per assumption
    table = pd.DataFrame({
        "Assumption": assumption_names(summary, sc_factor),
        "Best plan": summary["best_strategy"].map(arrow_text) + " (" + summary["best_id"] + ")",
        "Rank": (summary["baseline_rank"].astype(int).astype(str) + " of "
                 + summary["candidates"].astype(int).astype(str)),
        "Gap to best (s)": summary["baseline_time_gap"].round(1),
        "± SE (s)": summary["baseline_time_gap_se"].round(1),
        "In words": summary["summary"],
    })
    return table.reset_index(drop=True)


def robustness_figure(summary, noise_se=ROBUSTNESS_NOISE_SE, sc_factor=1.0):
    # The recommendation's paired gap to the best plan per assumption, with
    # whiskers of noise_se SEs: a dot near 0 whose whisker crosses it is a tie.
    # Open dots are within noise (shape, not colour only).
    names = assumption_names(summary, sc_factor).tolist()
    close = within_noise(summary, noise_se).tolist()
    figure = go.Figure(go.Scatter(
        x=summary["baseline_time_gap"], y=names, mode="markers",
        error_x={"type": "data", "array": noise_se * summary["baseline_time_gap_se"], "color": "#9A9DA6",
                 "thickness": 1.5, "width": 0},
        marker={"size": 11, "color": [("#FFFFFF" if c else ACCENT) for c in close],
                "symbol": "circle", "line": {"color": ACCENT, "width": 2}},
        customdata=np.column_stack([summary["baseline_rank"], summary["candidates"],
                                    summary["best_strategy"].map(arrow_text)]),
        hovertemplate=("%{y}: %{x:+.1f} s to the best plan (%{customdata[2]}); "
                       "rank %{customdata[0]} of %{customdata[1]}<extra></extra>"),
        showlegend=False))
    figure.add_vline(x=0, line_color="#8A8D93", line_width=1, annotation_text="best plan",
                     annotation_position="top", annotation_font_size=11, annotation_font_color="#6B6F78")
    # 0 (the best plan) always in view, with some room around the whiskers
    low = min(0.0, float((summary["baseline_time_gap"] - noise_se * summary["baseline_time_gap_se"]).min()))
    high = max(0.0, float((summary["baseline_time_gap"] + noise_se * summary["baseline_time_gap_se"]).max()))
    pad = 0.08 * max(high - low, 1.0)
    base_layout(figure, "", "", height=max(220, 34 * len(names) + 80))
    figure.update_layout(hovermode="closest", margin={"l": 10, "r": 20, "t": 28, "b": 46})
    figure.update_xaxes(title_text="Recommended plan vs the best plan (s, \u00b12 SE)", showgrid=True,
                        gridcolor="#F0F1F3", zeroline=False, range=[low - pad, high + pad])
    figure.update_yaxes(title_text=None, categoryorder="array", categoryarray=names[::-1], showgrid=False,
                        ticksuffix="  ")
    return figure


def run_robustness(setup, driver, table, seed=0, n_scenarios=None, workers=1, log=None, perturbations=None):
    # src.sensitivity on the run's own short list (its rank 1 first), on
    # fresh races the search (from `seed`) did not use; imported here because
    # src.sensitivity imports this module
    from src import sensitivity
    candidates = sensitivity.short_list(setup, driver, table)
    return sensitivity.robustness(setup, driver, candidates, perturbations or sensitivity.PERTURBATIONS,
                                  n_scenarios or ROBUSTNESS_SCENARIOS, workers=workers, seed=seed,
                                  log=log or (lambda message: None), fresh=True)


def stored_check(driver, plan_id, sc_factor=1.0, directory=OUTPUTS_DIR):
    # the stored check when it is of this plan at the 1x SC setting it was run at, else None
    stored = load_sensitivity(driver, directory)
    if stored is None or float(sc_factor) != 1.0 or stored["baseline_id"].iloc[0] != plan_id:
        return None
    return stored


def robustness_races(setup, driver, table, n_scenarios=None, perturbations=None):
    # races the check costs: plans x assumptions x scenarios
    from src import sensitivity
    plans = len(sensitivity.short_list(setup, driver, table))
    return plans * len(perturbations or sensitivity.PERTURBATIONS) * (n_scenarios or ROBUSTNESS_SCENARIOS)


# ---------------------------------------------------------------- pit window

# races per plan when the app computes the window (src.pit_window): ~60 plans,
# so 50 races is ~3,000 races; the stored CLI run uses 200
PIT_WINDOW_SCENARIOS = 50
PIT_WINDOW_MUTED = "#9A9DA6"
PIT_WINDOW_BAND = "rgba(91,60,196,0.12)"   # ACCENT, light
PIT_WINDOW_SHADE = "rgba(28,30,36,0.045)"


def stored_window(driver, sc_factor=1.0, directory=OUTPUTS_DIR):
    # the stored src.pit_window table of a driver, only at the 1x SC setting it was run at
    from src import pit_window
    if float(sc_factor) != 1.0:
        return None
    return pit_window.load_window(driver, directory)


def run_pit_window(setup, driver, seed=0, n_scenarios=None, workers=1, progress=None):
    # src.pit_window on fresh races the search (from `seed`) did not use
    from src import pit_window
    return pit_window.pit_window(setup, driver, n_scenarios=n_scenarios or PIT_WINDOW_SCENARIOS, seed=seed,
                                 workers=workers, log=lambda message: None, progress=progress)


def pit_window_races(setup, driver, n_scenarios=None):
    from src import pit_window
    return pit_window.plan_count(setup, driver) * (n_scenarios or PIT_WINDOW_SCENARIOS)


def window_rules(table, plan_id):
    # the rules ("fixed" or a reaction id) whose curve is drawn in the accent:
    # the recommended plan's when the window has them, else the best lap's
    from src import pit_window
    name = pit_window.series_of_plan(plan_id)
    rules = table.loc[table["series"].eq(name), "rules"]
    return rules.iloc[0] if len(rules) else pit_window.best_row(table)["rules"]


def lap_runs(laps):
    # consecutive runs of sorted laps: [12, 13, 14, 20] -> [(12, 14), (20, 20)]
    runs = []
    for lap in sorted(laps):
        if runs and lap == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], lap)
        else:
            runs.append((lap, lap))
    return runs


def pit_window_figure(table, plan_id=None, real=None, noise_se=2.0):
    # Gap to the best lap against the first stop lap. The plan types with the
    # recommendation's rules: an accent line with a soft band of noise_se
    # paired SEs; the other rules: a thin muted line. Grey bands: laps whose
    # stints run past the race data's tyre life. real = (lap, label).
    rules = window_rules(table, plan_id) if plan_id else table["rules"].iloc[0]
    figure = go.Figure()
    for (name, own_rules), group in table.groupby(["series", "rules"], sort=False):
        group = group.sort_values("pit_lap")
        lead = own_rules == rules
        if lead:
            band = noise_se * group["delta_se_s"]
            figure.add_trace(go.Scatter(
                x=pd.concat([group["pit_lap"], group["pit_lap"][::-1]]),
                y=pd.concat([group["delta_s"] + band, (group["delta_s"] - band)[::-1]]),
                fill="toself", fillcolor=PIT_WINDOW_BAND, line={"width": 0}, hoverinfo="skip", showlegend=False))
        figure.add_trace(go.Scatter(
            x=group["pit_lap"], y=group["delta_s"], mode="lines", name=name,
            line={"color": ACCENT if lead else PIT_WINDOW_MUTED, "width": 2.2 if lead else 1.2,
                  "dash": "solid" if lead else "dot"},
            customdata=group["delta_se_s"],
            hovertemplate=f"{name}, stop on lap %{{x}}: %{{y:+.1f}} s (SE %{{customdata:.1f}})<extra></extra>",
            showlegend=False))
        if lead:
            # the series name, small, above its first lap
            figure.add_annotation(x=group["pit_lap"].iloc[0], y=group["delta_s"].iloc[0], text=name.split(" ")[0],
                                  showarrow=False, yshift=14, xanchor="left", font={"size": 11, "color": ACCENT})
    for first, last in lap_runs(table.loc[table["extrapolated"] & table["rules"].eq(rules), "pit_lap"].unique()):
        figure.add_vrect(x0=first - 0.5, x1=last + 0.5, fillcolor=PIT_WINDOW_SHADE, line_width=0, layer="below")
    shaded = table["extrapolated"] & table["rules"].eq(rules)
    if shaded.any():
        figure.add_annotation(x=float(table.loc[shaded, "pit_lap"].min()) - 0.4, y=1, yref="paper", yanchor="bottom",
                              xanchor="left", showarrow=False, text="past the race data's tyre life",
                              font={"size": 10, "color": "#8A8D93"})
    if plan_id:
        from src.sensitivity import first_pit
        figure.add_vline(x=first_pit(plan_id), line_color=ACCENT, line_width=1, line_dash="dash",
                         annotation_text=f"recommended, lap {first_pit(plan_id)}", annotation_position="bottom right",
                         annotation_font_size=10, annotation_font_color=ACCENT)
    if real is not None:
        lap, label = real
        figure.add_vline(x=lap, line_color="#6B6F78", line_width=1, line_dash="dot",
                         annotation_text=f"{label}, lap {lap}", annotation_position="bottom right",
                         annotation_font_size=10, annotation_font_color="#6B6F78")
    base_layout(figure, "", "Race time vs the best lap (s)", height=320)
    figure.update_layout(hovermode="closest", margin={"l": 60, "r": 20, "t": 24, "b": 46})
    figure.update_xaxes(title_text="First stop (end of lap)", dtick=2, showline=True, linecolor="#D5D7DC",
                        ticks="outside", ticklen=4, tickcolor="#D5D7DC")
    figure.update_yaxes(gridcolor="#F0F1F3", rangemode="tozero", ticksuffix=" ")
    return figure


def pit_window_lines(table, plan_id=None, real=None):
    # (headline, details) in words: how flat the recommendation's plan type
    # is (else the accent curve's best), then the best lap and the real stop
    # on the accent curve's plan types
    from src import pit_window
    rules = window_rules(table, plan_id) if plan_id else pit_window.best_row(table)["rules"]
    lead = table.loc[table["rules"].eq(rules)]
    own = pit_window.series_of_plan(plan_id) if plan_id else None
    best = own if own in set(lead["series"]) else lead.loc[lead["delta_s"].idxmin(), "series"]
    headline = pit_window.flat_text(table, best) or pit_window.best_text(table)
    details = ([] if headline == pit_window.best_text(table) else [pit_window.best_text(table)]) \
        + pit_window.real_text(table, real, set(lead["series"]))
    return headline, " ".join(details)


# ---------------------------------------------------------------- downloads

def results_csv(result, kind="table"):
    # "table": the ranked finalists (top 5 first); "scenarios": one row per finalist x seed
    frame = result.scenarios if kind == "scenarios" else result.table
    return frame.to_csv(index=False).encode("utf-8")


def timing_csv(sim):
    return final_timing_table(sim).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------- drivers (V13)

# trait -> (card label, the metric that shows it in the races)
CHARACTER_TRAITS = {
    "start_s": ("Start", "lap1_places"),
    "degradation_multiplier": ("Tyre wear", "deg_slope"),
    "attack": ("Attack", "pass_lift"),
    "defence": ("Defence", "concede_lift"),
    "consistency_multiplier": ("Consistency", "lap_sd"),
    "follow_loss_s": ("In traffic", "traffic_loss"),
    "error_multiplier": ("Mistakes", "mistakes"),
    "stint_length_multiplier": ("Stint length", "stop_tyre_life"),
}
# metric -> (comparison label, format, scale): the traits-on signature side by side
COMPARE_METRICS = {
    "lap1_places": ("Places gained on lap 1", "{:+.2f}", 1.0),
    "deg_slope": ("Clean-air lap time change per tyre lap (s)", "{:+.3f}", 1.0),
    "lap_sd": ("Lap-time spread (s)", "{:.3f}", 1.0),
    "mistakes": ("Mistakes per race", "{:.2f}", 1.0),
    "pass_rate": ("Passes made per close battle (%)", "{:.1f}", 100.0),
    "concede_rate": ("Passes conceded per close battle (%)", "{:.1f}", 100.0),
    "traffic_loss": ("Time lost per held-up lap (s)", "{:.2f}", 1.0),
    "first_stop_lap": ("Lap of the first stop", "{:.1f}", 1.0),
    "stop_tyre_life": ("Tyre age at a stop (laps)", "{:.1f}", 1.0),
}
BASIS_TEXT = {"both": "data + research", "data": "data", "research": "research"}
COMPARE_COLOURS = (ACCENT, INK)


def character_path(directory=OUTPUTS_DIR):
    return directory / "driver_character.csv"


def load_character(directory=OUTPUTS_DIR):
    # the stored src.driver_character table, or None
    path = character_path(directory)
    return pd.read_csv(path) if path.exists() else None


def team_mate(setup, driver):
    # the other car of the driver's team on the grid (None if alone)
    grid = setup.grid
    team = grid.loc[grid["Abbreviation"].eq(driver), "TeamName"]
    if team.empty:
        return None
    others = grid.loc[grid["TeamName"].eq(team.iloc[0]) & grid["Abbreviation"].ne(driver), "Abbreviation"]
    return others.iloc[0] if len(others) else None


def trait_value_text(name, value):
    if name in ("start_s", "follow_loss_s"):
        return f"{value:+.3f} s"
    if name.endswith("multiplier"):
        return f"×{value:.2f}"
    return f"{value:+.3f} logit"


def effect_text(row):
    # the trait's effect in the races, traits on minus off, in plain units
    if row["metric"] in ("pass_lift", "concede_lift"):
        return f"{100 * row['effect']:+.2f} pp ± {100 * row['se']:.2f} pass chance per battle"
    units = {"lap1_places": "places", "deg_slope": "s/lap", "lap_sd": "s", "mistakes": "per race vs the field",
             "traffic_loss": "s per held-up lap", "first_stop_lap": "laps (first stop)",
             "stop_tyre_life": "laps of tyre age at a stop"}
    digits = {"deg_slope": 4, "lap_sd": 3, "traffic_loss": 3}.get(row["metric"], 2)
    return f"{row['effect']:+.{digits}f} ± {row['se']:.{digits}f} {units.get(row['metric'], '')}".rstrip()


def shows_text(row):
    # does the trait show in the races? (a table from before the "neutral"
    # column falls back on a zero expected effect)
    neutral = row.get("neutral")
    if neutral in (True, "True") or (neutral is None and row["expected"] == 0):
        return "neutral"
    if not row["visible"]:
        return "within noise"
    return "yes" if row["direction_ok"] in (True, "True") else "wrong way"


def driver_card(table, raw_traits, driver):
    # {"strengths": [...], "weaknesses": [...], "traits": DataFrame}: the
    # research in plain words and each trait with its basis and what it
    # does in the races (table: src.driver_character's, or None)
    from src.driver_character import plain_words
    strengths, weaknesses = plain_words(raw_traits, driver)
    entries = raw_traits["drivers"].get(driver, {})
    rows = []
    for name, (label, metric) in CHARACTER_TRAITS.items():
        entry = entries.get(name, {})
        row = {"Trait": label, "Value": trait_value_text(name, float(entry.get("value", 0.0))),
               "Basis": BASIS_TEXT.get(entry.get("basis"), entry.get("basis", "")),
               "Research": entry.get("research", ""), "In the races": "not measured", "Shows": ""}
        if table is not None:
            match = table[table["driver"].eq(driver) & table["metric"].eq(metric)]
            if len(match):
                row["In the races"] = effect_text(match.iloc[0])
                row["Shows"] = shows_text(match.iloc[0])
        rows.append(row)
    return {"strengths": strengths, "weaknesses": weaknesses, "traits": pd.DataFrame(rows)}


def comparison_html(table, first, second):
    # each signature (traits on) as a strip: the field's range as a thin line,
    # every other driver a faint tick, the two drivers as labelled dots
    names = (first, second)
    rows = []
    for metric, (label, fmt, scale) in COMPARE_METRICS.items():
        group = table[table["metric"].eq(metric)].set_index("driver")["traits_on"].dropna() * scale
        if group.empty or first not in group or second not in group:
            continue
        low, high = float(group.min()), float(group.max())
        span = (high - low) or 1.0

        def left(value):
            return 100 * (float(value) - low) / span

        ticks = "".join(f"<span style='position:absolute;left:{left(v):.1f}%;top:7px;width:1px;height:8px;"
                        f"background:#C9CCD3'></span>" for d, v in group.items() if d not in names)
        dots, values = [], []
        for driver, colour in zip(names, COMPARE_COLOURS):
            value = group[driver]
            dots.append(f"<span title='{driver}: {fmt.format(value)}' style='position:absolute;left:{left(value):.1f}%;"
                        f"top:4px;width:14px;height:14px;margin-left:-7px;border-radius:50%;background:{colour};"
                        f"box-shadow:0 0 0 2px #FFFFFF'></span>")
            values.append(f"<span style='color:{colour};font-weight:600'>{driver} {fmt.format(value)}</span>")
        rows.append(
            f"<div role='img' aria-label='{html.escape(label)}: {first} {fmt.format(group[first])}, "
            f"{second} {fmt.format(group[second])}, field {fmt.format(low)} to {fmt.format(high)}' "
            f"style='display:grid;grid-template-columns:minmax(12rem,1fr) 2fr minmax(9rem,auto);gap:1rem;"
            f"align-items:center;padding:.55rem 0;border-bottom:1px solid #ECEEF1'>"
            f"<span style='font-size:.9rem;color:{INK}'>{html.escape(label)}</span>"
            f"<div style='position:relative;height:22px'>"
            f"<span style='position:absolute;left:0;right:0;top:10px;height:2px;background:#E3E5EA;border-radius:1px'>"
            f"</span>{ticks}{''.join(dots)}</div>"
            f"<span style='font-size:.85rem;font-variant-numeric:tabular-nums;text-align:right'>"
            f"{' &nbsp; '.join(values)}</span></div>")
    return f"<div style='font-family:inherit'>{''.join(rows)}</div>"


def run_character(races=None, workers=1):
    # src.driver_character on fresh races, stored where load_character reads
    from src import driver_character
    table = driver_character.compute(races or driver_character.RACES, workers=workers)
    table.to_csv(character_path(), index=False, float_format="%.6g")
    return table


# ---------------------------------------------------------------- live call (V14)

LIVE_EVENTS = {"sc": "Safety Car", "vsc": "Virtual Safety Car", "rival": "A rival stops",
               "pace": "Pace change", "none": "No event"}
LIVE_SCENARIOS = 40
# measured: about 0.4 s of wall time per scenario with 4 workers (a rough guide)
LIVE_SECONDS_PER_SCENARIO = 0.4
LIVE_TABLE_COLUMNS = {
    "rank": "Rank", "id": "Plan", "from_lap": "From the decision lap", "gain_vs_plan_s": "Gain vs plan (s)",
    "gain_vs_plan_se_s": "± SE (s)", "mean_position": "Mean finish", "p_win": "Win %", "p_podium": "Podium %",
    "mean_race_time": "Mean race time (s)", "scenarios": "Races", "pre_race_plan": "Pre-race plan",
}


def live_plan_id(driver):
    # the stored pre-race run's rank 1, or None when no run is stored
    from src.live_strategy import stored_plan_id
    try:
        return stored_plan_id(driver)
    except FileNotFoundError:
        return None


def live_rival_compounds(setup):
    # the tyres a rival can stop for: the dry compounds the pace model knows, Hard first
    known = set(setup.pace_model.compound_offset)
    return [c for c in ("HARD", "MEDIUM", "SOFT") if c in known]


def run_live_call(setup, scenario, n_scenarios, seed=0, workers=1, log=None):
    from src.live_strategy import make_runner, reoptimise
    runner = make_runner(setup, scenario, workers)
    try:
        return reoptimise(setup, scenario, n_scenarios, seed, runner=runner, log=log or (lambda *_: None))
    finally:
        runner.close()


def live_call_runtime(n_scenarios, workers=1):
    # scaled from the 4-worker measurement; no faster beyond SATURATION_WORKERS
    return LIVE_SECONDS_PER_SCENARIO * n_scenarios * 4 / max(1, min(workers, SATURATION_WORKERS))


def live_call_metrics(result):
    # [(label, value, help)] of the headline: the plan found, its paired gains
    # over continuing the pre-race plan on fresh seeds, the plan's stop share
    lap = result.scenario.at_lap
    best = result.table[result.table["id"].eq(result.best_id)].iloc[0]
    kept = result.best_id == result.scenario.plan.id
    fresh = f"{result.fresh_scenarios} fresh races that took no part in the search"
    metrics = [
        ("Best plan from here", result.best_id,
         f"{'The pre-race plan, kept' if kept else 'A new plan'}: {best['from_lap']}."),
        ("Gain vs the pre-race plan", f"{result.gain_s:+.1f} s ± {result.gain_se_s:.1f}",
         f"Race time saved by switching instead of continuing the pre-race plan, on {fresh}. ± is the paired "
         f"standard error (same races for both plans). Positive: switching is faster."),
        ("Position gain", f"{result.position_gain:+.2f} ± {result.position_gain_se:.2f}",
         f"Places gained on average by switching, on the same {result.fresh_scenarios} fresh races."),
        (f"Plan stops on lap {lap}", f"{100 * result.plan_stop_share:.0f}%",
         f"Share of the fresh races in which the pre-race plan (with its pit rules) already stops at the end of "
         f"lap {lap}; the best plan does in {100 * result.best_stop_share:.0f}%."),
    ]
    reaction = getattr(result, "reaction_gain_s", float("nan"))
    if not np.isnan(reaction):
        metrics.append(("Plan's pit rules worth", f"{reaction:+.1f} s ± {result.reaction_gain_se_s:.1f}",
                        f"The pre-race plan with its pit rules against its base plan run as fixed, on the same "
                        f"{result.fresh_scenarios} fresh races: what its reactions already capture here."))
    return metrics


def live_call_table(table, top=8):
    head = table.head(top)
    columns = {key: label for key, label in LIVE_TABLE_COLUMNS.items() if key in head}
    shown = head[list(columns)].rename(columns=columns).reset_index(drop=True)
    for column in ("Win %", "Podium %"):
        if column in shown:
            shown[column] = (100 * shown[column]).round(1)
    for column in ("Gain vs plan (s)", "± SE (s)", "Mean race time (s)"):
        if column in shown:
            shown[column] = shown[column].round(1)
    if "Mean finish" in shown:
        shown["Mean finish"] = shown["Mean finish"].round(2)
    if "Pre-race plan" in shown:
        shown["Pre-race plan"] = ["yes" if bool(v) else "" for v in shown["Pre-race plan"]]
    return shown
