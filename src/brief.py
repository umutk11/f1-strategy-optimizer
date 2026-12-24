"""Strategy brief: a one-page Markdown report of a finished strategy search.

The dashboard offers it as a download next to the recommendation; the CLI
builds it from the stored outputs (the Monte Carlo table, and the robustness
check and the pit window when they are stored for the same plan and setting).

Usage: python -m src.brief --driver LEC --scenarios 1000
"""

import argparse
from pathlib import Path

import pandas as pd

from src import dashboard
from src.models import OUTPUTS_DIR
from src.monte_carlo import MonteCarloResult
from src.optimizer import RISK_WEIGHT
from src.strategy import parse_strategy_text

# short caveats, from the README's assumptions and measured limitations
CAVEATS = (
    "A replay, not a forecast: the pace and tyre models are fitted to this race, so the plan is the best "
    "given how the race was run.",
    "The other cars follow fixed pit-stop habits from the 2023-2024 races; they do not optimise against this plan.",
    "The model's best first stops come later than the teams' (Monza 2024: 5-11 laps): its tyre wear is low and "
    "linear, and it is not verified past the longest stints in the race data.",
    "Traffic costs more than in the real race (about 8 s per car against about 4 s).",
    "No crashes, failures, penalties, team orders or weather; red flags run as Safety Cars.",
)


def cell(value):
    # a Markdown table cell: a pipe would split it
    return str(value).replace("|", "\\|")


def markdown_table(frame):
    lines = ["| " + " | ".join(cell(c) for c in frame.columns) + " |",
             "|" + "|".join("---" for _ in frame.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def stint_lines(strategy):
    # one plain line per stint: "1. Medium, laps 1-26 (26 laps), then pit at the end of lap 26."
    stints = parse_strategy_text(strategy)
    lines, lap = [], 0
    for number, stint in enumerate(stints, start=1):
        first, lap = lap + 1, lap + stint.laps
        used = f", on a set with {stint.start_age} lap{'s' if stint.start_age != 1 else ''} on it" \
            if stint.start_age else ""
        end = "to the flag" if number == len(stints) else f"then pit at the end of lap {lap}"
        lines.append(f"{number}. {stint.compound.title()}, laps {first}-{lap} ({stint.laps} laps{used}), {end}.")
    return lines


def rules_line(reaction):
    if isinstance(reaction, str) and reaction != "fixed plan":
        return f"Pit rules: {reaction}. The stops can move from the planned laps in a race."
    return "A fixed plan: the stops do not react to the race."


def gap_line(table):
    # the second plan's paired gap to the first, or "" when there is none
    if len(table) < 2:
        return ""
    second = table.iloc[1]
    se = second.get("time_gap_se")
    se_text = f" (SE {se:.1f} s)" if pd.notna(se) else ""
    return (f"The next plan, {dashboard.arrow_text(second['strategy'])} ({second['id']}), is "
            f"{second['time_gap']:+.1f} s{se_text} on average over the same races.")


def tie_line(card, table):
    if len(table) == 1:
        return "It was the only plan left to compare."
    if card["near_ties"]:
        return f"{dashboard.near_tie_text(card['near_ties'])}; treat the top of the table as a group."
    return f"No other plan came within {dashboard.NEAR_TIE_S:.1f} s of it or inside the simulation's noise."


def next_plans_table(result):
    top = dashboard.top_table(result)
    columns = [c for c in ("Rank", "Near tie", "Plan", "Stints", "Stops", "Time vs best (s)", "± SE (s)",
                           "Mean finish", "Win %") if c in top]
    top = top[columns].copy()
    top["Time vs best (s)"] = top["Time vs best (s)"].map(lambda v: f"{v:+.1f}")
    if "± SE (s)" in top:
        top["± SE (s)"] = top["± SE (s)"].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    top["Mean finish"] = top["Mean finish"].map(lambda v: f"{v:.2f}")
    top["Win %"] = top["Win %"].map(lambda v: f"{v:.0f}%")
    return top


def robustness_section(summary, sc_factor=1.0):
    table = dashboard.robustness_table(summary, sc_factor=sc_factor)
    table["Gap to best (s)"] = table["Gap to best (s)"].map(lambda v: f"{v:+.1f}")
    table["± SE (s)"] = table["± SE (s)"].map(lambda v: f"{v:.1f}")
    table = table.rename(columns={"Rank": "This plan's rank"}).drop(columns="In words")
    races = int(summary["scenarios"].iloc[0])
    fresh = " fresh races not used in the search" if "first_seed" in summary else " races"
    return ["## Robustness", "",
            dashboard.robustness_verdict(summary), "",
            f"One assumption changes at a time, {races}{fresh} per assumption; every plan runs the same races.", "",
            markdown_table(table)]


def window_section(window, plan_id, real=None, team=None):
    headline, details = dashboard.pit_window_lines(window, plan_id, real)
    lines = ["## When to stop", "", headline]
    if details:
        lines += ["", details]
    if real is not None and "The real stop" not in details:
        # its compound order is not on the recommendation's curve
        lines += ["", f"{team or 'The team'} made the real first stop on lap {real[0]} ({real[1]})."]
    lines += ["", f"From {int(window['scenarios'].iloc[0])} fresh races per first-stop lap, every lap on the same "
                  f"races; gaps are paired, with their standard error."]
    return lines


def brief_markdown(result, circuit_label, team=None, sc_factor=1.0, sc_chance=None, robustness=None,
                   window=None, real=None, observed=None, races=None):
    # The brief of a finished search (a MonteCarloResult). Optional: team name,
    # the sc_probability dict, a robustness summary of the same plan, a pit
    # window table of the same driver, the real (first stop lap, compound
    # order), the observed tyre life, and the races simulated in all.
    card = dashboard.best_strategy_card(result, observed)
    table = result.table
    best = table.iloc[0]
    driver = f"{result.driver} ({team})" if team else result.driver
    stops = card["stops"]
    lines = [f"# Strategy brief: {driver}, {circuit_label}", "",
             f"From {result.n_scenarios} simulated races per plan, seed {result.seed}, "
             f"Safety Car likelihood {sc_factor:.2f}x.", "",
             "## Recommendation", "",
             f"**{dashboard.arrow_text(card['strategy'])}**, {stops} stop{'s' if stops != 1 else ''} "
             f"(plan {card['id']}).", ""]
    lines += stint_lines(card["strategy"])
    lines += ["", rules_line(best.get("reaction")), "",
              f"Expected: average finish P{card['mean_position']:.1f}, win {100 * card['p_win']:.0f}%, "
              f"podium {100 * card['p_podium']:.0f}%, top 10 {100 * card['p_top10']:.0f}%. "
              f"Average race time {card['mean_race_time']:.1f} s; its time against the field varies by "
              f"{card['risk_time']:.1f} s from race to race."]
    if card["extrapolation_note"]:
        lines += ["", f"**Caution.** {card['extrapolation_note']}"]

    lines += ["", "## Against the next plans", ""]
    gap = gap_line(table)
    lines += [f"{gap} {tie_line(card, table)}".strip(), "", markdown_table(next_plans_table(result)), "",
              "Time vs best is the average difference to the first plan over the same races; SE is its standard "
              f"error. A near tie is within {dashboard.NEAR_TIE_S:.1f} s or {dashboard.NEAR_TIE_SE:.0f} standard "
              "errors of the first plan."]

    if robustness is not None:
        lines += [""] + robustness_section(robustness, sc_factor)
    if window is not None:
        lines += [""] + window_section(window, card["id"], real, team)

    lines += ["", "## Assumptions", ""]
    if sc_chance is not None:
        lines.append(f"- Safety Car likelihood {sc_factor:.2f}x: a {100 * sc_chance['p_any_sc']:.0f}% chance of "
                     f"at least one Safety Car in the race (Virtual Safety Car: {100 * sc_chance['p_any_vsc']:.0f}%).")
    else:
        lines.append(f"- Safety Car likelihood {sc_factor:.2f}x (1x is the rate of the 2023-2024 dry races).")
    total = races if races is not None else (result.races or None)
    lines.append(f"- {result.n_scenarios} simulated races per plan, seeds {result.seed}-"
                 f"{result.seed + result.n_scenarios - 1}" + (f"; {total:,} races in the search." if total else "."))
    lines.append(f"- Ranked by average race time plus {RISK_WEIGHT:g} x the spread of the time against the field "
                 "(a small penalty for an unpredictable result).")
    lines.append("- Each simulated race draws its own Safety Cars, traffic, pit-stop times and pace.")

    lines += ["", "## Caveats", ""] + [f"- {text}" for text in CAVEATS]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI

def stored_result(driver, n_scenarios, seed=0, directory=OUTPUTS_DIR):
    # the stored Monte Carlo table as a MonteCarloResult (no per-race rows), or None
    path = Path(directory) / f"mc_table_{driver}_{n_scenarios}.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path).sort_values("rank").reset_index(drop=True)
    return MonteCarloResult(driver=driver, circuit="monza", n_scenarios=n_scenarios, seed=seed, table=table,
                            scenarios=pd.DataFrame(), races=0, elapsed=0.0)


def stored_brief(driver, n_scenarios=1000, circuit="monza", seed=0, directory=OUTPUTS_DIR, setup=None):
    # the brief of the stored outputs: the stored robustness check and pit
    # window only when they belong to this plan / driver (1x Safety Car)
    from src import pit_window
    from src.race_simulator import build_setup
    result = stored_result(driver, n_scenarios, seed, directory)
    if result is None:
        return None
    setup = setup or build_setup(circuit)
    teams = dict(zip(setup.grid["Abbreviation"], setup.grid["TeamName"]))
    plan_id = result.table.iloc[0]["id"]
    window = dashboard.stored_window(driver, 1.0, Path(directory))
    if window is not None and window["driver"].iloc[0] != driver:
        window = None
    return brief_markdown(result, dashboard.CIRCUITS.get(circuit, circuit), team=teams.get(driver),
                          sc_chance=dashboard.sc_probability(setup),
                          robustness=dashboard.stored_check(driver, plan_id, 1.0, Path(directory)),
                          window=window, real=pit_window.real_first_stop(driver))


def brief_path(driver, directory=OUTPUTS_DIR):
    return Path(directory) / f"brief_{driver}.md"


def main(argv=None):
    parser = argparse.ArgumentParser(description="One-page strategy brief from the stored outputs")
    parser.add_argument("--driver", default="LEC")
    parser.add_argument("--circuit", default="monza")
    parser.add_argument("--scenarios", type=int, default=1000, help="the stored mc_table_<driver>_<N>.csv to read")
    parser.add_argument("--seed", type=int, default=0, help="the seed the stored search was run from")
    parser.add_argument("--outputs", type=Path, default=OUTPUTS_DIR, help="directory of the stored outputs")
    parser.add_argument("--out", type=Path, default=None, help="default: <outputs>/brief_<driver>.md")
    args = parser.parse_args(argv)

    text = stored_brief(args.driver, args.scenarios, args.circuit, args.seed, args.outputs)
    if text is None:
        parser.error(f"no stored table mc_table_{args.driver}_{args.scenarios}.csv in {args.outputs}; "
                     f"run python -m src.monte_carlo first")
    path = args.out or brief_path(args.driver, args.outputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved {path}")
    return path


if __name__ == "__main__":
    main()
