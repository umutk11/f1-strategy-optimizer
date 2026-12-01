import numpy as np
import pandas as pd

from src.pit_data import DRY_COMPOUNDS, LAPS_PATH, STOPS_PATH


TYRE_LIFE_BINS = [0, 10, 20, 30, 40, np.inf]
TYRE_LIFE_LABELS = ["1-10", "11-20", "21-30", "31-40", "41+"]
PACE_DROP_BINS = [-np.inf, 0.25, 0.5, 1.0, 2.0, np.inf]
PACE_DROP_LABELS = ["<0.25", "0.25-0.5", "0.5-1", "1-2", "2+"]
LATE_RACE_FRACTION = 0.9
CLOSE_GAP_S = 3.0


def load(laps_path=LAPS_PATH, stops_path=STOPS_PATH):
    laps = pd.read_csv(laps_path)
    stops = pd.read_csv(stops_path)
    return laps, stops


def dry_data(laps, stops):
    # dry races, dry tyres, real strategy stops (no lap-1 damage stops)
    dry_laps = laps[laps["usable_for_model"]].copy()
    dry_laps["tyre_bucket"] = pd.cut(dry_laps["tyre_life"], TYRE_LIFE_BINS, labels=TYRE_LIFE_LABELS)
    dry_stops = stops[
        stops["pitted_this_lap"]
        & ~stops["wet_race"]
        & ~stops["early_stop"]
        & stops["compound"].isin(DRY_COMPOUNDS)
    ].copy()
    return dry_laps, dry_stops


def quantiles(values):
    return pd.Series({
        "n": len(values),
        "p10": values.quantile(0.1),
        "p25": values.quantile(0.25),
        "median": values.median(),
        "p75": values.quantile(0.75),
        "p90": values.quantile(0.9),
    })


def to_markdown(table, digits):
    # small replacement for DataFrame.to_markdown, which needs tabulate
    table = table.round(digits).reset_index()
    cells = [[str(v) for v in table.columns]] + table.astype(str).values.tolist()
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    lines.insert(1, "|" + "---|" * len(table.columns))
    return "\n".join(lines)


def show(title, table, digits=2):
    print(f"\n### {title}\n")
    print(to_markdown(table, digits))


def pit_rate(laps, by):
    table = laps.groupby(by, observed=True)["pitted_this_lap"].agg(laps="size", pits="sum")
    table["pit_rate_%"] = 100 * table["pits"] / table["laps"]
    return table


def standardized_ratio(laps, flag):
    # pit rate on flagged laps vs what the unflagged laps' rate would give for
    # the same compound and tyre-life mix
    base = laps[~laps[flag]].groupby(["compound", "tyre_bucket"], observed=True)["pitted_this_lap"].mean()
    flagged = laps[laps[flag]]
    expected = flagged.set_index(["compound", "tyre_bucket"]).index.map(base).to_numpy(dtype=float)
    observed = flagged["pitted_this_lap"].mean()
    return len(flagged), 100 * observed, 100 * np.nanmean(expected)


def free_stop(rows):
    # gap behind larger than the pit-lane time, or nobody behind on the same lap
    no_car_behind = rows["gap_behind"].isna() & rows["lap_number"].gt(1)
    return rows["gap_behind"].gt(rows["circuit_pit_lane_s"]) | no_car_behind


def main(laps_path=LAPS_PATH, stops_path=STOPS_PATH):
    laps, stops = load(laps_path, stops_path)
    dry_laps, dry_stops = dry_data(laps, stops)
    races = laps.groupby(["season", "round"]).agg(circuit=("circuit", "first"), wet=("wet_race", "first"))
    print(f"Races: {len(races)} ({int(races['wet'].sum())} wet), lap rows {len(laps)}, "
          f"model rows {len(dry_laps)}, pit entries {len(stops)}, dry strategy stops {len(dry_stops)}")
    print("Pit entries by flag:")
    print(stops[["pitted_this_lap", "retirement_pit", "no_tyre_change", "red_flag_stop", "early_stop"]].sum())

    green_stops = dry_stops[dry_stops["track_status"].eq("green")]
    show("Tyre life at pit by compound (dry, all stops)",
         dry_stops.groupby("compound")["tyre_life"].apply(quantiles).unstack(), 1)
    show("Tyre life at pit by compound (green-flag stops only)",
         green_stops.groupby("compound")["tyre_life"].apply(quantiles).unstack(), 1)
    dry_stops["stint"] = np.where(dry_stops["stint_number"].eq(1), "first", "later")
    show("Stint laps at pit: first stint vs later",
         dry_stops.groupby(["compound", "stint"])["stint_lap"].apply(quantiles).unstack(), 1)
    show("Fresh vs used set at pit (median stint laps)",
         dry_stops.groupby(["compound", "fresh_tyre"])["stint_lap"].median().unstack(), 1)

    per_circuit = green_stops.groupby(["circuit", "compound"])["stint_lap"].agg(["median", "size"])
    per_circuit = per_circuit["median"].round(0).astype(int).astype(str) + " (" + per_circuit["size"].astype(str) + ")"
    total = races.groupby("circuit")["wet"].agg(races="size", wet="sum")
    show("Per-circuit median stint laps at a green-flag pit, (n)",
         total.join(per_circuit.unstack()[DRY_COMPOUNDS]).fillna("-"))

    finishers = dry_laps[~dry_laps["dnf"]].groupby(["season", "round", "circuit", "driver"])["total_stops"].first()
    finishers = finishers.reset_index()
    show("Stops per finisher per dry race (%)",
         (100 * finishers["total_stops"].value_counts(normalize=True).sort_index()).to_frame("share_%"), 1)
    by_circuit = pd.crosstab(finishers["circuit"], finishers["total_stops"].clip(upper=3), normalize="index") * 100
    by_circuit.columns = [f"{c} stop" if c < 3 else "3+ stops" for c in by_circuit.columns]
    show("Stop count share by circuit (dry finishers, %)", by_circuit, 0)

    show("Stops by track status (dry)",
         (100 * dry_stops["track_status"].value_counts(normalize=True)).to_frame("share_%"), 1)
    lap_state = np.select(
        [dry_laps["sc_new"], dry_laps["vsc_new"], dry_laps["track_status"].eq("sc"),
         dry_laps["track_status"].eq("vsc"), dry_laps["track_status"].isin(["green", "yellow"])],
        ["SC new", "VSC new", "SC later lap", "VSC later lap", "green"],
        default="other",
    )
    dry_laps["lap_state"] = lap_state
    show("Pit rate per lap by track state", pit_rate(dry_laps, "lap_state"), 2)
    neutral_start = dry_laps["neutral_lap_count"].between(1, 2)
    sc_first2 = neutral_start & dry_laps["track_status"].eq("sc")
    vsc_first2 = neutral_start & dry_laps["track_status"].eq("vsc")
    dry_laps["window"] = np.select([sc_first2, vsc_first2, dry_laps["lap_state"].eq("green")],
                                   ["SC laps 1-2", "VSC laps 1-2", "green"], default="other")
    table = pit_rate(dry_laps[dry_laps["window"] != "other"], ["tyre_bucket", "window"])["pit_rate_%"].unstack()
    table["SC/green"] = table["SC laps 1-2"] / table["green"]
    table["VSC/green"] = table["VSC laps 1-2"] / table["green"]
    show("Pit rate (%) in the first two SC/VSC laps vs green, by tyre life", table, 2)

    green = dry_laps[dry_laps["lap_state"].eq("green") & dry_laps["lap_number"].gt(2)].copy()
    previous_gap = green.groupby(["season", "round", "driver"])["gap_behind"].shift()
    rows = []
    for flag, label in [("ahead_pitted_lag1", "car ahead pitted last lap"),
                        ("behind_pitted_lag1", "car behind pitted last lap"),
                        ("ahead_pitted_lag2", "car ahead pitted 2 laps ago"),
                        ("behind_pitted_lag2", "car behind pitted 2 laps ago"),
                        ("teammate_pitted_last_lap", "teammate pitted last lap")]:
        n, observed, expected = standardized_ratio(green, flag)
        rows.append({"trigger": label, "laps": n, "pit_rate_%": observed,
                     "baseline_%": expected, "ratio": observed / expected})
    green["close_behind_pitted"] = green["behind_pitted_lag1"] & previous_gap.lt(CLOSE_GAP_S)
    green["close_ahead_pitted"] = green["ahead_pitted_lag1"] & (
        green.groupby(["season", "round", "driver"])["gap_ahead"].shift().lt(CLOSE_GAP_S)
    )
    for flag, label in [("close_ahead_pitted", f"car ahead (<{CLOSE_GAP_S:.0f} s) pitted last lap"),
                        ("close_behind_pitted", f"car behind (<{CLOSE_GAP_S:.0f} s) pitted last lap")]:
        n, observed, expected = standardized_ratio(green, flag)
        rows.append({"trigger": label, "laps": n, "pit_rate_%": observed,
                     "baseline_%": expected, "ratio": observed / expected})
    show("Reaction to rivals (green laps, baseline = same compound and tyre-life mix)",
         pd.DataFrame(rows).set_index("trigger"), 2)
    show("Pit rate (%) when the car behind pitted last lap, by tyre life",
         pit_rate(green, ["tyre_bucket", "behind_pitted_lag1"])["pit_rate_%"].unstack(), 2)

    team_stops = dry_laps[dry_laps["pitted_this_lap"]][["season", "round", "team", "driver", "lap_number"]]
    pairs = team_stops.merge(team_stops, on=["season", "round", "team"], suffixes=("", "_mate"))
    pairs = pairs[pairs["driver"] != pairs["driver_mate"]]
    pairs["lap_diff"] = (pairs["lap_number"] - pairs["lap_number_mate"]).abs()
    nearest = pairs.groupby(["season", "round", "driver", "lap_number"])["lap_diff"].min()
    print("\n### Teammate stops\n")
    print(f"Stops with teammate stopping the same lap (double stack): "
          f"{100 * dry_stops['teammate_pitted_this_lap'].mean():.1f}%")
    print(f"Stops one lap after the teammate: {100 * dry_stops['teammate_pitted_last_lap'].mean():.1f}%")
    print(f"Stops within 2 laps of a teammate stop: {100 * nearest.le(2).sum() / len(team_stops):.1f}%")

    rows = {}
    for count in (1, 2, 3):
        subset = dry_stops[dry_stops["total_stops"].eq(count) & ~dry_stops["dnf"]]
        for number in range(1, count + 1):
            rows[f"{count}-stop, stop {number}"] = quantiles(
                subset.loc[subset["stop_number"].eq(number), "race_fraction"]
            )
    show("Pit window as race fraction (dry finishers)", pd.DataFrame(rows).T, 2)

    late = dry_stops[dry_stops["race_fraction"].gt(LATE_RACE_FRACTION)].copy()
    late["free_stop"] = free_stop(late)
    print(f"\n### Late stops (last {100 * (1 - LATE_RACE_FRACTION):.0f}% of laps)\n")
    print(f"{len(late)} of {len(dry_stops)} dry stops ({100 * len(late) / len(dry_stops):.1f}%)")
    print(f"under SC/VSC: {100 * late['track_status'].isin(['sc', 'vsc']).mean():.0f}%")
    print(f"gap behind > pit-lane time (free stop): {100 * late['free_stop'].mean():.0f}%")
    print(f"to SOFT: {100 * late['next_compound'].eq('SOFT').mean():.0f}%, "
          f"finished top 10: {100 * late['final_position'].le(10).mean():.0f}%")
    print(f"first stop of the race (two-compound rule): {100 * late['stop_number'].eq(1).mean():.0f}%")
    show("Late stops by new compound and finishing in the top 10",
         pd.crosstab(late["next_compound"], late["final_position"].le(10).rename("top10")), 0)
    late_laps = dry_laps[dry_laps["race_fraction"].gt(LATE_RACE_FRACTION) & dry_laps["lap_state"].eq("green")
                         & dry_laps["laps_remaining"].gt(0)].copy()
    late_laps["gap_behind_vs_pit"] = np.where(free_stop(late_laps), "gap > pit loss", "gap <= pit loss")
    late_laps["top10"] = late_laps["position"].le(10)
    show("Late-race green pit rate by gap behind vs pit-lane time",
         pit_rate(late_laps, ["gap_behind_vs_pit", "top10"]), 2)

    paced = dry_laps[dry_laps["lap_state"].eq("green") & dry_laps["pace_drop_s"].notna()].copy()
    paced["pace_bucket"] = pd.cut(paced["pace_drop_s"], PACE_DROP_BINS, labels=PACE_DROP_LABELS)
    show("Pit rate (%) by pace drop (s) and tyre life (green laps)",
         pit_rate(paced, ["tyre_bucket", "pace_bucket"])["pit_rate_%"].unstack(), 2)
    show("Pit rate by pace drop (all tyre ages)", pit_rate(paced, "pace_bucket"), 2)

    final = dry_laps[~dry_laps["dnf"]].sort_values("lap_number").groupby(
        ["season", "round", "driver"]).last()
    print("\n### Two-compound rule (dry finishers)\n")
    print(f"Finishers using 2+ dry compounds: {100 * final['dry_compounds_used'].ge(2).mean():.1f}% "
          f"({int(final['dry_compounds_used'].lt(2).sum())} of {len(final)} did not)")
    print(final[final["dry_compounds_used"].lt(2)][["circuit", "total_stops", "compound"]])
    needed = dry_stops[dry_stops["dry_compounds_used"].eq(1) & dry_stops["next_compound"].isin(DRY_COMPOUNDS)
                       & dry_stops["next_compound"].ne(dry_stops["compound"])]
    print(f"Stops that bring the second compound: {len(needed)}; median race fraction "
          f"{needed['race_fraction'].median():.2f}, in last 25%: {100 * needed['race_fraction'].gt(0.75).mean():.0f}%")
    one_compound_late = dry_laps[dry_laps["dry_compounds_used"].eq(1) & dry_laps["lap_state"].eq("green")]
    show("Green pit rate (%) for cars still on their first compound, by laps remaining",
         pit_rate(one_compound_late, pd.cut(one_compound_late["laps_remaining"], [-1, 5, 10, 20, 40, 100])), 2)

    hazard = pit_rate(dry_laps[dry_laps["lap_state"].eq("green")], ["compound", "tyre_bucket"])
    show("Green-flag pit hazard (% per lap) by compound and tyre life",
         hazard["pit_rate_%"].unstack(), 2)
    show("Green laps behind the hazard table", hazard["laps"].unstack(), 0)

    pit_lane = laps.groupby("circuit")["circuit_pit_lane_s"].median().round(1)
    show("Median pit-lane time by circuit (s)", pit_lane.to_frame("pit_lane_s"), 1)


if __name__ == "__main__":
    main()
