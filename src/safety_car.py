"""Data-driven Safety Car (SC) and Virtual Safety Car (VSC) model.

Fitted on the OpenF1 race-control messages and lap timing of the dry
2023-2024 races (``python -m src.safety_car`` prints every table of
docs/safety_car_research.md and writes config/safety_car_model.json).

Laps are the leader's laps. A neutralisation that is called during leader
lap ``start_lap`` and whose SC comes in (or whose VSC ends) during leader lap
``end_lap`` covers ``laps = end_lap - start_lap + 1`` laps; the first one is
only partly neutralised and ``end_lap + 1`` is the green restart lap.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import poisson

from src.models import exit_if_missing
from src.pit_data import CACHE_DIR, LAPS_PATH, PROJECT_ROOT, openf1_to_laps, read_race, seconds_since


MODEL_PATH = PROJECT_ROOT / "config" / "safety_car_model.json"
RACE_KEYS = ["season", "round"]
KINDS = ("sc", "vsc")
SEED = 0

# race fraction bins of the "phase" hazard candidate (laps 2+)
PHASE_BINS = (0.0, 1 / 3, 2 / 3, 1.0 + 1e-9)
# laps after a restart (restart lap = 1) in the "restart" hazard candidate
RESTART_RISK_LAPS = 2
# circuit multiplier: gamma prior strength grid (pseudo expected events)
SHRINKAGE_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, np.inf)
# hand-labelled temporary / street circuits (walls close to the racing line)
STREET_CIRCUITS = ("Baku", "Jeddah", "Las Vegas", "Melbourne", "Miami", "Monte Carlo", "Montreal", "Singapore")
MAX_HAZARD = 0.9
# lap-time reference: the driver's clean green laps this many laps around the period
REFERENCE_WINDOW_LAPS = 10
MIN_REFERENCE_LAPS = 3
RESTART_GAP_GROUPS = {"P2": (2, 2), "P3-P5": (3, 5), "P6-P10": (6, 10), "P11+": (11, 99)}
# wider restart gaps (damaged or stray cars, 1%) are left out of the sampling pools
RESTART_GAP_MAX_S = 3.0
# SC gap steps: gaps this wide (stragglers, cars far behind after a stop) are
# left out of the fit
GAP_STEP_MAX_S = 60.0
SIM_DRAWS = 2000


@dataclass(frozen=True)
class Neutralisation:
    kind: str        # "sc" or "vsc"
    start_lap: int   # leader lap on which it is called (partly neutralised)
    laps: int        # leader laps covered, start_lap included (>= 1)

    @property
    def end_lap(self):
        return self.start_lap + self.laps - 1

    @property
    def restart_lap(self):
        return self.end_lap + 1


# ---------------------------------------------------------------- events

def leader_lap_starts(laps):
    # time each leader lap starts (index 0 = lap 1), from the first car to start it
    starts = laps.groupby("LapNumber")["LapStartSeconds"].min().sort_index()
    starts = starts.reindex(range(1, int(starts.index.max()) + 1)).ffill()
    return np.maximum.accumulate(starts.to_numpy())


def leader_lap_at(t, starts):
    # leader lap running at time t (lap 1 before the first line crossing)
    return int(np.searchsorted(starts[1:], t, side="right")) + 1


def race_control_messages(raw, start):
    rc = raw["race_control"]
    rc = rc.assign(t=seconds_since(rc["date"], start)).sort_values("t", kind="stable")
    return pd.DataFrame({
        "t": rc["t"].to_numpy(),
        "message": rc["message"].fillna("").str.upper().str.strip().to_numpy(),
        "flag": rc["flag"].fillna("").str.upper().to_numpy(),
        "track": rc["scope"].fillna("").str.upper().eq("TRACK").to_numpy(),
    })


def neutralisation_events(messages):
    # One row per neutralisation, from the race-control messages. A VSC that
    # turns into an SC is one SC event from the VSC call; a red flag ends the
    # period (or starts one, when no SC came first) and marks it red.
    events, active = [], None

    def close(end_t, **flags):
        nonlocal active
        active.update(end_t=end_t, **flags)
        events.append(active)
        active = None

    for t, message, flag, track in messages.itertuples(index=False):
        if message.startswith("VIRTUAL SAFETY CAR DEPLOYED"):
            if active is None:
                active = {"kind": "vsc", "start_t": t, "upgraded": False, "red": False, "censored": False}
        elif message.startswith("VIRTUAL SAFETY CAR ENDING"):
            if active is not None and active["kind"] == "vsc":
                close(t)
        elif message.startswith("SAFETY CAR DEPLOYED"):
            if active is None:
                active = {"kind": "sc", "start_t": t, "upgraded": False, "red": False, "censored": False}
            elif active["kind"] == "vsc":
                active.update(kind="sc", upgraded=True, sc_t=t)
        elif message.startswith("SAFETY CAR IN THIS LAP"):
            if active is not None and active["kind"] == "sc":
                close(t)
        elif flag == "RED" and track:
            if active is None:
                active = {"kind": "sc", "start_t": t, "upgraded": False, "red": False, "censored": False}
            close(t, red=True)
        elif flag == "CHEQUERED" and track:
            if active is not None:
                close(t, censored=True)
            break
    columns = ["kind", "start_t", "end_t", "upgraded", "red", "censored"]
    return pd.DataFrame(events, columns=columns + ["sc_t"])[columns]


def drs_enabled_times(messages):
    # whole-track "DRS ENABLED" only (not "DRS ENABLED IN ZONE n")
    return messages.loc[messages["message"].eq("DRS ENABLED"), "t"].to_numpy()


def race_info(race_dir):
    # events with leader laps, the leader lap starts and the DRS messages of one race
    raw = read_race(race_dir)
    session = raw["session"]
    start = pd.Timestamp(session["date_start"])
    laps = openf1_to_laps(raw)
    starts = leader_lap_starts(laps)
    messages = race_control_messages(raw, start)
    events = neutralisation_events(messages)
    events["start_lap"] = [leader_lap_at(t, starts) for t in events["start_t"]]
    events["end_lap"] = [leader_lap_at(t, starts) for t in events["end_t"]]
    events["laps"] = events["end_lap"] - events["start_lap"] + 1
    chequered = messages["flag"].eq("CHEQUERED") & messages["track"]
    return {
        "session": session,
        "laps": laps,
        "starts": starts,
        "events": events,
        "drs_t": drs_enabled_times(messages),
        "has_chequered": bool(chequered.any()),
        "lapped_messages": messages.loc[messages["message"].str.startswith("LAPPED CAR"), "t"].to_numpy(),
    }


def load_races(cache_dir=CACHE_DIR, laps_path=LAPS_PATH):
    # every cached race with its season / round / circuit / wet flag from the lap dataset
    dataset = pd.read_csv(laps_path, usecols=RACE_KEYS + ["circuit", "total_laps", "wet_race", "rain_race"])
    meta = dataset.drop_duplicates(RACE_KEYS).set_index(RACE_KEYS)
    races = []
    for race_dir in sorted(Path(cache_dir).iterdir()):
        if not (race_dir / "race_control.json").exists():
            continue
        info = race_info(race_dir)
        key = (info["session"]["year"], info["session"]["round"])
        if key not in meta.index:
            continue
        row = meta.loc[key]
        info.update(season=key[0], round=key[1], circuit=row["circuit"], total_laps=int(row["total_laps"]),
                    wet_race=bool(row["wet_race"]), rain_race=bool(row["rain_race"]))
        races.append(info)
    races.sort(key=lambda r: (r["season"], r["round"]))
    return races


def event_table(races):
    rows = []
    for race in races:
        for event in race["events"].to_dict("records"):
            rows.append({"season": race["season"], "round": race["round"], "circuit": race["circuit"],
                         "total_laps": race["total_laps"], "wet_race": race["wet_race"], **event})
    return pd.DataFrame(rows)


def concat(frames):
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True)


def dry_races(races):
    # wet races (intermediates or wets used) are a different regime and the
    # simulator is dry, so they are left out of every fit
    return [r for r in races if not r["wet_race"]]


# ---------------------------------------------------------------- hazard

def risk_laps(race):
    # One row per leader lap on which a new period can be called: laps
    # strictly inside a period (after its call lap, up to its end) are not
    # at risk. restart_index = 1 on the green lap after an SC, 2 on the next.
    events = race["events"].sort_values("start_lap")
    total = race["total_laps"]
    outcome = np.full(total + 1, "none", dtype=object)
    inside = np.zeros(total + 1, dtype=bool)
    restart_index = np.zeros(total + 1, dtype=int)
    for event in events.itertuples():
        if event.start_lap <= total:
            outcome[event.start_lap] = event.kind
        inside[event.start_lap + 1:event.end_lap + 1] = True
        if event.kind == "sc":
            for k in range(1, RESTART_RISK_LAPS + 1):
                if event.end_lap + k <= total:
                    restart_index[event.end_lap + k] = k
    laps = np.arange(1, total + 1)
    table = pd.DataFrame({
        "season": race["season"], "round": race["round"], "circuit": race["circuit"],
        "total_laps": total, "lap": laps, "fraction": laps / total,
        "restart_index": restart_index[1:], "outcome": outcome[1:],
    })
    return table[~inside[1:]].reset_index(drop=True)


def risk_table(races):
    return pd.concat([risk_laps(r) for r in races], ignore_index=True)


def phase_of(fraction):
    return np.clip(np.searchsorted(PHASE_BINS, fraction, side="right") - 1, 0, len(PHASE_BINS) - 2)


SHAPES = {
    "constant": lambda lap, fraction, restart: np.full(np.shape(lap), "all", dtype=object),
    "lap1": lambda lap, fraction, restart: np.where(np.asarray(lap) == 1, "lap1", "later").astype(object),
    "lap1_phase": lambda lap, fraction, restart: np.where(
        np.asarray(lap) == 1, "lap1", np.char.add("phase", phase_of(fraction).astype(str))).astype(object),
    "lap1_restart": lambda lap, fraction, restart: np.select(
        [np.asarray(lap) == 1, np.asarray(restart) > 0], ["lap1", "restart"], "later").astype(object),
    "lap1_restart_phase": lambda lap, fraction, restart: np.select(
        [np.asarray(lap) == 1, np.asarray(restart) > 0], ["lap1", "restart"],
        np.char.add("phase", phase_of(fraction).astype(str))).astype(object),
}


def hazard_bins(table, shape):
    return SHAPES[shape](table["lap"].to_numpy(), table["fraction"].to_numpy(), table["restart_index"].to_numpy())


def fit_bin_rates(table, shape):
    # per bin and kind: Jeffreys posterior mean (events + 0.5) / (laps + 1)
    bins = hazard_bins(table, shape)
    rates = {}
    for label in sorted(set(bins)):
        in_bin = table["outcome"].to_numpy()[bins == label]
        rates[label] = {kind: (float(np.sum(in_bin == kind)) + 0.5) / (len(in_bin) + 1) for kind in KINDS}
        rates[label]["laps"] = int(len(in_bin))
        rates[label].update({f"{kind}_events": int(np.sum(in_bin == kind)) for kind in KINDS})
    return rates


def base_hazards(table, shape, rates):
    bins = hazard_bins(table, shape)
    return {kind: np.array([rates[b][kind] for b in bins]) for kind in KINDS}


def lap_log_likelihood(table, hazards):
    outcome = table["outcome"].to_numpy()
    p_sc = np.minimum(hazards["sc"], MAX_HAZARD)
    p_vsc = np.minimum(hazards["vsc"], MAX_HAZARD - p_sc)
    p = np.select([outcome == "sc", outcome == "vsc"], [p_sc, p_vsc], 1 - p_sc - p_vsc)
    return np.log(p)


# circuit effect: a multiplier m_c on the whole hazard, gamma(s, s) prior,
# posterior mean (observed + s) / (expected + s); s from the negative binomial
# marginal likelihood across circuits

def circuit_counts(table, hazards, kinds=KINDS):
    expected = sum(hazards[k] for k in kinds)
    observed = table["outcome"].isin(kinds).to_numpy().astype(float)
    frame = pd.DataFrame({"circuit": table["circuit"], "expected": expected, "observed": observed})
    return frame.groupby("circuit")[["expected", "observed"]].sum()


def negative_binomial_loglik(observed, expected, s):
    if np.isinf(s):
        return float(np.sum(observed * np.log(expected) - expected - gammaln(observed + 1)))
    return float(np.sum(gammaln(observed + s) - gammaln(s) - gammaln(observed + 1)
                        + s * np.log(s / (s + expected)) + observed * np.log(expected / (s + expected))))


def choose_circuit_shrinkage(counts, grid=SHRINKAGE_GRID):
    scores = {s: negative_binomial_loglik(counts["observed"], counts["expected"], s) for s in grid}
    return max(scores, key=scores.get), scores


def circuit_multipliers(counts, s):
    if np.isinf(s):
        return pd.Series(1.0, index=counts.index)
    return (counts["observed"] + s) / (counts["expected"] + s)


def street_multiplier(table, hazards, kinds=KINDS):
    # one multiplier for street circuits and one for the rest, each the
    # ratio of observed to expected events (Jeffreys +0.5 on the events)
    counts = circuit_counts(table, hazards, kinds)
    street = counts.index.isin(STREET_CIRCUITS)
    result = {}
    for label, mask in (("street", street), ("permanent", ~street)):
        result[label] = float((counts.loc[mask, "observed"].sum() + 0.5) / (counts.loc[mask, "expected"].sum() + 0.5))
    return result


# ---------------------------------------------------------------- durations

def closed_events(events, kind):
    # periods with a measured length: not ended by a red flag or the flag
    return events[events["kind"].eq(kind) & ~events["red"] & ~events["censored"]]


def empirical_pmf(values):
    # observed lengths from the shortest to one past the longest, each
    # count + 0.5 (Jeffreys), so an unseen one-lap-longer period stays possible
    values = np.asarray(values)
    support = np.arange(values.min(), values.max() + 2)
    counts = np.array([np.sum(values == v) for v in support], dtype=float) + 0.5
    return support, counts / counts.sum()


def shifted_poisson_pmf(values):
    # 1 + Poisson(mean - 1), cut at twice the longest and renormalised
    values = np.asarray(values)
    support = np.arange(1, 2 * values.max() + 1)
    pmf = poisson.pmf(support - 1, max(values.mean() - 1, 1e-6))
    return support, pmf / pmf.sum()


DURATION_FITS = {"empirical": empirical_pmf, "shifted_poisson": shifted_poisson_pmf}


def pmf_at(support, pmf, value):
    index = np.flatnonzero(support == value)
    return float(pmf[index[0]]) if len(index) else 0.0


def loo_duration_scores(values):
    # leave-one-out log-likelihood of each duration fit
    values = np.asarray(values)
    scores = {}
    for name, fit in DURATION_FITS.items():
        held_out = [pmf_at(*fit(np.delete(values, i)), values[i]) for i in range(len(values))]
        scores[name] = float(np.sum(np.log(np.maximum(held_out, 1e-12))))
    return scores


def fit_duration(values):
    scores = loo_duration_scores(values)
    best = max(scores, key=scores.get)
    support, pmf = DURATION_FITS[best](values)
    return {"fit": best, "laps": support.astype(int).tolist(), "p": np.round(pmf, 5).tolist(),
            "mean_laps": round(float(np.dot(support, pmf)), 3), "observed": sorted(int(v) for v in values),
            "loo_loglik": {k: round(v, 3) for k, v in scores.items()}}


# ---------------------------------------------------------------- lap times and gaps

def add_lapped(laps, starts):
    # lapped on lap N = the leader started lap N + 1 before this car started lap N
    next_start = np.append(starts[1:], np.inf)
    lap_index = laps["LapNumber"].astype(int).to_numpy() - 1
    return laps.assign(lapped=laps["LapStartSeconds"].to_numpy() > next_start[np.clip(lap_index, 0, len(starts) - 1)])


def period_role(lap, start_lap, end_lap):
    if lap == start_lap == end_lap:
        return "single"
    if lap == start_lap:
        return "first"
    if lap == end_lap:
        return "last"
    if start_lap < lap < end_lap:
        return "middle"
    if lap == end_lap + 1:
        return "restart"
    return None


def neutral_lap_mask(events, lap_number):
    # call lap through restart lap of every period (not green-flag pace)
    lap_number = np.asarray(lap_number)
    mask = np.zeros(len(lap_number), dtype=bool)
    for event in events.itertuples():
        mask |= (lap_number >= event.start_lap) & (lap_number <= event.end_lap + 1)
    return mask


def clean_green(laps, events):
    status = laps["TrackStatus"].astype(str)
    return (
        status.isin(["1", "2", "12"]).to_numpy()
        & ~neutral_lap_mask(events, laps["LapNumber"])
        & laps["LapNumber"].gt(1).to_numpy()
        & ~laps["IsPitInLap"].to_numpy() & ~laps["IsPitOutLap"].to_numpy()
        & laps["LapTimeSeconds"].notna().to_numpy()
    )


def neutral_lap_ratios(race):
    # every lead-lap car's lap time on each lap of a period, over the median
    # of its own clean green laps within REFERENCE_WINDOW_LAPS of the period
    events = race["events"]
    laps = add_lapped(race["laps"], race["starts"])
    green = clean_green(laps, events)
    rows = []
    for event in events[~events["red"] & ~events["censored"]].itertuples():
        window = laps["LapNumber"].between(event.start_lap - REFERENCE_WINDOW_LAPS, event.end_lap + REFERENCE_WINDOW_LAPS)
        reference = laps[green & window].groupby("Driver")["LapTimeSeconds"].agg(["median", "size"])
        reference = reference.loc[reference["size"] >= MIN_REFERENCE_LAPS, "median"]
        on = laps[laps["LapNumber"].between(event.start_lap, event.end_lap + 1)
                  & ~laps["lapped"] & ~laps["IsPitInLap"] & ~laps["IsPitOutLap"]
                  & laps["LapTimeSeconds"].notna() & laps["Driver"].isin(reference.index)]
        first_start = laps.groupby("LapNumber")["LapStartSeconds"].min()
        for lap in on.itertuples():
            rows.append({
                "season": race["season"], "round": race["round"], "kind": event.kind,
                "role": period_role(lap.LapNumber, event.start_lap, event.end_lap),
                "leader": lap.LapStartSeconds == first_start[lap.LapNumber],
                "ratio": lap.LapTimeSeconds / reference[lap.Driver],
            })
    return pd.DataFrame(rows, columns=["season", "round", "kind", "role", "leader", "ratio"])


def lead_lap_order(laps, lap_number):
    # lead-lap cars on a lap in the order they start it (pit-out laps left out)
    on = laps[laps["LapNumber"].eq(lap_number) & ~laps["lapped"] & ~laps["IsPitOutLap"]]
    return on.sort_values("LapStartSeconds")


def restart_gaps(race):
    # gap to the car ahead at the line, at the start of each SC restart lap
    laps = add_lapped(race["laps"], race["starts"])
    rows = []
    for event in closed_events(race["events"], "sc").itertuples():
        order = lead_lap_order(laps, event.end_lap + 1)
        gaps = np.diff(order["LapStartSeconds"].to_numpy())
        for position, gap in enumerate(gaps, start=2):
            rows.append({"season": race["season"], "round": race["round"], "start_lap": event.start_lap,
                         "position": position, "gap_s": gap})
    return pd.DataFrame(rows, columns=["season", "round", "start_lap", "position", "gap_s"])


def bunching(race, top=10):
    # median gap to the car ahead (top 10) and leader-to-P10 spread at the
    # start of each lap from the SC call lap (k = 0, before the SC) to the restart
    laps = add_lapped(race["laps"], race["starts"])
    rows = []
    for event in closed_events(race["events"], "sc").itertuples():
        for lap in range(event.start_lap, event.end_lap + 2):
            order = lead_lap_order(laps, lap).head(top)
            if lap == 1 or len(order) < top:
                continue
            start = order["LapStartSeconds"].to_numpy()
            rows.append({"season": race["season"], "round": race["round"], "start_lap": event.start_lap,
                         "k": lap - event.start_lap, "restart": lap == event.end_lap + 1,
                         "median_gap_s": float(np.median(np.diff(start))), "spread_s": float(start[-1] - start[0])})
    return pd.DataFrame(rows)


def sc_gap_pairs(race):
    # Each lead-lap car's gap to the car ahead at the line at the start of
    # SC lap k and of lap k - 1 (k = 1: the end of the call lap); the
    # restart (k = laps) is the reset, so it is not a step
    laps = add_lapped(race["laps"], race["starts"])
    rows = []
    for event in closed_events(race["events"], "sc").itertuples():
        gaps = {}
        for lap in range(max(event.start_lap, 2), event.end_lap + 1):
            order = lead_lap_order(laps, lap)
            gaps[lap] = pd.Series(np.diff(order["LapStartSeconds"].to_numpy()), index=order["Driver"].iloc[1:])
        for lap in range(event.start_lap + 1, event.end_lap + 1):
            if lap - 1 not in gaps:
                continue
            both = gaps[lap].index.intersection(gaps[lap - 1].index)
            for driver in both:
                rows.append({"season": race["season"], "round": race["round"], "start_lap": event.start_lap,
                             "step": "first" if lap - 1 == event.start_lap else "middle", "driver": driver,
                             "gap_before_s": gaps[lap - 1][driver], "gap_after_s": gaps[lap][driver]})
    return pd.DataFrame(rows, columns=["season", "round", "start_lap", "step", "driver", "gap_before_s",
                                       "gap_after_s"])


def fit_gap_step(pairs):
    # least squares gap_after = intercept + slope * gap_before
    pairs = pairs[(pairs["gap_before_s"] < GAP_STEP_MAX_S) & (pairs["gap_after_s"] < GAP_STEP_MAX_S)]
    design = np.column_stack([np.ones(len(pairs)), pairs["gap_before_s"]])
    (intercept, slope), *_ = np.linalg.lstsq(design, pairs["gap_after_s"].to_numpy(), rcond=None)
    return {"intercept": round(float(intercept), 3), "slope": round(float(slope), 3), "n": int(len(pairs))}


def fit_gap_steps(pairs):
    return {step: fit_gap_step(pairs[pairs["step"].eq(step)]) for step in ("first", "middle")}


def gap_step_check(pairs):
    # Season held out: mean absolute error of the gap after a step for the
    # fitted step and for gaps kept as they are (Phase 7b, no bunching
    # before the restart)
    pairs = pairs[(pairs["gap_before_s"] < GAP_STEP_MAX_S) & (pairs["gap_after_s"] < GAP_STEP_MAX_S)]
    rows = {}
    for train, test in [(2023, 2024), (2024, 2023)]:
        steps = fit_gap_steps(pairs[pairs["season"].eq(train)])
        for step in ("first", "middle"):
            held = pairs[pairs["season"].eq(test) & pairs["step"].eq(step)]
            predicted = queue_gaps(held["gap_before_s"], {"sc_gap_step": steps[step]})
            rows[f"{train} -> {test}, {step}"] = {
                "n": len(held), "mae_fitted_s": float(np.abs(predicted - held["gap_after_s"]).mean()),
                "mae_unchanged_s": float(np.abs(held["gap_before_s"] - held["gap_after_s"]).mean()),
            }
    return pd.DataFrame(rows).T


def vsc_gap_change(race):
    # gap to the leader at the start of the VSC call lap and of the restart
    # lap, for lead-lap cars that did not pit in between
    laps = add_lapped(race["laps"], race["starts"])
    rows = []
    for event in closed_events(race["events"], "vsc").itertuples():
        if event.start_lap == 1:
            continue
        before = lead_lap_order(laps, event.start_lap)
        after = lead_lap_order(laps, event.end_lap + 1)
        pitted = laps.loc[laps["LapNumber"].between(event.start_lap, event.end_lap + 1)
                          & (laps["IsPitInLap"] | laps["IsPitOutLap"]), "Driver"]
        gap_before = (before.set_index("Driver")["LapStartSeconds"] - before["LapStartSeconds"].iloc[0])
        gap_after = (after.set_index("Driver")["LapStartSeconds"] - after["LapStartSeconds"].iloc[0])
        both = gap_before.index.intersection(gap_after.index).difference(pitted)
        for driver in both:
            if gap_before[driver] > 0:
                rows.append({"season": race["season"], "round": race["round"], "driver": driver,
                             "gap_before_s": gap_before[driver], "gap_after_s": gap_after[driver]})
    return pd.DataFrame(rows)


def lapped_cars(race):
    # lapped cars at the SC call and at the restart, and the unlap message
    laps = add_lapped(race["laps"], race["starts"])
    rows = []
    for event in closed_events(race["events"], "sc").itertuples():
        def count(lap):
            on = laps[laps["LapNumber"].eq(lap)]
            return int(on["lapped"].sum())
        message = np.any((race["lapped_messages"] >= event.start_t) & (race["lapped_messages"] <= event.end_t))
        rows.append({"season": race["season"], "circuit": race["circuit"], "start_lap": event.start_lap,
                     "laps": event.laps, "lapped_at_call": count(event.start_lap),
                     "lapped_at_restart": count(event.end_lap + 1), "unlap_message": bool(message)})
    return pd.DataFrame(rows)


def laps_after(t, lap, starts):
    # leader laps from the start of `lap` to time t, in units of that lap's length
    return (t - starts[lap - 1]) / (starts[lap] - starts[lap - 1])


def drs_delays(race):
    # Racing laps without DRS: from the race start (lap 1 counts as one) and
    # from an SC restart lap, to the DRS ENABLED message, rounded to whole
    # leader laps; seconds after the VSC end. A message after the next
    # period was called belongs to that period.
    starts, drs = race["starts"], np.sort(race["drs_t"])
    events = race["events"].sort_values("start_t")
    rows = []
    first = drs[drs > starts[0]]
    if len(first) and len(starts) > 2 and (events.empty or first[0] < events["start_t"].iloc[0]):
        rows.append({"season": race["season"], "kind": "start",
                     "delay_laps": 1 + int(round(laps_after(first[0], 2, starts)))})
    next_start = np.append(events["start_t"].to_numpy()[1:], np.inf)
    for event, until in zip(events.itertuples(), next_start):
        after = drs[(drs > event.end_t) & (drs < until)]
        if event.red or event.censored or not len(after):
            continue
        row = {"season": race["season"], "kind": event.kind, "delay_s": after[0] - event.end_t}
        restart = event.end_lap + 1
        if event.kind == "sc" and restart < len(starts):
            row["delay_laps"] = int(round(laps_after(after[0], restart, starts)))
        rows.append(row)
    return pd.DataFrame(rows, columns=["season", "kind", "delay_laps", "delay_s"])


def position_swaps(laps, events_by_race):
    # pairwise order changes per car between the end of lap N-1 and lap N
    # (cars with no pit in/out on either lap), labelled by lap type
    laps = laps.sort_values(RACE_KEYS + ["driver", "lap_number"])
    rows = []
    for (season, round_), race in laps.groupby(RACE_KEYS):
        events = events_by_race.get((season, round_))
        if events is None:
            continue
        label = {}
        for event in events.itertuples():
            for lap in range(event.start_lap, event.end_lap + 1):
                label[lap] = "neutral"
            if not event.red:
                for k in (1, 2, 3):
                    label.setdefault(event.end_lap + k, f"{event.kind}_restart+{k - 1}")
        pivot = race.pivot_table(index="driver", columns="lap_number", values="position")
        pit = race.assign(p=(race["pit_in_raw"] | race["pit_out_lap"]).astype(int)).pivot_table(
            index="driver", columns="lap_number", values="p", aggfunc="max").fillna(1).astype(bool)
        for lap in pivot.columns:
            if lap < 2 or lap - 1 not in pivot.columns:
                continue
            kind = label.get(lap, "green" if lap >= 5 else "opening")
            if kind == "neutral":
                continue
            ok = pivot[lap].notna() & pivot[lap - 1].notna() & ~pit[lap] & ~pit[lap - 1]
            before, after = pivot.loc[ok, lap - 1].to_numpy(), pivot.loc[ok, lap].to_numpy()
            if len(before) < 2:
                continue
            swaps = np.sum(np.sign(before[:, None] - before[None, :]) * np.sign(after[:, None] - after[None, :]) < 0) / 2
            rows.append({"season": season, "round": round_, "lap": lap, "type": kind,
                         "cars": len(before), "swaps": swaps})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- simulator API

def load_safety_car_model(path=MODEL_PATH):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_model(model, path=MODEL_PATH):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(model, file, indent=2)


def circuit_name(model, circuit):
    # a pit-model circuit name ("Monza") or a config/circuits.json key ("monza")
    names = {name.lower(): name for name in model["circuit_effect"]["multipliers"]}
    if circuit is None or circuit.lower() in names:
        return names.get((circuit or "").lower())
    circuits_path = PROJECT_ROOT / "config" / "circuits.json"
    circuits = json.loads(circuits_path.read_text(encoding="utf-8"))
    mapped = circuits.get(circuit, {}).get("pit_model_circuit")
    return names.get((mapped or "").lower())


def circuit_sc_params(model, circuit=None):
    # model with the hazards of one circuit (times its multiplier when the
    # circuit effect is applied; an unknown circuit gets the global hazard)
    name = circuit_name(model, circuit)
    effect = model["circuit_effect"]
    multiplier = effect["multipliers"].get(name, 1.0) if effect["applied"] and name else 1.0
    hazard = {kind: {b: min(p * multiplier, MAX_HAZARD) for b, p in model["hazard"][kind].items()}
              for kind in KINDS}
    return {**model, "circuit": name, "multiplier": multiplier, "hazard": hazard}


def lap_hazards(params, total_laps):
    # per-lap call probabilities (index 0 = lap 1)
    lap = np.arange(1, total_laps + 1)
    return {kind: np.where(lap == 1, params["hazard"][kind]["lap1"], params["hazard"][kind]["later"])
            for kind in KINDS}


def sample_duration(params, kind, rng):
    duration = params["duration"][kind]
    return int(rng.choice(duration["laps"], p=np.asarray(duration["p"]) / np.sum(duration["p"])))


def sample_neutralisations(params, total_laps, rng):
    # Lap by lap from lap 1: a period is called with the lap's SC / VSC
    # hazard, lasts a sampled number of leader laps (cut at the flag) and no
    # new one can be called until its restart lap, which is at risk again.
    hazards = lap_hazards(params, total_laps)
    p_sc, p_any = hazards["sc"], hazards["sc"] + hazards["vsc"]
    u = rng.random(total_laps)
    periods, next_free = [], 1
    for index in np.flatnonzero(u < p_any):
        lap = int(index) + 1
        if lap < next_free:
            continue
        kind = "sc" if u[index] < p_sc[index] else "vsc"
        laps = min(sample_duration(params, kind, rng), total_laps - lap + 1)
        periods.append(Neutralisation(kind, lap, laps))
        next_free = lap + laps
    return periods


def lap_role(periods, lap):
    # (period, role) for a leader lap: role is "first", "middle", "last",
    # "single" (a one-lap period) or "restart" (green lap after it); None if green
    for period in periods:
        role = period_role(lap, period.start_lap, period.end_lap)
        if role is not None:
            return period, role
    return None, None


def lap_time_factor(params, kind, role):
    # median lap time on this lap of a period over the car's green-flag pace;
    # an SC is never a single lap unless the flag cuts it, so that uses "first"
    factors = params["lap_time_factor"][kind]
    return factors.get(role, factors["first"])["median"]


def pit_loss_factor(params, kind):
    return params["pit_loss_factor"][kind]


def drs_delay_laps(params, season=None):
    # green laps without DRS after an SC restart (the restart lap counts as one)
    delays = params["drs_delay_laps"]
    return int(delays.get(str(season), delays["default"]))


def queue_gaps(gaps, params):
    # SC bunching: gap to the car ahead at the end of a full SC lap before
    # the in-lap, from the gap at its start (the queue forms behind the SC).
    # The in-lap ends at the restart gaps (sample_restart_gaps).
    fit = params["sc_gap_step"]
    return fit["intercept"] + fit["slope"] * np.asarray(gaps, dtype=float)


def sample_restart_gaps(n_cars, rng, params):
    # gap (s) to the car ahead at the line on the restart lap for P2..Pn,
    # bootstrapped from the measured restarts of each position group
    groups = params["restart_gaps_s"]["groups"]
    gaps = np.empty(max(n_cars - 1, 0))
    for position in range(2, n_cars + 1):
        name = next(g for g, (low, high) in RESTART_GAP_GROUPS.items() if low <= position <= high)
        gaps[position - 2] = rng.choice(groups[name])
    return gaps


# ---------------------------------------------------------------- fitting

def fit_hazard(table, shape="lap1"):
    rates = fit_bin_rates(table, shape)
    return {kind: {label: round(rates[label][kind], 6) for label in rates} for kind in KINDS}, rates


def fit_core(races):
    # hazard and durations: everything sample_neutralisations needs
    events = event_table(races)
    hazard, _ = fit_hazard(risk_table(races))
    return {"hazard": hazard, "duration": {kind: fit_duration(closed_events(events, kind)["laps"].to_numpy())
                                           for kind in KINDS}}


def simulated_counts(params, total_laps, rng, draws=SIM_DRAWS):
    counts = np.zeros((draws, 2), dtype=int)
    for draw in range(draws):
        for period in sample_neutralisations(params, total_laps, rng):
            counts[draw, KINDS.index(period.kind)] += 1
    return counts


def race_summary(params, total_laps, rng, draws=SIM_DRAWS):
    counts = simulated_counts(params, total_laps, rng, draws)
    return {"total_laps": total_laps,
            "p_any_sc": float(np.mean(counts[:, 0] > 0)), "p_any_vsc": float(np.mean(counts[:, 1] > 0)),
            "p_any_neutralisation": float(np.mean(counts.sum(axis=1) > 0)),
            "mean_sc": float(counts[:, 0].mean()), "mean_vsc": float(counts[:, 1].mean()),
            "sc_count_distribution": {str(k): float(np.mean(np.minimum(counts[:, 0], 3) == k)) for k in range(4)}}


def observed_counts(races):
    rows = []
    for race in races:
        kinds = race["events"]["kind"]
        rows.append({"season": race["season"], "round": race["round"], "circuit": race["circuit"],
                     "total_laps": race["total_laps"], "sc": int((kinds == "sc").sum()),
                     "vsc": int((kinds == "vsc").sum())})
    return pd.DataFrame(rows)


def dispersion_check(params, races, rng, draws=SIM_DRAWS):
    # Is the spread of SC counts across races what independent lap hazards
    # imply? Each draw simulates every race once (its own length).
    sc = np.column_stack([simulated_counts(params, r["total_laps"], rng, draws)[:, 0] for r in races])
    observed = observed_counts(races)["sc"].to_numpy()
    simulated_var = sc.var(axis=1, ddof=1)
    return {"observed_var": float(observed.var(ddof=1)), "simulated_var_median": float(np.median(simulated_var)),
            "p_value_var_at_least_observed": float(np.mean(simulated_var >= observed.var(ddof=1))),
            "observed_races_2plus_sc": int(np.sum(observed >= 2)),
            "simulated_races_2plus_sc": float(np.mean(np.sum(sc >= 2, axis=1)))}


def season_calibration(races, rng, draws=SIM_DRAWS):
    # fit on one season, simulate every race of the other
    rows = []
    for season in sorted({r["season"] for r in races}):
        train = [r for r in races if r["season"] != season]
        core = fit_core(train)
        for race in (r for r in races if r["season"] == season):
            summary = race_summary(core, race["total_laps"], rng, draws)
            observed = observed_counts([race]).iloc[0]
            rows.append({"season": season, "circuit": race["circuit"],
                         "p_any_sc": summary["p_any_sc"], "p_any_vsc": summary["p_any_vsc"],
                         "mean_sc": summary["mean_sc"], "mean_vsc": summary["mean_vsc"],
                         "any_sc": observed["sc"] > 0, "any_vsc": observed["vsc"] > 0,
                         "sc": observed["sc"], "vsc": observed["vsc"]})
    return pd.DataFrame(rows)


def calibration_summary(table):
    grouped = table.groupby("season")
    summary = pd.DataFrame({
        "races": grouped.size(),
        "pred_races_with_sc": grouped["p_any_sc"].sum(), "obs_races_with_sc": grouped["any_sc"].sum(),
        "pred_sc": grouped["mean_sc"].sum(), "obs_sc": grouped["sc"].sum(),
        "pred_races_with_vsc": grouped["p_any_vsc"].sum(), "obs_races_with_vsc": grouped["any_vsc"].sum(),
        "pred_vsc": grouped["mean_vsc"].sum(), "obs_vsc": grouped["vsc"].sum(),
        "brier_any_sc": grouped.apply(lambda g: np.mean((g["p_any_sc"] - g["any_sc"]) ** 2), include_groups=False),
    })
    return summary


# held-out multinomial log-likelihood of the hazard candidates

def race_ids(table):
    return (table["season"].astype(str) + "-" + table["round"].astype(str)).to_numpy()


def held_out_hazards(train, test, shape, circuit=False, street=False):
    rates = fit_bin_rates(train, shape)
    hazards, train_hazards = base_hazards(test, shape, rates), base_hazards(train, shape, rates)
    factor = np.ones(len(test))
    if street:
        m = street_multiplier(train, train_hazards)
        factor *= np.where(test["circuit"].isin(STREET_CIRCUITS), m["street"], m["permanent"])
    if circuit:
        counts = circuit_counts(train, train_hazards)
        s, _ = choose_circuit_shrinkage(counts)
        factor *= test["circuit"].map(circuit_multipliers(counts, s)).fillna(1.0).to_numpy()
    return {kind: hazards[kind] * factor for kind in KINDS}


def per_group_loglik(table, groups, **candidate):
    scores = {}
    for group in np.unique(groups):
        train, test = table[groups != group], table[groups == group]
        scores[group] = lap_log_likelihood(test, held_out_hazards(train, test, **candidate)).sum()
    return pd.Series(scores)


HAZARD_CANDIDATES = {
    "constant": {"shape": "constant"},
    "lap1": {"shape": "lap1"},
    "lap1_phase": {"shape": "lap1_phase"},
    "lap1_restart": {"shape": "lap1_restart"},
    "lap1_restart_phase": {"shape": "lap1_restart_phase"},
    "lap1 + circuit EB": {"shape": "lap1", "circuit": True},
    "lap1 + street": {"shape": "lap1", "street": True},
    "lap1 + street + circuit EB": {"shape": "lap1", "street": True, "circuit": True},
}


def compare_hazards(table, baseline="lap1"):
    # leave-one-race-out and season-held-out log-likelihood; the race-level
    # paired difference to the baseline and its standard error
    by_race, by_season = race_ids(table), table["season"].to_numpy()
    scores = {name: (per_group_loglik(table, by_race, **c), per_group_loglik(table, by_season, **c))
              for name, c in HAZARD_CANDIDATES.items()}
    rows = {}
    for name, (race, season) in scores.items():
        diff = race - scores[baseline][0]
        in_sample = lap_log_likelihood(table, held_out_hazards(table, table, **HAZARD_CANDIDATES[name])).sum()
        rows[name] = {"in_sample": in_sample, "race_cv": race.sum(), "season_cv": season.sum(),
                      "race_cv_vs_lap1": diff.sum(), "se": diff.std() * np.sqrt(len(diff)),
                      "season_cv_vs_lap1": season.sum() - scores[baseline][1].sum()}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- measured effects


def lap_time_factor_table(ratios):
    grouped = ratios.groupby(["kind", "role"])["ratio"]
    table = pd.DataFrame({"n": grouped.size(), "median": grouped.median(),
                          "p25": grouped.quantile(0.25), "p75": grouped.quantile(0.75)})
    table["leader_median"] = ratios[ratios["leader"]].groupby(["kind", "role"])["ratio"].median()
    return table


def restart_gap_groups(gaps):
    groups = {}
    for name, (low, high) in RESTART_GAP_GROUPS.items():
        in_group = gaps[gaps["position"].between(low, high)]["gap_s"]
        groups[name] = in_group[in_group <= RESTART_GAP_MAX_S].round(3).tolist()
    return groups


def restart_gap_table(gaps):
    rows = {}
    for name, (low, high) in RESTART_GAP_GROUPS.items():
        g = gaps[gaps["position"].between(low, high)]["gap_s"]
        rows[name] = {"n": len(g), "p10": g.quantile(0.1), "p25": g.quantile(0.25), "median": g.median(),
                      "p75": g.quantile(0.75), "p90": g.quantile(0.9),
                      f"share_over_{RESTART_GAP_MAX_S:g}s": float((g > RESTART_GAP_MAX_S).mean())}
    return pd.DataFrame(rows).T


def bunching_table(bunch):
    # spread leader-P10 as a share of the spread at the SC call (k = 0)
    first = bunch[bunch["k"].eq(0)].set_index(RACE_KEYS + ["start_lap"])["spread_s"]
    share = bunch["spread_s"] / first.reindex(pd.MultiIndex.from_frame(bunch[RACE_KEYS + ["start_lap"]])).to_numpy()
    bunch = bunch.assign(spread_share=share)
    table = bunch.groupby("k").agg(events=("spread_s", "size"), median_gap_s=("median_gap_s", "median"),
                                   spread_s=("spread_s", "median"), spread_share=("spread_share", "median"))
    restart = bunch[bunch["restart"]]
    table.loc["restart"] = [len(restart), restart["median_gap_s"].median(), restart["spread_s"].median(),
                            restart["spread_share"].median()]
    return table


def pass_rate_table(swaps):
    table = swaps.groupby("type")[["swaps", "cars"]].sum()
    table["laps"] = swaps.groupby("type").size()
    table["swaps_per_car"] = table["swaps"] / table["cars"]
    table["vs_green"] = table["swaps_per_car"] / table.loc["green", "swaps_per_car"]
    return table


def pit_loss_factors(all_laps):
    # reuses the field-relative measurement of pit_decision (no second copy)
    from src.pit_decision import pit_loss_by_status
    return pit_loss_by_status(all_laps)


def red_flag_shares(events):
    sc = events[events["kind"].eq("sc")]
    lap1 = sc["start_lap"].eq(1)
    return {"lap1": round(float(sc.loc[lap1, "red"].mean()), 4), "later": round(float(sc.loc[~lap1, "red"].mean()), 4),
            "red_events": int(sc["red"].sum()), "sc_events": int(len(sc))}


# ---------------------------------------------------------------- report

def show(title, table, digits=3):
    print(f"\n### {title}\n")
    print(table.round(digits).to_string() if hasattr(table, "round") else table)


def rounded(table, digits=4):
    return {str(k): {str(c): (round(float(v), digits) if pd.notna(v) else None) for c, v in row.items()}
            for k, row in table.iterrows()}


def main():
    pd.set_option("display.width", 200)
    rng = np.random.default_rng(SEED)
    exit_if_missing([CACHE_DIR], "data/cache/openf1 is not in git: download the 2023-24 OpenF1 races once with "
                    "python -m src.pit_data (network, long first run), see README Installation.")
    all_races = load_races()
    races = dry_races(all_races)
    wet = [f"{r['circuit']} {r['season']}" for r in all_races if r["wet_race"]]
    print(f"Races: {len(all_races)} cached, {len(races)} dry used; wet left out: {', '.join(wet)}")
    truncated = [f"{r['circuit']} {r['season']}" for r in races if not r["has_chequered"]]
    print(f"Race control without a chequered flag (checked on lap times instead): {truncated}")

    events = event_table(races)
    show("Neutralisations (leader laps)", events.drop(columns=["start_t", "end_t", "total_laps"]))
    table = risk_table(races)
    print(f"\nAt-risk laps: {len(table)}; calls: {table['outcome'].value_counts().to_dict()}")

    comparison = compare_hazards(table)
    show("Hazard candidates: held-out log-likelihood (race CV = leave one race out)", comparison, 2)
    hazard, rates = fit_hazard(table)
    show("Chosen hazard: lap 1 + one later rate (Jeffreys posterior means)", pd.DataFrame(rates).T, 5)

    base = base_hazards(table, "lap1", rates)
    counts = circuit_counts(table, base)
    s, s_scores = choose_circuit_shrinkage(counts)
    multipliers = circuit_multipliers(counts, s)
    show(f"Circuit multipliers, gamma prior strength s = {s} (NB marginal log-lik by s: "
         f"{ {k: round(v, 2) for k, v in s_scores.items()} })",
         counts.assign(multiplier=multipliers), 3)
    street = street_multiplier(table, base)
    print(f"Street-circuit multipliers (diagnostic): {street}")

    durations = {kind: fit_duration(closed_events(events, kind)["laps"].to_numpy()) for kind in KINDS}
    for kind in KINDS:
        print(f"\n{kind.upper()} duration (laps covered, call lap included): {durations[kind]}")
    upgraded = int(events["upgraded"].sum())
    vsc_calls = int(events["kind"].eq("vsc").sum() + upgraded)
    print(f"VSC turned into SC: {upgraded} of {vsc_calls} VSC calls")
    red = red_flag_shares(events)
    print(f"Red flags (folded into SC): {red}")

    core = {"hazard": hazard, "duration": durations}
    observed = observed_counts(races)
    implied = race_summary(core, int(np.median(observed["total_laps"])), rng)
    print(f"\nImplied per race ({implied['total_laps']} laps): {implied}")
    print(f"Observed: races with SC {np.mean(observed['sc'] > 0):.3f}, with VSC {np.mean(observed['vsc'] > 0):.3f}, "
          f"mean SC {observed['sc'].mean():.3f} (var {observed['sc'].var():.3f}), mean VSC {observed['vsc'].mean():.3f}, "
          f"SC count distribution {observed['sc'].clip(upper=3).value_counts(normalize=True).sort_index().round(3).to_dict()}")
    monza = race_summary(core, 53, rng)
    monza_eb = race_summary({"hazard": {k: {b: p * multipliers["Monza"] for b, p in hazard[k].items()} for k in KINDS},
                             "duration": durations}, 53, rng)
    print(f"Monza (53 laps), global hazard: {monza}")
    print(f"Monza with its EB multiplier {multipliers['Monza']:.3f} (not applied): {monza_eb}")
    dispersion = dispersion_check(core, races, rng)
    print(f"SC count dispersion across races: {dispersion}")
    calibration = season_calibration(races, rng)
    calibration_table = calibration_summary(calibration)
    show("Season-held-out calibration (fit on the other season)", calibration_table, 3)

    ratios = concat([neutral_lap_ratios(r) for r in races])
    factors = lap_time_factor_table(ratios)
    show("Lap time / the car's own green-flag pace", factors, 3)

    gaps = concat([restart_gaps(r) for r in races])
    show("Gap to the car ahead at the line on the SC restart lap (s)", restart_gap_table(gaps), 3)
    bunch = bunching_table(concat([bunching(r) for r in races]))
    show("Bunching: top 10 at the start of each lap from the SC call (k = 0)", bunch, 3)
    pairs = concat([sc_gap_pairs(r) for r in races])
    gap_steps = fit_gap_steps(pairs)
    print(f"\nSC gap steps, gap after = intercept + slope x gap before (lead-lap cars): {gap_steps}")
    gap_check = gap_step_check(pairs)
    show("SC gap steps, season held out (mean absolute error, s)", gap_check, 3)
    vsc_gaps = concat([vsc_gap_change(r) for r in races])
    vsc_ratio = float((vsc_gaps["gap_after_s"] / vsc_gaps["gap_before_s"]).median())
    vsc_change = float((vsc_gaps["gap_after_s"] - vsc_gaps["gap_before_s"]).median())
    vsc_abs = float((vsc_gaps["gap_after_s"] - vsc_gaps["gap_before_s"]).abs().median())
    print(f"\nVSC: gap to the leader after / before, median {vsc_ratio:.3f} (n = {len(vsc_gaps)}), "
          f"median change {vsc_change:+.2f} s, median |change| {vsc_abs:.2f} s")
    lapped = concat([lapped_cars(r) for r in races])
    show("Lapped cars at SC call and restart", lapped)

    drs = concat([drs_delays(r) for r in races])
    show("DRS: laps without DRS after the start / an SC restart, by season",
         drs.dropna(subset=["delay_laps"]).groupby(["kind", "season"])["delay_laps"].value_counts().unstack(fill_value=0))
    print(f"VSC: DRS enabled a median {drs.loc[drs['kind'].eq('vsc'), 'delay_s'].median():.0f} s after VSC ENDING")

    all_laps = pd.read_csv(LAPS_PATH)
    passes = pass_rate_table(position_swaps(all_laps, {(r["season"], r["round"]): r["events"] for r in races}))
    show("Position swaps per car and lap (no pit in/out on the lap or the one before)", passes, 4)
    pit_loss = pit_loss_factors(all_laps)
    show("Pit loss by track status (pit_decision.pit_loss_by_status)", pit_loss, 3)

    drs_modes = drs.dropna(subset=["delay_laps"]).query("kind == 'sc'").groupby("season")["delay_laps"].agg(
        lambda d: int(d.mode().iloc[0]))
    model = {
        "description": "SC/VSC calls per leader lap (lap 1 vs later), durations in leader laps, lap-time and "
                       "pit-loss factors, restart gaps and DRS delay, fitted on the dry 2023-2024 races",
        "laps_convention": "A period called during leader lap start_lap and ending (SC IN THIS LAP / VSC ENDING) "
                           "during end_lap covers laps = end_lap - start_lap + 1 leader laps; start_lap is only "
                           "partly neutralised and end_lap + 1 is the green restart lap. A new period can be "
                           "called from the restart lap on.",
        "hazard": hazard,
        "hazard_counts": {label: {k: v for k, v in r.items() if k not in KINDS} for label, r in rates.items()},
        "circuit_effect": {
            "applied": False,
            "reason": "partial pooling (gamma-Poisson empirical Bayes) is not better out of sample than one "
                      "global hazard (race CV and season CV within noise), so the multipliers are diagnostic",
            "prior_strength": s, "multipliers": {c: round(float(m), 4) for c, m in multipliers.items()},
            "street_multiplier": {k: round(v, 4) for k, v in street.items()},
        },
        "duration": durations,
        "vsc_to_sc": {"upgraded": upgraded, "vsc_calls": vsc_calls,
                      "probability": round(upgraded / vsc_calls, 4),
                      "note": "counted as an SC called on the VSC lap; no separate VSC phase is sampled"},
        "red_flag": {**red, "modelled_as": "sc",
                     "note": "a red flag is an SC-class incident: it is in the SC hazard and sampled as an SC; "
                             "the free tyre change and standing restart are not modelled"},
        "lap_time_factor": {kind: {role: {"median": round(float(r["median"]), 4), "p25": round(float(r["p25"]), 4),
                                          "p75": round(float(r["p75"]), 4), "n": int(r["n"])}
                                   for (k, role), r in factors.iterrows() if k == kind} for kind in KINDS},
        "pit_loss_factor": {kind: round(float(pit_loss.loc[kind, "ratio_to_green"]), 3) for kind in KINDS},
        "restart_gaps_s": {"groups": restart_gap_groups(gaps), "max_gap_s": RESTART_GAP_MAX_S,
                           "summary": rounded(restart_gap_table(gaps), 3)},
        "bunching": rounded(bunch, 3),
        "sc_gap_step": {**gap_steps["middle"],
                        "note": "gap to the car ahead at the end of each full SC lap before the in-lap = intercept "
                                "+ slope x gap at its start (lead-lap cars); the in-lap ends at restart_gaps_s; "
                                "the call lap keeps its gaps (a fitted call-lap step was not better than unchanged "
                                "gaps with a season held out)",
                        "call_lap_step_not_applied": gap_steps["first"],
                        "season_check": rounded(gap_check, 3)},
        "vsc_gap_ratio": round(vsc_ratio, 4),
        "drs_delay_laps": {**{str(k): v for k, v in drs_modes.items()}, "default": int(drs_modes.iloc[-1])},
        "restart_pass_rate_vs_green": {k: round(float(v), 3) for k, v in passes["vs_green"].items()},
        "lapped_cars_rule": "lapped cars unlap behind the SC before the restart (0 lapped cars at any restart); "
                            "the simulator should move them to the back of the lead lap at the restart",
        "per_race": implied,
        "monza": {"global": monza, "with_eb_multiplier": monza_eb},
        "validation": {
            "hazard_candidates": rounded(comparison, 3),
            "season_calibration": rounded(calibration_table, 3),
            "sc_count_dispersion": {k: round(v, 4) for k, v in dispersion.items()},
            "selection": "a term is kept when its leave-one-race-out gain is above about 2 standard errors of "
                         "the paired race-level difference and the season-held-out score agrees",
        },
        "data": {"source": "OpenF1 race_control + laps (data/cache/openf1), data/processed/pit_laps_2023_2024.csv.gz",
                 "races": len(races), "excluded_wet": wet, "at_risk_laps": int(len(table))},
    }
    save_model(model)
    print(f"\nSaved {MODEL_PATH}")


if __name__ == "__main__":
    main()
