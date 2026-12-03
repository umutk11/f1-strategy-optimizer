import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.circuit_features import load_circuit_features
from src.driver_profiles import battle_ratings, load_driver_profiles
from src.models import (
    FINISHED,
    OUTPUTS_DIR,
    PROCESSED_LAPS_PATH,
    RESULTS_PATH,
    RETIRED,
    RUNNING,
    SNAPSHOT_COLUMNS,
    RaceState,
    apply_pit_stop,
    complete_lap,
    create_cars,
    format_gap,
    record_rejoins,
    replay_race,
    timing_snapshot,
    update_timing,
)
from src.overtake_data import BATTLES_PATH
from src.overtake_model import (
    FOLLOW_GAP_QUANTILES_S,
    MAX_ATTACK_GAP_S,
    PASS_GAP_QUANTILES_S,
    circuit_follow_params,
    drs_available,
    follow_loss,
    follow_weight,
    load_overtake_model,
    overtake_probability,
    sample_gap,
)
from src.pace_model import PaceModel, add_gap_ahead, fit_pace_model, load_circuit, predict_lap_time, select_clean_laps
from src.pace_variability import PaceDeviation, circuit_params, driver_scale, load_params, sample_pace_deviation
from src.pit_data import FUEL_EFFECT_RACE_S, PACE_WINDOW_LAPS
from src.pit_decision import (
    choose_compound,
    decide_pit,
    load_model,
    sample_race_life_factor,
    target_laps,
    with_max_stint_limits,
)
from src.pit_model import sample_pit_loss, split_pit_loss
from src.strategy import as_stints, pit_laps, strategy_from_pit_log, validate_strategy


SEED = 0
VALIDATION_RACES = 200
# passes are also reported for laps before this one (about the first stint)
EARLY_PASS_LAPS = 20
# early battles within this gap with an attacker this much faster per lap
CLOSE_BATTLE_S = 1.0
FAST_ATTACKER_S = 0.3
FAST_ATTACKER_LABEL = f"early battles within {CLOSE_BATTLE_S} s, attacker > {FAST_ATTACKER_S} s/lap faster %"
# laps per race that the official top 6 start within CLOSE_BATTLE_S of the car ahead
FRONT_POSITIONS = 6
FRONT_CLOSE_LABEL = f"official top {FRONT_POSITIONS}: laps within {CLOSE_BATTLE_S} s of the car ahead"
OVERTAKE_LOG_COLUMNS = ["lap", "attacker", "defender", "gap", "pace_advantage", "drs", "probability", "success"]


@dataclass
class StartModel:
    # lap 1 from the grid: predicted lap + loss_s + grid_slot_s per slot + Normal(0, noise_std)
    loss_s: float
    grid_slot_s: float
    noise_std: float


@dataclass
class RaceSetup:
    circuit: dict
    pace_model: PaceModel
    # clean-air pace deviation process (pace_variability.circuit_params)
    pace_components: dict
    # mean tyre life of the race's clean laps, to centre the deviation
    mean_tyre_life: float
    start_model: StartModel
    # pit decision model with the circuit's max-stint limits applied
    pit_model: dict
    # Abbreviation, TeamName, GridPosition (0 = pit-lane start)
    grid: pd.DataFrame
    start_compounds: dict
    # laps already on the starting set (FastF1 TyreLife on lap 1 minus 1)
    start_tyre_age: dict
    overtake_model: dict = field(default_factory=load_overtake_model)
    driver_profiles: dict = field(default_factory=load_driver_profiles)
    # circuit covariates of the circuit-aware follow model (config/circuit_features.json)
    circuit_features: dict = field(default_factory=load_circuit_features)
    # driver -> factor on every std of pace_components (missing = 1)
    driver_scale: dict = field(default_factory=dict)


@dataclass
class SimulatedRace:
    race: RaceState
    snapshots: pd.DataFrame
    pit_log: pd.DataFrame
    overtake_log: pd.DataFrame
    # driver -> list of Stint, for classified cars
    strategies: dict
    # driver -> rule violations, only for invalid strategies
    invalid: dict


def fit_start_model(first_laps, pace_model, grid_slot):
    # Lap 1 is timed from the start for every car, so its time holds the
    # standing start, the grid stagger and the first-lap bunching. Regress the
    # excess over the predicted lap on the grid slot.
    first_laps = first_laps[first_laps["Driver"].isin(grid_slot)]
    excess = first_laps["LapTimeSeconds"].to_numpy() - np.array([
        predict_lap_time(pace_model, driver, compound, tyre_life, 1)
        for driver, compound, tyre_life in zip(
            first_laps["Driver"], first_laps["Compound"], first_laps["TyreLife"]
        )
    ])
    slots = first_laps["Driver"].map(grid_slot).to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(slots)), slots])
    (loss, per_slot), *_ = np.linalg.lstsq(design, excess, rcond=None)
    residuals = excess - design @ [loss, per_slot]
    return StartModel(float(loss), float(per_slot), float(np.std(residuals, ddof=2)))


def restrict_compound_choice(model, compounds):
    # The pooled compound table can pick a compound the race's pace model has
    # no data for (Soft at Monza 2024); give those a weight of zero.
    choice = {
        current: {
            bucket: {c: (n if c in compounds else 0) for c, n in counts.items()}
            for bucket, counts in buckets.items()
        }
        for current, buckets in model["compound_choice"].items()
    }
    return {**model, "compound_choice": choice}


def build_setup(circuit_key="monza", laps=None, results=None):
    circuit = load_circuit(circuit_key)
    laps = add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH) if laps is None else laps)
    results = pd.read_csv(RESULTS_PATH) if results is None else results

    clean = select_clean_laps(laps)
    pace_model = fit_pace_model(clean, circuit)
    variability = load_params()

    # a driver without clean laps (TSU, out on lap 7) has no pace to simulate
    grid = results[results["Abbreviation"].isin(pace_model.driver_base_pace)]
    grid = grid[["Abbreviation", "TeamName", "GridPosition"]].reset_index(drop=True)
    first_laps = laps[laps["LapNumber"] == 1]
    start_compounds = first_laps.set_index("Driver")["Compound"].to_dict()
    start_tyre_age = (first_laps.set_index("Driver")["TyreLife"] - 1).astype(int).to_dict()
    grid_slot = {
        car.driver: car.position - 1
        for car in create_cars(grid, start_compounds)
    }

    pit_model = with_max_stint_limits(load_model(), circuit["pit_model_circuit"])
    pit_model = restrict_compound_choice(pit_model, pace_model.compound_offset)
    return RaceSetup(
        circuit=circuit,
        pace_model=pace_model,
        pace_components=circuit_params(variability, circuit["pit_model_circuit"]),
        mean_tyre_life=float(clean["TyreLife"].mean()),
        start_model=fit_start_model(first_laps, pace_model, grid_slot),
        pit_model=pit_model,
        grid=grid,
        start_compounds={d: start_compounds[d] for d in grid["Abbreviation"]},
        start_tyre_age={d: start_tyre_age[d] for d in grid["Abbreviation"]},
        driver_scale={d: driver_scale(variability, d) for d in grid["Abbreviation"]},
    )


# ---------------------------------------------------------------- one lap

def start_of_lap_order(race):
    # Order, neighbours and gaps as the lap starts, like the pit dataset: cars
    # on the same lap number in classification order. Lap 1 starts from the
    # grid, so it has no gaps (the dataset masks them too).
    running = [car for car in race.cars if car.status == RUNNING]
    order = {}
    for index, car in enumerate(running):
        ahead = running[index - 1] if index > 0 and car.lap > 0 else None
        behind = running[index + 1] if index + 1 < len(running) and car.lap > 0 else None
        order[car.driver] = {
            "position": car.position,
            "ahead": ahead.driver if ahead else None,
            "behind": behind.driver if behind else None,
            "gap_ahead": car.interval_to_ahead if ahead else None,
            "gap_behind": behind.interval_to_ahead if behind else np.nan,
        }
    return order


def raw_lap_time(setup, car, lap_number, deviation, grid_slot, rng):
    # clean-air lap; traffic is added by resolve_traffic
    compound, tyre_life = car.compound, car.tyre_age + 1
    if car.pending_stop:
        # out-lap: the measured pit loss is relative to staying out on the old
        # set, so the base lap is the old set one lap older
        compound = car.pending_stop["old_compound"]
        tyre_life = car.pending_stop["old_tyre_age"] + 1
    pace = predict_lap_time(setup.pace_model, car.driver, compound, tyre_life, lap_number)
    if lap_number == 1:
        start = setup.start_model
        return pace + start.loss_s + start.grid_slot_s * grid_slot + rng.normal(0.0, start.noise_std)
    return pace + deviation.at(lap_number, tyre_life)


def centred_deviation(deviation, mean_tyre_life):
    # The pace model is fitted on this race, so its driver term already holds
    # the driver's mean deviation over the race (as the per-race fit behind
    # the battle data's pace advantage does). Only the deviation around that
    # mean is drawn; a new race mean would count the race-level spread twice.
    form = deviation.noise.mean() + deviation.degradation_slope * mean_tyre_life
    return PaceDeviation(noise=deviation.noise - form, degradation_slope=deviation.degradation_slope)


def expected_lap_time(setup, car, lap_number):
    # noise-free clean-air lap, like the per-race clean-air fit behind the
    # battle data's pace advantage
    return predict_lap_time(setup.pace_model, car.driver, car.compound, car.tyre_age + 1, lap_number)


def battle_probability(setup, attacker, defender, gap, pace_advantage, lap_number, defender_gap=None):
    # defender_gap: the defender's own gap to the car ahead of it (None if
    # it leads its lap); within DRS range the two cars are a DRS train
    attacker_rating, defender_rating = battle_ratings(setup.driver_profiles, attacker.driver, defender.driver)
    # Phase 7 hook: racing laps since the start or the last restart
    season = setup.circuit.get("season", 2024)
    drs = bool(drs_available(gap, lap_number, season))
    defender_drs = defender_gap is not None and bool(drs_available(defender_gap, lap_number, season))
    probability = overtake_probability({
        "gap_s": gap,
        "pace_advantage_s": pace_advantage,
        "tyre_age_diff": defender.tyre_age - attacker.tyre_age,
        "drs_available": drs,
        "defender_drs_available": defender_drs,
        "circuit_overtake_factor": setup.circuit.get("overtake_factor", 1.0),
        "attacker_rating": attacker_rating,
        "defender_rating": defender_rating,
    }, setup.overtake_model)
    return probability, drs


def relative_lap_rank(setup, attacker, defender, lap_noise, rng):
    # Where the attacker's lap noise minus the defender's sits in its normal
    # distribution: near 0 on the attacker's relatively best laps. Uniform on
    # (0, 1), so a pass when it is below the pass probability keeps the
    # model's pass rate while passes fall on the laps where the attacker is
    # relatively quick (in the data the passed defender lost 1.1 s on the
    # lap, the held one 0.1 s). Without lap noise it is a plain draw.
    lap_std = setup.pace_components.get("lap_std", 0.0)
    std = lap_std * math.hypot(setup.driver_scale.get(attacker.driver, 1.0), setup.driver_scale.get(defender.driver, 1.0))
    if std == 0:
        return rng.random()
    relative = lap_noise[attacker.driver] - lap_noise[defender.driver]
    return 0.5 * (1 + math.erf(relative / (std * math.sqrt(2))))


def behind(end_time, ahead_time, gap_quantiles, rng):
    # A car may not cross the line closer behind than the smallest measured
    # gap; one that would is placed at a gap drawn from the measured ones,
    # so held-up cars neither pile up at a single gap nor lose extra time
    # when they were not going to be alongside anyway.
    if end_time >= ahead_time + gap_quantiles[0]:
        return end_time
    return ahead_time + sample_gap(gap_quantiles, rng)


def resolve_traffic(setup, race, lap_times, rng):
    # Turns clean-air lap times into final ones. Cars on the same lap are
    # taken front to back in road order at the start of the lap; each one
    # fights the car directly ahead (the defender).
    #   pass (relative_lap_rank < overtake_probability): the attacker gains
    #     at most one place and loses only dirty air; the defender crosses
    #     the line behind it.
    #   no pass: the attacker's lap follows the defender's final lap
    #     (follow_loss, measured given the defender's own loss), so a train
    #     moves with its leader on slow and on fast laps. Its own lap noise
    #     keeps the share the follow fit leaves unexplained. It then crosses
    #     the line behind every car that was ahead of it.
    # Only same-lap cars fight, so a lapped car neither defends nor holds a
    # leader up (blue flags). A car on its out-lap is in the pit lane at the
    # line, so it neither fights nor holds anyone up; the pit loss already
    # holds out-lap traffic. In-laps fight, since the stop is decided at the
    # end of the lap. Lap 1 is covered by the start model.
    lap = race.current_lap
    running = [car for car in race.cars if car.status == RUNNING]
    final = dict(lap_times)
    for car in running:
        car.traffic_penalty = 0.0
    if lap == 1:
        return final
    circuit = setup.circuit
    follow = circuit_follow_params(setup.overtake_model["follow"], circuit["pit_model_circuit"],
                                   circuit.get("season", 2024), setup.circuit_features)

    by_lap = {}
    for car in running:
        if car.pending_stop is None:
            by_lap.setdefault(car.lap, []).append(car)
    for cars in by_lap.values():
        cars.sort(key=lambda car: car.total_time)
        end = {car.driver: car.total_time + lap_times[car.driver] for car in cars}
        expected = {car.driver: expected_lap_time(setup, car, lap) for car in cars}
        lap_noise = {car.driver: lap_times[car.driver] - expected[car.driver] for car in cars}
        # latest line crossing among the cars ahead of the defender
        ceiling = -np.inf
        for index, (defender, attacker) in enumerate(zip(cars, cars[1:])):
            gap = attacker.total_time - defender.total_time
            defender_gap = defender.total_time - cars[index - 1].total_time if index > 0 else None
            pace_advantage = expected[defender.driver] - expected[attacker.driver]
            probability, drs = 0.0, False
            if gap <= MAX_ATTACK_GAP_S:
                probability, drs = battle_probability(setup, attacker, defender, gap, pace_advantage, lap,
                                                      defender_gap)
            passed = probability > 0 and relative_lap_rank(setup, attacker, defender, lap_noise, rng) < probability
            if passed:
                end[attacker.driver] += follow_loss(gap, 0.0, 0.0, follow)
                end[attacker.driver] = behind(end[attacker.driver], ceiling, FOLLOW_GAP_QUANTILES_S, rng)
                end[defender.driver] = behind(end[defender.driver], end[attacker.driver], PASS_GAP_QUANTILES_S, rng)
            else:
                defender_loss = end[defender.driver] - defender.total_time - expected[defender.driver]
                weight = follow_weight(gap, follow)
                lap_time = (expected[attacker.driver] + follow_loss(gap, pace_advantage, defender_loss, follow)
                            + math.sqrt(1 - weight**2) * lap_noise[attacker.driver])
                end[attacker.driver] = behind(attacker.total_time + lap_time, max(ceiling, end[defender.driver]),
                                              FOLLOW_GAP_QUANTILES_S, rng)
            ceiling = max(ceiling, end[defender.driver])
            if probability > 0:
                race.overtake_log.append({
                    "lap": lap, "attacker": attacker.driver, "defender": defender.driver,
                    "gap": round(gap, 3), "pace_advantage": round(pace_advantage, 3), "drs": drs,
                    "probability": round(probability, 4), "success": passed,
                })
        for car in cars:
            final[car.driver] = end[car.driver] - car.total_time
            car.traffic_penalty = final[car.driver] - lap_times[car.driver]
    return final


def pace_drop(stint_times):
    # as pit_data.add_pace_drop: rolling mean of the last clean laps minus its
    # best value so far in the stint, using laps before the current one
    if len(stint_times) < PACE_WINDOW_LAPS:
        return np.nan
    recent = np.convolve(stint_times, np.ones(PACE_WINDOW_LAPS) / PACE_WINDOW_LAPS, mode="valid")
    return recent[-1] - recent.min()


def flag_lap(race, car):
    # A lapped car takes the flag a lap early, as in the dataset. The finish
    # rule in simulate_race only ends a race one lap early, so a car more than
    # one lap down is treated as one lap down here too.
    return race.total_laps - min(car.laps_down, 1)


def pit_features(setup, race, cars, history, pitted, used, stint_times, life_factor=1.0):
    # life_factor: this race's tyre life (pit_decision.sample_race_life_factor)
    lap = race.current_lap
    starts = history[lap]
    last, before_last = pitted.get(lap - 1, set()), pitted.get(lap - 2, set())
    previous, earlier = history.get(lap - 1, {}), history.get(lap - 2, {})
    circuit = setup.circuit
    total_laps = np.array([flag_lap(race, car) for car in cars])

    def rival_pitted(order, side, stops):
        return np.array([order.get(car.driver, {}).get(side) in stops for car in cars])

    return {
        "compound": np.array([car.compound for car in cars], dtype=object),
        "tyre_life": np.array([car.tyre_age for car in cars], dtype=float),
        "target_laps": np.array([
            target_laps(setup.pit_model["target_stint_laps"], circuit["pit_model_circuit"], car.compound)
            for car in cars
        ]) * life_factor,
        "laps_remaining": total_laps - lap,
        "total_laps": total_laps,
        "race_laps_remaining": race.total_laps - lap,
        # Phase 7 hook: SC/VSC status and laps under it
        "track_status": race.track_status.lower(),
        "neutral_lap_count": 0,
        "behind_pitted_lag1": rival_pitted(previous, "behind", last),
        "ahead_pitted_lag1": rival_pitted(previous, "ahead", last),
        "behind_pitted_lag2": rival_pitted(earlier, "behind", before_last),
        "ahead_pitted_lag2": rival_pitted(earlier, "ahead", before_last),
        "teammate_pitted_last_lap": np.array([
            any(other.team == car.team and other.driver in last for other in race.cars if other is not car)
            for car in cars
        ]),
        "gap_behind": np.array([starts[car.driver]["gap_behind"] for car in cars], dtype=float),
        "pit_loss_s": circuit["pit_loss_s"],
        "position": np.array([starts[car.driver]["position"] for car in cars]),
        "dry_compounds_used": np.array([len(used[car.driver]) for car in cars]),
        "stops_so_far": np.array([car.pit_stops for car in cars]),
        "pace_drop_s": np.array([pace_drop(stint_times[car.driver]) for car in cars], dtype=float),
    }


def choose_stops(setup, race, history, pitted, used, stint_times, forced, rng, life_factor=1.0):
    # {driver: (new compound, new tyre age)} for cars pitting at the end of this lap
    lap = race.current_lap
    running = [car for car in race.cars if car.status == RUNNING]
    stops = {}
    for car in running:
        if car.driver in forced and car.pit_in:
            stint = forced[car.driver][car.pit_stops + 1]
            stops[car.driver] = (stint.compound, stint.start_age)

    deciding = [car for car in running if car.driver not in forced]
    if not deciding or lap >= race.total_laps:
        return stops
    features = pit_features(setup, race, deciding, history, pitted, used, stint_times, life_factor)
    for car, pit in zip(deciding, np.atleast_1d(decide_pit(features, setup.pit_model, rng))):
        if pit:
            laps_remaining = flag_lap(race, car) - lap
            compound = choose_compound(car.compound, laps_remaining, len(used[car.driver]), setup.pit_model, rng)
            stops[car.driver] = (compound, 0)
    return stops


# ---------------------------------------------------------------- race

def simulate_race(setup, rng, forced_strategies=None, retirements=None, scenario_id="sim"):
    # forced_strategies: {driver: [Stint, ...]} run as given (pit laps and
    # compounds); everyone else uses the pit decision model.
    # retirements: {driver: lap} retires the car at the end of that lap.
    forced = {d: as_stints(s) for d, s in (forced_strategies or {}).items()}
    retirements = retirements or {}
    start_compounds = {**setup.start_compounds, **{d: s[0].compound for d, s in forced.items()}}
    start_tyre_age = {**setup.start_tyre_age, **{d: s[0].start_age for d, s in forced.items()}}
    cars = create_cars(setup.grid, start_compounds, start_tyre_age)
    for car in cars:
        if car.driver in forced:
            car.pit_laps = pit_laps(forced[car.driver])

    circuit = setup.circuit
    race = RaceState(circuit_name=circuit["circuit_name"], total_laps=circuit["total_laps"], cars=cars)
    total = race.total_laps
    grid_slot = {car.driver: car.position - 1 for car in cars}
    deviation = {
        car.driver: centred_deviation(
            sample_pace_deviation(setup.pace_components, total, rng, setup.driver_scale.get(car.driver, 1.0)),
            setup.mean_tyre_life,
        )
        for car in cars
    }
    # pass draws get their own stream, so a change in the number of battles
    # does not shift the start and pit-stop draws
    traffic_rng = np.random.default_rng(rng.integers(2**63))
    # the race's tyre life for model-driven cars; a race of forced strategies
    # draws nothing, so its other draws match runs without the pit model
    life_factor = sample_race_life_factor(setup.pit_model, rng) if len(forced) < len(cars) else 1.0
    used = {car.driver: {car.compound} for car in cars}
    # fuel-corrected clean lap times of the current stint, for the pace drop
    stint_times = {car.driver: [] for car in cars}
    history, pitted, snapshots = {}, {}, []

    for lap_number in range(1, total + 1):
        race.current_lap = lap_number
        history[lap_number] = start_of_lap_order(race)
        running = [car for car in race.cars if car.status == RUNNING]
        lap_times = resolve_traffic(setup, race, {
            car.driver: raw_lap_time(setup, car, lap_number, deviation[car.driver], grid_slot[car.driver], rng)
            for car in running
        }, traffic_rng)

        # the race ends when the leader takes the flag; a lapped car whose
        # last crossing came after that has already finished, a lap down
        finish_time = min(
            (car.total_time + car.out_lap_loss + lap_times[car.driver] for car in running),
            default=np.inf,
        ) if lap_number == total else np.inf
        for car in running:
            if car.total_time >= finish_time:
                car.status = FINISHED
                car.pit_in = car.pit_out = False
                if car.pending_stop:
                    # a lapped car that pitted on its last lap took the flag
                    # in the pit lane: the stop was never made
                    car.compound, car.tyre_age = car.pending_stop["old_compound"], car.pending_stop["old_tyre_age"]
                    car.pit_stops -= 1
                    car.pending_stop = None
                continue
            was_out_lap = car.pending_stop is not None
            complete_lap(car, lap_times[car.driver])
            if lap_number > 1 and not was_out_lap:
                fuel = FUEL_EFFECT_RACE_S * (total - lap_number + 1) / total
                stint_times[car.driver].append(lap_times[car.driver] - fuel)
            if retirements.get(car.driver) == lap_number:
                car.status = RETIRED
            elif lap_number == total:
                car.status = FINISHED
        update_timing(race)
        # log out-laps before this lap's stops, so a car pitting again at the
        # end of its out-lap keeps both stops
        record_rejoins(race)

        stops = choose_stops(setup, race, history, pitted, used, stint_times, forced, rng, life_factor)
        by_driver = {car.driver: car for car in race.cars}
        for driver, (compound, tyre_age) in stops.items():
            in_lap_loss, out_lap_loss = split_pit_loss(circuit, sample_pit_loss(circuit, rng))
            apply_pit_stop(by_driver[driver], compound, in_lap_loss, out_lap_loss, tyre_age)
            used[driver].add(compound)
            stint_times[driver] = []
        pitted[lap_number] = set(stops)

        update_timing(race)
        snapshots.extend(timing_snapshot(race, scenario_id))

    max_stint = setup.pit_model["constraints"]["max_stint_laps"]
    strategies, invalid = {}, {}
    for car in race.cars:
        if car.status != FINISHED:
            continue
        strategy = strategy_from_pit_log(
            car.driver, start_compounds[car.driver], car.lap, race.pit_log, start_tyre_age[car.driver]
        )
        strategies[car.driver] = strategy
        problems = validate_strategy(strategy, car.lap, max_stint)
        if problems:
            invalid[car.driver] = problems

    return SimulatedRace(
        race=race,
        snapshots=pd.DataFrame(snapshots, columns=SNAPSHOT_COLUMNS),
        pit_log=pd.DataFrame(race.pit_log),
        overtake_log=pd.DataFrame(race.overtake_log, columns=OVERTAKE_LOG_COLUMNS),
        strategies=strategies,
        invalid=invalid,
    )


# ---------------------------------------------------------------- validation

def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def race_summary(race, official):
    # official: driver -> official finishing position (classified cars)
    classified = [car for car in race.cars if car.status == FINISHED]
    finish = {car.driver: car.position for car in classified}
    drivers = [d for d in finish if d in official]
    p10 = classified[9] if len(classified) >= 10 else None
    return {
        "winner": classified[0].driver,
        "winner_time": classified[0].total_time,
        "p10_gap": p10.gap_to_leader if p10 and p10.laps_down == 0 else np.nan,
        "spearman": spearman([finish[d] for d in drivers], [official[d] for d in drivers]),
        "position_mae": float(np.mean([abs(finish[d] - official[d]) for d in drivers])),
    }


def lead_lap_times(race):
    return {car.driver: car.total_time for car in race.cars if car.status == FINISHED and car.laps_down == 0}


def stop_stats(stop_counts, first_stop_laps):
    counts = pd.Series(stop_counts).clip(upper=3)
    first = pd.Series(first_stop_laps, dtype=float)
    return {
        "1 stop %": 100 * counts.eq(1).mean(),
        "2 stops %": 100 * counts.eq(2).mean(),
        "3+ stops %": 100 * counts.eq(3).mean(),
        "mean stops": float(pd.Series(stop_counts).mean()),
        "first stop lap p25": first.quantile(0.25),
        "first stop lap median": first.median(),
        "first stop lap p75": first.quantile(0.75),
    }


def fast_attacker_share(lap, gap, pace_advantage):
    # % of battles before EARLY_PASS_LAPS within CLOSE_BATTLE_S where the
    # attacker is more than FAST_ATTACKER_S per lap faster
    early = (lap < EARLY_PASS_LAPS) & (gap <= CLOSE_BATTLE_S)
    return 100 * float((pace_advantage[early] > FAST_ATTACKER_S).mean())


def front_close_laps(attackers, gap, front):
    return int(((gap < CLOSE_BATTLE_S) & attackers.isin(front)).sum())


def real_passes(circuit, front=()):
    # passes at the line in the battle dataset (both cars racing): all, and
    # before EARLY_PASS_LAPS; the early fast-attacker share; and the laps the
    # front drivers start within CLOSE_BATTLE_S of the car ahead
    battles = pd.read_csv(BATTLES_PATH, usecols=["season", "circuit", "lap_number", "driver", "gap_s",
                                                 "pace_advantage_s", "passed"])
    race = battles[battles["circuit"].eq(circuit["pit_model_circuit"]) & battles["season"].eq(circuit["season"])]
    early = race["lap_number"] < EARLY_PASS_LAPS
    share = fast_attacker_share(race["lap_number"], race["gap_s"], race["pace_advantage_s"])
    close = front_close_laps(race["driver"], race["gap_s"], front)
    return int(race["passed"].sum()), int(race.loc[early, "passed"].sum()), share, close


def real_reference(laps, results, circuit, drivers):
    # the real race through the same timing code (lap times, no penalties)
    race, _ = replay_race(laps, results, circuit["circuit_name"], circuit["total_laps"])
    official = results.set_index("Abbreviation")["Position"].astype(int)
    summary = race_summary(race, {d: official[d] for d in drivers})
    summary["times"] = lead_lap_times(race)
    pit_in = laps[laps["IsPitInLap"].astype(bool) & laps["Driver"].isin(drivers)]
    stops = pit_in.groupby("Driver")["LapNumber"]
    front = [d for d in drivers if official[d] <= FRONT_POSITIONS]
    passes, early_passes, fast_share, close = real_passes(circuit, front)
    return {
        **summary,
        **stop_stats(stops.size().reindex(drivers, fill_value=0).tolist(), stops.min().tolist()),
        "invalid strategies %": 0.0,
        "passes per race": passes,
        f"passes, laps 1-{EARLY_PASS_LAPS - 1}": early_passes,
        FAST_ATTACKER_LABEL: fast_share,
        FRONT_CLOSE_LABEL: close,
    }


def run_validation(setup, official, n_races=VALIDATION_RACES, seed=SEED):
    rows, stop_counts, first_stops, invalid, winners, times, logs = [], [], [], 0, [], [], []
    front = [d for d, position in official.items() if position <= FRONT_POSITIONS]
    for run in range(n_races):
        result = simulate_race(setup, np.random.default_rng(seed + run), scenario_id=f"sim_{run}")
        rows.append({
            **race_summary(result.race, official),
            "passes": result.overtake_log["success"].sum(),
            "early_passes": result.overtake_log.query(f"lap < {EARLY_PASS_LAPS}")["success"].sum(),
            "traffic_s_per_car": result.snapshots["traffic_penalty"].sum() / len(result.race.cars),
            "front_close_laps": front_close_laps(result.overtake_log["attacker"], result.overtake_log["gap"], front),
        })
        for strategy in result.strategies.values():
            stop_counts.append(len(strategy) - 1)
            if len(strategy) > 1:
                first_stops.append(strategy[0].laps)
        invalid += len(result.invalid)
        winners.append(rows[-1]["winner"])
        times.append(lead_lap_times(result.race))
        logs.append(result.overtake_log)
    table = pd.DataFrame(rows)
    battles = pd.concat(logs)
    summary = {
        "winner": pd.Series(winners).value_counts(normalize=True).mul(100).round(0).head(4).to_dict(),
        "winner_time": table["winner_time"].median(),
        "p10_gap": table["p10_gap"].median(),
        "spearman": table["spearman"].mean(),
        "position_mae": table["position_mae"].mean(),
        **stop_stats(stop_counts, first_stops),
        "invalid strategies %": 100 * invalid / len(stop_counts),
        "passes per race": table["passes"].mean(),
        f"passes, laps 1-{EARLY_PASS_LAPS - 1}": table["early_passes"].mean(),
        FAST_ATTACKER_LABEL: fast_attacker_share(
            battles["lap"], battles["gap"], battles["pace_advantage"]),
        FRONT_CLOSE_LABEL: table["front_close_laps"].mean(),
        "traffic time per car, s": table["traffic_s_per_car"].mean(),
        # median race time per driver over the races it finished on the lead lap
        "times": pd.DataFrame(times).median().to_dict(),
    }
    spread = {
        "winner_time": table["winner_time"].quantile([0.1, 0.9]).tolist(),
        "p10_gap": table["p10_gap"].quantile([0.1, 0.9]).tolist(),
    }
    return summary, spread


def strategy_text(strategy):
    return " -> ".join(f"{s.compound[0]}{s.laps}" + (f"(+{s.start_age})" if s.start_age else "") for s in strategy)


def print_race(result, official_position):
    race = result.race
    print(f"{race.circuit_name} - simulated race, final classification\n")
    print(f"{'POS':>3}  {'DRV':<4} {'TEAM':<16} {'GAP':>10} {'STOPS':>5}  {'STRATEGY':<22} OFFICIAL")
    for car in race.cars:
        strategy = result.strategies.get(car.driver)
        print(
            f"P{car.position:<2}  {car.driver:<4} {car.team:<16} "
            f"{format_gap(car.gap_to_leader, car.laps_down, car.status):>10} {car.pit_stops:>5}  "
            f"{strategy_text(strategy) if strategy else '-':<22} P{official_position[car.driver]}"
        )
    print("\nPit log:")
    columns = ["lap", "driver", "old_compound", "new_compound", "old_tyre_age", "pit_loss",
               "position_before", "position_after", "rejoin_ahead", "gap_ahead", "rejoin_behind", "gap_behind"]
    print(result.pit_log[columns].round(2).to_string(index=False))
    log = result.overtake_log
    print(f"\nOn-track passes: {log['success'].sum()} in {len(log)} battles within {MAX_ATTACK_GAP_S} s")
    print(f"Invalid strategies: {result.invalid or 'none'}")


def main():
    laps = pd.read_csv(PROCESSED_LAPS_PATH)
    results = pd.read_csv(RESULTS_PATH)
    setup = build_setup("monza", laps, results)
    start = setup.start_model
    print(
        f"Start model (lap 1): +{start.loss_s:.2f} s, +{start.grid_slot_s:.3f} s per grid slot, "
        f"noise std {start.noise_std:.2f} s"
    )
    pace = setup.pace_components
    print(f"Pace deviation: AR(1) std {pace['lap_std']:.3f} s, autocorrelation {pace['lap_autocorrelation']:.3f}, "
          f"degradation slope std {pace['driver_slope_std']:.4f} s/lap per lap; "
          f"driver scales {min(setup.driver_scale.values()):.2f}-{max(setup.driver_scale.values()):.2f}")
    print(f"Simulated drivers: {len(setup.grid)} (no pace data: "
          f"{sorted(set(results['Abbreviation']) - set(setup.grid['Abbreviation']))})\n")

    official_position = results.set_index("Abbreviation")["Position"].astype(int)
    result = simulate_race(setup, np.random.default_rng(SEED), scenario_id=f"sim_seed_{SEED}")
    print_race(result, official_position)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    result.snapshots.to_csv(OUTPUTS_DIR / "simulated_race_snapshots.csv", index=False)
    result.pit_log.to_csv(OUTPUTS_DIR / "simulated_pit_log.csv", index=False)
    result.overtake_log.to_csv(OUTPUTS_DIR / "simulated_overtake_log.csv", index=False)

    drivers = setup.grid["Abbreviation"].tolist()
    official = {d: official_position[d] for d in drivers}
    started = time.perf_counter()
    simulated, spread = run_validation(setup, official)
    elapsed = time.perf_counter() - started
    real = real_reference(laps, results, setup.circuit, drivers)
    # a driver's own race time is free of the "fastest of 19 draws" effect
    # that pulls the simulated winner time down
    both = [d for d in real["times"] if d in simulated["times"]]
    bias = np.array([simulated["times"][d] - real["times"][d] for d in both])
    front = [simulated["times"][d] - real["times"][d] for d in both if official[d] <= 6]
    simulated["race time bias, lead-lap drivers"] = bias.mean()
    simulated["race time bias, official top 6"] = float(np.mean(front))
    simulated["race time MAE, lead-lap drivers"] = np.abs(bias).mean()
    del simulated["times"], real["times"]

    print(f"\nValidation: {VALIDATION_RACES} seeded races in {elapsed:.1f} s vs Monza 2024 (real lap times)\n")
    table = pd.DataFrame({"simulated": simulated, "real": real})
    print(table.to_string())
    print(f"\nWinner time p10-p90: {spread['winner_time'][0]:.1f} - {spread['winner_time'][1]:.1f} s")
    print(f"P10 gap p10-p90: {spread['p10_gap'][0]:.1f} - {spread['p10_gap'][1]:.1f} s")
    print("Race time bias per driver (sim median - real, s), official order:")
    print({d: round(float(b), 1) for d, b in sorted(zip(both, bias), key=lambda item: official[item[0]])})


if __name__ == "__main__":
    main()
