import copy
import dataclasses
import functools
import math
import time
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np
from numpy.random.bit_generator import ISeedSequence
import pandas as pd

from src.circuit_features import load_circuit_features
from src.driver_profiles import battle_ratings, load_driver_profiles
from src import driver_traits as traits_module
from src.driver_traits import (error_draws, error_loss, load_driver_traits, stint_length_factors, trait, trait_scales,
                               with_trait_profiles)
from src.fresh_tyre import load_fresh_tyre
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
    timing_rows,
    update_timing,
)
from src.overtake_data import BATTLES_PATH, DRS_GAP_S, drs_enabled
from src.overtake_model import (
    FOLLOW_GAP_QUANTILES_S,
    MAX_ATTACK_GAP_S,
    PASS_GAP_QUANTILES_S,
    REJOIN_FOLLOW_LAPS,
    circuit_follow_params,
    follow_loss,
    battle_logistic,
    battle_overtake_probability,
    battle_weights,
    measured_pace_advantage,
    true_pace_logit_shift,
    follow_weight,
    load_overtake_model,
    overtake_probability,
    sample_gap,
)
from src.pace_model import PaceModel, add_gap_ahead, fit_pace_model, load_circuit, predict_lap_time, select_clean_laps
from src.pace_variability import PaceDeviation, circuit_params, driver_scale, load_params, sample_pace_deviation
from src.pit_data import FUEL_EFFECT_RACE_S, PACE_WINDOW_LAPS
from src.pit_decision import (
    REJOIN_TERMS,
    STOP_GAIN_TERMS,
    TERMS as PIT_TERMS,
    choose_compound,
    decide_pit,
    design_matrix,
    forced_and_blocked,
    load_model,
    pit_probability,
    sample_race_life_factor,
    target_laps,
    uses_rejoin,
    with_max_stint_limits,
)
from src.pit_model import sample_pit_loss, split_pit_loss
from src.safety_car import (
    circuit_sc_params,
    lap_role,
    lap_time_factor,
    load_safety_car_model,
    pit_loss_factor,
    queue_gaps,
    sample_neutralisations,
    sample_restart_gaps,
)
from src.race_life import race_life_of, sample_life_factor
from src.rejoin import RejoinProjection, project_rejoin, rejoin_bounds, scalar_rules
from src.rejoin_data import (HORIZON_MIDDLE, REJOIN_COLUMNS, ahead_known, expected_neutral_laps, projected_ahead,
                             set_lap_delta)
from src.stop_gain import stop_gain
from src.stop_gain_data import STOP_GAIN_COLUMNS, THREAT_LAG_COLUMN, expected_compounds, rejoin_gaps, stop_gain_state
from src.strategist import (STAY_OUT_LAPS, in_pit_window, is_on, later_clear_air, load_strategist, min_stint_of,
                            strategist_shift)
from src.strategy import MIN_FIRST_STOP_LAP, as_stints, pit_laps, strategy_from_pit_log, validate_strategy
from src.strategy_generator import sc_stop_min_laps, setup_bounds


SEED = 0
VALIDATION_RACES = 200
# pit_decision simulation check, 37 held-out real races (README, Pit Decision
# Model) and the 2023-24 dry stops: share of stops under SC / VSC, and the
# share of SC stops made at the end of the SC's call lap (98 of 133)
REAL_STOPS_UNDER_SC_PCT = 10.4
REAL_STOPS_UNDER_VSC_PCT = 3.9
REAL_SC_STOPS_ON_CALL_LAP_PCT = 73.7
# The same 37 races had fewer SCs than the simulator samples (0.46 against
# 0.66 a race), so the raw share is not like for like: share of the races with
# 0 / 1 / 2+ SCs, and SC stops per SC (111 in 17; docs/sc_stop_share_diagnosis.md)
REAL_SC_COUNT_MIX = (0.595, 0.351, 0.054)
REAL_STOPS_PER_SC = 111 / 17
# passes are also reported for laps before this one (about the first stint)
EARLY_PASS_LAPS = 20
# early battles within this gap with an attacker this much faster per lap
CLOSE_BATTLE_S = 1.0
FAST_ATTACKER_S = 0.3
FAST_ATTACKER_LABEL = f"early battles within {CLOSE_BATTLE_S} s, attacker > {FAST_ATTACKER_S} s/lap faster %"
# laps per race that the official top 6 start within CLOSE_BATTLE_S of the car ahead
FRONT_POSITIONS = 6
FRONT_CLOSE_LABEL = f"official top {FRONT_POSITIONS}: laps within {CLOSE_BATTLE_S} s of the car ahead"
# laps of a period that are neutralised (lap_role); "restart" is a green lap
NEUTRAL_ROLES = ("first", "middle", "last", "single")
# Pass-chance multiplier on the laps after an SC restart (0 = restart lap).
# The overtaking model was not fitted on restart laps. From the bunched
# restart gaps alone it gives 1.49x / 1.38x / 1.19x the green-lap pass rate
# per car (80 forced-SC Monza races), against 4.87x / 2.27x / 1.27x position
# swaps in the 41-race data (safety_car_model.json,
# restart_pass_rate_vs_green), so the multiplier is the ratio of the two:
# 4.87 / 1.49 and 2.27 / 1.38; lap 2 is within noise and gets none.
RESTART_PASS_MULTIPLIER = {0: 3.27, 1: 1.64}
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
    # the circuit's SC/VSC model (safety_car.circuit_sc_params); None = no
    # periods are sampled (every race is green unless periods are given)
    safety_car: dict = None
    # fresh-tyre params (src.fresh_tyre.load_fresh_tyre); None = no fresh-tyre
    # delta on the laps of a new set, and none in the stop gain
    fresh_tyre: dict = None
    # False feeds 0 for every stop-gain input of the pit decision (a baseline
    # for the runtime check; the race no longer reacts to the stop gain)
    use_stop_gain: bool = True
    # the strategist layer of every deciding car (src.strategist); None or
    # strength 0 = off (the baseline hazard only)
    strategist: dict = None
    # the race's own tyre life (src.race_life: log_mean, sd of the posterior
    # from its stops), drawn once per race; None draws it from the pit
    # model's prior, as for a race that has not been run
    race_life: dict = None
    # per-driver traits (src.driver_traits.load_driver_traits); None = off
    driver_traits: dict = None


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
    # the race's SC/VSC periods (safety_car.Neutralisation)
    neutralisations: list = field(default_factory=list)

    def traffic_total(self, driver):
        # the driver's summed traffic_penalty over its snapshot rows
        snapshots = self.snapshots
        return float(snapshots.loc[snapshots["driver"].eq(driver), "traffic_penalty"].sum())


TRAFFIC_COLUMN = SNAPSHOT_COLUMNS.index("traffic_penalty")


class LazySimulatedRace(SimulatedRace):
    # race_result's SimulatedRace: its three tables are built from the run's
    # rows on first read (the optimiser reads only the target's traffic)
    def __init__(self, race, snapshot_rows, pit_rows, overtake_rows, strategies, invalid, neutralisations):
        self.race, self.strategies, self.invalid, self.neutralisations = race, strategies, invalid, neutralisations
        self._rows = snapshot_rows, pit_rows, overtake_rows

    @functools.cached_property
    def snapshots(self):
        return pd.DataFrame(self._rows[0], columns=SNAPSHOT_COLUMNS)

    @functools.cached_property
    def pit_log(self):
        return pd.DataFrame(self._rows[1])

    @functools.cached_property
    def overtake_log(self):
        return pd.DataFrame(self._rows[2], columns=OVERTAKE_LOG_COLUMNS)

    def traffic_total(self, driver):
        # the column sum of the table's rows: numpy's sum of the same values
        if "snapshots" in self.__dict__:
            return super().traffic_total(driver)
        values = [row[TRAFFIC_COLUMN] for row in self._rows[0] if row[3] == driver]
        return float(np.array(values, dtype=float).sum())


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


def build_setup(circuit_key="monza", laps=None, results=None, race_life="replay"):
    # race_life: "replay" uses the race's own tyre life (src.race_life),
    # "prior" draws it from the pit model's prior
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
    strategist = load_strategist()
    traits = load_driver_traits(grid=grid["Abbreviation"]) if traits_module.DRIVER_TRAITS else None
    scales = {d: driver_scale(variability, d) for d in grid["Abbreviation"]}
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
        driver_profiles=with_trait_profiles(load_driver_profiles(), traits),
        driver_scale=trait_scales(scales, traits),
        safety_car=circuit_sc_params(load_safety_car_model(), circuit_key),
        fresh_tyre=load_fresh_tyre(),
        strategist=strategist if is_on(strategist) else None,
        race_life=race_life_of(circuit) if race_life == "replay" else None,
        driver_traits=traits,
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
            # for the stop gain: the start-of-lap time and the last lap's time
            "start_s": car.total_time,
            "last_lap_s": (car.lap_end_times[-1] - car.lap_end_times[-2]) if car.lap >= 2 else np.inf,
        }
    return order


def lap_tyre(car):
    # compound and tyre life the lap is driven on
    if car.pending_stop:
        # out-lap: the measured pit loss is relative to staying out on the old
        # set, so the base lap is the old set one lap older
        return car.pending_stop["old_compound"], car.pending_stop["old_tyre_age"] + 1
    return car.compound, car.tyre_age + 1


def laps_on_set(car, new_set):
    # the lap on a new set fitted at a stop that the car is driving (out-lap
    # = 1), None otherwise; new_set: the car's set was new when fitted
    if not new_set or car.pending_stop:
        return None
    return car.tyre_age + 1


def green_pace(setup, car, lap_number):
    # the car's noise-free clean-air lap on the tyre it is driving
    return predict_lap_time(setup.pace_model, car.driver, *lap_tyre(car), lap_number)


def clean_pace(setup, car, lap_number, on_set=None):
    # the car's noise-free clean-air lap on the tyre it is driving, with the
    # fresh-tyre delta (on_set: laps_on_set)
    return predict_lap_time(setup.pace_model, car.driver, *lap_tyre(car), lap_number,
                            fresh_tyre=setup.fresh_tyre, laps_on_set=on_set)


def degradation_trait_s(setup, driver, compound, tyre_life, lap_number):
    # the driver's own degradation (driver traits) on a lap after lap 1,
    # centred on the race's mean tyre life so its race pace level stays
    traits = setup.driver_traits
    if traits is None or lap_number == 1:
        return 0.0
    multiplier = trait(traits, driver, "degradation_multiplier")
    return float((multiplier - 1) * setup.pace_model.degradation_rate[compound]
                 * (tyre_life - setup.mean_tyre_life))


def driver_pace(setup, car, lap_number, on_set=None):
    # clean_pace with the driver's degradation trait: the car's noise-free
    # clean-air lap, so resolve_traffic does not take the trait for lap noise
    pace = clean_pace(setup, car, lap_number, on_set)
    if setup.driver_traits is None or lap_number == 1:
        return pace
    return pace + degradation_trait_s(setup, car.driver, *lap_tyre(car), lap_number)


def raw_lap_time(setup, car, lap_number, deviation, grid_slot, rng, on_set=None, pace=None):
    # clean-air lap; traffic is added by resolve_traffic. on_set: laps_on_set;
    # pace: driver_pace when the caller has it
    if pace is None:
        pace = driver_pace(setup, car, lap_number, on_set)
    if lap_number == 1:
        start = setup.start_model
        return (pace + start.loss_s + start.grid_slot_s * grid_slot + rng.normal(0.0, start.noise_std)
                + trait(setup.driver_traits, car.driver, "start_s"))
    return pace + deviation.at(lap_number, lap_tyre(car)[1])


def centred_deviation(deviation, mean_tyre_life):
    # The pace model is fitted on this race, so its driver term already holds
    # the driver's mean deviation over the race (as the per-race fit behind
    # the battle data's pace advantage does). Only the deviation around that
    # mean is drawn; a new race mean would count the race-level spread twice.
    form = deviation.noise.mean() + deviation.degradation_slope * mean_tyre_life
    return PaceDeviation(noise=deviation.noise - form, degradation_slope=deviation.degradation_slope)


def expected_lap_time(setup, car, lap_number, on_set=None):
    # noise-free clean-air lap, like the per-race clean-air fit behind the
    # battle data's pace advantage (with the driver's degradation trait)
    pace = predict_lap_time(setup.pace_model, car.driver, car.compound, car.tyre_age + 1, lap_number,
                            fresh_tyre=setup.fresh_tyre, laps_on_set=on_set)
    if setup.driver_traits is None or lap_number == 1:
        return pace
    return pace + degradation_trait_s(setup, car.driver, car.compound, car.tyre_age + 1, lap_number)


def racing_lap_index(race):
    # racing laps since the start or the last SC restart (that lap = 1); a
    # VSC does not restart the count, since DRS is back on the lap after it
    return race.current_lap - race.racing_start_lap + 1


@lru_cache(maxsize=None)
def drs_open(season, racing_lap_index):
    # overtake_data.drs_enabled of one lap, as a bool (called for every battle)
    return bool(drs_enabled(season, racing_lap_index))


def battle_probability(setup, attacker, defender, gap, pace_advantage, lap_number, defender_gap=None, drs_laps=0):
    # lap_number: the racing_lap_index, which sets DRS; defender_gap: the
    # defender's own gap to the car ahead of it (None if it leads its lap);
    # within DRS range the two cars are a DRS train; drs_laps: laps in a row
    # the attacker already started within DRS range of this defender
    attacker_rating, defender_rating = battle_ratings(setup.driver_profiles, attacker.driver, defender.driver)
    # drs_available for both cars with one drs_enabled
    enabled = drs_open(setup.circuit.get("season", 2024), lap_number)
    drs = enabled and gap < DRS_GAP_S
    defender_drs = enabled and defender_gap is not None and defender_gap < DRS_GAP_S
    # pace_advantage is the true one: the model reads it on the measured
    # scale, with the draw's own logit shift (overtake_model.measured_pace_advantage)
    model = setup.overtake_model
    probability = battle_overtake_probability(model, gap, measured_pace_advantage(model, pace_advantage),
                                              defender.tyre_age - attacker.tyre_age, drs, defender_drs,
                                              setup.circuit.get("overtake_factor", 1.0),
                                              attacker_rating + true_pace_logit_shift(model), defender_rating,
                                              drs_laps)
    return probability, drs


def drs_laps(attacker, defender, gap, lap):
    # laps in a row the attacker already started within DRS_GAP_S of this
    # defender (overtake_model.add_drs_laps): 0 on its first such lap and at
    # 1 s or more; records this lap on the attacker
    previous = attacker.drs_pair
    if gap >= DRS_GAP_S:
        attacker.drs_pair = None
        return 0
    laps = previous[2] + 1 if previous is not None and previous[0] == defender.driver and previous[1] == lap - 1 else 0
    attacker.drs_pair = (defender.driver, lap, laps)
    return laps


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


def car_rng(rng, driver):
    # rng is one Generator for every car, or {driver: Generator} (simulate_race)
    return rng[driver] if isinstance(rng, dict) else rng


def behind(end_time, ahead_time, gap_quantiles, rng):
    # A car may not cross the line closer behind than the smallest measured
    # gap; one that would is placed at a gap drawn from the measured ones,
    # so held-up cars neither pile up at a single gap nor lose extra time
    # when they were not going to be alongside anyway.
    if end_time >= ahead_time + gap_quantiles[0]:
        return end_time
    return ahead_time + sample_gap(gap_quantiles, rng)


def laps_since_out_lap(car, lap):
    # laps since the car's last out-lap (the lap after a pit lap), None
    # before its first stop; planned stops later in the race do not count
    done = [pit_lap for pit_lap in car.pit_laps if pit_lap < lap]
    return lap - max(done) - 1 if done else None


def rejoining(car, lap):
    # in the REJOIN_FOLLOW_LAPS laps after its out-lap (follow_loss's rejoin term)
    since = laps_since_out_lap(car, lap)
    return since is not None and 1 <= since <= REJOIN_FOLLOW_LAPS


def resolve_traffic(setup, race, lap_times, rng, on_set=None, pace=None, follow=None, log_drivers=None,
                    mistakes=None):
    # rng: a Generator or the cars' own traffic streams (car_rng); on_set:
    # {driver: laps_on_set} for the fresh-tyre delta (None = none); pace:
    # {driver: driver_pace} when the caller has it (for a car not on its
    # out-lap it is expected_lap_time); follow: the circuit's follow
    # parameters (circuit_follow_params) when the caller has them;
    # log_drivers: only the battles of these drivers go to the overtake log
    # (None = every battle; race_result keeps only theirs anyway);
    # mistakes: {driver: error_loss} already in lap_times (None = none). A
    # held-up car's mistake is its own loss, not lap noise the follow model
    # explains: it keeps all of it.
    # Turns clean-air lap times into final ones. Cars on the same lap are
    # taken front to back in road order at the start of the lap; each one
    # fights the car directly ahead (the defender).
    #   pass (relative_lap_rank < overtake_probability): the attacker gains
    #     at most one place and loses only dirty air; the defender crosses
    #     the line behind it.
    #   no pass: the attacker's lap follows the defender's final lap
    #     (follow_loss, measured given the defender's own loss), so a train
    #     moves with its leader on slow and on fast laps. Its own lap noise
    #     keeps the share the follow fit leaves unexplained. In the laps
    #     after its out-lap it takes on less of its pace advantage (the
    #     follow model's rejoin term). It then crosses
    #     the line behind every car that was ahead of it.
    # Only same-lap cars fight, so a lapped car neither defends nor holds a
    # leader up (blue flags). A car on its out-lap is in the pit lane at the
    # line, so it neither fights nor holds anyone up; the pit loss already
    # holds out-lap traffic. In-laps fight, since the stop is decided at the
    # end of the lap. Lap 1 is covered by the start model.
    lap = race.current_lap
    running = [car for car in race.cars if car.status == RUNNING]
    restart_multiplier = (RESTART_PASS_MULTIPLIER.get(lap - race.racing_start_lap, 1.0)
                          if race.racing_start_lap > 1 else 1.0)
    final = dict(lap_times)
    for car in running:
        car.traffic_penalty = 0.0
    if lap == 1:
        return final
    circuit = setup.circuit
    if follow is None:
        follow = circuit_follow_params(setup.overtake_model["follow"], circuit["pit_model_circuit"],
                                       circuit.get("season", 2024), setup.circuit_features)
    racing_lap = racing_lap_index(race)
    traits = setup.driver_traits
    held_up_gap = traits["held_up_gap_s"] if traits is not None else None
    # battle_probability's and relative_lap_rank's per-lap inputs, and
    # follow_loss / follow_weight on plain floats (scalar_rules' loss_one:
    # the same float operations)
    drs_on = drs_open(circuit.get("season", 2024), racing_lap)
    overtake_factor = circuit.get("overtake_factor", 1.0)
    overtake, profiles = setup.overtake_model, setup.driver_profiles
    lap_std = setup.pace_components.get("lap_std", 0.0)
    scales = setup.driver_scale
    loss_one = scalar_rules(follow, drs_on, overtake, overtake_factor)[1]
    weights = battle_weights(overtake["coefficients"])
    # battle_probability's true pace advantage on the measured scale, with the draw's logit shift
    logit_shift = true_pace_logit_shift(overtake)
    follow_share, follow_gap = follow["follow_share"], follow["follow_gap_s"]
    per_car = isinstance(rng, dict)
    mistakes = mistakes or {}

    by_lap = {}
    for car in running:
        if car.pending_stop is None:
            by_lap.setdefault(car.lap, []).append(car)
    for cars in by_lap.values():
        cars.sort(key=lambda car: car.total_time)
        end = {car.driver: car.total_time + lap_times[car.driver] for car in cars}
        expected = {car.driver: (expected_lap_time(setup, car, lap, (on_set or {}).get(car.driver)) if pace is None
                                 else pace[car.driver])
                    for car in cars}
        lap_noise = {car.driver: lap_times[car.driver] - expected[car.driver] for car in cars}
        # latest line crossing among the cars ahead of the defender
        ceiling = -np.inf
        for index, (defender, attacker) in enumerate(zip(cars, cars[1:])):
            gap = attacker.total_time - defender.total_time
            defender_gap = defender.total_time - cars[index - 1].total_time if index > 0 else None
            pace_advantage = expected[defender.driver] - expected[attacker.driver]
            probability, drs = 0.0, False
            laps_in_drs = drs_laps(attacker, defender, gap, lap)
            if gap <= MAX_ATTACK_GAP_S:
                # battle_probability
                attacker_rating, defender_rating = battle_ratings(profiles, attacker.driver, defender.driver)
                drs = drs_on and gap < DRS_GAP_S
                defender_drs = drs_on and defender_gap is not None and defender_gap < DRS_GAP_S
                measured = measured_pace_advantage(overtake, pace_advantage)
                probability = (battle_overtake_probability(overtake, gap, measured,
                                                           defender.tyre_age - attacker.tyre_age, drs, defender_drs,
                                                           overtake_factor, attacker_rating + logit_shift,
                                                           defender_rating, laps_in_drs)
                               if weights is None else
                               battle_logistic(weights, overtake["intercept"], gap, measured,
                                               defender.tyre_age - attacker.tyre_age, drs, defender_drs,
                                               overtake_factor, attacker_rating + logit_shift, defender_rating,
                                               laps_in_drs))
                probability = min(probability * restart_multiplier, 1.0)
            attacker_rng = rng[attacker.driver] if per_car else rng
            passed = False
            if probability > 0:
                # relative_lap_rank
                std = lap_std * math.hypot(scales.get(attacker.driver, 1.0), scales.get(defender.driver, 1.0))
                if std == 0:
                    rank = attacker_rng.random()
                else:
                    relative = lap_noise[attacker.driver] - lap_noise[defender.driver]
                    rank = 0.5 * (1 + math.erf(relative / (std * math.sqrt(2))))
                passed = rank < probability
            if passed:
                end[attacker.driver] += loss_one(float(gap), 0.0, 0.0, 0.0)
                end[attacker.driver] = behind(end[attacker.driver], ceiling, FOLLOW_GAP_QUANTILES_S, attacker_rng)
                end[defender.driver] = behind(end[defender.driver], end[attacker.driver], PASS_GAP_QUANTILES_S,
                                              rng[defender.driver] if per_car else rng)
            else:
                defender_loss = end[defender.driver] - defender.total_time - expected[defender.driver]
                weight = follow_share * min(max(1 - float(gap) / follow_gap, 0.0), 1.0)
                mistake = mistakes.get(attacker.driver, 0.0)
                lap_time = (expected[attacker.driver]
                            + loss_one(float(gap), float(pace_advantage), float(defender_loss),
                                       float(rejoining(attacker, lap)))
                            + math.sqrt(1 - weight**2) * (lap_noise[attacker.driver] - mistake) + mistake)
                if held_up_gap is not None and gap <= held_up_gap:
                    lap_time += trait(traits, attacker.driver, "follow_loss_s")
                end[attacker.driver] = behind(attacker.total_time + lap_time, max(ceiling, end[defender.driver]),
                                              FOLLOW_GAP_QUANTILES_S, attacker_rng)
            ceiling = max(ceiling, end[defender.driver])
            if probability > 0 and (log_drivers is None or attacker.driver in log_drivers
                                    or defender.driver in log_drivers):
                race.overtake_log.append({
                    "lap": lap, "attacker": attacker.driver, "defender": defender.driver,
                    "gap": round(gap, 3), "pace_advantage": round(pace_advantage, 3), "drs": drs,
                    "probability": round(probability, 4), "success": passed,
                })
        for car in cars:
            final[car.driver] = end[car.driver] - car.total_time
            car.traffic_penalty = final[car.driver] - lap_times[car.driver]
    return final


def neutralised_laps(race, lap_times, rng):
    # Under SC/VSC nobody races: no battles and no dirty air. Each car keeps
    # its place, and one whose lap would bring it within the smallest
    # held-up gap of the car ahead is put a measured held-up gap behind it
    # (resolve_traffic's order floor). A car on its out-lap is in the pit
    # lane, so it neither queues nor holds anyone up.
    final = dict(lap_times)
    ceiling = -np.inf
    for car in race.cars:
        if car.status != RUNNING:
            continue
        car.traffic_penalty = 0.0
        if car.pending_stop is not None:
            continue
        end = behind(car.total_time + lap_times[car.driver], ceiling, FOLLOW_GAP_QUANTILES_S, car_rng(rng, car.driver))
        final[car.driver] = end - car.total_time
        ceiling = end
    return final


def set_line_gaps(queue, gaps):
    # puts each car of `queue` (the order at the line) `gaps` behind the one ahead
    line = queue[0].total_time
    for car, gap in zip(queue[1:], gaps):
        line += gap
        car.total_time = line
        car.lap_end_times[-1] = line


def close_up_field(race, params, lapped):
    # End of a full SC lap before the in-lap: the queue forms behind the SC,
    # each lead-lap gap to the car ahead closes as measured
    # (safety_car.queue_gaps). A car lapped at the call (`lapped`: the slow
    # SC laps would hide it from laps_down) keeps its interval to the car
    # ahead, so it follows the queue; it unlaps at the restart (bunch_field).
    queue = [car for car in race.cars if car.status == RUNNING]
    if len(queue) < 2:
        return
    intervals = np.diff([car.total_time for car in queue])
    lead_lap = np.array([car.driver not in lapped for car in queue[1:]])
    set_line_gaps(queue, np.where(lead_lap, queue_gaps(intervals, params), intervals))


def bunch_field(race, params, rng):
    # End of the SC in-lap: the field is fully bunched at any SC length, so
    # the gaps at the line become measured restart gaps in the order at the
    # line; it is the end state of close_up_field's queue. A lapped car is
    # behind every lead-lap car on the same line, so it lines up at the back
    # of the lead lap: it unlaps.
    queue = [car for car in race.cars if car.status == RUNNING]
    if queue:
        set_line_gaps(queue, sample_restart_gaps(len(queue), rng, params))


def race_lap_role(periods, lap):
    # safety_car.lap_role, except that a period called on the restart lap of
    # the period before it has its call lap there (latest period first)
    return lap_role(sorted(periods, key=lambda period: period.start_lap, reverse=True), lap)


def stop_loss_factor(params, periods, lap):
    # Factor on the whole loss of a stop at the end of `lap`. The ratio
    # (pit_decision.pit_loss_by_status) is field-relative and measured on
    # stops whose in- and out-lap are both under the status; stops across a
    # period's edge cost a green stop or more (green in-lap and SC out-lap
    # 1.13x, n = 10; VSC in-lap and green out-lap 1.16x, n = 6). A stop on an
    # SC's last lap counts as under SC: its out-lap starts behind the SC, and
    # no SC stop in the data has a green out-lap.
    period, role = race_lap_role(periods, lap)
    if role not in NEUTRAL_ROLES:
        return 1.0
    if period.kind == "vsc" and lap == period.end_lap:
        return 1.0
    return pit_loss_factor(params, period.kind)


PACE_WINDOW = np.ones(PACE_WINDOW_LAPS) / PACE_WINDOW_LAPS
# the window's equal weight as a float (StintTimes)
WINDOW_WEIGHT = float(PACE_WINDOW[0])


class StintTimes(list):
    # A stint's fuel-corrected clean lap times (append only), with the
    # rolling means pace_drop has computed so far and their minimum, so each
    # window's mean is computed once.
    def __init__(self, times=(), means=(), best=np.inf):
        super().__init__(times)
        self.means, self.best = list(means), best

    def copy(self):
        return StintTimes(self, self.means, self.best)


def pace_drop(stint_times):
    # as pit_data.add_pace_drop: rolling mean of the last clean laps minus its
    # best value so far in the stint, using laps before the current one
    if len(stint_times) < PACE_WINDOW_LAPS:
        return np.nan
    if not isinstance(stint_times, StintTimes):
        recent = np.convolve(stint_times, PACE_WINDOW, mode="valid")
        return recent[-1] - recent.min()
    means, weight = stint_times.means, WINDOW_WEIGHT
    while len(means) <= len(stint_times) - PACE_WINDOW_LAPS:
        start = len(means)
        # np.convolve's sum for one window, in its order (a dot product
        # from 0.0, element by element; checked on 300,000 random windows)
        mean = 0.0
        for lap_time in stint_times[start:start + PACE_WINDOW_LAPS]:
            mean += lap_time * weight
        means.append(mean)
        # as recent.min(): a NaN mean propagates
        best = stint_times.best
        stint_times.best = mean if start == 0 or mean < best or mean != mean else best
    return means[-1] - stint_times.best


def flag_lap(race, car):
    # A lapped car takes the flag a lap early, as in the dataset. The finish
    # rule in simulate_race only ends a race one lap early, so a car more than
    # one lap down is treated as one lap down here too.
    return race.total_laps - min(car.laps_down, 1)


def stop_gain_context(setup):
    # the stop gain's pace and following parameters at the race's circuit
    circuit = setup.circuit
    pace = setup.pace_model
    follow = circuit_follow_params(setup.overtake_model["follow"], circuit["pit_model_circuit"],
                                   circuit.get("season", 2024), setup.circuit_features)
    return {"pace": {"compound": pace.compound_offset, "degradation": pace.degradation_rate}, "follow": follow,
            # rejoin_data.set_lap_delta per new compound, filled as needed (rejoin_inputs)
            "set_lap_delta": {}}


def neighbour(starts, car, side, by_driver):
    # The car directly ahead / behind in the start-of-lap order if it is on
    # the same lap: the pair is less than the front car's last lap apart
    # (it would have lapped the other otherwise). A lapped car on the road in
    # between is not next to it in that order, which is by time on one line.
    # The pit dataset (stop_gain_data) compares the gap with the deciding
    # car's own previous lap instead; the two differ only for a gap near one
    # lap time, so the difference is left as it is (V2 Task 5 review note).
    # The reactive target (TargetPolicy) gets its neighbours from here too.
    start = starts[car.driver]
    other = start[side]
    gap = start[f"gap_{side}"]
    if other is None or gap is None or not math.isfinite(gap):
        return None, np.nan
    front = starts[other] if side == "ahead" else start
    return (by_driver[other], gap) if gap < front["last_lap_s"] else (None, np.nan)


def model_pit_lane_s(circuit):
    # The pit-lane time the pit decision model was fitted on: the dataset's
    # circuit_pit_lane_s (pit_decision.model_laps, stop_gain_data.add_pit_loss),
    # not the circuit's physical pit_loss_s, which the race time of a stop
    # and the reactive target keep. A circuit without it uses pit_loss_s.
    return float(circuit.get("pit_model_pit_lane_s", circuit["pit_loss_s"]))


def stop_gain_inputs(setup, race, cars, starts, used, laps_remaining, loss_factor, green):
    # start-of-lap state of the deciding cars for stop_gain_data.stop_gain_features;
    # green: the green pit loss (pit_features)
    by_driver = {car.driver: car for car in race.cars}
    pace = setup.pace_model.driver_base_pace
    own = {"compound": np.array([car.compound for car in cars], dtype=object),
           "tyre_life": np.array([car.tyre_age for car in cars], dtype=float),
           "laps_remaining": laps_remaining,
           "dry_compounds_used": np.array([len(used[car.driver]) for car in cars], dtype=float)}
    for side in ("ahead", "behind"):
        pairs = [neighbour(starts, car, side, by_driver) for car in cars]
        own[f"gap_{side}"] = np.array([gap for _, gap in pairs], dtype=float)
        own[f"{side}_same_lap"] = np.array([other is not None for other, _ in pairs])
        own[f"{side}_compound"] = np.array([other.compound if other else None for other, _ in pairs], dtype=object)
        own[f"{side}_tyre_life"] = np.array([other.tyre_age if other else np.nan for other, _ in pairs], dtype=float)
        own[f"{side}_dry_compounds_used"] = np.array(
            [len(used[other.driver]) if other else np.nan for other, _ in pairs], dtype=float)
        own[f"pace_diff_{side}"] = np.array(
            [pace[other.driver] - pace[car.driver] if other else 0.0 for car, (other, _) in zip(cars, pairs)])
    own["green_pit_loss_s"] = np.full(len(cars), green)
    own["stop_pit_loss_s"] = np.full(len(cars), green * loss_factor)
    # a stop rejoins behind the last car that started the lap less than its
    # loss after it (stop_gain_data.rejoin_gaps), in the order of the lap
    order = sorted(starts, key=lambda driver: starts[driver]["start_s"])
    start_s = np.array([starts[driver]["start_s"] for driver in order])
    rejoin = dict(zip(order, rejoin_gaps(start_s, green * loss_factor)))
    own["rejoin_gap_s"] = np.array([rejoin[car.driver] if race.current_lap > 1 else np.nan for car in cars])
    return own


# the stop-gain terms that are 0 off an SC / VSC call lap (pit_decision.call_lap_gain)
CALL_LAP_GAIN_TERMS = {"sc_gain", "sc_gain_log", "sc_gain_cap4", "sc_gain_cap6", "sc_gain_sq"}


def lean_decision_inputs(setup):
    # Can the deciding cars' features skip the stop gain off an SC / VSC call
    # lap? Only when nothing reads it there: the pit model's stop-gain terms
    # are all call-lap terms, no term reads the projected undercut, and the
    # strategist layer (which reads the gain and the threats) is off.
    terms = setup.pit_model["coefficients"]
    return (setup.strategist is None and "undercut_projected_ahead" not in terms
            and all(term in CALL_LAP_GAIN_TERMS for term in terms if term in STOP_GAIN_TERMS))


def rejoin_inputs(setup, race, cars, starts, pitted, own, state, gain, context, project=None, strategist=False,
                  later=False, margin=False, defer_cost=False):
    # The rejoin-projection terms (rejoin_data) of the deciding cars, built
    # from the start-of-lap field as the pit dataset builds them: expected
    # laps at the horizon's middle, the lead lap, the cars on their out-lap,
    # the field's rejoin laps, the expected neutral laps and the stop's loss.
    # Deterministic: no random draw. project: bool per car, the cars to
    # project (None = all); the others (a forced or blocked stop, whose
    # decision the terms cannot change) get 0 / False. strategist: also the
    # strategist's inputs (clear_air_later from the same projection inputs,
    # undercut_projected_ahead). later / margin: the reactive target's
    # avoid_traffic / undercut_attempt inputs (clear_air_later_laps,
    # undercut_projected_margin_s; strategy_generator.Reaction).
    # defer_cost (the lean deciding cars; not with the strategist or margin
    # inputs, which read it): the traffic cost of the projected cars is
    # their lower bound (RejoinProjection.cost_floor) and out["rejoin_cost_pending"]
    # = (projection, projected car indices) computes the exact one
    # (choose_stops, for the cars whose decision it can change).
    lap = race.current_lap
    n = len(cars)
    out = {"rejoin_positions_lost": np.zeros(n), "rejoin_traffic_cost_s": np.zeros(n),
           "rejoin_drs_train": np.zeros(n, dtype=bool), "rejoin_clear_air": np.zeros(n, dtype=bool)}
    if strategist:
        out["clear_air_later"] = np.zeros(n, dtype=bool)
    if later:
        out["clear_air_later_laps"] = np.zeros((n, STAY_OUT_LAPS), dtype=bool)
    chosen = np.arange(n) if project is None else np.flatnonzero(project)
    if lap > 1 and len(chosen):
        by_driver = {car.driver: car for car in race.cars}
        order = sorted(starts, key=lambda driver: starts[driver]["start_s"])
        field = [by_driver[driver] for driver in order]
        pace = setup.pace_model
        # the inputs as lists: the projection reads them as Python scalars
        start = [float(starts[driver]["start_s"]) for driver in order]
        first = min(start)
        order_start = [time - first for time in start]

        def clean_lap(driver, compound, tyre_life):
            # predict_lap_time without the fuel term, which is the same for
            # every car on the lap and cancels in the projection
            return (pace.driver_base_pace[driver] + pace.compound_offset[compound]
                    + pace.degradation_rate[compound] * tyre_life)

        expected = [clean_lap(car.driver, car.compound, car.tyre_age + HORIZON_MIDDLE) for car in field]
        projected = [cars[i] for i in chosen]
        new = [c if c in pace.compound_offset else car.compound
               for car, c in zip(projected, np.asarray(state["new_compound"], dtype=object)[chosen])]
        delta = context.setdefault("set_lap_delta", {})
        delta.update({c: set_lap_delta(setup.fresh_tyre, c) for c in set(new) - set(delta)})
        new_lap = [clean_lap(car.driver, c, HORIZON_MIDDLE) + delta[c] for car, c in zip(projected, new)]
        status = race.track_status.lower()
        if status in ("sc", "vsc"):
            durations = (setup.safety_car or load_safety_car_model())["duration"]
            neutral = [int(expected_neutral_laps(np.array([status], dtype=object),
                                                 np.array([race.neutral_lap_count]), durations)[0])] * len(chosen)
        else:
            neutral = [0] * len(chosen)
        index = {driver: i for i, driver in enumerate(order)}
        stopping = [index[car.driver] for car in projected]
        loss = np.asarray(own["stop_pit_loss_s"], dtype=float)[chosen]
        # the lead lap is laps_down == 0 here; the pit dataset uses the
        # field's median previous lap after the leader (rejoin_data), which
        # differs only for a car about a lap down
        inputs = dict(
            order_start_s=order_start, expected_lap_s=expected,
            on_lead_lap=[car.laps_down == 0 for car in field],
            in_pit=[driver in pitted.get(lap - 1, set()) for driver in order],
            stopping=stopping, pit_loss_s=loss,
            new_lap_s=new_lap, neutral_laps=neutral, follow=context["follow"], drs_enabled=True,
            overtake=setup.overtake_model, overtake_factor=setup.circuit.get("overtake_factor", 1.0),
            # the pace model's laps are the true pace (rejoin.scalar_rules)
            true_pace=True,
            # the field's rejoining cars: only the projection reads them, so
            # the deferred levels build them on first use (with_rejoining)
            rejoining=lambda: np.array([s is not None and 1 <= s + HORIZON_MIDDLE <= REJOIN_FOLLOW_LAPS
                                        for s in (laps_since_out_lap(car, lap) for car in field)]))
        result = None
        if defer_cost and not (strategist or margin):
            deferred = DeferredRejoin.start(setup.pit_model["coefficients"], inputs, chosen)
            if deferred is not None:
                result = deferred.result
                out["rejoin_cost_pending"] = deferred
        if result is None:
            result = project_rejoin(**with_rejoining(inputs))
        for key, column, cast in (("rejoin_positions_lost", "positions_lost", float),
                                  ("rejoin_traffic_cost_s", "traffic_cost_s", float),
                                  ("rejoin_drs_train", "drs_train_ahead", bool),
                                  ("rejoin_clear_air", "clear_air", bool)):
            out[key][chosen] = result[column].astype(cast)
        if strategist or later:
            # stay out k laps: the same inputs moved k expected laps on (no second projection)
            start = np.array(start)
            clear = later_clear_air(start - start.min(), expected, stopping, loss, STAY_OUT_LAPS)
            if strategist:
                out["clear_air_later"][chosen] = clear.any(axis=1)
            if later:
                out["clear_air_later_laps"][chosen] = clear
    out["undercut_projected_ahead"] = np.zeros(n, dtype=bool)
    if strategist or margin or "undercut_projected_ahead" in setup.pit_model["coefficients"]:
        known = ahead_known(own["compound"], own["ahead_compound"], own["gap_ahead"], own["ahead_same_lap"],
                            own["laps_remaining"], context["pace"])
        out["undercut_projected_ahead"] = projected_ahead(gain["undercut_margin_ahead_s"], gain["rejoin_cost_s"],
                                                          out["rejoin_traffic_cost_s"], known)
        if margin:
            # projected_ahead's margin (> 0: ahead); -inf where it is unknown
            ahead_by = (np.asarray(gain["undercut_margin_ahead_s"], dtype=float)
                        + np.asarray(gain["rejoin_cost_s"], dtype=float) - out["rejoin_traffic_cost_s"])
            out["undercut_projected_margin_s"] = np.where(known, ahead_by, -np.inf)
    return out


def with_rejoining(inputs):
    # the projection inputs with the field's rejoining cars built (rejoin_inputs)
    if callable(inputs["rejoining"]):
        inputs["rejoining"] = inputs["rejoining"]()
    return inputs


class DeferredRejoin:
    # The lean deciding cars' rejoin terms at the bounds that give each car
    # its highest stop probability (pit model weights: positions lost and
    # traffic cost not positive), refined only for the cars whose pit draw
    # is below it (choose_stops):
    #   level 1: rejoin_bounds (no projection): positions lost and traffic
    #     cost at their lowest, clear air / DRS train at the weight's side;
    #   level 2: the projection without the horizon (RejoinProjection), the
    #     traffic cost at cost_floor;
    #   then the horizon's exact traffic cost of the cars still unsure.
    TERMS = (("rejoin_positions_lost", "positions_lost", float), ("rejoin_traffic_cost_s", "traffic_cost_s", float),
             ("rejoin_drs_train", "drs_train_ahead", bool), ("rejoin_clear_air", "clear_air", bool))
    # the projection inputs with one entry per projected car
    PER_CAR = ("stopping", "pit_loss_s", "new_lap_s", "neutral_laps")

    def __init__(self, inputs, chosen, result, projection=None):
        self.inputs, self.chosen, self.result, self.projection = inputs, chosen, result, projection

    @classmethod
    def start(cls, coefficients, inputs, chosen):
        # None when the weights' signs give no bound
        weight = {term: coefficients.get(term, 0.0) for term, _, _ in cls.TERMS}
        if weight["rejoin_traffic_cost_s"] > 0:
            return None
        bounds = None if weight["rejoin_positions_lost"] > 0 else rejoin_bounds(
            inputs["order_start_s"], inputs["expected_lap_s"], inputs["on_lead_lap"], inputs["in_pit"],
            inputs["stopping"], inputs["pit_loss_s"], inputs["new_lap_s"], inputs["neutral_laps"], inputs["follow"])
        if bounds is not None:
            m = len(chosen)
            return cls(inputs, chosen, {
                "positions_lost": np.array(bounds[0], dtype=float),
                "traffic_cost_s": np.array(bounds[1], dtype=float),
                "drs_train_ahead": np.full(m, weight["rejoin_drs_train"] > 0),
                "clear_air": np.full(m, weight["rejoin_clear_air"] > 0)})
        return cls(inputs, chosen, None).projected()

    def projected(self, rows=None):
        # level 2, or None when the follow parameters give no cost floor;
        # rows (indices into chosen, None = all): project only those cars.
        # The others' draws are above their highest stop probability, so
        # their terms cannot change their decision and keep this level's.
        inputs, chosen = with_rejoining(self.inputs), self.chosen
        if rows is not None:
            rows = np.asarray(rows, dtype=int)
            inputs = {**inputs, **{key: np.asarray(inputs[key])[rows] for key in self.PER_CAR}}
            chosen = chosen[rows]
        projection = RejoinProjection(**inputs)
        floor = projection.cost_floor()
        if floor is None:
            return None
        return DeferredRejoin(inputs, chosen,
                              {**projection.outputs(), "traffic_cost_s": np.array(floor, dtype=float)}, projection)

    def refine(self, features, rows):
        # the next level's terms in features for the cars (rows: indices
        # into chosen) whose draw is below their highest stop probability;
        # returns the next level (of those cars only), None after the exact cost
        chosen = self.chosen
        if self.projection is not None:
            features["rejoin_traffic_cost_s"][chosen[rows]] = self.projection.traffic_costs(rows)
            return None
        level = self.projected(rows)
        if level is None:
            level_result = project_rejoin(**with_rejoining(self.inputs))
            target = chosen
        else:
            level_result, target = level.result, level.chosen
        for key, column, cast in self.TERMS:
            features[key][target] = level_result[column].astype(cast)
        return level


def pit_features(setup, race, cars, history, pitted, used, stint_times, life_factor=1.0, loss_factor=1.0,
                 threats=None, context=None, next_compounds=None, open_only=False, rules=None, lean=False):
    # life_factor: this race's tyre life (pit_decision.sample_race_life_factor);
    # loss_factor: the factor on a stop at the end of this lap (stop_loss_factor);
    # threats: {lap: {driver: undercut_threat_behind_s}} of earlier laps;
    # context: stop_gain_context(setup), built here when None;
    # next_compounds: {driver: compound} of the cars whose next set is known
    # (a reactive target's plan) in place of expected_next_compound;
    # open_only: project the rejoin only for the cars whose stop is neither
    # forced nor blocked (pit_decision.forced_and_blocked), as the pit
    # decision cannot use it for the others;
    # rules: the strategy_generator.Reaction of a reactive target (cars is
    # that one car). Its features feed only policy_stop, so the rejoin is
    # projected only when a projection rule (undercut_attempt,
    # avoid_traffic) is on, with that rule's extra inputs.
    # lean (the deciding cars of choose_stops): where lean_decision_inputs
    # holds, off an SC / VSC call lap the stop gain is 0 and the neighbour
    # inputs only it reads are left out: the pit decision is the same.
    # The threats of such a lap are then 0; only the cover term and the
    # strategist read them.
    # The pit loss in the features: the pit model's pit-lane time for the
    # model-driven cars (and the strategist layer, fitted on the same
    # dataset replay), the physical pit_loss_s for the reactive target.
    lap = race.current_lap
    starts = history[lap]
    # a reactive target's rejoin projection, computed on first use (LazyFeatures)
    pending = None
    last, before_last = pitted.get(lap - 1, set()), pitted.get(lap - 2, set())
    previous, earlier = history.get(lap - 1, {}), history.get(lap - 2, {})
    circuit = setup.circuit
    pit_loss_s = model_pit_lane_s(circuit) if rules is None else float(circuit["pit_loss_s"])
    total_laps = np.array([flag_lap(race, car) for car in cars])

    pitted_by_team = Counter(other.team for other in race.cars if other.driver in last)
    # the drivers' stint-length traits move only the model-driven cars' stops
    # (a reactive target's features feed its own plan's rules, so it keeps 1)
    own_stint_length = stint_length_factors(setup.driver_traits if rules is None else None,
                                            [car.driver for car in cars])

    def rival_pitted(order, side, stops):
        if not stops and cars:
            return np.zeros(len(cars), dtype=bool)
        return np.array([order.get(car.driver, {}).get(side) in stops for car in cars])

    features = {
        "compound": np.array([car.compound for car in cars], dtype=object),
        "tyre_life": np.array([car.tyre_age for car in cars], dtype=float),
        "target_laps": np.array([
            target_laps(setup.pit_model["target_stint_laps"], circuit["pit_model_circuit"], car.compound)
            for car in cars
        ]) * life_factor * own_stint_length,
        "laps_remaining": total_laps - lap,
        "total_laps": total_laps,
        "race_laps_remaining": race.total_laps - lap,
        "track_status": race.track_status.lower(),
        "neutral_lap_count": race.neutral_lap_count,
        "behind_pitted_lag1": rival_pitted(previous, "behind", last),
        "ahead_pitted_lag1": rival_pitted(previous, "ahead", last),
        "behind_pitted_lag2": rival_pitted(earlier, "behind", before_last),
        "ahead_pitted_lag2": rival_pitted(earlier, "ahead", before_last),
        # a team-mate (another car of the team) pitted at the end of last lap
        "teammate_pitted_last_lap": np.array([
            pitted_by_team.get(car.team, 0) - (car.driver in last) > 0 for car in cars
        ]),
        "gap_behind": np.array([starts[car.driver]["gap_behind"] for car in cars], dtype=float),
        "pit_loss_s": pit_loss_s,
        "position": np.array([starts[car.driver]["position"] for car in cars]),
        "dry_compounds_used": np.array([len(used[car.driver]) for car in cars]),
        "stops_so_far": np.array([car.pit_stops for car in cars]),
        "pace_drop_s": np.array([pace_drop(stint_times[car.driver]) for car in cars], dtype=float),
    }
    # stop gain (src.stop_gain): deterministic expected values, no random
    # draw. Its inputs are added under their own names; the model's own
    # features above (gap_behind, pit_loss_s, ...) keep their definitions.
    if setup.use_stop_gain:
        context = context or stop_gain_context(setup)
        # choose_stops' deciding cars (lean asked for), lean inputs or not
        deciding = lean and rules is None and not next_compounds
        if lean and rules is None and not next_compounds and not (
                features["track_status"] in ("sc", "vsc") and race.neutral_lap_count == 1):
            lean = context.get("lean")
            if lean is None:
                lean = context["lean"] = lean_decision_inputs(setup)
        else:
            lean = False
        if lean:
            # what the rejoin projection reads (stop_gain_inputs, stop_gain_state)
            green = pit_loss_s
            own = {"compound": features["compound"], "laps_remaining": features["laps_remaining"],
                   "dry_compounds_used": np.array([len(used[car.driver]) for car in cars], dtype=float),
                   "green_pit_loss_s": np.full(len(cars), green),
                   "stop_pit_loss_s": np.full(len(cars), green * loss_factor)}
            state = {"new_compound": expected_compounds(own["compound"], own["laps_remaining"],
                                                        own["dry_compounds_used"], setup.pit_model,
                                                        context.setdefault("next_compounds", {}))}
            gain = {column: np.zeros(len(cars)) for column in STOP_GAIN_COLUMNS}
        else:
            own = stop_gain_inputs(setup, race, cars, starts, used, features["laps_remaining"], loss_factor,
                                   pit_loss_s)
            # stop_gain_features, with the plan's next compounds where known
            state = stop_gain_state(own, setup.pit_model)
            if next_compounds:
                state["new_compound"] = np.array([next_compounds.get(car.driver, compound)
                                                  for car, compound in zip(cars, state["new_compound"])],
                                                 dtype=object)
            gain = stop_gain(state, context["pace"], setup.fresh_tyre, context["follow"])
        features.update({key: value for key, value in own.items() if key not in features})
        if rules is None:
            strategist = setup.strategist is not None
            later = margin = False
            needed = uses_rejoin(setup.pit_model) or strategist
        else:
            strategist = False
            later, margin = rules.avoid_traffic is not None, rules.undercut_attempt is not None
            needed = later or margin
        if needed:
            # the lean cars' traffic cost waits for their pit draws (choose_stops)
            # when the pit model's weight on it is not positive (a lower cost
            # can only raise the stop probability)
            # (on an SC / VSC call lap too: only the pit model reads the
            # rejoin terms there unless the projected undercut is a term)
            coefficients = setup.pit_model["coefficients"]
            defer = (deciding and coefficients.get("rejoin_traffic_cost_s", 0.0) <= 0
                     and (lean or "undercut_projected_ahead" not in coefficients))
            project = None
            if open_only:
                forced, blocked = forced_and_blocked(features, setup.pit_model)
                if lean:
                    # for choose_stops' decide_pit: the same features decide it
                    features["forced_blocked"] = (forced, blocked)
                project = ~(forced | blocked)
                if project.shape != (len(cars),):
                    project = np.broadcast_to(project, (len(cars),))

            def projection():
                return rejoin_inputs(setup, race, cars, starts, pitted, own, state, gain, context, project,
                                     strategist, later=later, margin=margin, defer_cost=defer)
            if rules is None:
                features.update(projection())
            else:
                # the target's policy reads it only near its planned stop
                pending = projection
    else:
        gain = {column: np.zeros(len(cars)) for column in STOP_GAIN_COLUMNS}
        features.update({column: np.zeros(len(cars)) for column in REJOIN_COLUMNS})
        features["clear_air_later"] = np.zeros(len(cars), dtype=bool)
        # no projection: the target's projection rules never fire
        features["clear_air_later_laps"] = np.zeros((len(cars), STAY_OUT_LAPS), dtype=bool)
        features["undercut_projected_margin_s"] = np.full(len(cars), -np.inf)
    features.update(gain)
    lag = (threats or {}).get(lap - 1, {})
    features[THREAT_LAG_COLUMN] = np.array([lag.get(car.driver, 0.0) for car in cars], dtype=float)
    return features if pending is None else LazyFeatures(features, pending)


class LazyFeatures(dict):
    # Pit features with terms that are computed on the first read of a key
    # that is not there yet (pending: a function returning those terms). The
    # reactive target's policy reads its rejoin projection only near the
    # planned stop; the projection draws nothing and reads only this lap's
    # state, so computing it later in the same lap gives the same values.
    # Every read (item, get, in, iteration, keys / values / items, len, copy,
    # dict(...) / {**...}) sees the pending terms.
    def __init__(self, features, pending):
        super().__init__(features)
        self.pending = pending

    def complete(self):
        # every term, the pending ones included; returns self. The pending
        # terms are new keys; a key written since is kept.
        if self.pending is not None:
            pending, self.pending = self.pending, None
            for key, value in pending().items():
                dict.setdefault(self, key, value)
        return self

    def __missing__(self, key):
        if self.pending is None:
            raise KeyError(key)
        return self.complete()[key]

    def get(self, key, default=None):
        if self.pending is not None and not dict.__contains__(self, key):
            self.complete()
        return dict.get(self, key, default)

    def __contains__(self, key):
        if self.pending is not None and not dict.__contains__(self, key):
            self.complete()
        return dict.__contains__(self, key)

    def __iter__(self):
        return dict.__iter__(self.complete())

    def __len__(self):
        return dict.__len__(self.complete())

    def keys(self):
        return dict.keys(self.complete())

    def values(self):
        return dict.values(self.complete())

    def items(self):
        return dict.items(self.complete())

    def copy(self):
        return dict(self.complete())


# ---------------------------------------------------------------- reactive target

@dataclass
class TargetPolicy:
    # A forced car's plan with reaction rules (strategy_generator.Reaction).
    # The compounds and the number of stops are the plan's; laps[k] is the lap
    # stop k + 1 is planned at now: the plan's lap, shifted by as many laps as
    # the stops before it moved (the stints between stops keep their length).
    stints: list
    reaction: object
    laps: list
    # {compound: (min stint laps, max set age)} (strategy_generator.setup_bounds)
    bounds: dict
    total_laps: int
    # {"compound": {c: offset}, "degradation": {c: s per lap}} (stop_gain_context)
    pace: dict = field(default_factory=lambda: {"compound": {}, "degradation": {}})
    # laps since the last stop before an SC/VSC call-lap stop
    # (strategy_generator.sc_stop_min_laps)
    min_laps_since_stop: int = 1


def stint_tyre_time(pace, compound, start_age, laps):
    # the tyre part of a stint's laps: compound offset + degradation x set age
    # (ages start_age + 1 .. start_age + laps); an unknown compound costs 0
    offset = pace["compound"].get(compound, 0.0)
    degradation = pace["degradation"].get(compound, 0.0)
    return laps * offset + degradation * (laps * start_age + laps * (laps + 1) / 2)


def plan_tyre_time(target, index, start, lap):
    # tyre time of the rest of the race when stop index + 1 is made at the
    # end of `lap` and the later stops shift with it (policy_stopped);
    # start: the lap the current stint began after
    shift = lap - target.laps[index]
    edges = [start, lap, *(planned + shift for planned in target.laps[index + 1:]), target.total_laps]
    return sum(stint_tyre_time(target.pace, stint.compound, stint.start_age, end - begin)
               for stint, begin, end in zip(target.stints[index:], edges, edges[1:]))


def policy_sc_gain(target, car, lap, features):
    # The plan-aware gain of making the next stop now, on an SC/VSC lap,
    # instead of on its planned lap: the pit-loss saving (green loss minus
    # this lap's loss) minus the deterministic tyre time the move costs (the
    # current stint ends sooner, the last one runs that much longer on older
    # tyres). Fuel and driver pace are the same either way. 0 when every
    # planned stop is made.
    index = car.pit_stops
    if index >= len(target.laps):
        return 0.0
    start = car.pit_laps[-1] if car.pit_laps else 0
    # (no stop-gain inputs, setup.use_stop_gain False: no saving)
    saving = (float(np.asarray(features.get("green_pit_loss_s", 0.0)).ravel()[0])
              - float(np.asarray(features.get("stop_pit_loss_s", 0.0)).ravel()[0]))
    cost = plan_tyre_time(target, index, start, lap) - plan_tyre_time(target, index, start, target.laps[index])
    return saving - cost


def policy_can_stop(target, car, lap, short_stint=False):
    # Can the next stop be made at the end of `lap`? The stint it ends must
    # stay within the bounds (short_stint waives its minimum: an SC/VSC stop),
    # and so must every later stint once the later stops shift with it.
    index = car.pit_stops
    if not MIN_FIRST_STOP_LAP <= lap < target.total_laps:
        return False
    stint = target.stints[index]
    low, high = target.bounds[stint.compound]
    start = car.pit_laps[-1] if car.pit_laps else 0
    if car.tyre_age + (lap - car.lap) > high or (not short_stint and lap - start < low):
        return False
    shift = lap - target.laps[index]
    edges = [lap, *(planned + shift for planned in target.laps[index + 1:]), target.total_laps]
    for later, begin, end in zip(target.stints[index + 1:], edges, edges[1:]):
        low, high = target.bounds[later.compound]
        if end - begin < low or later.start_age + end - begin > high:
            return False
    return True


def policy_stop(target, car, lap, features):
    # Does the reactive target stop at the end of `lap`? features: its
    # pit_features (one car). Deterministic: no random draw. Only the next
    # planned stop moves:
    #   cover / undercut: stop now, within the window of the planned lap;
    #   neutralised: stop now on an SC/VSC call lap when the plan-aware gain
    #     (policy_sc_gain) is above the threshold, at least
    #     min_laps_since_stop laps after the last stop, at any lap the rest
    #     of the plan can still be completed from;
    #   undercut_attempt: stop now, within the window, when the projection
    #     puts the target ahead of the car ahead after its stop by more than
    #     the threshold (undercut_projected_margin_s);
    #   stay out: on or after the planned lap, wait while the overcut pays,
    #     up to the window;
    #   avoid_traffic: on or after the planned lap, wait while the projected
    #     traffic cost of a stop now is above the threshold, a stop now does
    #     not rejoin in clear air and a stop 1..STAY_OUT_LAPS laps later,
    #     inside the window, does;
    #   otherwise the stop is made on its planned lap.
    index = car.pit_stops
    if index >= len(target.laps):
        return False
    reaction, planned = target.reaction, target.laps[index]

    def value(key):
        return float(np.asarray(features[key]).ravel()[0])

    near = abs(lap - planned) <= reaction.window
    react = near and (
        (reaction.cover is not None and bool(np.asarray(features["behind_pitted_lag1"]).ravel()[0])
         and value(THREAT_LAG_COLUMN) > reaction.cover)
        or (reaction.undercut is not None and value("undercut_margin_ahead_s") > reaction.undercut)
        or (reaction.undercut_attempt is not None
            and value("undercut_projected_margin_s") > reaction.undercut_attempt))
    start = car.pit_laps[-1] if car.pit_laps else 0
    neutral = (reaction.neutralised is not None and features["neutral_lap_count"] == 1
               and lap - start >= target.min_laps_since_stop
               and policy_sc_gain(target, car, lap, features) > reaction.neutralised)
    if (react or neutral) and policy_can_stop(target, car, lap, short_stint=neutral):
        return True
    if lap < planned:
        return False
    # on or after the planned lap: the stop is due, unless a waiting rule
    # holds and a stop a lap later is possible inside the window
    if (not reaction.stay_out and reaction.avoid_traffic is None) or lap + 1 > planned + reaction.window \
            or not policy_can_stop(target, car, lap + 1):
        return True
    wait = reaction.stay_out and value("overcut_value_s") > 0
    if (not wait and reaction.avoid_traffic is not None and value("rejoin_traffic_cost_s") > reaction.avoid_traffic
            and not bool(np.asarray(features["rejoin_clear_air"]).ravel()[0])):
        # clearer air: none now, clear at a stop k laps later, for the k the window still allows
        clear = np.asarray(features["clear_air_later_laps"]).reshape(-1)
        wait = bool(clear[:planned + reaction.window - lap].any())
    return not wait


def policy_stopped(target, index, lap):
    # stop `index` (0 = first) was made at the end of `lap`: later stops shift with it
    shift = lap - target.laps[index]
    target.laps[index:] = [planned + shift for planned in target.laps[index:]]


def choose_stops(setup, race, history, pitted, used, stint_times, forced, streams, life_factor=1.0,
                 loss_factor=1.0, threats=None, context=None, policies=None):
    # {driver: (new compound, new tyre age)} for cars pitting at the end of this lap;
    # streams: the cars' CarStreams; loss_factor, threats, context: pit_features
    # (this lap's undercut threats are added to threats); policies: {driver:
    # TargetPolicy} of the forced cars that react (the others run their plan)
    lap = race.current_lap
    policies = policies or {}
    running = [car for car in race.cars if car.status == RUNNING]
    stops = {}
    for car in running:
        if car.driver in forced and car.driver not in policies and car.pit_in:
            stint = forced[car.driver][car.pit_stops + 1]
            stops[car.driver] = (stint.compound, stint.start_age)

    deciding = [car for car in running if car.driver not in forced]
    if deciding and lap < race.total_laps:
        features = pit_features(setup, race, deciding, history, pitted, used, stint_times, life_factor,
                                loss_factor, threats, context, open_only=True, lean=True)
        if threats is not None:
            threats[lap] = dict(zip([car.driver for car in deciding], features["undercut_threat_behind_s"]))
        uniforms = [streams[car.driver].pit_draws[lap - 1] for car in deciding]
        # the strategist layer (src.strategist) of every deciding car; no draw
        shift = None
        if setup.strategist is not None:
            min_stint = min_stint_of(setup.strategist, setup.circuit["pit_model_circuit"], features["compound"])
            features["in_pit_window"] = in_pit_window(features, setup.pit_model, min_stint)
            shift = strategist_shift(features, setup.strategist)
        probability = None
        forced_blocked = features.pop("forced_blocked", None)
        pending = features.pop("rejoin_cost_pending", None)
        if pending is not None:
            # The projected cars' rejoin terms are at the bounds that give
            # their highest stop probability. A car whose draw is above it
            # stays out whatever the terms; the next level (DeferredRejoin)
            # is computed only while some car's draw is below it (margin:
            # the rounding of the probability). Each level changes only the
            # rejoin columns of the design matrix.
            terms = list(setup.pit_model["coefficients"])
            matrix = design_matrix(features, terms)
            rejoin_columns = [(j, term) for j, term in enumerate(terms) if term in REJOIN_TERMS]
            while True:
                probability = pit_probability(features, setup.pit_model, matrix)
                if pending is None:
                    break
                rows = [k for k, i in enumerate(pending.chosen) if uniforms[i] < probability[i] + 1e-9]
                if not rows:
                    break
                pending = pending.refine(features, rows)
                for j, term in rejoin_columns:
                    matrix[:, j] = np.asarray(PIT_TERMS[term][1](features), dtype=float)
        for car, pit in zip(deciding, np.atleast_1d(decide_pit(features, setup.pit_model, None, uniforms,
                                                                shift=shift, probability=probability,
                                                                forced_blocked=forced_blocked))):
            if pit:
                laps_remaining = flag_lap(race, car) - lap
                compound = choose_compound(car.compound, laps_remaining, len(used[car.driver]), setup.pit_model,
                                           streams[car.driver].stop_rng(car.pit_stops + 1))
                stops[car.driver] = (compound, 0)

    # Reactive targets: their own features every lap, computed as the
    # deciding cars' (no draw), with the plan's next compound as the new set;
    # their threats join this lap's, for their cover rule on the next lap.
    for car in running:
        target = policies.get(car.driver)
        if target is None or lap >= race.total_laps:
            continue
        upcoming = target.stints[min(car.pit_stops + 1, len(target.stints) - 1)]
        features = pit_features(setup, race, [car], history, pitted, used, stint_times, life_factor, loss_factor,
                                threats, context, next_compounds={car.driver: upcoming.compound},
                                rules=target.reaction)
        if threats is not None:
            threats.setdefault(lap, {})[car.driver] = float(features["undercut_threat_behind_s"][0])
        if policy_stop(target, car, lap, features):
            policy_stopped(target, car.pit_stops, lap)
            stint = target.stints[car.pit_stops + 1]
            stops[car.driver] = (stint.compound, stint.start_age)
    return stops


# ---------------------------------------------------------------- race

@dataclass
class CarStreams:
    # One car's random numbers for draws that depend on how the race goes,
    # so that forcing another car's strategy (the optimiser's common random
    # numbers) leaves this car's draws for the same situation unchanged.
    # pit_draws[lap - 1]: the U(0, 1) of the pit decision at the end of lap.
    pit_draws: np.ndarray
    # the held-up and passed gaps of resolve_traffic / neutralised_laps
    traffic: np.random.Generator
    # parent of one child stream per stop (compound choice, pit loss); read
    # only: the children are built from its seed sequence as stops.spawn
    # builds them, without advancing its child count, so copies share it
    stops: np.random.Generator
    _stop_streams: dict = field(default_factory=dict)
    # the stop streams before any draw, by stop number, shared by copies:
    # a copy's stream is a copy of it (building one from its seed costs more)
    _fresh_streams: dict = field(default_factory=dict)

    def stop_rng(self, number):
        # the stream of the car's stop `number` (1 = first), whatever came
        # before: the parent's child number - 1, the stream that the
        # number-th stops.spawn(1) would return
        while number not in self._stop_streams:
            index = len(self._stop_streams)
            fresh = self._fresh_streams.get(index + 1)
            if fresh is None:
                bits = self.stops.bit_generator
                seeds = bits.seed_seq
                key = seeds.spawn_key + (seeds.n_children_spawned + index,)
                child = np.random.SeedSequence(seeds.entropy, spawn_key=key, pool_size=seeds.pool_size)
                fresh = self._fresh_streams[index + 1] = np.random.Generator(type(bits)(child))
            self._stop_streams[index + 1] = copy_generator(fresh)
        return self._stop_streams[number]


def car_streams(rng, drivers, total_laps):
    # spawned in grid order after the SC stream; spawning does not advance rng
    streams = {}
    for driver, child in zip(drivers, rng.spawn(len(drivers))):
        pit, traffic, stops = child.spawn(3)
        streams[driver] = CarStreams(pit.random(total_laps), traffic, stops)
    return streams


def race_periods(setup, total_laps, neutralisations, rng):
    # (periods, SC model) of one race: sampled from setup.safety_car when
    # neutralisations is None, else the given ones ([] = a green race)
    params = setup.safety_car
    if neutralisations is None:
        return (sample_neutralisations(params, total_laps, rng) if params else []), params
    periods = sorted(neutralisations, key=lambda period: period.start_lap)
    for period, after in zip(periods, periods[1:]):
        if after.start_lap < period.restart_lap:
            raise ValueError(f"overlapping periods: {period} and {after}")
    if periods and periods[-1].end_lap > total_laps:
        raise ValueError(f"{periods[-1]} runs past the flag (lap {total_laps})")
    if periods and params is None:
        params = circuit_sc_params(load_safety_car_model(), setup.circuit["pit_model_circuit"])
    return periods, params


@dataclass
class RaceRun:
    # The state of one race in progress (simulate_race, simulate_group).
    # setup, deviation, grid_slot, periods, sc_params and the streams'
    # pit_draws are read only, so a copy (copy_run) shares them.
    setup: object
    rng: np.random.Generator
    scenario_id: str
    forced: dict
    policies: dict
    retirements: dict
    start_compounds: dict
    start_tyre_age: dict
    race: RaceState
    grid_slot: dict
    deviation: dict
    sc_rng: np.random.Generator
    periods: list
    sc_params: dict
    streams: dict
    traffic_rngs: dict
    life_factor: float
    # driver -> driver_traits.error_draws (read only; {} = traits off)
    errors: dict
    gain_context: dict
    used: dict
    stint_times: dict
    history: dict = field(default_factory=dict)
    pitted: dict = field(default_factory=dict)
    snapshots: list = field(default_factory=list)
    threats: dict = field(default_factory=dict)
    new_set: set = field(default_factory=set)
    lapped_at_call: set = field(default_factory=set)
    # the drivers the result reports on (race_result; None = every car)
    report_drivers: frozenset = None


def start_race(setup, rng, forced_strategies=None, retirements=None, scenario_id="sim", neutralisations=None):
    # the RaceRun of simulate_race before lap 1 (its arguments)
    forced_strategies = forced_strategies or {}
    forced = {d: as_stints(getattr(s, "stints", s)) for d, s in forced_strategies.items()}
    reactions = {d: s.reaction for d, s in forced_strategies.items() if getattr(s, "reaction", None) is not None}
    bounds = setup_bounds(setup) if reactions else None
    # the stop gain's parameters (shared by the reactive targets and pit_features)
    gain_context = stop_gain_context(setup)
    policies = {d: TargetPolicy(forced[d], reaction, pit_laps(forced[d]), bounds, setup.circuit["total_laps"],
                                 gain_context["pace"], sc_stop_min_laps())
                for d, reaction in reactions.items()}
    retirements = retirements or {}
    start_compounds = {**setup.start_compounds, **{d: s[0].compound for d, s in forced.items()}}
    start_tyre_age = {**setup.start_tyre_age, **{d: s[0].start_age for d, s in forced.items()}}
    cars = create_cars(setup.grid, start_compounds, start_tyre_age)
    for car in cars:
        # a reactive car's pit laps are the stops it makes (apply_pit_stop)
        if car.driver in forced and car.driver not in policies:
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
    # SC/VSC draws come from a child stream: spawning does not advance rng,
    # so a race without periods makes exactly the draws it made before. Its
    # periods are drawn first, so they depend on the seed alone.
    sc_rng = rng.spawn(1)[0]
    periods, sc_params = race_periods(setup, total, neutralisations, sc_rng)
    # Everything else that depends on how the race goes (pit decisions,
    # compounds, pit losses, traffic gaps) comes from each car's own streams;
    # rng itself only draws the pace deviations, the start and the tyre life,
    # a fixed number of draws per seed.
    streams = car_streams(rng, [car.driver for car in cars], total)
    traffic_rngs = {driver: s.traffic for driver, s in streams.items()}
    # mistakes (driver traits): child streams spawned after the cars', so the
    # cars' streams and rng's own draws are those of a race without traits
    errors = error_draws(setup.driver_traits, rng, [car.driver for car in cars], total)
    # the race's tyre life for model-driven cars; a race of forced strategies
    # draws nothing, so its other draws match runs without the pit model
    if len(forced) == len(cars):
        life_factor = 1.0
    elif setup.race_life is not None:
        life_factor = sample_life_factor(setup.race_life, rng)
    else:
        life_factor = sample_race_life_factor(setup.pit_model, rng)
    return RaceRun(
        setup=setup, rng=rng, scenario_id=scenario_id, forced=forced, policies=policies, retirements=retirements,
        start_compounds=start_compounds, start_tyre_age=start_tyre_age, race=race, grid_slot=grid_slot,
        deviation=deviation, sc_rng=sc_rng, periods=periods, sc_params=sc_params, streams=streams,
        traffic_rngs=traffic_rngs, life_factor=life_factor, errors=errors, gain_context=gain_context,
        used={car.driver: {car.compound} for car in cars},
        # fuel-corrected clean lap times of the current stint, for the pace drop
        stint_times={car.driver: StintTimes() for car in cars},
    )
    # (history, pitted, snapshots; threats: each lap's undercut threats for
    # the lag; new_set: the cars whose set was new when fitted at a stop
    # (fresh-tyre delta); lapped_at_call: laps down from the last green lap's
    # timing, at each SC's call lap)


def lap_before_stops(run, lap_number):
    # lap_number up to its stop decisions; returns the loss factor of a stop at its end
    setup, race, circuit = run.setup, run.race, run.setup.circuit
    total, periods, sc_params = race.total_laps, run.periods, run.sc_params
    race.current_lap = lap_number
    period, role = race_lap_role(periods, lap_number)
    neutral = role in NEUTRAL_ROLES
    race.track_status = period.kind.upper() if neutral else "GREEN"
    race.safety_car = neutral and period.kind == "sc"
    race.neutral_lap_count = lap_number - period.start_lap + 1 if neutral else 0
    if role == "restart" and period.kind == "sc":
        race.racing_start_lap = lap_number
    if role == "first":
        # laps down from the last green lap's timing
        run.lapped_at_call = {car.driver for car in race.cars if car.laps_down > 0}
    run.history[lap_number] = start_of_lap_order(race)
    running = [car for car in race.cars if car.status == RUNNING]
    on_set = {car.driver: laps_on_set(car, car.driver in run.new_set) for car in running}
    # driver_pace depends on the driver, the lap's tyre, the lap and on_set
    # only: kept for the race's copies (the optimiser's other strategies)
    known = run.gain_context.setdefault("driver_pace", {})
    pace = {}
    for car in running:
        key = (car.driver, *lap_tyre(car), lap_number, on_set[car.driver])
        value = known.get(key)
        if value is None:
            value = known[key] = driver_pace(setup, car, lap_number, on_set[car.driver])
        pace[car.driver] = value
    clean_air = {
        car.driver: raw_lap_time(setup, car, lap_number, run.deviation[car.driver], run.grid_slot[car.driver],
                                 run.rng, on_set[car.driver], pace[car.driver])
        for car in running
    }
    mistakes = None
    if run.errors and not neutral and racing_lap_index(race) > 1:
        # a driver's mistake on a green racing lap (not on an out-lap)
        mistakes = {car.driver: error_loss(setup.driver_traits, car.driver, run.errors[car.driver], lap_number)
                    for car in running if car.pending_stop is None}
        for driver, loss in mistakes.items():
            clean_air[driver] += loss
    # The period's factor is on the car's own green pace; the lap noise
    # (and on lap 1 the start) stays on top. On a restart lap it is added
    # after the traffic, so the following model sees green-pace laps.
    # A factor of 1 adds nothing (t + 0.0 is t).
    factor = lap_time_factor(sc_params, period.kind, role) if period else 1.0
    extra = ({car.driver: (factor - 1) * green_pace(setup, car, lap_number) for car in running}
             if factor != 1.0 else None)
    if neutral and lap_number > 1:
        lap_times = neutralised_laps(race, {d: t + extra[d] for d, t in clean_air.items()} if extra else clean_air,
                                     run.traffic_rngs)
    else:
        # lap 1 has no battles either way: the start model orders the field
        lap_times = resolve_traffic(setup, race, clean_air, run.traffic_rngs, on_set, pace,
                                    run.gain_context["follow"], run.report_drivers, mistakes)
        if extra:
            lap_times = {d: t + extra[d] for d, t in lap_times.items()}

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
        # pace drop uses green laps only, as pit_data.add_pace_drop
        if lap_number > 1 and not was_out_lap and not neutral:
            fuel = FUEL_EFFECT_RACE_S * (total - lap_number + 1) / total
            run.stint_times[car.driver].append(lap_times[car.driver] - fuel)
        if run.retirements.get(car.driver) == lap_number:
            car.status = RETIRED
        elif lap_number == total:
            car.status = FINISHED
    update_timing(race)
    # SC bunching at the line, before this lap's stops: the call lap keeps
    # its gaps, each full lap closes the queue up, and the in-lap ends at
    # the restart gaps. A race that ends under SC keeps the queue it has.
    if neutral and period.kind == "sc" and role != "first" and lap_number < total:
        if lap_number == period.end_lap:
            bunch_field(race, sc_params, run.sc_rng)
        else:
            close_up_field(race, sc_params, run.lapped_at_call)
        update_timing(race)
    # log out-laps before this lap's stops, so a car pitting again at the
    # end of its out-lap keeps both stops; race_result reports only the
    # report drivers' stops
    record_rejoins(race, run.report_drivers)
    return stop_loss_factor(sc_params, periods, lap_number)


def run_stops(run, loss_factor, policies=None):
    # choose_stops on the run (policies: run.policies when None)
    return choose_stops(run.setup, run.race, run.history, run.pitted, run.used, run.stint_times, run.forced,
                        run.streams, run.life_factor, loss_factor, run.threats, run.gain_context,
                        run.policies if policies is None else policies)


def lap_after_stops(run, lap_number, loss_factor, stops):
    # lap_number's stops ({driver: (compound, tyre age)}) and its timing rows
    race, circuit = run.race, run.setup.circuit
    by_driver = {car.driver: car for car in race.cars}
    for driver, (compound, tyre_age) in stops.items():
        # both shares scale, so the in-lap / out-lap split keeps its proportions
        stop_rng = run.streams[driver].stop_rng(by_driver[driver].pit_stops + 1)
        in_lap_loss, out_lap_loss = split_pit_loss(circuit, sample_pit_loss(circuit, stop_rng))
        apply_pit_stop(by_driver[driver], compound, loss_factor * in_lap_loss, loss_factor * out_lap_loss,
                       tyre_age)
        by_driver[driver].pending_stop.update(track_status=race.track_status.lower(),
                                              neutral_lap_count=race.neutral_lap_count)
        run.used[driver].add(compound)
        run.stint_times[driver] = StintTimes()
        if tyre_age == 0:
            run.new_set.add(driver)
        else:
            run.new_set.discard(driver)
    run.pitted[lap_number] = set(stops)

    if stops:
        # without a stop nothing update_timing reads has changed since
        # lap_before_stops' last call, and it gives the same order and gaps
        update_timing(race)
    run.snapshots.extend(timing_rows(race, run.scenario_id, run.report_drivers))


def race_result(run):
    # the SimulatedRace of a run past its last lap; with run.report_drivers,
    # its snapshots, logs and strategies are those drivers' only (the pit
    # log's rows of their stops, the overtake log's battles they were in)
    race = run.race
    keep = run.report_drivers
    max_stint = run.setup.pit_model["constraints"]["max_stint_laps"]
    strategies, invalid = {}, {}
    for car in race.cars:
        if car.status != FINISHED or (keep is not None and car.driver not in keep):
            continue
        strategy = strategy_from_pit_log(
            car.driver, run.start_compounds[car.driver], car.lap, race.pit_log, run.start_tyre_age[car.driver]
        )
        strategies[car.driver] = strategy
        problems = validate_strategy(strategy, car.lap, max_stint)
        if problems:
            invalid[car.driver] = problems

    return LazySimulatedRace(
        race, run.snapshots, race.pit_log if keep is None else [r for r in race.pit_log if r["driver"] in keep],
        race.overtake_log if keep is None else
        [r for r in race.overtake_log if r["attacker"] in keep or r["defender"] in keep],
        strategies, invalid, run.periods)


def simulate_race(setup, rng, forced_strategies=None, retirements=None, scenario_id="sim", neutralisations=None):
    # forced_strategies: {driver: [Stint, ...] or strategy_generator.Candidate}
    # run as given (pit laps and compounds); a Candidate with a reaction
    # moves its stops by its rules (TargetPolicy). Everyone else uses the
    # pit decision model.
    # retirements: {driver: lap} retires the car at the end of that lap.
    # neutralisations: None samples SC/VSC periods from setup.safety_car;
    # a list of safety_car.Neutralisation runs those ([] = a green race).
    run = start_race(setup, rng, forced_strategies, retirements, scenario_id, neutralisations)
    for lap_number in range(1, run.race.total_laps + 1):
        loss_factor = lap_before_stops(run, lap_number)
        lap_after_stops(run, lap_number, loss_factor, run_stops(run, loss_factor))
    return race_result(run)


# ---------------------------------------------------------------- shared prefixes

class BlankSeed(ISeedSequence):
    # a seed for a bit generator whose state is set right after (copy_generator)
    def generate_state(self, n_words, dtype=np.uint32):
        return np.zeros(n_words, dtype=dtype)


BLANK_SEED = BlankSeed()


def copy_generator(generator):
    # copy.deepcopy(generator) at about a fifth of the cost: the bit
    # generator's state and a shallow copy of its seed sequence (spawn reads
    # and advances its own child count; the entropy pool is never written).
    # The twin is built on a blank seed, as its state is replaced at once.
    bits = generator.bit_generator
    twin = type(bits)(BLANK_SEED)
    twin.__setstate__((bits.state, copy.copy(bits.seed_seq)))
    return np.random.Generator(twin)


def copy_run(run):
    # an independent copy of a race in progress; the read-only parts are shared
    race = copy.copy(run.race)
    race.cars = []
    for car in run.race.cars:
        twin = copy.copy(car)
        twin.lap_end_times, twin.pit_laps = list(car.lap_end_times), list(car.pit_laps)
        twin.pending_stop = None if car.pending_stop is None else dict(car.pending_stop)
        race.cars.append(twin)
    race.pit_log, race.overtake_log = list(run.race.pit_log), list(run.race.overtake_log)
    # a stop's stream is drawn only while the stop is the car's next one
    # (stop_rng(pit_stops + 1)), so the streams of the stops already made
    # are shared, not copied
    made = {car.driver: car.pit_stops for car in run.race.cars}
    streams = {driver: CarStreams(s.pit_draws, copy_generator(s.traffic), s.stops,
                                  {k: v if k <= made.get(driver, 0) else copy_generator(v)
                                   for k, v in s._stop_streams.items()}, s._fresh_streams)
               for driver, s in run.streams.items()}
    return dataclasses.replace(
        run, rng=copy_generator(run.rng), race=race, sc_rng=copy_generator(run.sc_rng), streams=streams,
        traffic_rngs={driver: s.traffic for driver, s in streams.items()},
        used={d: set(v) for d, v in run.used.items()}, stint_times={d: v.copy() for d, v in run.stint_times.items()},
        history=dict(run.history), pitted=dict(run.pitted), snapshots=list(run.snapshots),
        threats=dict(run.threats), new_set=set(run.new_set), lapped_at_call=set(run.lapped_at_call),
        policies=dict(run.policies))


class Rider:
    # One forced strategy of the target in simulate_group: a fixed plan
    # (policy None) or a reactive one (its own TargetPolicy and its own
    # undercut threats, which only its own features read).
    def __init__(self, index, stints, policy):
        self.index, self.stints, self.policy = index, stints, policy
        self.plan = pit_laps(stints)
        self.threats = {}

    def needs_features(self, car, lap, neutral_lap_count):
        # policy_stop reads the features on this lap (or the cover rule reads
        # this lap's threat on the next); otherwise it returns False unread
        target = self.policy
        index = car.pit_stops
        if index >= len(target.laps):
            return False
        reaction, planned = target.reaction, target.laps[index]
        return (abs(lap - planned) <= reaction.window or lap >= planned or abs(lap + 1 - planned) <= reaction.window
                or (reaction.neutralised is not None and neutral_lap_count == 1))

    def decide(self, run, car, lap, loss_factor):
        # (compound, tyre age) of the target's stop at the end of `lap`, or
        # None: choose_stops' decision for this strategy on the shared state
        if self.policy is None:
            # the forced loop: the car's pit-in flag is `lap in` its plan
            if car.lap in self.plan:
                stint = self.stints[car.pit_stops + 1]
                return stint.compound, stint.start_age
            return None
        race = run.race
        if lap >= race.total_laps or not self.needs_features(car, lap, race.neutral_lap_count):
            return None
        target = self.policy
        upcoming = target.stints[min(car.pit_stops + 1, len(target.stints) - 1)]
        lag = self.threats.get(lap - 1)
        threats = {lap - 1: {car.driver: lag}} if lag is not None else {}
        features = pit_features(run.setup, race, [car], run.history, run.pitted, run.used, run.stint_times,
                                run.life_factor, loss_factor, threats, run.gain_context,
                                next_compounds={car.driver: upcoming.compound}, rules=target.reaction)
        self.threats[lap] = float(features["undercut_threat_behind_s"][0])
        if policy_stop(target, car, lap, features):
            policy_stopped(target, car.pit_stops, lap)
            stint = target.stints[car.pit_stops + 1]
            return stint.compound, stint.start_age
        return None


def simulate_group(setup, seed, driver, strategies, scenario_id="sim", neutralisations=None, report_drivers=None):
    # simulate_race(setup, default_rng(seed), {driver: strategy}) for every
    # strategy (stints or a Candidate; all with the same first stint), one
    # result per strategy, with the laps before the strategies' first
    # different decision simulated once. The target's decisions are made on
    # the shared state as choose_stops makes them (no random draw); where they
    # differ, the race is copied (copy_run) and each copy goes on with its
    # strategies, depth first. Results of strategies that decided alike are
    # the same object. The rows equal simulate_race's: the other cars never
    # read the target's plan, its reactive features or its threats.
    # report_drivers: the drivers the results report on (race_result; None
    # = every car; the optimiser reads only the target's).
    strategies = list(strategies)
    firsts = {(as_stints(getattr(s, "stints", s))[0].compound, as_stints(getattr(s, "stints", s))[0].start_age)
              for s in strategies}
    if len(firsts) != 1:
        raise ValueError(f"simulate_group needs one first stint, got {sorted(firsts)}")
    first = as_stints(getattr(strategies[0], "stints", strategies[0]))[:1]
    # the shared race: the target forced onto its first stint with no stop planned
    run = start_race(setup, np.random.default_rng(seed), {driver: first}, None, scenario_id, neutralisations)
    next(car for car in run.race.cars if car.driver == driver).pit_laps = []
    run.report_drivers = None if report_drivers is None else frozenset(report_drivers)
    bounds = setup_bounds(setup)
    riders = []
    for index, strategy in enumerate(strategies):
        stints = as_stints(getattr(strategy, "stints", strategy))
        reaction = getattr(strategy, "reaction", None)
        policy = None if reaction is None else TargetPolicy(
            stints, reaction, pit_laps(stints), bounds, setup.circuit["total_laps"], run.gain_context["pace"],
            sc_stop_min_laps())
        riders.append(Rider(index, stints, policy))
    results = [None] * len(strategies)
    for result, members in run_riders(run, driver, riders, 1):
        for rider in members:
            results[rider.index] = result
    return results


def run_riders(run, driver, riders, first_lap):
    # (SimulatedRace, riders) of each branch of run from first_lap on
    total = run.race.total_laps
    car = next(c for c in run.race.cars if c.driver == driver)
    for lap_number in range(first_lap, total + 1):
        loss_factor = lap_before_stops(run, lap_number)
        stops = run_stops(run, loss_factor)
        groups = {}
        if car.status == RUNNING:
            for rider in riders:
                groups.setdefault(rider.decide(run, car, lap_number, loss_factor), []).append(rider)
        else:
            groups[None] = riders
        branches = list(groups.items())
        for decision, members in branches[1:]:
            child = copy_run(run)
            lap_after_stops(child, lap_number, loss_factor, with_target_stop(stops, driver, decision, members))
            yield from run_riders(child, driver, members, lap_number + 1)
        decision, riders = branches[0]
        lap_after_stops(run, lap_number, loss_factor, with_target_stop(stops, driver, decision, riders))
    yield race_result(run), riders


def with_target_stop(stops, driver, decision, riders):
    # the lap's stops with the target's, in choose_stops' order (a fixed
    # plan's stop first, a reactive one's last)
    if decision is None:
        return stops
    if riders[0].policy is None:
        return {driver: decision, **stops}
    return {**stops, driver: decision}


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


def race_kind(periods):
    # validation subset: "green", "sc" (at least one SC) or "vsc only"
    kinds = {period.kind for period in periods}
    return "sc" if "sc" in kinds else ("vsc only" if kinds else "green")


def matched_sc_share(sc_counts, sc_stops, stops, mix=REAL_SC_COUNT_MIX):
    # % of stops under SC with the races reweighted to the real mix of races
    # with 0 / 1 / 2+ SCs; NaN when a group has no race
    group = np.minimum(np.asarray(sc_counts, dtype=int), len(mix) - 1)
    races = np.bincount(group, minlength=len(mix))
    if not races.all():
        return np.nan
    weight = (np.asarray(mix) / races)[group]
    return 100 * float(weight @ np.asarray(sc_stops) / (weight @ np.asarray(stops)))


def racing_battles(log, pit_log):
    # the overtake log's battles in which neither car is on its in-lap. The
    # real battle rows (overtake_data.extract_battles) drop every lap on which
    # either car is on an in-lap or an out-lap (a car on its out-lap never
    # fights here), so the pass counts compare like for like; at the line a
    # real car on its in-lap is in the pit lane (realism_gaps V13 §2, V14 §1)
    if log.empty or pit_log.empty:
        return log
    in_laps = pd.MultiIndex.from_arrays([pit_log["driver"], pit_log["lap"]])
    on_in_lap = (pd.MultiIndex.from_arrays([log["attacker"], log["lap"]]).isin(in_laps)
                 | pd.MultiIndex.from_arrays([log["defender"], log["lap"]]).isin(in_laps))
    return log[~on_in_lap]


def race_record(result, official, front):
    # everything the validation summary needs from one simulated race
    log, pit_log = result.overtake_log, result.pit_log
    racing = racing_battles(log, pit_log)
    return {
        "kind": race_kind(result.neutralisations),
        "sc_count": sum(period.kind == "sc" for period in result.neutralisations),
        "row": {
            **race_summary(result.race, official),
            "passes": racing["success"].sum(),
            "early_passes": racing.query(f"lap < {EARLY_PASS_LAPS}")["success"].sum(),
            "traffic_s_per_car": result.snapshots["traffic_penalty"].sum() / len(result.race.cars),
            "front_close_laps": front_close_laps(racing["attacker"], racing["gap"], front),
        },
        "stop_counts": [len(strategy) - 1 for strategy in result.strategies.values()],
        "first_stops": [strategy[0].laps for strategy in result.strategies.values() if len(strategy) > 1],
        "invalid": len(result.invalid),
        "times": lead_lap_times(result.race),
        "log": log,
        "stop_status": pit_log["track_status"].tolist() if len(pit_log) else [],
        "stop_neutral_lap": pit_log["neutral_lap_count"].tolist() if len(pit_log) else [],
    }


def summarise(records):
    table = pd.DataFrame([r["row"] for r in records])
    battles = pd.concat([r["log"] for r in records])
    stop_counts = [n for r in records for n in r["stop_counts"]]
    status = pd.Series([s for r in records for s in r["stop_status"]], dtype=object)
    neutral_lap = pd.Series([n for r in records for n in r["stop_neutral_lap"]], dtype=float)
    sc_stops = neutral_lap[status.eq("sc").to_numpy()]
    sc_counts = [r["sc_count"] for r in records]
    stops_under_sc = [r["stop_status"].count("sc") for r in records]
    summary = {
        "races": len(records),
        "winner": table["winner"].value_counts(normalize=True).mul(100).round(0).head(4).to_dict(),
        "winner_time": table["winner_time"].median(),
        "p10_gap": table["p10_gap"].median(),
        "spearman": table["spearman"].mean(),
        "position_mae": table["position_mae"].mean(),
        **stop_stats(stop_counts, [lap for r in records for lap in r["first_stops"]]),
        "invalid strategies %": 100 * sum(r["invalid"] for r in records) / len(stop_counts),
        "stops under SC %": 100 * status.eq("sc").mean(),
        "stops under SC %, real SC mix": matched_sc_share(
            sc_counts, stops_under_sc, [len(r["stop_status"]) for r in records]),
        "SCs per race": float(np.mean(sc_counts)),
        "stops per SC": sum(stops_under_sc) / sum(sc_counts) if sum(sc_counts) else np.nan,
        "stops under VSC %": 100 * status.eq("vsc").mean(),
        "SC stops on the call lap %": 100 * sc_stops.eq(1).mean() if len(sc_stops) else np.nan,
        "passes per race": table["passes"].mean(),
        f"passes, laps 1-{EARLY_PASS_LAPS - 1}": table["early_passes"].mean(),
        FAST_ATTACKER_LABEL: fast_attacker_share(
            battles["lap"], battles["gap"], battles["pace_advantage"]),
        FRONT_CLOSE_LABEL: table["front_close_laps"].mean(),
        "traffic time per car, s": table["traffic_s_per_car"].mean(),
        # median race time per driver over the races it finished on the lead lap
        "times": pd.DataFrame([r["times"] for r in records]).median().to_dict(),
    }
    spread = {
        "winner_time": table["winner_time"].quantile([0.1, 0.9]).tolist(),
        "p10_gap": table["p10_gap"].quantile([0.1, 0.9]).tolist(),
    }
    return summary, spread


def run_validation(setup, official, n_races=VALIDATION_RACES, seed=SEED):
    # {subset: (summary, spread)} for all races and for the green, SC and
    # VSC-only races; the periods are sampled (setup.safety_car)
    front = [d for d, position in official.items() if position <= FRONT_POSITIONS]
    records = [
        race_record(simulate_race(setup, np.random.default_rng(seed + run), scenario_id=f"sim_{run}"),
                    official, front)
        for run in range(n_races)
    ]
    subsets = {"all": records}
    for kind in ("green", "sc", "vsc only"):
        subsets[kind] = [r for r in records if r["kind"] == kind]
    return {name: summarise(subset) for name, subset in subsets.items() if subset}


def strategy_text(strategy):
    return " -> ".join(f"{s.compound[0]}{s.laps}" + (f"(+{s.start_age})" if s.start_age else "") for s in strategy)


def print_race(result, official_position):
    race = result.race
    print(f"{race.circuit_name} - simulated race, final classification "
          f"(track status at the flag: {race.track_status})\n")
    print(f"{'POS':>3}  {'DRV':<4} {'TEAM':<16} {'GAP':>10} {'STOPS':>5}  {'STRATEGY':<22} OFFICIAL")
    for car in race.cars:
        strategy = result.strategies.get(car.driver)
        print(
            f"P{car.position:<2}  {car.driver:<4} {car.team:<16} "
            f"{format_gap(car.gap_to_leader, car.laps_down, car.status):>10} {car.pit_stops:>5}  "
            f"{strategy_text(strategy) if strategy else '-':<22} P{official_position[car.driver]}"
        )
    periods = ", ".join(f"{p.kind.upper()} laps {p.start_lap}-{p.end_lap}" for p in result.neutralisations)
    print(f"\nSC/VSC: {periods or 'none (green race)'}")
    print("\nPit log:")
    columns = ["lap", "driver", "track_status", "old_compound", "new_compound", "old_tyre_age", "pit_loss",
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
    subsets = run_validation(setup, official)
    elapsed = time.perf_counter() - started
    real = real_reference(laps, results, setup.circuit, drivers)
    real_times = real.pop("times")
    # Monza 2024 had no SC or VSC; the pit model's 37-race check gives the
    # real share of stops under them
    real.update({"races": 1, "stops under SC %": REAL_STOPS_UNDER_SC_PCT, "stops under VSC %": REAL_STOPS_UNDER_VSC_PCT,
                 "stops under SC %, real SC mix": REAL_STOPS_UNDER_SC_PCT, "SCs per race": 17 / 37,
                 "stops per SC": REAL_STOPS_PER_SC,
                 "SC stops on the call lap %": REAL_SC_STOPS_ON_CALL_LAP_PCT})
    columns, biases = {}, {}
    for name, (simulated, spread) in subsets.items():
        # a driver's own race time is free of the "fastest of 19 draws" effect
        # that pulls the simulated winner time down
        times = simulated.pop("times")
        both = [d for d in real_times if d in times]
        bias = np.array([times[d] - real_times[d] for d in both])
        simulated["race time bias, lead-lap drivers"] = bias.mean()
        simulated["race time bias, official top 6"] = float(np.mean([b for d, b in zip(both, bias) if official[d] <= 6]))
        simulated["race time MAE, lead-lap drivers"] = np.abs(bias).mean()
        simulated["winner time p10-p90"] = "{:.1f} - {:.1f}".format(*spread["winner_time"])
        simulated["P10 gap p10-p90"] = "{:.1f} - {:.1f}".format(*spread["p10_gap"])
        columns[f"sim: {name}"] = simulated
        biases[name] = {d: round(float(b), 1) for d, b in sorted(zip(both, bias), key=lambda item: official[item[0]])}
    columns["real"] = real

    print(f"\nValidation: {VALIDATION_RACES} seeded races in {elapsed:.1f} s vs Monza 2024 (real lap times; "
          "subsets: no SC/VSC, at least one SC, VSC only)\n")
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(columns).to_string())
    print("\nRace time bias per driver (sim median - real, s), official order:")
    for name, bias in biases.items():
        print(f"{name}: {bias}")


if __name__ == "__main__":
    main()
