from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Tracked copies of the few inputs from the git-ignored data/raw and
# data/cache that the simulator and the backtest read, so a fresh clone runs
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"


def first_existing(*paths):
    # the first path that exists, else the first one (a read then names the tracked copy)
    return next((path for path in paths if Path(path).exists()), paths[0])


def exit_if_missing(paths, how):
    # a CLI whose inputs are not in git stops with what to run, not a traceback
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise SystemExit(f"Missing input data: {', '.join(missing)}\n{how}")


PROCESSED_LAPS_PATH = PROJECT_ROOT / "data" / "processed" / "monza_2024_laps.csv"
RESULTS_PATH = first_existing(REFERENCE_DIR / "monza_2024_race_results.csv",
                              PROJECT_ROOT / "data" / "raw" / "monza_2024_race_results.csv")
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RUNNING = "RUNNING"
FINISHED = "FINISHED"
RETIRED = "RETIRED"

SNAPSHOT_COLUMNS = [
    "scenario_id",
    "lap",
    "sector",
    "driver",
    "position",
    "total_time",
    "gap_to_leader",
    "interval_to_ahead",
    "laps_down",
    "compound",
    "tyre_age",
    "status",
    "safety_car",
    "pit_in",
    "pit_out",
    "traffic_penalty",
    # appended in Phase 7b: "GREEN" / "SC" / "VSC" on the lap, and the lap of the period (0 on green laps)
    "track_status",
    "neutral_lap_count",
]


@dataclass
class CarState:
    driver: str
    team: str
    lap: int = 0
    # last completed sector of the current lap; the simulation is lap based for now
    sector: int = 0
    total_time: float = 0.0
    # measured in laps
    distance_completed: float = 0.0
    compound: str = ""
    tyre_age: int = 0
    pit_stops: int = 0
    status: str = RUNNING
    position: int = 0
    gap_to_leader: float = 0.0
    interval_to_ahead: float = 0.0
    laps_down: int = 0
    # total_time at the end of each completed lap, used to compare cars on the same line
    lap_end_times: list = field(default_factory=list)
    # planned laps on which the car enters the pits
    pit_laps: list = field(default_factory=list)
    # True when the lap just completed is a pit-in lap
    pit_in: bool = False
    # True when the lap just completed is the out-lap after a stop
    pit_out: bool = False
    # pit loss still to be added to the next lap (the out-lap)
    out_lap_loss: float = 0.0
    # details of the stop in progress, written to RaceState.pit_log on rejoin
    pending_stop: dict = None
    # seconds that traffic added to the lap just completed (0 in clean air)
    traffic_penalty: float = 0.0
    # (defender, lap, drs_laps) of the last lap the car started within DRS
    # range of a car on its lap, else None (race_simulator.drs_laps)
    drs_pair: tuple = None


@dataclass
class RaceState:
    circuit_name: str
    total_laps: int
    cars: list
    current_lap: int = 0
    # status of the current lap: "GREEN", "SC" or "VSC" (a period's call lap to its last lap)
    track_status: str = "GREEN"
    safety_car: bool = False
    # lap of the current SC/VSC period (1 = call lap), 0 on green laps
    neutral_lap_count: int = 0
    # first lap of the current racing run: lap 1 or the last SC restart lap
    racing_start_lap: int = 1
    # one entry per completed pit stop, see record_rejoins
    pit_log: list = field(default_factory=list)
    # one entry per battle (attacker within MAX_ATTACK_GAP_S), see race_simulator.resolve_traffic
    overtake_log: list = field(default_factory=list)


def create_cars(results, start_compounds, start_tyre_age=None):
    # a grid position of 0 means a pit-lane start, so those cars start at the back
    grid = results[["Abbreviation", "TeamName", "GridPosition"]].copy()
    grid["GridOrder"] = grid["GridPosition"].where(grid["GridPosition"] > 0, float("inf"))
    grid = grid.sort_values(["GridOrder", "Abbreviation"])

    start_tyre_age = start_tyre_age or {}
    cars = []
    for position, row in enumerate(grid.itertuples(index=False), start=1):
        cars.append(CarState(
            driver=row.Abbreviation,
            team=row.TeamName,
            compound=start_compounds[row.Abbreviation],
            tyre_age=start_tyre_age.get(row.Abbreviation, 0),
            position=position,
        ))
    return cars


def is_pit_in_lap(car, lap):
    return lap in car.pit_laps


def complete_lap(car, lap_time):
    car.pit_out = car.out_lap_loss > 0
    car.total_time += lap_time + car.out_lap_loss
    car.out_lap_loss = 0.0
    car.lap += 1
    car.sector = 3
    car.distance_completed = float(car.lap)
    car.tyre_age += 1
    car.lap_end_times.append(car.total_time)
    car.pit_in = is_pit_in_lap(car, car.lap)


def apply_pit_stop(car, new_compound, in_lap_loss, out_lap_loss, new_tyre_age=0):
    # Called at the end of the in-lap, after complete_lap. The car is stationary
    # while the clock runs, so only time is added, never distance. The in-lap
    # share goes onto the lap just completed, the rest onto the out-lap.
    car.total_time += in_lap_loss
    car.lap_end_times[-1] = car.total_time
    car.out_lap_loss = out_lap_loss
    car.pit_in = True
    if car.lap not in car.pit_laps:
        car.pit_laps.append(car.lap)
    car.pending_stop = {
        "lap": car.lap,
        "driver": car.driver,
        "old_compound": car.compound,
        "new_compound": new_compound,
        "old_tyre_age": car.tyre_age,
        "new_tyre_age": new_tyre_age,
        "pit_loss": in_lap_loss + out_lap_loss,
        "position_before": car.position,
    }
    car.compound = new_compound
    # complete_lap adds 1, so the out-lap shows TyreLife 1 as in FastF1
    car.tyre_age = new_tyre_age
    car.pit_stops += 1


def road_neighbours(race, car):
    # Cars that crossed the line just before and just after `car` did, on any
    # lap, so a lapped car can be the neighbour. A car whose next crossing is
    # not simulated yet (one lapping `car`) cannot be the car behind.
    ahead = behind = None
    gap_ahead = gap_behind = float("inf")
    for other in race.cars:
        if other is car or other.status == RETIRED:
            continue
        before = [t for t in other.lap_end_times if t <= car.total_time]
        after = [t for t in other.lap_end_times if t > car.total_time]
        if before and car.total_time - before[-1] < gap_ahead:
            ahead, gap_ahead = other.driver, car.total_time - before[-1]
        if after and after[0] - car.total_time < gap_behind:
            behind, gap_behind = other.driver, after[0] - car.total_time
    return (
        ahead, gap_ahead if ahead else float("nan"),
        behind, gap_behind if behind else float("nan"),
    )


def record_rejoins(race, drivers=None):
    # call after update_timing on every lap; logs cars that just did an out-lap
    # (drivers: only these cars' stops are logged; None = every car's)
    for car in race.cars:
        if not car.pit_out or car.pending_stop is None:
            continue
        if drivers is not None and car.driver not in drivers:
            car.pending_stop = None
            continue
        ahead, gap_ahead, behind, gap_behind = road_neighbours(race, car)
        race.pit_log.append({
            **car.pending_stop,
            "position_after": car.position,
            "rejoin_ahead": ahead,
            "gap_ahead": round(gap_ahead, 3),
            "rejoin_behind": behind,
            "gap_behind": round(gap_behind, 3),
        })
        car.pending_stop = None


def time_behind(car, other):
    # time between `other` and `car` crossing the line of the lap `car` last finished
    return car.total_time - other.lap_end_times[car.lap - 1]


def update_timing(race):
    # retired cars go to the back; others by distance, then by who got there first
    race.cars.sort(key=lambda car: (
        car.status == RETIRED,
        -car.distance_completed,
        car.total_time,
    ))

    leader = race.cars[0]
    leader_lap_time = (
        leader.lap_end_times[-1] - leader.lap_end_times[-2]
        if leader.lap >= 2 else leader.total_time
    )

    # time_behind inlined: the line times of the leader and the car ahead
    leader_ends = leader.lap_end_times
    ahead = None
    for index, car in enumerate(race.cars):
        car.position = index + 1

        if car.status == RETIRED or car.lap == 0:
            car.gap_to_leader = float("nan") if car.status == RETIRED else 0.0
            car.interval_to_ahead = car.gap_to_leader
            car.laps_down = 0
            ahead = car
            continue

        if index > 0:
            line = car.lap - 1
            car.gap_to_leader = gap = car.total_time - leader_ends[line]
            car.interval_to_ahead = car.total_time - ahead.lap_end_times[line]
        else:
            car.gap_to_leader = gap = 0.0
            car.interval_to_ahead = 0.0
        if car.status == FINISHED:
            # at the flag laps down is a lap count; the gap can exceed a
            # leader lap after a late stop or slow last lap
            car.laps_down = leader.lap - car.lap
        else:
            # a car is a lap down when it is a full leader lap behind on the same line
            car.laps_down = int(gap // leader_lap_time)
        ahead = car


def format_gap(gap, laps_down, status=RUNNING):
    if status == RETIRED:
        return "DNF"
    if laps_down > 0:
        return f"+{laps_down} LAP" + ("S" if laps_down > 1 else "")
    if gap == 0:
        return "LEADER"
    return f"+{gap:.3f}"


def timing_rows(race, scenario_id, drivers=None):
    # one tuple per car in SNAPSHOT_COLUMNS order (cheaper than dicts for a
    # DataFrame with those columns); drivers: only those cars' rows (None = all)
    return [
        (scenario_id, race.current_lap, car.sector, car.driver, car.position, round(car.total_time, 3),
         round(car.gap_to_leader, 3), round(car.interval_to_ahead, 3), car.laps_down, car.compound, car.tyre_age,
         car.status, race.safety_car, car.pit_in, car.pit_out, round(car.traffic_penalty, 3), race.track_status,
         race.neutral_lap_count)
        for car in race.cars if drivers is None or car.driver in drivers
    ]


def timing_snapshot(race, scenario_id):
    return [dict(zip(SNAPSHOT_COLUMNS, row)) for row in timing_rows(race, scenario_id)]


def replay_race(laps, results, circuit_name, total_laps, scenario_id="replay"):
    # feed real lap times into the timing system to check ordering and gaps
    first_laps = laps[laps["LapNumber"] == 1].set_index("Driver")
    cars = create_cars(results, first_laps["Compound"].to_dict())
    race = RaceState(circuit_name=circuit_name, total_laps=total_laps, cars=cars)
    if "IsPitInLap" in laps.columns:
        pit_in_laps = laps[laps["IsPitInLap"].astype(bool)]
        for car in cars:
            driver_laps = pit_in_laps.loc[pit_in_laps["Driver"] == car.driver, "LapNumber"]
            car.pit_laps = driver_laps.astype(int).tolist()

    retired = set(results.loc[results["Status"] == "Retired", "Abbreviation"])
    last_lap = laps.groupby("Driver")["LapNumber"].max().to_dict()
    laps_by_key = laps.set_index(["Driver", "LapNumber"])

    snapshots = []
    for lap_number in range(1, total_laps + 1):
        race.current_lap = lap_number
        race.safety_car = bool(
            laps.loc[laps["LapNumber"] == lap_number, "IsSafetyCarLap"].any()
        )
        race.track_status = "SC" if race.safety_car else "GREEN"
        race.neutral_lap_count = race.neutral_lap_count + 1 if race.safety_car else 0

        for car in race.cars:
            if (car.driver, lap_number) not in laps_by_key.index:
                # no lap completed (retired), so no pit-in on this lap
                car.pit_in = car.pit_out = False
                continue
            lap = laps_by_key.loc[(car.driver, lap_number)]
            complete_lap(car, lap["LapTimeSeconds"])
            car.compound = lap["Compound"]
            car.tyre_age = int(lap["TyreLife"])
            car.pit_stops = int(lap["StintNumber"]) - 1
            # real lap times already contain the pit loss; only flag the out-lap
            car.pit_out = bool(lap.get("IsPitOutLap", False))
            if car.driver in retired and lap_number == last_lap[car.driver]:
                car.status = RETIRED

        if lap_number == total_laps:
            for car in race.cars:
                if car.status == RUNNING:
                    car.status = FINISHED

        update_timing(race)
        snapshots.extend(timing_snapshot(race, scenario_id))

    return race, pd.DataFrame(snapshots, columns=SNAPSHOT_COLUMNS)


def main():
    from src.pace_model import load_circuit

    circuit = load_circuit("monza")
    laps = pd.read_csv(PROCESSED_LAPS_PATH)
    results = pd.read_csv(RESULTS_PATH)

    race, snapshots = replay_race(
        laps, results, circuit["circuit_name"], circuit["total_laps"]
    )

    official = results.set_index("Abbreviation")["Position"].astype(int)
    print(f"{race.circuit_name} - final timing after lap {race.current_lap}\n")
    print(f"{'POS':>3}  {'DRV':<4} {'TEAM':<16} {'GAP':>10} {'INT':>10}  OFFICIAL")
    for index, car in enumerate(race.cars):
        interval = ""
        if index > 0:
            ahead = race.cars[index - 1]
            interval = format_gap(
                car.interval_to_ahead, car.laps_down - ahead.laps_down, car.status
            )
        print(
            f"P{car.position:<2}  {car.driver:<4} {car.team:<16} "
            f"{format_gap(car.gap_to_leader, car.laps_down, car.status):>10} "
            f"{interval:>10}  P{official[car.driver]}"
        )

    matches = sum(car.position == official[car.driver] for car in race.cars)
    print(f"\nPositions matching the official result: {matches}/{len(race.cars)}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    snapshots.to_csv(OUTPUTS_DIR / "timing_snapshots.csv", index=False)


if __name__ == "__main__":
    main()
