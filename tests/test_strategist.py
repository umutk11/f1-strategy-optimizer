from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.strategist import (
    PATH_STATS,
    STRATEGIST_TERMS,
    ReplaySample,
    fit_strategist,
    in_pit_window,
    later_clear_air,
    path_stats,
    race_reactions,
    stopped_probability,
    strategist_shift,
)

PARAMS = {
    "strength": 1.0,
    "weights": {"undercut_attempt": 0.8, "cover": 0.6, "stay_out": 0.5, "traffic": 0.4},
    "caps": {"undercut_attempt": 3.0, "cover": 3.0, "stay_out": 3.0, "traffic": 3.0},
    "blocked_cost_s": 1.6,
    "min_stint_laps": {"global": {"SOFT": 8, "MEDIUM": 10, "HARD": 12}, "circuits": {}},
}


def features(n=1, **values):
    # one or more deciding cars inside their pit window with no play at all
    base = {
        "in_pit_window": np.ones(n, dtype=bool),
        "undercut_projected_ahead": np.zeros(n, dtype=bool), "undercut_margin_ahead_s": np.zeros(n),
        "rejoin_cost_s": np.zeros(n), "rejoin_traffic_cost_s": np.zeros(n),
        "behind_pitted_lag1": np.zeros(n, dtype=bool), "threat_behind_lag1_s": np.zeros(n),
        "rejoin_clear_air": np.zeros(n, dtype=bool), "clear_air_later": np.zeros(n, dtype=bool),
        "overcut_value_s": np.zeros(n),
    }
    base.update({key: np.broadcast_to(np.asarray(value), (n,)).copy() for key, value in values.items()})
    return base


# ---------------------------------------------------------------- the shift

def test_no_play_no_shift():
    assert strategist_shift(features(3), PARAMS).tolist() == [0.0, 0.0, 0.0]


def test_undercut_attempt_raises_stop_probability():
    f = features(2, undercut_projected_ahead=[True, False], undercut_margin_ahead_s=[1.5, 1.5])
    shift = strategist_shift(f, PARAMS)
    assert shift[0] == pytest.approx(0.8 * 1.5) and shift[1] == 0.0
    base = np.array([0.05, 0.05])
    moved = stopped_probability(base, shift)
    assert moved[0] > 0.05 and moved[1] == 0.05


def test_cover_raises_it_with_the_threat_of_the_car_behind():
    f = features(3, behind_pitted_lag1=[True, True, False], threat_behind_lag1_s=[2.0, -1.0, 2.0])
    assert strategist_shift(f, PARAMS).tolist() == pytest.approx([0.6 * 2.0, 0.0, 0.0])


def test_traffic_lowers_it_and_clear_air_raises_it():
    # car 0: traffic now, clear air if it stays out a lap or more (stay out)
    # car 1: clear air now, traffic on every later lap (the gap closes: go now)
    # car 2: traffic now and later: nothing to gain by waiting (the baseline prices it)
    f = features(3, rejoin_clear_air=[False, True, False], clear_air_later=[True, False, False],
                 rejoin_traffic_cost_s=[2.0, -0.2, 2.0])
    shift = strategist_shift(f, PARAMS)
    assert shift[0] == pytest.approx(-0.4 * 2.0)
    assert shift[1] == pytest.approx(0.4 * (1.6 + 0.2))
    assert shift[2] == 0.0
    moved = stopped_probability(np.full(3, 0.05), shift)
    assert moved[0] < 0.05 < moved[1] and moved[2] == 0.05


def test_stay_out_lowers_it_when_the_overcut_pays_into_clear_air():
    f = features(2, overcut_value_s=[1.0, 1.0], clear_air_later=[True, False], rejoin_clear_air=[True, False])
    shift = strategist_shift(f, PARAMS)
    assert shift[0] == pytest.approx(-0.5 * 1.0)
    assert shift[1] == 0.0


def test_inputs_are_capped():
    f = features(1, undercut_projected_ahead=True, undercut_margin_ahead_s=20.0)
    assert strategist_shift(f, PARAMS)[0] == pytest.approx(0.8 * 3.0)


def test_outside_pit_window_no_shift():
    # [RF] every play at once, but the car may not move its stop: shift 0
    f = features(1, in_pit_window=False, undercut_projected_ahead=True, undercut_margin_ahead_s=2.0,
                 behind_pitted_lag1=True, threat_behind_lag1_s=2.0, rejoin_traffic_cost_s=3.0,
                 clear_air_later=True)
    assert strategist_shift(f, PARAMS).tolist() == [0.0]

    # the window: green, neither blocked nor forced, at least the minimum
    # stint, more than STAY_OUT_LAPS laps left
    from src.pit_decision import load_model, with_max_stint_limits

    model = with_max_stint_limits(load_model(), "Monza")
    state = {
        "compound": np.array(["MEDIUM"] * 6, dtype=object),
        "tyre_life": np.array([15.0, 15.0, 15.0, 5.0, 200.0, 15.0]),
        "laps_remaining": np.array([30, 30, 0, 30, 30, 3]), "total_laps": np.array([53] * 6),
        "track_status": np.array(["green", "sc", "green", "green", "green", "green"], dtype=object),
        "neutral_lap_count": np.array([0, 1, 0, 0, 0, 0]),
        "dry_compounds_used": np.array([2] * 6), "stops_so_far": np.array([1] * 6),
    }
    window = in_pit_window(state, model, np.array([10.0] * 6))
    # open / SC lap / at the flag (blocked) / below the minimum stint / worn out (forced) / 3 laps left
    assert window.tolist() == [True, False, False, False, False, False]


def test_shift_zero_is_exactly_the_base_probability():
    base = np.array([0.0, 1e-9, 0.031, 0.9999])
    assert np.array_equal(stopped_probability(base, np.zeros(4)), base)
    assert stopped_probability(0.03, 0.0) == 0.03


def test_strength_zero_is_off():
    f = features(1, undercut_projected_ahead=True, undercut_margin_ahead_s=2.0)
    assert strategist_shift(f, {**PARAMS, "strength": 0.0}).tolist() == [0.0]
    assert strategist_shift(f, None).tolist() == [0.0]


# ---------------------------------------------------------------- stay out k laps

def test_later_clear_air_moves_with_the_expected_pace():
    # car 1 starts 20 s behind car 0 and rejoins 25 s later: k laps later it
    # rejoins at 45 + 90k, car 0 crosses at 91k, 45 - k s ahead: never within 2.5 s
    start = np.array([0.0, 20.0])
    expected = np.array([91.0, 90.0])
    clear = later_clear_air(start, expected, np.array([1]), np.array([25.0]), laps=3)
    assert clear.shape == (1, 3)
    assert clear.tolist() == [[True, True, True]]
    # the other way round: the stopping car is the slower one ahead of a car
    # it rejoins 2.6 s ahead of now: k laps later the faster car is 1 s
    # closer each lap, so it is ahead and within 2.5 s from k = 1
    start = np.array([0.0, 27.6])
    expected = np.array([91.0, 90.0])
    clear = later_clear_air(start, expected, np.array([0]), np.array([25.0]), laps=3)
    # car 0 rejoins at 25 + 91k, car 1 crosses at 27.6 + 90k: car 1 is ahead
    # of the rejoin when 27.6 + 90k < 25 + 91k, i.e. k > 2.6
    assert clear.tolist() == [[True, True, False]]


def test_later_clear_air_draws_nothing():
    rng_state = np.random.get_state()
    a = later_clear_air(np.array([0.0, 1.0, 30.0]), np.array([90.0, 90.5, 91.0]), np.array([0, 1]),
                        np.array([25.0, 25.0]))
    b = later_clear_air(np.array([0.0, 1.0, 30.0]), np.array([90.0, 90.5, 91.0]), np.array([0, 1]),
                        np.array([25.0, 25.0]))
    assert np.array_equal(a, b)
    assert np.array_equal(np.random.get_state()[1], rng_state[1])


# ---------------------------------------------------------------- reaction moments

def reaction_race():
    # AAA leads BBB by 1.5 s, BBB leads CCC by 0.5 s on every lap; CCC stops
    # on lap 10 (a cover chance for BBB), AAA on lap 20 (an overcut chance for BBB)
    rows = []
    for lap in range(1, 31):
        order = ["AAA", "BBB", "CCC"]
        gaps = [np.nan, 1.5, 0.5]
        for i, driver in enumerate(order):
            rows.append({
                "driver": driver, "lap_number": lap, "position": i + 1, "total_laps": 30,
                "car_ahead": order[i - 1] if i and lap > 1 else None, "gap_ahead": gaps[i] if lap > 1 else np.nan,
                "car_behind": order[i + 1] if i + 1 < 3 and lap > 1 else None,
                "gap_behind": gaps[i + 1] if i + 1 < 3 and lap > 1 else np.nan,
                "pitted_this_lap": (driver, lap) in {("CCC", 10), ("AAA", 20), ("BBB", 22)},
                "track_status": "green", "wet_lap": False, "neutral_lap_count": 0,
            })
    return pd.DataFrame(rows)


def test_path_stats_follow_the_reaction_stats_definitions():
    from src.reaction_stats import cover_by_gap, overcut_success, undercut_success

    race = reaction_race()
    reactions = race_reactions(race)
    column = {name: i for i, name in enumerate(PATH_STATS)}
    # real stops of every car: the per-driver counts add up to reaction_stats'
    totals = sum(path_stats(reactions, d, [race.loc[race["driver"].eq(d) & race["pitted_this_lap"],
                                                    "lap_number"].tolist()], 30)[0]
                 for d in ("AAA", "BBB", "CCC"))
    cover = cover_by_gap(race.assign(race="r"))
    for label in ("0-1", "1-2", "2-3"):
        row = cover[cover["gap_bin"].eq(label)].iloc[0]
        assert totals[column[f"cover_opp_{label}"]] == row["attempts"]
        assert totals[column[f"cover_hit_{label}"]] == row["successes"]
        assert totals[column[f"base_opp_{label}"]] == row["base_pairs"]
        assert totals[column[f"base_hit_{label}"]] == row["base_stops"]
    for name, table in (("undercut", undercut_success(race.assign(race="r"))),
                        ("overcut", overcut_success(race.assign(race="r")))):
        for row in table[table["gap_bin"].ne("all")].itertuples():
            assert totals[column[f"{name}_{row.gap_bin}"]] == row.attempts, (name, row.gap_bin)
    # BBB covering on lap 11 instead of its real lap 22: a cover hit
    covered = path_stats(reactions, "BBB", [[11]], 30)[0]
    assert covered[column["cover_hit_0-1"]] == 1


# ---------------------------------------------------------------- the fit

def synthetic_sample(weights, paths=3000, laps=30, seed=0):
    # paths of independent laps; each lap has a base logit and at most one
    # play. The path statistics count the stops on the laps of each play.
    rng = np.random.default_rng(seed)
    n = paths * laps
    path = np.repeat(np.arange(paths), laps)
    base = np.tile(np.linspace(-5.0, -2.5, laps), paths)
    play = rng.integers(0, 6, n)  # 0-1 none, 2 undercut, 3 cover, 4 stay out, 5 traffic (+/-)
    x = np.zeros((n, len(STRATEGIST_TERMS)))
    x[play == 2, 0] = rng.uniform(0.5, 2.5, (play == 2).sum())
    x[play == 3, 1] = rng.uniform(0.5, 2.5, (play == 3).sum())
    x[play == 4, 2] = -rng.uniform(0.5, 2.5, (play == 4).sum())
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    x[play == 5, 3] = (sign * rng.uniform(0.5, 2.5, n))[play == 5]
    shift = x @ np.asarray(weights)
    y = rng.random(n) < 1 / (1 + np.exp(-(base + shift)))
    stats = np.zeros((paths, len(PATH_STATS)))
    column = {name: i for i, name in enumerate(PATH_STATS)}

    def add(name, values):
        stats[:, column[name]] = np.bincount(path, weights=values.astype(float), minlength=paths)

    add("cover_opp_0-1", play == 3)
    add("cover_hit_0-1", (play == 3) & y)
    add("base_opp_0-1", play <= 1)
    add("base_hit_0-1", (play <= 1) & y)
    add("undercut_0-1", (play == 2) & y)
    add("overcut_0-1", (play == 4) & y)
    add("undercut_1-2", (play == 5) & (x[:, 3] > 0) & y)
    add("undercut_2-3", (play == 5) & (x[:, 3] < 0) & y)
    counts = np.bincount(path, weights=y.astype(float), minlength=paths)
    for k, name in enumerate(["stops_0", "stops_1", "stops_2", "stops_3+"]):
        stats[:, column[name]] = np.minimum(counts, 3) == k
    lap = np.tile(np.arange(1, laps + 1), paths)
    first = pd.Series(np.where(y, lap, np.inf)).groupby(path).min().to_numpy()
    stats[:, column["first_stop"]] = np.where(np.isfinite(first), first / laps, np.nan)
    stats[:, column["stops"]] = counts
    frame = pd.DataFrame(stats, columns=PATH_STATS)
    frame["race_id"] = np.arange(paths) // 60
    frame["fold"] = frame["race_id"] % 3
    keep = np.any(x != 0, axis=1)
    sample = ReplaySample(frame, path[keep], base[keep], x[keep], y[keep], np.zeros(keep.sum()))
    return sample, frame


def test_fit_recovers_planted_params():
    planted = [1.0, 0.8, 0.6, 0.5]
    _, data = synthetic_sample(planted, seed=1)
    proposal, _ = synthetic_sample([0.0] * 4, seed=2)
    fit = fit_strategist(proposal, proposal.paths["fold"].to_numpy(), data)
    assert fit["weights"] == pytest.approx(planted, abs=0.2)
    # held-out folds: the fitted layer is closer to the data than the layer off
    folds = fit["folds"]
    assert (folds["Q_held_out"] < folds["Q_held_out_layer_off"]).all()


# ---------------------------------------------------------------- in the race simulator

@pytest.fixture(scope="module")
def monza_setup():
    from src.race_simulator import build_setup

    return build_setup("monza")


def race_frames(setup, seed):
    from src.race_simulator import simulate_race

    result = simulate_race(setup, np.random.default_rng(seed))
    return result.snapshots, result.pit_log, result.overtake_log


def test_zero_strength_is_byte_identical(monza_setup):
    # [RF] the layer at strength 0 (and with no config) races exactly as the baseline
    strong = {**PARAMS, "weights": {t: 2.0 for t in STRATEGIST_TERMS}}
    for seed in (0, 5):
        off = race_frames(replace(monza_setup, strategist=None), seed)
        zero = race_frames(replace(monza_setup, strategist={**strong, "strength": 0.0}), seed)
        for a, b in zip(off, zero):
            pd.testing.assert_frame_equal(a, b)
    # and it is not a no-op when on
    on = [race_frames(replace(monza_setup, strategist=strong), seed)[1] for seed in range(4)]
    off = [race_frames(replace(monza_setup, strategist=None), seed)[1] for seed in range(4)]
    assert any(not a.equals(b) for a, b in zip(on, off))


def test_rivals_draws_unchanged(monkeypatch, monza_setup):
    # CRN: the layer draws nothing. Every car's pre-drawn pit uniforms and the
    # race's SC/VSC periods are the same with the layer on and off, and every
    # decision uses the car's own pre-drawn uniform.
    import src.race_simulator as simulator
    from src.race_simulator import simulate_race

    real_decide, real_streams = simulator.decide_pit, simulator.car_streams
    strong = {**PARAMS, "weights": {t: 2.0 for t in STRATEGIST_TERMS}}

    def run(strategist):
        seen = {"calls": []}

        def recording(features, model, rng, uniforms=None, **kwargs):
            assert rng is None
            seen["calls"].append(list(uniforms))
            return real_decide(features, model, rng, uniforms, **kwargs)

        def streams(*args):
            seen["streams"] = real_streams(*args)
            return seen["streams"]

        monkeypatch.setattr(simulator, "decide_pit", recording)
        monkeypatch.setattr(simulator, "car_streams", streams)
        result = simulate_race(replace(monza_setup, strategist=strategist), np.random.default_rng(11))
        return result, seen

    on, seen_on = run(strong)
    off, seen_off = run(None)
    assert on.neutralisations == off.neutralisations
    assert seen_on["streams"].keys() == seen_off["streams"].keys()
    for driver, stream in seen_on["streams"].items():
        assert np.array_equal(stream.pit_draws, seen_off["streams"][driver].pit_draws)
    assert seen_on["calls"][0] == seen_off["calls"][0]
    draws = {float(u) for s in seen_on["streams"].values() for u in s.pit_draws}
    assert all(float(u) in draws for call in seen_on["calls"] for u in call)


def test_projection_only_for_cars_inside_their_pit_window(monkeypatch, monza_setup):
    # [RF] a car whose stop is forced or blocked is not projected
    import src.race_simulator as simulator
    from src.race_simulator import simulate_race

    projected = []
    real_project = simulator.project_rejoin
    real_bounds = simulator.rejoin_bounds
    real_forced = simulator.forced_and_blocked

    def project(*args, **kwargs):
        projected.append(len(np.atleast_1d(kwargs["stopping"])))
        return real_project(*args, **kwargs)

    def bounds(*args, **kwargs):
        # the deciding cars' rejoin starts at its bounds (DeferredRejoin)
        projected.append(len(np.atleast_1d(args[4])))
        return real_bounds(*args, **kwargs)

    def forced_every_other(features, model):
        forced, blocked = real_forced(features, model)
        forced = np.array(np.broadcast_to(forced, np.shape(features["tyre_life"])))
        forced[::2] = True
        return forced, blocked

    monkeypatch.setattr(simulator, "project_rejoin", project)
    monkeypatch.setattr(simulator, "rejoin_bounds", bounds)
    monkeypatch.setattr(simulator, "forced_and_blocked", forced_every_other)
    simulate_race(replace(monza_setup, strategist=None), np.random.default_rng(2))
    assert projected and all(n <= 10 for n in projected)
