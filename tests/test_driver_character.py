import math

import numpy as np
import pandas as pd
import pytest

from src import driver_character as dc
from src import driver_traits


# ---------------------------------------------------------------- plain words

def test_rating_side_reads_the_research_rating():
    assert dc.rating_side("strong H") == 1
    assert dc.rating_side("average-strong L") == 1
    assert dc.rating_side("average M") == 0
    assert dc.rating_side("weak-average M") == -1
    assert dc.rating_side("weak H") == -1


def test_plain_words_lists_strengths_and_weaknesses_by_confidence():
    raw = {"drivers": {"AAA": {
        "start_s": {"research": "weak M"},
        "attack": {"research": "strong L"},
        "defence": {"research": "strong H"},
        "error_multiplier": {"research": "average M"},
    }}}
    strengths, weaknesses = dc.plain_words(raw, "AAA")
    # high confidence first
    assert strengths == [dc.WORDS["defence"][0], dc.WORDS["attack"][0]]
    assert weaknesses == [dc.WORDS["start_s"][1]]
    assert dc.plain_words(raw, "ZZZ") == ([], [])


def test_every_driver_of_the_traits_file_has_words():
    raw = dc.read_raw_traits()
    for driver in raw["drivers"]:
        strengths, weaknesses = dc.plain_words(raw, driver)
        assert all(isinstance(w, str) and w for w in strengths + weaknesses)
    # the research's best-known cases
    assert dc.WORDS["start_s"][1] in dc.plain_words(raw, "NOR")[1]
    assert dc.WORDS["defence"][0] in dc.plain_words(raw, "VER")[0]


# ---------------------------------------------------------------- one race

def snapshot_rows(driver, laps, pit_in=(), lap_time=lambda lap, age: 80.0, finished_after=None):
    rows, total, age = [], 0.0, 0
    for lap in range(1, laps + 1):
        age += 1
        done = finished_after is not None and lap > finished_after
        if not done:
            total += lap_time(lap, age)
        rows.append({"driver": driver, "lap": lap, "total_time": total, "tyre_age": age,
                     "pit_in": lap in pit_in, "pit_out": lap - 1 in pit_in, "traffic_penalty": 0.0,
                     "track_status": "GREEN", "status": "FINISHED" if done else "RUNNING", "position": 1})
        if lap in pit_in:
            age = 0
    return rows


def test_stop_sums_read_the_first_stop_lap_and_the_old_sets_age():
    # as the simulator logs it: the stop lap's snapshot already shows the new
    # set (age 0); AAA starts on a 2-lap-old set and stops after laps 15 and 30
    rows = []
    for driver, stops, start_age in (("AAA", (15, 30), 2), ("BBB", (20,), 0), ("CCC", (), 0)):
        age = start_age
        for lap in range(1, 41):
            age = 0 if lap in stops else age + 1
            rows.append({"driver": driver, "lap": lap, "tyre_age": age, "pit_in": lap in stops})
    sums = dc.stop_sums(pd.DataFrame(rows))
    assert sums.loc["AAA", "first_stop_sum"] == 15 and sums.loc["BBB", "first_stop_sum"] == 20
    assert sums.loc["AAA", "stop_life_sum"] == 17 + 15 and sums.loc["AAA", "stops"] == 2
    assert sums.loc["BBB", "stop_life_sum"] == 20 and "CCC" not in sums.index


def test_clean_laps_drop_lap_one_pit_laps_and_laps_after_the_flag():
    snaps = pd.DataFrame(snapshot_rows("AAA", 12, pit_in=(5,), finished_after=10))
    laps = dc.clean_laps(snaps)
    # lap 1, the in-lap 5, the out-lap 6, and 11-12 after the flag go
    assert laps["lap"].tolist() == [2, 3, 4, 7, 8, 9, 10]
    assert laps["stint"].tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert np.allclose(laps["clean_s"], 80.0)


def test_clean_laps_skip_the_first_green_lap_after_a_neutralised_one():
    rows = snapshot_rows("AAA", 6)
    rows[2]["track_status"] = "SC"
    laps = dc.clean_laps(pd.DataFrame(rows))
    assert laps["lap"].tolist() == [2, 5, 6]


def test_clean_laps_take_the_traffic_part_off():
    rows = snapshot_rows("AAA", 4)
    rows[2]["traffic_penalty"] = 0.7
    laps = dc.clean_laps(pd.DataFrame(rows)).set_index("lap")
    assert laps.loc[3, "lap_s"] == pytest.approx(80.0)
    assert laps.loc[3, "clean_s"] == pytest.approx(79.3)


def test_stint_fit_recovers_the_slope_and_flags_a_mistake():
    rows = snapshot_rows("AAA", 20, lap_time=lambda lap, age: 80.0 + 0.05 * age + (6.0 if lap == 12 else 0.0))
    laps, mistake = dc.stint_fit(dc.clean_laps(pd.DataFrame(rows)))
    assert laps.loc[mistake, "lap"].tolist() == [12]
    fit = laps[~mistake]
    assert (fit["dx"] * fit["dy"]).sum() / (fit["dx"] ** 2).sum() == pytest.approx(0.05)
    assert np.allclose(fit["residual"], 0.0, atol=1e-9)


def test_stint_fit_skips_short_stints():
    rows = snapshot_rows("AAA", 12, pit_in=(4,))
    laps, _ = dc.stint_fit(dc.clean_laps(pd.DataFrame(rows)))
    # stint 0 has laps 2-3 only
    assert set(laps["stint"]) == {1}


def test_trait_lifts_invert_the_logit_offset():
    battles = pd.DataFrame({"attacker": ["A"], "defender": ["B"], "probability": [0.5]})
    lifts = dc.trait_lifts(battles, lambda a, d: (0.15, 0.2))
    assert lifts["attack_lift"][0] == pytest.approx(0.5 - 1 / (1 + math.exp(0.15)))
    # a stronger defence makes the pass less likely
    assert lifts["defence_lift"][0] == pytest.approx(0.5 - 1 / (1 + math.exp(-0.2)))
    assert lifts["defence_lift"][0] < 0
    assert dc.trait_lifts(battles, None) == {"attack_lift": 0.0, "defence_lift": 0.0}


# ---------------------------------------------------------------- effects

def sums(**columns):
    # (seeds, drivers, SUM_COLUMNS) array with the given columns
    shape = next(iter(columns.values())).shape
    out = np.zeros(shape + (len(dc.SUM_COLUMNS),))
    for name, values in columns.items():
        out[..., dc.SUM_COLUMNS.index(name)] = values
    return out


def test_metrics_are_ratios_of_sums():
    totals = sums(races=np.array([10.0]), places_gained=np.array([5.0]), sxy=np.array([2.0]),
                  sxx=np.array([40.0]), ss_res=np.array([9.0]), dof=np.array([100.0]),
                  passes=np.array([3.0]), attacks=np.array([12.0]), held_loss=np.array([4.0]),
                  held_laps=np.array([8.0]))
    m = dc.metrics(totals)
    assert m["lap1_places"][0] == pytest.approx(0.5)
    assert m["deg_slope"][0] == pytest.approx(0.05)
    assert m["lap_sd"][0] == pytest.approx(0.3)
    assert m["pass_rate"][0] == pytest.approx(0.25)
    assert m["traffic_loss"][0] == pytest.approx(0.5)


def test_bootstrap_effect_is_paired():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(50, 2))
    races = np.ones((50, 2))
    off = sums(races=races, places_gained=noise)
    on = sums(races=races, places_gained=noise + np.array([1.0, 0.0]))
    effect, se, value_on, value_off = dc.bootstrap_effects(on, off, n=200)["lap1_places"]
    # the shared noise cancels: the effect is exact and its SE zero
    assert effect == pytest.approx([1.0, 0.0])
    assert se == pytest.approx([0.0, 0.0], abs=1e-12)
    assert value_on - value_off == pytest.approx(effect)


def test_expected_effects_follow_the_trait_units():
    traits = {"drivers": {"A": {**driver_traits.NEUTRAL, "start_s": -0.61, "follow_loss_s": 0.02,
                                "error_multiplier": 2.0, "attack": 0.1}},
              "errors": {"base_per_lap": 0.001, "mean_rate": 0.05}}
    off = sums(races=np.array([10.0]), laps=np.array([500.0]), attacks=np.array([4.0]),
               attack_pq=np.array([1.0]), ss_res=np.array([1.0]), dof=np.array([1.0]))
    expected = dc.expected_effects(traits, ["A"], off)
    assert expected["lap1_places"][0] == pytest.approx(1.0)
    assert expected["traffic_loss"][0] == pytest.approx(0.02)
    assert expected["mistakes"][0] == pytest.approx(0.001 * 2.0 * 50)
    assert expected["pass_lift"][0] == pytest.approx(0.1 * 0.25)
    assert expected["deg_slope"][0] == pytest.approx(0.0)


def test_a_neutral_trait_value_has_no_expected_direction():
    traits = {"drivers": {"A": dict(driver_traits.NEUTRAL), "B": {**driver_traits.NEUTRAL, "error_multiplier": 1.2}},
              "errors": {"base_per_lap": 0.001, "loss_quantiles_s": (5.0, 6.0), "field_cost_s": 0.0}}
    assert dc.is_neutral(traits, "A", "error_multiplier")
    assert not dc.is_neutral(traits, "B", "error_multiplier")


def test_expected_stint_effect_is_the_factor_share_of_the_traits_off_stint():
    traits = {"drivers": {"A": {**driver_traits.NEUTRAL, "stint_length_multiplier": 1.05}},
              "errors": {"base_per_lap": 0.001, "mean_rate": 0.05}}
    off = sums(races=np.array([10.0]), first_stop_sum=np.array([180.0]), first_stops=np.array([10.0]),
               stop_life_sum=np.array([400.0]), stops=np.array([20.0]))
    expected = dc.expected_effects(traits, ["A"], off)
    assert expected["first_stop_lap"][0] == pytest.approx(0.05 * 18)
    assert expected["stop_tyre_life"][0] == pytest.approx(0.05 * 20)


# ---------------------------------------------------------------- the simulator

@pytest.fixture(scope="module")
def arms():
    on, off, drivers = dc.run_arms(12, seed=0, workers=1)
    setup, _ = dc.build_setups()
    return on, off, drivers, setup


def test_build_setups_switch_only_the_traits():
    on_setup, off_setup = dc.build_setups()
    assert on_setup.driver_traits is not None and off_setup.driver_traits is None
    assert driver_traits.DRIVER_TRAITS is True


def test_race_sums_cover_the_grid(arms):
    on, off, drivers, setup = arms
    assert on.shape == off.shape == (12, len(setup.grid), len(dc.SUM_COLUMNS))
    assert drivers == sorted(setup.grid["Abbreviation"])
    places = dc.SUM_COLUMNS.index("places_gained")
    # lap 1 only reorders the grid
    assert np.allclose(on[..., places].sum(axis=1), 0.0)
    assert (on[..., dc.SUM_COLUMNS.index("laps")] > 0).all()
    # every car stops at least once (two-compound rule)
    assert (on[..., dc.SUM_COLUMNS.index("first_stops")] == 1).all()
    # without traits there are no trait lifts
    assert not off[..., dc.SUM_COLUMNS.index("attack_lift")].any()


def test_start_trait_moves_lap_one_the_expected_way(arms):
    on, off, drivers, setup = arms
    table = dc.character_table(on, off, drivers, setup.driver_traits, dc.read_raw_traits(), 0.048)
    start = table[table["metric"].eq("lap1_places")].set_index("driver")
    # NOR (start +0.40 s, the research's worst starter) loses places, PIA (-0.31 s) gains
    assert start.loc["NOR", "effect"] < 0 < start.loc["PIA", "effect"]
    assert np.corrcoef(start["effect"], start["expected"])[0, 1] > 0.8
    assert set(table["metric"]) == set(dc.METRICS)
    assert len(table) == len(dc.METRICS) * len(drivers)
    assert (table["races"] == 12).all()
    summary = dc.direction_summary(table)
    assert summary["metric"].tolist() == list(dc.METRICS)


def test_stored_table_shows_the_visible_traits():
    table = dc.load_character()
    if table is None:
        pytest.skip("outputs/driver_character.csv not computed")
    summary = dc.direction_summary(table).set_index("metric")
    # starts, consistency and the battle lifts show the expected way for most drivers
    for metric in ("lap1_places", "lap_sd", "pass_lift", "concede_lift"):
        row = summary.loc[metric]
        assert row["visible_right_way"] >= 0.8 * row["drivers_with_trait"], metric
