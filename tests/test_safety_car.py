import numpy as np
import pandas as pd
import pytest

from src.safety_car import (
    KINDS,
    Neutralisation,
    circuit_sc_params,
    drs_delay_laps,
    empirical_pmf,
    fit_bin_rates,
    fit_gap_step,
    lap_hazards,
    lap_role,
    lap_time_factor,
    leader_lap_at,
    load_safety_car_model,
    neutralisation_events,
    pit_loss_factor,
    queue_gaps,
    risk_laps,
    sample_neutralisations,
    sample_restart_gaps,
)


@pytest.fixture(scope="module")
def model():
    return load_safety_car_model()


@pytest.fixture(scope="module")
def monza(model):
    return circuit_sc_params(model, "monza")


def expected_counts(params, total_laps):
    # exact expected number of calls per kind: probability that each lap is
    # free (not inside a period) times its hazard, durations cut at the flag
    hazards = lap_hazards(params, total_laps)
    free = np.zeros(total_laps + 2)
    free[1] = 1.0
    expected = dict.fromkeys(KINDS, 0.0)
    for lap in range(1, total_laps + 1):
        p_none = 1.0
        for kind in KINDS:
            p = hazards[kind][lap - 1]
            expected[kind] += free[lap] * p
            p_none -= p
            duration = params["duration"][kind]
            for laps, share in zip(duration["laps"], np.asarray(duration["p"]) / np.sum(duration["p"])):
                free[min(lap + laps, total_laps + 1)] += free[lap] * p * share
        free[lap + 1] += free[lap] * p_none
    return expected


def messages(rows):
    return pd.DataFrame(rows, columns=["t", "message", "flag", "track"])


def test_config_loads_with_plausible_values(model):
    for kind in KINDS:
        assert 0 < model["hazard"][kind]["later"] < model["hazard"][kind]["lap1"] < 0.5
        duration = model["duration"][kind]
        assert min(duration["laps"]) >= 1
        assert sum(duration["p"]) == pytest.approx(1.0, abs=1e-3)
    assert 0.3 < model["per_race"]["p_any_sc"] < 0.7


def test_circuit_lookup_accepts_config_key_and_pit_model_name(model):
    assert circuit_sc_params(model, "monza")["circuit"] == "Monza"
    assert circuit_sc_params(model, "Monza")["circuit"] == "Monza"
    unknown = circuit_sc_params(model, "Nowhere")
    assert unknown["circuit"] is None and unknown["multiplier"] == 1.0
    assert unknown["hazard"] == model["hazard"]


def test_sampling_is_reproducible_with_a_seed(monza):
    first = [sample_neutralisations(monza, 53, np.random.default_rng(7)) for _ in range(3)]
    again = [sample_neutralisations(monza, 53, np.random.default_rng(7)) for _ in range(3)]
    assert first == again


def test_periods_never_overlap_or_leave_the_race(monza):
    rng = np.random.default_rng(1)
    for total_laps in (5, 53, 78):
        for _ in range(400):
            periods = sample_neutralisations(monza, total_laps, rng)
            for period in periods:
                assert period.kind in KINDS
                assert period.laps >= 1
                assert 1 <= period.start_lap and period.end_lap <= total_laps
            for earlier, later in zip(periods, periods[1:]):
                assert later.start_lap > earlier.end_lap


def test_mean_sc_per_race_matches_the_fitted_hazard(monza):
    rng = np.random.default_rng(3)
    draws = 4000
    counts = np.array([[sum(p.kind == k for p in sample_neutralisations(monza, 53, rng)) for k in KINDS]
                       for _ in range(draws)])
    expected = expected_counts(monza, 53)
    for i, kind in enumerate(KINDS):
        se = counts[:, i].std() / np.sqrt(draws)
        assert counts[:, i].mean() == pytest.approx(expected[kind], abs=4 * se)


def test_factors_are_in_plausible_ranges(model):
    assert 1.3 < lap_time_factor(model, "sc", "middle") < 1.9
    assert 1.1 < lap_time_factor(model, "vsc", "first") < 1.5
    for kind in KINDS:
        assert 0.95 < lap_time_factor(model, kind, "restart") < 1.1
    assert lap_time_factor(model, "sc", "single") == lap_time_factor(model, "sc", "first")
    assert 0.4 < pit_loss_factor(model, "sc") < pit_loss_factor(model, "vsc") < 1.0


def test_restart_gaps_and_drs_delay(model):
    gaps = sample_restart_gaps(20, np.random.default_rng(0), model)
    assert gaps.shape == (19,)
    assert np.all((gaps >= 0) & (gaps <= model["restart_gaps_s"]["max_gap_s"]))
    assert sample_restart_gaps(1, np.random.default_rng(0), model).shape == (0,)
    assert drs_delay_laps(model, 2023) == 2
    assert drs_delay_laps(model, 2024) == 1
    assert drs_delay_laps(model) == 1


def test_gap_step_fit_recovers_a_known_line():
    rng = np.random.default_rng(0)
    before = rng.uniform(0.3, 30.0, 400)
    pairs = pd.DataFrame({"gap_before_s": np.append(before, 80.0),
                          "gap_after_s": np.append(1.5 + 0.2 * before + rng.normal(0, 0.1, 400), 0.0)})

    fit = fit_gap_step(pairs)

    # the 80 s straggler is left out
    assert fit["n"] == 400
    assert fit["intercept"] == pytest.approx(1.5, abs=0.05)
    assert fit["slope"] == pytest.approx(0.2, abs=0.01)


def test_queue_closes_up_toward_the_measured_queue_gap(model):
    step = model["sc_gap_step"]
    queue_gap = step["intercept"] / (1 - step["slope"])
    gaps = np.array([0.3, 2.0, 10.0, 40.0])

    after = queue_gaps(gaps, model)

    # each full SC lap removes most of the distance to the queue gap and
    # keeps the order (slope in (0, 1), positive intercept)
    assert 0 < step["slope"] < 0.5 and 1.0 < queue_gap < 2.5
    assert np.all(np.abs(after - queue_gap) < np.abs(gaps - queue_gap))
    assert np.all(np.diff(after) > 0)
    assert queue_gaps(queue_gap, model) == pytest.approx(queue_gap)
    # the queue is wider than the restart line-up the in-lap ends at
    assert queue_gap > max(s["median"] for s in model["restart_gaps_s"]["summary"].values())


def test_lap_role_follows_the_lap_convention():
    periods = [Neutralisation("sc", 10, 4), Neutralisation("vsc", 30, 1)]
    roles = [lap_role(periods, lap)[1] for lap in (9, 10, 11, 13, 14, 30, 31)]
    assert roles == [None, "first", "middle", "last", "restart", "single", "restart"]
    assert periods[0].end_lap == 13 and periods[0].restart_lap == 14


def test_events_from_race_control_messages():
    events = neutralisation_events(messages([
        (100, "VIRTUAL SAFETY CAR DEPLOYED", "", False),
        (130, "SAFETY CAR DEPLOYED", "", False),
        (400, "SAFETY CAR IN THIS LAP", "", False),
        (500, "RED FLAG", "RED", True),
        (900, "VIRTUAL SAFETY CAR DEPLOYED", "", False),
        (950, "CHEQUERED FLAG", "CHEQUERED", True),
    ]))
    assert events["kind"].tolist() == ["sc", "sc", "vsc"]
    assert events["upgraded"].tolist() == [True, False, False]
    assert events["red"].tolist() == [False, True, False]
    assert events["censored"].tolist() == [False, False, True]
    assert events["end_t"].tolist() == [400, 500, 950]


def test_leader_lap_and_risk_laps():
    starts = np.array([0.0, 100.0, 190.0, 280.0])
    assert [leader_lap_at(t, starts) for t in (5, 100, 150, 300)] == [1, 2, 2, 4]
    race = {"season": 2024, "round": 1, "circuit": "X", "total_laps": 10,
            "events": pd.DataFrame({"kind": ["sc"], "start_lap": [3], "end_lap": [5]})}
    table = risk_laps(race)
    assert table["lap"].tolist() == [1, 2, 3, 6, 7, 8, 9, 10]
    assert table.loc[table["lap"].eq(3), "outcome"].item() == "sc"
    assert table.loc[table["lap"].eq(6), "restart_index"].item() == 1


def test_bin_rates_and_duration_pmf():
    table = pd.DataFrame({"lap": [1, 1, 2, 3, 4], "fraction": 0.5, "restart_index": 0,
                          "outcome": ["sc", "none", "vsc", "none", "none"]})
    rates = fit_bin_rates(table, "lap1")
    assert rates["lap1"]["sc"] == pytest.approx(1.5 / 3)
    assert rates["later"]["vsc"] == pytest.approx(1.5 / 4)
    support, pmf = empirical_pmf([3, 3, 4])
    assert support.tolist() == [3, 4, 5]
    assert pmf.tolist() == pytest.approx([2.5 / 4.5, 1.5 / 4.5, 0.5 / 4.5])
