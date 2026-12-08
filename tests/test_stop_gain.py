import numpy as np
import pytest

from src.overtake_model import FOLLOW_PARAMS, follow_loss
from src.stop_gain import HORIZON_LAPS, NO_CAR, stop_gain

PACE = {"compound": {"MEDIUM": 0.0, "HARD": 0.3}, "degradation": {"MEDIUM": 0.1, "HARD": 0.05}}
# the Monza 2024 PaceModel (race_simulator.build_setup), rounded
MONZA_2024 = {"compound": {"HARD": 0.0, "MEDIUM": 0.2885}, "degradation": {"HARD": 0.0520, "MEDIUM": 0.0453}}
OUTPUTS = ("undercut_margin_ahead_s", "undercut_threat_behind_s", "overcut_value_s", "neutralised_gain_s",
           "rejoin_cost_s")


def make_state(**overrides):
    state = {
        "compound": "MEDIUM", "tyre_life": 5.0, "laps_remaining": 30, "pit_loss_s": 25.0,
        "gap_ahead": 1.0, "gap_behind": 2.0,
        "ahead_compound": "MEDIUM", "ahead_tyre_life": 20.0, "ahead_same_lap": True,
        "behind_compound": "MEDIUM", "behind_tyre_life": 10.0, "behind_same_lap": True,
        "pace_diff_ahead": 0.0, "pace_diff_behind": 0.0,
    }
    state.update(overrides)
    return {key: np.atleast_1d(np.asarray(value, dtype=object if isinstance(value, str) else None))
            for key, value in state.items()}


def test_old_tyres_ahead_give_a_positive_undercut_margin():
    close = stop_gain(make_state(gap_ahead=1.0), PACE)
    far = stop_gain(make_state(gap_ahead=5.0), PACE)
    assert close["undercut_margin_ahead_s"][0] > 0
    assert far["undercut_margin_ahead_s"][0] < 0
    # the gap enters one for one
    assert close["undercut_margin_ahead_s"][0] - far["undercut_margin_ahead_s"][0] == pytest.approx(4.0)


def test_threat_mirrors_opportunity():
    me = dict(compound="MEDIUM", tyre_life=12.0, gap_behind=1.5, behind_compound="HARD",
              behind_tyre_life=3.0, pace_diff_behind=-0.2)
    mine = stop_gain(make_state(**me), PACE)
    # the car behind deciding, with me as its car ahead
    other = make_state(compound="HARD", tyre_life=3.0, gap_ahead=1.5, ahead_compound="MEDIUM",
                       ahead_tyre_life=12.0, pace_diff_ahead=0.2)
    theirs = stop_gain(other, PACE)
    assert mine["undercut_threat_behind_s"][0] == pytest.approx(theirs["undercut_margin_ahead_s"][0])


def test_missing_or_lapped_neighbour_gives_zero():
    leader = stop_gain(make_state(gap_ahead=np.nan, ahead_compound=None, ahead_tyre_life=np.nan,
                                  pace_diff_ahead=np.nan), PACE)
    lapped = stop_gain(make_state(ahead_same_lap=False), PACE)
    last = stop_gain(make_state(gap_behind=np.nan, behind_compound=None, behind_tyre_life=np.nan,
                                pace_diff_behind=np.nan), PACE)
    for result in (leader, lapped):
        assert result["undercut_margin_ahead_s"][0] == NO_CAR
        assert result["overcut_value_s"][0] == NO_CAR
    assert last["undercut_threat_behind_s"][0] == NO_CAR
    assert stop_gain(make_state(behind_same_lap=False), PACE)["undercut_threat_behind_s"][0] == NO_CAR
    for result in (leader, lapped, last):
        for key in OUTPUTS:
            assert np.isfinite(result[key]).all()


def test_no_payback_at_the_flag():
    for gap in (0.2, 1.0, 3.0):
        result = stop_gain(make_state(laps_remaining=1, gap_ahead=gap, ahead_tyre_life=40.0), PACE)
        assert result["undercut_margin_ahead_s"][0] <= -gap


def test_horizon_is_clipped_to_the_laps_remaining():
    two = stop_gain(make_state(laps_remaining=2), PACE)["undercut_margin_ahead_s"][0]
    many = [stop_gain(make_state(laps_remaining=n), PACE)["undercut_margin_ahead_s"][0]
            for n in (HORIZON_LAPS, HORIZON_LAPS + 5, 50)]
    assert many[0] == pytest.approx(many[1]) == pytest.approx(many[2])
    assert two != pytest.approx(many[0])


def test_unknown_compound_does_not_raise():
    mine = stop_gain(make_state(compound="SOFT"), PACE)
    for key in ("undercut_margin_ahead_s", "undercut_threat_behind_s", "overcut_value_s"):
        assert mine[key][0] == NO_CAR
    ahead = stop_gain(make_state(ahead_compound="SOFT"), PACE)
    assert ahead["undercut_margin_ahead_s"][0] == NO_CAR
    assert ahead["undercut_threat_behind_s"][0] != NO_CAR


def test_rejoin_cost_follows_the_following_model():
    clear = stop_gain(make_state(rejoin_gap_s=np.nan), PACE)
    assert clear["rejoin_cost_s"][0] == 0.0

    def cost(gap):
        return HORIZON_LAPS * follow_loss(gap, 0.0, 0.0, FOLLOW_PARAMS)

    # (default FOLLOW_PARAMS lose time within 1 s only) I rejoin 0.3 s behind
    # a car: the car behind (gap 0.4 s) rejoins 0.7 s behind it, the car
    # ahead (gap 1 s) rejoins ahead of it (no cost)
    clear = stop_gain(make_state(gap_behind=0.4), PACE)
    near = stop_gain(make_state(gap_behind=0.4, rejoin_gap_s=0.3), PACE)
    assert near["rejoin_cost_s"][0] == pytest.approx(cost(0.3))
    assert near["undercut_margin_ahead_s"][0] == pytest.approx(clear["undercut_margin_ahead_s"][0] - cost(0.3))
    assert near["undercut_threat_behind_s"][0] == pytest.approx(clear["undercut_threat_behind_s"][0] - cost(0.7))
    assert near["overcut_value_s"][0] == pytest.approx(clear["overcut_value_s"][0])
    # 1.5 s: the car ahead rejoins 0.5 s behind it, and its loss is my overcut gain
    far = stop_gain(make_state(gap_behind=0.4, rejoin_gap_s=1.5), PACE)
    assert far["overcut_value_s"][0] == pytest.approx(clear["overcut_value_s"][0] + cost(0.5))
    assert cost(0.3) > cost(0.5) > cost(0.7) > 0.0


def test_pinned_values_of_the_default_state():
    # me MEDIUM 5 laps old, ahead MEDIUM 20, behind MEDIUM 10, degradation
    # 0.1 s/lap, offsets cancel, pit losses cancel (both cars stop in the
    # 3-lap horizon); tyre loss per lap = 0.1 x age:
    # undercut  = ahead (21, new 1, new 2) - me (new 1, 2, 3) - gap 1
    #           = (2.1 - 0.1) + (0.1 - 0.2) + (0.2 - 0.3) - 1 = 0.8
    # threat    = me (6, new 1, new 2) - behind (new 1, 2, 3) - gap 2
    #           = (0.6 - 0.1) + (0.1 - 0.2) + (0.2 - 0.3) - 2 = -1.7
    # overcut   = ahead (new 1, 2, 3) - me (6, new 1, new 2) - gap 1
    #           = (0.1 - 0.6) + (0.2 - 0.1) + (0.3 - 0.2) - 1 = -1.3
    # neutralised = me (6, new 1, new 2) - me (new 1, 2, 3), equal losses = 0.3
    result = stop_gain(make_state(), PACE)
    assert result["undercut_margin_ahead_s"][0] == pytest.approx(0.8)
    assert result["undercut_threat_behind_s"][0] == pytest.approx(-1.7)
    assert result["overcut_value_s"][0] == pytest.approx(-1.3)
    assert result["neutralised_gain_s"][0] == pytest.approx(0.3)
    assert result["rejoin_cost_s"][0] == 0.0


def test_neutralised_gain_holds_the_pit_loss_saving():
    # stop now under an SC at 12 s against a green stop next lap at 25 s
    sc = stop_gain(make_state(pit_loss_s=12.0, green_pit_loss_s=25.0), PACE)
    assert sc["neutralised_gain_s"][0] == pytest.approx(13.0 + 0.3)
    green = stop_gain(make_state(pit_loss_s=25.0), PACE)
    assert green["neutralised_gain_s"][0] == pytest.approx(0.3)
    # no neighbour needed
    alone = stop_gain(make_state(pit_loss_s=12.0, green_pit_loss_s=25.0, gap_ahead=np.nan, gap_behind=np.nan), PACE)
    assert alone["neutralised_gain_s"][0] == pytest.approx(13.3)
    # at the flag a stop is not paid back: I stay out instead of stopping next lap
    late = stop_gain(make_state(laps_remaining=1, pit_loss_s=12.0, green_pit_loss_s=25.0), PACE)
    assert late["neutralised_gain_s"][0] == pytest.approx((0.6 - 0.1) - 12.0)


def test_new_set_uses_the_next_compound():
    base = stop_gain(make_state(), MONZA_2024)
    hard = stop_gain(make_state(new_compound="HARD"), MONZA_2024)
    # my laps 1..3 on a new HARD instead of a new MEDIUM:
    # 3 x (0 - 0.2885) + (0.0520 - 0.0453) x (1 + 2 + 3) = -0.8253 s for me
    assert hard["undercut_margin_ahead_s"][0] - base["undercut_margin_ahead_s"][0] == pytest.approx(0.8253)
    # the ahead car's laps 2..3 on a new HARD (ages 1, 2): -0.5770 + 0.0201
    ahead_hard = stop_gain(make_state(ahead_new_compound="HARD"), MONZA_2024)
    assert ahead_hard["undercut_margin_ahead_s"][0] - base["undercut_margin_ahead_s"][0] == pytest.approx(-0.5569)
    # an unknown new compound falls back to the current one
    unknown = stop_gain(make_state(new_compound="SOFT", behind_new_compound="SOFT"), MONZA_2024)
    for key in OUTPUTS:
        assert unknown[key][0] == pytest.approx(base[key][0])


def test_no_late_undercut_or_threat_with_two_laps_left():
    for gap in (0.2, 1.0, 3.0):
        result = stop_gain(make_state(laps_remaining=2, gap_ahead=gap, gap_behind=gap,
                                      ahead_tyre_life=40.0, behind_tyre_life=1.0, tyre_life=40.0), PACE)
        assert result["undercut_margin_ahead_s"][0] <= -gap
        assert result["undercut_threat_behind_s"][0] <= -gap


def test_nan_laps_remaining_gives_no_car():
    result = stop_gain(make_state(laps_remaining=np.nan, rejoin_gap_s=0.5), PACE)
    for key in OUTPUTS:
        assert result[key][0] == NO_CAR


def test_fresh_tyre_term_changes_the_new_set_laps_only():
    fresh = {"adopted": True, "delta_s": {"MEDIUM": [0.0, -0.4, -0.2, 0.0, 0.0]}}
    plain = stop_gain(make_state(), PACE)
    quick = stop_gain(make_state(), PACE, fresh=fresh)
    # undercut: my laps 2 and 3 on the new set (-0.6) against the ahead car's
    # second lap on its new set (-0.4); out-laps sit in the pit loss
    assert quick["undercut_margin_ahead_s"][0] - plain["undercut_margin_ahead_s"][0] == pytest.approx(0.2)
    off = stop_gain(make_state(), PACE, fresh={**fresh, "adopted": False})
    assert off["undercut_margin_ahead_s"][0] == pytest.approx(plain["undercut_margin_ahead_s"][0])


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(7)
    n = 50
    compounds = np.array(["MEDIUM", "HARD", "SOFT", None], dtype=object)
    state = {
        "compound": rng.choice(compounds[:3], n),
        "tyre_life": rng.integers(1, 35, n).astype(float),
        "laps_remaining": rng.integers(0, 40, n),
        "pit_loss_s": rng.uniform(15, 26, n),
        "gap_ahead": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0, 8, n)),
        "gap_behind": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(0, 8, n)),
        "ahead_compound": rng.choice(compounds, n),
        "ahead_tyre_life": rng.integers(1, 35, n).astype(float),
        "ahead_same_lap": rng.random(n) < 0.9,
        "behind_compound": rng.choice(compounds, n),
        "behind_tyre_life": rng.integers(1, 35, n).astype(float),
        "behind_same_lap": rng.random(n) < 0.9,
        "pace_diff_ahead": rng.normal(0, 0.4, n),
        "pace_diff_behind": rng.normal(0, 0.4, n),
        "rejoin_gap_s": np.where(rng.random(n) < 0.5, np.nan, rng.uniform(0, 5, n)),
        "green_pit_loss_s": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(20, 26, n)),
        "new_compound": rng.choice(compounds, n),
        "ahead_new_compound": rng.choice(compounds, n),
        "behind_new_compound": rng.choice(compounds, n),
    }
    state["laps_remaining"] = np.where(rng.random(n) < 0.05, np.nan, state["laps_remaining"])
    fresh = {"adopted": True, "delta_s": {"MEDIUM": [0.1, -0.3, -0.1, 0.0, 0.0]}}
    together = stop_gain(state, PACE, fresh=fresh)
    for i in range(n):
        alone = stop_gain({key: value[i:i + 1] for key, value in state.items()}, PACE, fresh=fresh)
        for key in OUTPUTS:
            assert together[key][i] == pytest.approx(alone[key][0], abs=1e-12)
    for key in OUTPUTS:
        assert together[key].shape == (n,)
        assert np.isfinite(together[key]).all()
