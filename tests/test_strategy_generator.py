import itertools
import re

import pandas as pd
import pytest

from src.strategy import is_valid_strategy, pit_laps, validate_strategy
from src.strategy_generator import (
    STOP_COUNTS,
    Candidate,
    compound_sequences,
    fit_min_stint_laps,
    generate_strategies,
    make_candidate,
    neighbours,
    pit_windows,
    stint_bounds,
    strategy_id,
)


TOTAL_LAPS = 30
# {compound: (min stint laps, max set age)}
BOUNDS = {"MEDIUM": (5, 20), "HARD": (6, 26)}
THREE_BOUNDS = {"SOFT": (4, 12), "MEDIUM": (5, 20), "HARD": (6, 26)}
ID_PATTERN = re.compile(r"^[SMH](-[SMH])+_p\d+(-\d+)*$")


def max_age(bounds):
    return {c: high for c, (_, high) in bounds.items()}


def brute_force_ids(total_laps, bounds, start_age=0, step=3, stop_counts=STOP_COUNTS):
    # every pit-lap grid and compound order, checked rule by rule
    ids = set()
    grid = [lap for lap in range(2, total_laps) if lap % step == 0]
    for stops in stop_counts:
        for sequence in itertools.product(bounds, repeat=stops + 1):
            if len(set(sequence)) < 2:
                continue
            for laps in itertools.combinations(grid, stops):
                edges = [0, *laps, total_laps]
                lengths = [b - a for a, b in zip(edges, edges[1:])]
                ages = [lengths[0] + start_age, *lengths[1:]]
                if all(n >= bounds[c][0] for c, n in zip(sequence, lengths)) and all(
                        a <= bounds[c][1] for c, a in zip(sequence, ages)):
                    ids.add(strategy_id(sequence, laps))
    return ids


def test_strategy_id_format():
    assert strategy_id(("MEDIUM", "HARD"), (15,)) == "M-H_p15"
    assert strategy_id(("MEDIUM", "HARD", "HARD"), (18, 36)) == "M-H-H_p18-36"


def test_make_candidate_builds_stints_and_keeps_the_start_age_on_the_first_set():
    candidate = make_candidate(("MEDIUM", "HARD", "HARD"), (12, 21), TOTAL_LAPS, start_age=2)

    assert candidate.id == "M-H-H_p12-21"
    assert [tuple(s) for s in candidate.stints] == [("MEDIUM", 12, 2), ("HARD", 9, 0), ("HARD", 9, 0)]
    assert candidate.stops == 2
    assert candidate.pit_laps == [12, 21]
    assert candidate.compounds == ("MEDIUM", "HARD", "HARD")


def test_compound_sequences_need_two_dry_compounds():
    assert compound_sequences(["MEDIUM", "HARD"], 1) == [("MEDIUM", "HARD"), ("HARD", "MEDIUM")]
    for stops in STOP_COUNTS:
        sequences = compound_sequences(list(THREE_BOUNDS), stops)
        assert len(sequences) == 3 ** (stops + 1) - 3
        assert len(set(sequences)) == len(sequences)
        assert all(len(s) == stops + 1 and len(set(s)) >= 2 for s in sequences)


def test_pit_windows_respect_stint_bounds_grid_and_start_age():
    bounds = {"MEDIUM": (5, 14), "HARD": (6, 26)}

    windows = pit_windows(("MEDIUM", "HARD"), TOTAL_LAPS, bounds, step=3)
    # M 5..14 laps, H 6..26 laps to the flag, on the 3-lap grid
    assert windows == [(6,), (9,), (12,)]
    # 4 laps already on the Medium: it may run 10 more at most
    assert pit_windows(("MEDIUM", "HARD"), TOTAL_LAPS, bounds, start_age=4, step=3) == [(6,), (9,)]
    assert pit_windows(("MEDIUM", "HARD"), TOTAL_LAPS, bounds, step=1) == [(lap,) for lap in range(5, 15)]


def test_generator_matches_a_brute_force_enumeration():
    for bounds, start_age in ((BOUNDS, 0), (BOUNDS, 3), (THREE_BOUNDS, 0)):
        candidates = generate_strategies(TOTAL_LAPS, bounds, start_age)

        assert {c.id for c in candidates} == brute_force_ids(TOTAL_LAPS, bounds, start_age)


def test_generated_candidates_are_valid_and_cover_one_to_three_stops():
    candidates = generate_strategies(TOTAL_LAPS, BOUNDS, start_age=2)

    assert {c.stops for c in candidates} == {1, 2, 3}
    ids = [c.id for c in candidates]
    assert len(ids) == len(set(ids))
    for c in candidates:
        assert isinstance(c, Candidate)
        assert ID_PATTERN.match(c.id) and c.id == strategy_id(c.compounds, c.pit_laps)
        assert validate_strategy(c.stints, TOTAL_LAPS, max_age(BOUNDS)) == []
        assert len(set(c.compounds)) >= 2
        assert all(lap % 3 == 0 for lap in c.pit_laps)
        assert c.pit_laps == sorted(set(c.pit_laps))
        assert 2 <= c.pit_laps[0] and c.pit_laps[-1] < TOTAL_LAPS
        assert all(s.laps >= BOUNDS[s.compound][0] for s in c.stints)
        assert c.stints[0].start_age == 2 and all(s.start_age == 0 for s in c.stints[1:])
        assert c.stints[0].laps + 2 <= BOUNDS[c.compounds[0]][1]


def test_no_stop_at_the_end_of_lap_1_or_on_the_final_lap():
    bounds = {"MEDIUM": (1, 29), "HARD": (1, 29)}

    candidates = generate_strategies(TOTAL_LAPS, bounds, step=1, stop_counts=(1,))

    laps = sorted(lap for c in candidates for lap in c.pit_laps)
    assert laps[0] == 2 and laps[-1] == TOTAL_LAPS - 1
    assert all(is_valid_strategy(c.stints, TOTAL_LAPS, max_age(bounds)) for c in candidates)


def test_stop_counts_can_be_restricted_and_impossible_counts_are_empty():
    assert {c.stops for c in generate_strategies(TOTAL_LAPS, BOUNDS, stop_counts=(2,))} == {2}
    # four stints of at least 8 laps do not fit in 30
    tight = {"MEDIUM": (8, 30), "HARD": (10, 40)}
    assert {c.stops for c in generate_strategies(TOTAL_LAPS, tight)} == {1, 2}


def test_neighbours_move_one_pit_lap_within_the_bounds():
    candidate = make_candidate(("MEDIUM", "HARD", "HARD"), (12, 21), TOTAL_LAPS)

    result = neighbours(candidate, TOTAL_LAPS, BOUNDS, max_shift=1)

    assert {c.id for c in result} == {"M-H-H_p11-21", "M-H-H_p13-21", "M-H-H_p12-20", "M-H-H_p12-22"}
    assert all(c.compounds == candidate.compounds for c in result)


def test_neighbours_stop_at_the_min_and_max_stint():
    bounds = {"MEDIUM": (8, 15), "HARD": (6, 26)}

    at_max = neighbours(make_candidate(("MEDIUM", "HARD"), (15,), TOTAL_LAPS), TOTAL_LAPS, bounds)
    at_min = neighbours(make_candidate(("MEDIUM", "HARD"), (8,), TOTAL_LAPS), TOTAL_LAPS, bounds)
    used = neighbours(make_candidate(("MEDIUM", "HARD"), (12,), TOTAL_LAPS, start_age=3), TOTAL_LAPS, bounds)

    assert [c.id for c in at_max] == ["M-H_p14"]
    assert [c.id for c in at_min] == ["M-H_p9"]
    # 3 laps on the set: 12 + 3 = 15 is the limit
    assert [c.id for c in used] == ["M-H_p11"]
    assert used[0].stints[0].start_age == 3


def test_neighbours_never_duplicate_or_reorder_pit_laps():
    bounds = {"MEDIUM": (1, 30), "HARD": (1, 30)}
    candidate = make_candidate(("MEDIUM", "HARD", "MEDIUM"), (10, 12), TOTAL_LAPS)

    result = neighbours(candidate, TOTAL_LAPS, bounds, max_shift=2)

    ids = [c.id for c in result]
    assert len(ids) == len(set(ids)) and candidate.id not in ids
    for c in result:
        assert c.pit_laps == sorted(set(c.pit_laps))
        changed = [(a, b) for a, b in zip(candidate.pit_laps, c.pit_laps) if a != b]
        assert len(changed) == 1 and abs(changed[0][0] - changed[0][1]) <= 2
    assert set(ids) == {"M-H-M_p8-12", "M-H-M_p9-12", "M-H-M_p11-12", "M-H-M_p10-11",
                        "M-H-M_p10-13", "M-H-M_p10-14"}


def test_neighbours_of_generated_candidates_stay_valid():
    for c in generate_strategies(TOTAL_LAPS, BOUNDS, start_age=1)[::7]:
        for other in neighbours(c, TOTAL_LAPS, BOUNDS, max_shift=1):
            assert is_valid_strategy(other.stints, TOTAL_LAPS, max_age(BOUNDS))
            assert all(s.laps >= BOUNDS[s.compound][0] for s in other.stints)
            assert other.stints[0].start_age == 1
            assert pit_laps(other.stints) == other.pit_laps


def test_stint_bounds_use_the_circuit_value_or_the_global_one():
    min_table = {"global": {"MEDIUM": 9, "HARD": 11}, "circuits": {"Monza": {"MEDIUM": 10}}}
    max_table = {"global": {"MEDIUM": 35, "HARD": 48}, "circuits": {"Monza": {"MEDIUM": 26, "HARD": 41}}}

    assert stint_bounds("Monza", ["MEDIUM", "HARD"], min_table, max_table) == {"MEDIUM": (10, 26), "HARD": (11, 41)}
    assert stint_bounds("Elsewhere", ["HARD"], min_table, max_table) == {"HARD": (11, 48)}


def test_min_stint_leaves_out_final_and_neutralised_stints():
    # driver AAA: stints of 20 (green) and 5 (final); BBB: 10 (with an SC lap), 4 (green), 30 (final)
    rows = [("AAA", 1, 20, 0), ("AAA", 2, 5, 0), ("BBB", 1, 10, 1), ("BBB", 2, 4, 0), ("BBB", 3, 30, 0)]
    stints = pd.DataFrame([{"season": 2024, "round": 1, "driver": d, "stint_number": n, "laps": laps,
                            "neutral_laps": neutral, "circuit": "Alpha", "compound": "MEDIUM"}
                           for d, n, laps, neutral in rows])
    laps = pd.DataFrame([{"season": 2024, "round": 1, "driver": d, "stint_number": n} for d, n, _, _ in rows])

    table = fit_min_stint_laps(stints, laps, quantile=0.0)

    # only 20 and 4 count; the 0 quantile is their minimum
    assert table["global"] == {"MEDIUM": 4}
    assert table["circuits"]["Alpha"]["MEDIUM"] == 4
    assert fit_min_stint_laps(stints, laps, quantile=1.0)["global"] == {"MEDIUM": 20}


@pytest.mark.parametrize("step", [1, 2, 3])
def test_every_step_gives_grid_laps_only(step):
    candidates = generate_strategies(TOTAL_LAPS, BOUNDS, step=step, stop_counts=(1, 2))

    assert candidates and all(lap % step == 0 for c in candidates for lap in c.pit_laps)
    assert {c.id for c in candidates} == brute_force_ids(TOTAL_LAPS, BOUNDS, step=step, stop_counts=(1, 2))


# ---------------------------------------------------------------- policy ids (V3 projection rules)

# every V2 reaction id form: they parse to the same rules, with the V3 rules off
V2_IDS = {
    "w4": dict(window=4),
    "w2c0": dict(window=2, cover=0.0),
    "w4u0.5": dict(window=4, undercut=0.5),
    "w2s": dict(window=2, stay_out=True),
    "w0n2": dict(window=0, neutralised=2.0),
    "w2c0u0.5n0": dict(window=2, cover=0.0, undercut=0.5, neutralised=0.0),
    "w4c0u0sn0": dict(window=4, cover=0.0, undercut=0.0, stay_out=True, neutralised=0.0),
    "w4c-1e-05u0.5": dict(window=4, cover=-1e-05, undercut=0.5),
}


@pytest.mark.parametrize("rules, fields", V2_IDS.items())
def test_v2_policy_ids_parse_and_round_trip_unchanged(rules, fields):
    from src.strategy_generator import Reaction, reaction_id, split_policy_id

    base, reaction = split_policy_id(f"M-H_p25~{rules}")
    assert base == "M-H_p25"
    assert reaction == Reaction(**fields)
    assert reaction.undercut_attempt is None and reaction.avoid_traffic is None
    assert reaction_id(reaction) == rules


@pytest.mark.parametrize("fields, rules", [
    (dict(window=2, undercut_attempt=0.5), "w2a0.5"),
    (dict(window=4, avoid_traffic=1.0), "w4t1"),
    (dict(window=2, cover=0.0, undercut=0.5, neutralised=0.0, undercut_attempt=0.0, avoid_traffic=1.5),
     "w2c0u0.5n0a0t1.5"),
    (dict(window=4, stay_out=True, undercut_attempt=-0.5, avoid_traffic=-1.0), "w4sa-0.5t-1"),
    (dict(window=2, undercut=0.5, avoid_traffic=2.0), "w2u0.5t2"),
])
def test_projection_rule_ids_round_trip(fields, rules):
    from src.strategy_generator import Reaction, reaction_id, split_policy_id

    reaction = Reaction(**fields)
    assert reaction_id(reaction) == rules
    assert split_policy_id(f"M-H_p25~{rules}") == ("M-H_p25", reaction)


def test_projection_rules_in_plain_words():
    from src.strategy_generator import Reaction, reaction_text

    text = reaction_text(Reaction(window=2, undercut_attempt=0.5, avoid_traffic=1.0))
    assert text == ("within 2 laps of the plan: undercut the car ahead if projected ahead of it after its stop "
                    "by > 0.5 s, delay while the rejoin traffic costs > 1 s and a stop up to 3 laps later "
                    "rejoins in clear air")


def test_policy_grid_adds_the_projection_rules_to_the_v2_grid():
    from src.strategy_generator import POLICY_GRID, reaction_id

    v2 = [r for r in POLICY_GRID if r.undercut_attempt is None and r.avoid_traffic is None]
    new = [r for r in POLICY_GRID if r not in v2]
    # the V2 grid is kept whole and in order
    assert [reaction_id(r) for r in v2] == ["w2c0", "w2u0", "w2u0.5", "w2s", "w4c0", "w4u0", "w4u0.5", "w4s",
                                            "w0n0", "w0n2", "w2c0u0.5n0", "w4c0u0.5n0", "w2c0u0sn0", "w4c0u0sn0"]
    assert any(r.undercut_attempt is not None for r in new) and any(r.avoid_traffic is not None for r in new)
    # runtime: at most two new policies (the policy stage about 1.1x the V2 one)
    assert len(new) <= 2
