import numpy as np
import pandas as pd
import pytest

from src.race_simulator import build_setup
from src.start_order import ORDER_PATH, race_bootstrap, reorder_stats, simulated_stats


def race(rows, race_id="r1"):
    return pd.DataFrame([{"race_id": race_id, "driver": d, "grid": g, "lap1_position": p, "pace_s": s}
                         for d, g, p, s in rows])


def test_lap_one_that_sorts_by_pace_has_beta_one():
    table = race([("A", 1, 2, 91.0), ("B", 2, 3, 92.0), ("C", 3, 1, 90.0)])
    stats = reorder_stats(table, "lap1_position")
    assert stats["beta"] == pytest.approx(1.0)
    assert stats["misordered"] == 0.0


def test_lap_one_that_keeps_the_grid_has_beta_zero_and_counts_the_misorder():
    table = race([("A", 1, 1, 91.0), ("B", 2, 2, 92.0), ("C", 3, 3, 90.0)])
    stats = reorder_stats(table, "lap1_position")
    assert stats["beta"] == pytest.approx(0.0)
    assert stats["mean_change"] == 0.0
    # C, 2 s/lap faster, is stuck behind B
    assert stats["misordered"] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(ORDER_PATH)


def test_reference_covers_the_dry_races_with_a_green_lap_one(table):
    assert table["race_id"].nunique() >= 25
    assert table.groupby("race_id")["grid"].apply(lambda grid: grid.is_unique).all()


@pytest.fixture(scope="module")
def comparison(table):
    # the Monza 2024 start model on the 2023-24 grids and paces, and the
    # race-cluster bootstrap 80% interval of each real statistic
    rng = np.random.default_rng(0)
    return race_bootstrap(table, rng, 300), simulated_stats(table, build_setup("monza").start_model, rng)


@pytest.mark.parametrize("stat", ["beta", "mean_change", "misordered"])
def test_start_model_reorders_lap_one_like_the_real_races(comparison, stat):
    interval, simulated = comparison
    low, high = interval[stat]
    assert low <= simulated[stat] <= high, (stat, simulated[stat], low, high)
