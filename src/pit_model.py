import numpy as np
import pandas as pd

from src.pace_model import (
    PROCESSED_LAPS_PATH,
    add_gap_ahead,
    fit_pace_model,
    load_circuit,
    predict_lap_time,
    select_clean_laps,
)

# Stationary time is crew work, not circuit-specific, so it lives here rather
# than in circuits.json. pit_loss_s already contains a typical stop of
# STATIONARY_MEDIAN_S; only the deviation from it is added.
STATIONARY_MEDIAN_S = 2.5
STATIONARY_STD_S = 0.3
STATIONARY_MIN_S = 1.8
# slow stops (wheel-gun problem, unsafe-release hold); Monza 2024 had
# 4 of 30 stops 7-14 s above the median loss
SLOW_STOP_PROB = 0.1
SLOW_STOP_EXTRA_S = (5.0, 15.0)


def measure_pit_losses(laps, model):
    # Pit loss = (in-lap + out-lap) - the same two laps without stopping.
    # The no-stop laps are predicted on the old tyre, one lap older on the
    # out-lap, in clean air.
    laps = laps.sort_values(["Driver", "LapNumber"])
    green = (
        laps["IncludeInSimulation"]
        & ~laps["IsSafetyCarLap"]
        & laps["LapTimeSeconds"].notna()
    )
    rows = []
    for driver, group in laps[green].groupby("Driver"):
        by_lap = group.set_index("LapNumber")
        for lap_number, in_lap in by_lap[by_lap["IsPitInLap"]].iterrows():
            out_lap = by_lap.loc[lap_number + 1] if lap_number + 1 in by_lap.index else None
            if out_lap is None or not out_lap["IsPitOutLap"]:
                continue
            compound, tyre_life = in_lap["Compound"], in_lap["TyreLife"]
            expected = predict_lap_time(
                model, driver, compound, tyre_life, lap_number
            ) + predict_lap_time(
                model, driver, compound, tyre_life + 1, lap_number + 1
            )
            actual = in_lap["LapTimeSeconds"] + out_lap["LapTimeSeconds"]
            pit_lane = (
                pd.to_timedelta(out_lap["PitOutTime"])
                - pd.to_timedelta(in_lap["PitInTime"])
            ).total_seconds()
            rows.append({
                "Driver": driver,
                "LapNumber": int(lap_number),
                "ActualSeconds": actual,
                "ExpectedSeconds": expected,
                "PitLossSeconds": actual - expected,
                "PitLaneSeconds": pit_lane,
            })
    return pd.DataFrame(rows)


def sample_stationary_time(rng):
    stationary = max(rng.normal(STATIONARY_MEDIAN_S, STATIONARY_STD_S), STATIONARY_MIN_S)
    if rng.random() < SLOW_STOP_PROB:
        stationary += rng.uniform(*SLOW_STOP_EXTRA_S)
    return stationary


def sample_pit_loss(circuit, rng):
    return circuit["pit_loss_s"] + sample_stationary_time(rng) - STATIONARY_MEDIAN_S


def split_pit_loss(circuit, pit_loss):
    # (in-lap, out-lap) seconds; the stationary time and its random deviation
    # fall on the out-lap side
    in_lap = circuit["pit_loss_in_lap_s"]
    return in_lap, pit_loss - in_lap


def main():
    circuit = load_circuit("monza")
    laps = add_gap_ahead(pd.read_csv(PROCESSED_LAPS_PATH))
    model = fit_pace_model(select_clean_laps(laps), circuit)
    losses = measure_pit_losses(laps, model)

    print(f"Green-flag pit stops: {len(losses)}")
    print(losses.round(3).to_string(index=False))
    loss = losses["PitLossSeconds"]
    print(f"\nPit loss median: {loss.median():.2f} s, mean {loss.mean():.2f} s")
    print(f"Pit loss IQR: {loss.quantile(0.25):.2f} - {loss.quantile(0.75):.2f} s, std {loss.std():.2f} s")
    print(f"Pit lane time (PitIn -> PitOut) median: {losses['PitLaneSeconds'].median():.2f} s")
    print(f"Config pit_loss_s: {circuit.get('pit_loss_s')}")

    rng = np.random.default_rng(0)
    sampled = np.array([sample_pit_loss(circuit, rng) for _ in range(10_000)])
    print(
        f"\nSampled pit loss (10k stops): median {np.median(sampled):.2f} s, "
        f"mean {sampled.mean():.2f} s, IQR {np.quantile(sampled, 0.25):.2f} - "
        f"{np.quantile(sampled, 0.75):.2f} s, slow (>30 s) {(sampled > 30).mean():.1%}"
    )


if __name__ == "__main__":
    main()
