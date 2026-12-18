"""Huber fit of the pace model's tyre terms (V5, measurement).

Slow laps in traffic are the pace fit's largest residuals and they can pull
the degradation rates. The tyre and dirty-air terms are fitted here with a
Huber loss; each driver's level is then the mean over the driver's laps, since
the simulator needs the mean lap time and not the typical one.
Scored with the checks and the adoption rule of src.pace_prior.
"""
import numpy as np
import pandas as pd

from src.pace_model import PaceModel, fit_pace_model, load_circuit, pace_design, predict_lap_times
from src.pace_prior import adopted, check_summary, race_list, rolling_errors
from src.pit_data import LAPS_PATH

HUBER_K = 1.345
MAX_ITERATIONS = 50
TOLERANCE = 1e-6


def huber_coefficients(design, target, k=HUBER_K):
    # iteratively reweighted least squares, scale from the residuals' MAD
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    for _ in range(MAX_ITERATIONS):
        residual = target - design @ coefficients
        scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        if scale < 1e-9:
            break
        weight = np.sqrt(np.minimum(1.0, k * scale / np.maximum(np.abs(residual), 1e-12)))
        new, *_ = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)
        done = np.max(np.abs(design @ (new - coefficients))) < TOLERANCE
        coefficients = new
        if done:
            break
    return coefficients


def fit_robust_pace_model(clean_laps, circuit, prior=None):
    # same signature and result as pace_model.fit_pace_model; prior is unused
    design, target, names = pace_design(clean_laps, circuit)
    coefficients = huber_coefficients(design, target)
    is_driver = np.array([term == "driver" for term, _ in names])
    rest = target - design[:, ~is_driver] @ coefficients[~is_driver]
    levels = design[:, is_driver]
    coefficients[is_driver] = levels.T @ rest / levels.sum(axis=0)
    fitted = dict(zip(names, coefficients.tolist()))
    compounds = [c for term, c in names if term == "rate"]
    return PaceModel(
        driver_base_pace={d: fitted[term, d] for term, d in names if term == "driver"},
        compound_offset={c: fitted.get(("offset", c), 0.0) for c in compounds},
        degradation_rate={c: fitted["rate", c] for c in compounds},
        fuel_s_per_kg=circuit["fuel_s_per_kg"], start_fuel_kg=circuit["start_fuel_kg"],
        total_laps=circuit["total_laps"], dirty_air_penalty=fitted.get(("dirty_air", None), 0.0),
    )


def race_rows(races):
    # nothing is learned across races, so a race's score is the same in every fold
    rows = []
    for race in races:
        base = rolling_errors(race, None)
        robust = rolling_errors(race, None, fit=fit_robust_pace_model)
        if len(base):
            rows.append({"season": race.key[0], "round": race.key[1], "laps": len(base),
                         "abs_base": base.sum(), "abs_pooled": robust.sum()})
    return pd.DataFrame(rows)


def monza_gain():
    from src.pace_validation import monza_clean_laps, rolling_splits

    circuit, clean = load_circuit("monza"), monza_clean_laps()
    maes = [float(pd.concat([predict_lap_times(fit(train, circuit), test)["PredictionError"].abs()
                             for train, test in rolling_splits(clean)]).mean())
            for fit in (fit_pace_model, fit_robust_pace_model)]
    return {"mae_without_s": maes[0], "mae_with_s": maes[1], "gain_s": maes[0] - maes[1]}


def run_checks(laps):
    rows = race_rows(race_list(laps))
    checks = {"five_fold": check_summary(rows)}
    for season in (2024, 2023):
        checks[f"season_{season}"] = check_summary(rows[rows["season"].eq(season)])
    checks["rolling_origin_monza_2024"] = monza_gain()
    return checks


def main():
    from src.pace_validation import monza_clean_laps

    checks = run_checks(pd.read_csv(LAPS_PATH))
    print(pd.DataFrame(checks).T.round(4).to_string())
    print(f"\nAdopted: {adopted(checks)}")
    circuit, clean = load_circuit("monza"), monza_clean_laps()
    for name, fit in (("least squares", fit_pace_model), ("Huber", fit_robust_pace_model)):
        model = fit(clean, circuit)
        print(f"Monza 2024 {name}: rates { {c: round(v, 4) for c, v in model.degradation_rate.items()} }, "
              f"offsets { {c: round(v, 3) for c, v in model.compound_offset.items()} }, "
              f"dirty air {model.dirty_air_penalty:.3f}")


if __name__ == "__main__":
    main()
