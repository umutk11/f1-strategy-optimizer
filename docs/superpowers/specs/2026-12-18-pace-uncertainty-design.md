# V5 design: pace-fit uncertainty and fair SC reference

Date: 2026-12-18. Follows V4 (`2026-12-15-calibration-design.md`). The rules below were written before any measurement.

## Problem

1. The tyre terms that decide the one-stop lap (two degradation rates, one compound offset) are point estimates from one race. The recommendation gives a single lap without saying how well the data fix it, and the first stop comes out 5-8 laps later than the teams'.
2. A single race confounds tyre age with driver and traffic effects. The other 2023-2024 races carry information about typical rates that the fit ignores.
3. The validation compares the simulator's raw SC stop share with a reference from races that had fewer SCs (`docs/sc_stop_share_diagnosis.md`).
4. The `final` run takes about twice its 10-minute target.

## Tasks

1. **Tyre prior** (`src/pace_prior.py`). Partial pooling: a Gaussian prior on each compound's rate and offset, with the mean and the between-race spread taken from other races, is added to `pace_model.fit_pace_model` as penalty rows. `prior=None` keeps the old fit exactly. One strength multiplier is chosen inside the training races.
2. **Stop window** (`src/stop_window.py`). A bootstrap of the Monza pace fit by driver stint (laps of a stint are correlated, so laps are not resampled one by one) gives the distribution of the best one-stop lap and of the cost of the real stop lap.
3. **SC reference.** Report SC stops per SC event and the share reweighted to the reference races' SC-count mix, next to the raw share.
4. **Runtime.** Profile the race and remove overhead only where the results stay identical (golden test).

## Rules

- **The prior is adopted only if** the held-out lap MAE improves on all four checks: race-grouped 5-fold, 2023 to 2024, 2024 to 2023 (each rolling-origin within the test race: fit the laps up to a split, predict the next 8), and the Monza 2024 rolling-origin check with a prior fitted without Monza 2024; **and** the 5-fold gain is more than 2 standard errors over races (paired).
- If it is not adopted, the module and the result stay as a measurement and the simulator is not changed.
- No decision uses the backtest's stop lap. A change that moves the stop closer to the teams' but fails the rule is rejected.
- Tasks 2 and 3 are reporting only. Task 4 may not change any result.
- No new dependency.

## Added after tasks 1-3, before its measurement

5. **Robust tyre terms** (`src/robust_pace.py`). The largest residuals are slow laps in traffic, which least squares lets pull the rates. Tyre and dirty-air terms are fitted with a Huber loss; driver levels stay means, because the simulator needs the mean lap time. Same four checks and the same rule as the prior (all four improve, 5-fold gain above 2 SE). The tuning constant is the textbook 1.345, not searched.
