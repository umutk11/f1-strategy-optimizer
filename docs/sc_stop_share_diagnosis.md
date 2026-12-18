# SC stop share: simulator vs data (V4 calibration, Task 3 diagnosis)

Measurement only. Nothing here changed a model or a parameter.

## Question

On the 37-race held-out replay (`pit_decision.simulation_check`: real track status, gaps and neighbours, model decisions), the pit model makes 9.2 % of its stops under SC (G2, V4 Task 2). The real share on those races is 10.4 %. The full Monza simulator (`python -m src.race_simulator`, 200 seeded races) gives 14.2 %. Where does the extra 4 points come from?

## Method

- **Simulator:** the same 200 seeded races as the validation (seed 0 + run). A wrapper around `decide_pit` records the deciding cars' model inputs and probability on every SC/VSC lap. Every car is model-driven in the validation. The runs are the code before and after Task 3 (`pit_model_pit_lane_s` 25.0 → 24.6 s at Monza).
- **Data:** the replay set, i.e. the 37 races `simulation_laps` keeps (dry, no red flag, finishers) from `pit_decision.comparison_laps()`, with the stop-gain state. The model probability is `pit_probability` on the real state with the shipped `config/pit_decision_model.json`.
- **SC event:** a run of neutralised laps, taken from each lap's most common status, that contains at least one SC lap. In the data, a VSC upgraded to an SC is one event that starts on the VSC lap. The simulator samples an upgrade as an SC called on that lap.
- **Monza:** Monza 2023 and 2024 had no SC or VSC, so the data has no Monza call laps to compare. All data comparisons use the 37 races.

## 1. Inputs on the SC call lap (SC lap 1, deciding cars)

| | data, 37 races | sim, before | sim, after |
|---|---:|---:|---:|
| car-laps | 238 | 2451 | 2451 |
| tyre life, median (laps) | 6 | 5 | 5 |
| life ratio (tyre life / target), median | 0.32 | 0.29 | 0.28 |
| life ratio >= 0.5 | 32.4 % | 39.1 % | 38.9 % |
| life ratio >= 0.75 | 16.8 % | 23.4 % | 23.3 % |
| laps remaining, median | 43 | 40 | 40 |
| still owe a second dry compound | 76.5 % | 64.9 % | 64.8 % |
| inside the window (owe a compound and life >= 0.5) | 26.1 % | 19.5 % | 19.4 % |
| stops so far, mean | 0.26 | 0.43 | 0.43 |
| neutralised_gain_s > 0 | 98.7 % | 100 % | 100 % |
| neutralised_gain_s, median (s) | 8.64 | 9.37 | 9.22 |
| max(gain, 0), mean (s) | 8.91 | 9.48 | 9.34 |
| neutralised_gain_s, p75 (s) | 9.82 | 9.77 | 9.59 |
| model probability, mean | 32.8 % | 29.4 % | 29.0 % |
| stop rate | 34.0 % | 25.5 % | 25.2 % |
| SC lap 2+: stop rate / mean probability | 3.0 % / 2.2 % | 2.7 % / 2.5 % | 2.7 % / 2.5 % |

On an SC call lap the simulator's cars are not more willing to stop than the real ones. The stop rate and the model probability are lower (25 % vs 34 %, 29 % vs 33 %). The simulated neutralised gain is about 0.6 s higher at the median. Task 3 removes 0.15 s of that: the saving is (1 − 0.636) × 0.4 s. The window share is lower in the simulator because fewer of its cars still owe a compound. The inputs therefore do not explain an excess.

## 2. SC frequency and timing

| | data, 37 races | sim, after |
|---|---:|---:|
| SC events per race | 0.46 (17 in 37) | 0.655 |
| races without an SC / with 1 / with 2+ | 59.5 / 35.1 / 5.4 % | 47.0 / 43.0 / 10.0 % |
| SC events per race, called on laps 1-3 | 0.19 | 0.27 |
| SC events per race, called on laps 4-10 | 0.05 | 0.05 |
| SC events per race, called on lap 11+ | 0.22 | 0.35 |
| **SC stops per SC event** | **6.5** | **6.3** |
| SC stops per event, called on laps 1-3 | 1.1 | 0.9 |
| SC stops per event, called on laps 4-10 | 11.0 | 10.3 |
| SC stops per event, called on lap 11+ | 10.1 | 10.0 |
| stops per race (all) | 29.5 | 29.2 |
| stops under SC | 10.4 % | 14.2 % |

The simulator makes as many stops per SC as the real field, in every timing bin. It samples about 1.4 times as many SCs per race. Most of the extra events are mid-race calls (lap 11+), which are the ones that produce stops.

**Counterfactuals with the simulator's own stops per event:**

- The data's SC events per race and timing give 9.9 % of stops under SC.
- Reweighting the 200 simulated races to the data's mix of 0 / 1 / 2+ SC races gives 10.0 %.

Both are within noise of the replay (9.2 %) and the real share (10.4 %). The data has only 17 SC events and 111 SC stops, so a share of 10.4 % carries a few points of sampling noise.

## 3. Which SC lap the stops fall on

| SC stops on | data, 37 races (111 stops) | sim, before | sim, after |
|---|---:|---:|---:|
| SC lap 1 (call lap) | 71.7 % | 75.2 % | 74.5 % |
| SC lap 2 | 8.8 % | 13.6 % | 14.6 % |
| SC lap 3+ | 19.5 % | 11.3 % | 11.0 % |

Stops on later SC laps are not the excess. The simulator has fewer stops on lap 3+ and more on lap 2. The data's lap 3+ share comes partly from VSCs upgraded to an SC: their call lap is a VSC lap, so the first SC lap already counts 2 or more (Silverstone 2023, Shanghai 2024). The difference between lap 2 and lap 3+ sits on about 30 real stops.

## 4. Why the simulator samples more SCs

The SC hazard (`config/safety_car_model.json`) is fitted on the 41 dry 2023-2024 races: 27 SC-class events, 0.66 per race, of which 7 are red flags sampled as SCs. The circuit multipliers are not applied (out of sample, pooling was not better than one global hazard). The 37 replay races drop the 4 dry races with a red flag: Melbourne 2023, Mexico City 2023, Interlagos 2023 and Suzuka 2024 (`simulation_laps`). By lap status, those 4 races hold 7 SC-class runs (SC or red): Melbourne 4, the other three 1 each. Counted the same way, the 41 races hold 17 + 7 = 24 events (0.59 per race) and the 37 replay races 17 (0.46 per race). The real 10.4 % is therefore measured on a lower SC exposure than the one the simulator samples. The rest of the gap to the model's 27 events (0.66) is the counting convention: race-control events vs lap status, and nearby periods that the lap status merges into one run.

## Conclusion

- **What drives the excess:** SC exposure, not the pit decision. The simulator's stops per SC event match the data (6.3 vs 6.5, and in each timing bin). At the data's SC frequency and timing its share would be about 10 %. The 14.2 % vs 10.4 % comparison sets the simulator's SC rate (all dry races, red flags included as SCs) against a reference measured on races without red flags.
- **Effect of Task 3:** 14.25 % → 14.22 % of stops under SC, and 75.2 % → 74.5 % of SC stops on the call lap. The call-lap gain is 0.15 s lower, as computed. Neutral in practice.
- **Data-backed fix to the pit model:** none. On call laps the model's stop rate is, if anything, lower than in the data. Nothing should be tuned to bring the raw share to 10.4 % at Monza: that would offset a difference in exposure with the decision model.
- **Recommendation only, not applied:**
  - Report the simulator's SC stop share against an exposure-matched reference. Candidates are SC stops per SC event (data 6.5) or the share reweighted to the reference races' SC-count mix (10.0 % vs 10.4 %), not the raw 10.4 %. This is cheap and needs no model change.
  - Whether red flags should keep being sampled as SCs is a separate question about the SC model. In the data a red flag gives a free tyre change, which is not counted as a stop. The question belongs to a red-flag model, not to this task.

## Follow-up (V5): the matched share is in the validation

`python -m src.race_simulator` now prints the exposure-matched figures recommended above (`matched_sc_share`). On the 200 seeded races the raw share is 14.2%, the share at the real mix of races with 0 / 1 / 2+ SCs is **10.0%** (real 10.4%), and there are 6.3 stops per SC (real 6.5). No model changed.
