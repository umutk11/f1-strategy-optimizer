"""Do drivers differ in stint length beyond car and race? (V13, 2023-24 data)

Team-mate pairs: the same race, team, stint number and compound, both stints
ending in a green-flag strategy stop (set age >= 3). diff = log(age_A /
age_B) with A, B in name order. The car, the race and the compound cancel;
what is left is the drivers' own tendency plus the team's split of
strategies. Model: diff = d_A - d_B + e, ridge-fitted driver effects d.

- race-grouped 5-fold CV and both season splits: does the fitted d predict
  held-out pair differences better than 0?
- season-to-season correlation of d (drivers with 8+ pairs in each season);
- the sd of the couple effect (d_A - d_B) by profile likelihood over the
  team-mate couples, with its 95% upper bound (Delta log-lik 1.92), and a
  sign-flip permutation test of the couples' mean differences.

    python -m src.stint_length_audit
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.pit_data import LAPS_PATH
from src.pit_decision import model_laps

MIN_STOP_AGE = 3
RIDGE = (1, 3, 10, 30, 100)
PERMUTATIONS = 2000
MIN_COUPLE_PAIRS = 5


def team_mate_pairs(laps):
    stops = laps[laps["pitted_this_lap"] & laps["track_status"].eq("green") & laps["tyre_life"].ge(MIN_STOP_AGE)]
    rows = []
    for (race_id, team, stint, compound), group in stops.groupby(["race_id", "team", "stint_number", "compound"]):
        if len(group) != 2 or group["driver"].nunique() != 2:
            continue
        a, b = group.sort_values("driver").itertuples()
        rows.append({"race_id": race_id, "season": a.season, "circuit": a.circuit, "team": team, "stint": stint,
                     "compound": compound, "A": a.driver, "B": b.driver, "age_a": a.tyre_life, "age_b": b.tyre_life})
    pairs = pd.DataFrame(rows)
    pairs["diff"] = np.log(pairs["age_a"] / pairs["age_b"])
    pairs["diff_laps"] = pairs["age_a"] - pairs["age_b"]
    return pairs


def fit_effects(pairs, drivers, ridge):
    index = {d: i for i, d in enumerate(drivers)}
    x = np.zeros((len(pairs), len(drivers)))
    x[np.arange(len(pairs)), pairs["A"].map(index)] = 1
    x[np.arange(len(pairs)), pairs["B"].map(index)] = -1
    return pd.Series(np.linalg.solve(x.T @ x + ridge * np.eye(len(drivers)), x.T @ pairs["diff"].to_numpy()),
                     index=drivers)


def predicted(pairs, effects):
    return effects[pairs["A"]].to_numpy() - effects[pairs["B"]].to_numpy()


def held_out_gain(pairs, drivers, ridge):
    # % change of the held-out squared error against predicting 0 (negative = better)
    out = {}
    folds = GroupKFold(5).split(pairs, groups=pairs["race_id"])
    err = zero = 0.0
    for train, test in folds:
        effects = fit_effects(pairs.iloc[train], drivers, ridge)
        held = pairs.iloc[test]
        err += ((held["diff"] - predicted(held, effects)) ** 2).sum()
        zero += (held["diff"] ** 2).sum()
    out["5-fold"] = 100 * (err / zero - 1)
    for train_season, test_season in ((2023, 2024), (2024, 2023)):
        effects = fit_effects(pairs[pairs["season"].eq(train_season)], drivers, ridge)
        held = pairs[pairs["season"].eq(test_season)]
        out[f"{train_season}->{test_season}"] = 100 * (((held["diff"] - predicted(held, effects)) ** 2).mean()
                                                       / (held["diff"] ** 2).mean() - 1)
    return out


def season_correlation(pairs, drivers, ridge=1, min_pairs=8):
    by_season = {}
    for season in (2023, 2024):
        part = pairs[pairs["season"].eq(season)]
        counts = pd.concat([part["A"], part["B"]]).value_counts()
        by_season[season] = (fit_effects(part, drivers, ridge), counts)
    both = [d for d in drivers if all(by_season[s][1].get(d, 0) >= min_pairs for s in by_season)]
    return float(np.corrcoef(by_season[2023][0][both], by_season[2024][0][both])[0, 1]), len(both)


def couple_sd(pairs):
    # profile likelihood of tau^2 = var(d_A - d_B) over couples, each pair
    # diff = couple effect + N(0, s2): (MLE tau, 95% upper tau)
    groups = [g.to_numpy() for _, g in pairs.groupby(pairs["A"] + "-" + pairs["B"])["diff"]]

    def nll(tau2, s2):
        total = 0.0
        for x in groups:
            n, m = len(x), x.mean()
            v = tau2 + s2 / n
            total += 0.5 * (np.log(v) + m * m / v) + 0.5 * ((n - 1) * np.log(s2) + ((x - m) ** 2).sum() / s2)
        return total

    taus, noises = np.linspace(0, 0.05, 201), np.geomspace(1e-3, 0.5, 91)
    profile = np.array([min(nll(t, s) for s in noises) for t in taus])
    upper = taus[np.where(profile - profile.min() <= 1.92)[0].max()]
    return float(np.sqrt(taus[profile.argmin()])), float(np.sqrt(upper))


def permutation_p(pairs, seed=0, n=PERMUTATIONS, min_pairs=MIN_COUPLE_PAIRS):
    couple = pairs["A"] + "-" + pairs["B"]
    keep = couple.map(couple.value_counts()).ge(min_pairs)
    diff, couple = pairs.loc[keep, "diff"], couple[keep]
    sizes = couple.value_counts()

    def statistic(values):
        means = values.groupby(couple).mean()
        return float((means**2 * sizes[means.index]).sum())

    observed = statistic(diff)
    rng = np.random.default_rng(seed)
    null = [statistic(diff * rng.choice([-1, 1], len(diff))) for _ in range(n)]
    return float(np.mean(np.array(null) >= observed)), len(sizes)


def main():
    pairs = team_mate_pairs(model_laps(pd.read_csv(LAPS_PATH)))
    drivers = sorted(set(pairs["A"]) | set(pairs["B"]))
    print(f"{len(pairs)} team-mate pairs in {pairs['race_id'].nunique()} races, {len(drivers)} drivers; "
          f"sd of the pair difference {pairs['diff'].std():.3f} (log), {pairs['diff_laps'].std():.2f} laps, "
          f"median |difference| {pairs['diff_laps'].abs().median():.1f} laps")
    print("Held-out squared error vs no driver effect (%; negative = the driver effects help):")
    for ridge in RIDGE:
        gains = held_out_gain(pairs, drivers, ridge)
        print(f"  ridge {ridge:>3}: " + ", ".join(f"{k} {v:+.2f}" for k, v in gains.items()))
    corr, n = season_correlation(pairs, drivers)
    print(f"Season-to-season correlation of the driver effects ({n} drivers): {corr:+.3f}")
    tau, upper = couple_sd(pairs)
    print(f"sd of the couple effect d_A - d_B: MLE {tau:.3f}, 95% upper {upper:.3f} (log); per driver "
          f"{upper / np.sqrt(2):.3f} = {16.9 * upper / np.sqrt(2):.2f} laps on a Monza Medium (16.9), "
          f"{22.8 * upper / np.sqrt(2):.2f} on a Hard (22.8)")
    p, couples = permutation_p(pairs)
    print(f"Sign-flip permutation p of the couples' mean differences ({couples} couples): {p:.3f}")
    effects = fit_effects(pairs, drivers, 10)
    counts = pd.concat([pairs["A"], pairs["B"]]).value_counts()
    table = pd.DataFrame({"effect_log": effects, "laps_at_20": 20 * effects, "pairs": counts[drivers]})
    print("Ridge-10 driver effects (log stint age vs the team-mate):")
    print(table.sort_values("effect_log").round(3).to_string())


if __name__ == "__main__":
    main()
