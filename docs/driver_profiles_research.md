# Driver Profiles Research (Attack / Defence)

Purpose: give each driver an overtaking profile (attack and defence ratings and a readable role) that changes the pass probability in the simulator. The first part is a short web review, tagged `[Dx]`. It is a sanity check only. The second part is what the 2023–2024 battle data says (`src/driver_profiles.py`). Every number used by the simulator comes from the data.

## 1. How racecraft is described

| Topic | What the sources say | Use here |
|---|---|---|
| Car vs driver | Multilevel models of race results find the car dominates. Van Kesteren & Bergkamp (rank-ordered logit, 2014–2021) attribute about 88% of the variance to the constructor [D1]. Bell et al. (cross-classified random effects, 1950–2014) find team effects bigger than driver effects and growing over time [D2]. | Fit a car term next to the driver term and let race-grouped CV decide which one is supported. |
| Ratings method | Both papers treat driver and constructor as random effects on the log-odds of beating a rival, which read like Elo or Bradley–Terry strengths [D1][D2]. | Same idea for battles: logit = base model + attack(attacker) − defence(defender), with Normal(0, sd) priors and sd chosen by CV. |
| Defending reputations | Anthony Davidson (Sky) called **Sainz** the best defender on the grid after Singapore and Monza 2023 [D3]. **Alonso** is often named the best defender (Hungary 2021 against Hamilton) [D4]. **Magnussen** held up a train of cars at Jeddah 2024 to help Hülkenberg, and got two 10 s penalties for it [D5]. | Checked against the data in §2.4. |
| Overtake counts | **Pérez** made the most on-track passes in 2023 (80 by one count that leaves out lap 1, restarts and lapped cars) [D6]. Counting rules differ between sources. | Raw counts mix car pace and racecraft. The ratings measure passes beyond what pace explains. |
| Game ratings | In EA's F1 24 launch ratings, **Verstappen** has the top "racecraft" (98), with Alonso (94) and Pérez (93) next, and **Bottas** has the top "awareness" (97) [D7]. | A reputation reference only, not data. |
| Risk / aggression | Aggressive defending often ends in penalties (Magnussen at Jeddah [D5]). | Not in the battle data (see §2.5). |

## 2. What the 2023–2024 data says

> **Phase 6b update.** The base overtake model gained a DRS-train term, and the ratings were refitted on its out-of-fold logit. CV: base 0.14079, + car 0.13833, + car + driver (stored, sd 0.3 and 0.025) 0.13834; car attack only 0.13987, car defence only 0.13929. The car effect is still clear and the driver effect is still not. Ferrari 2024's attack fell from +0.17 to +0.08 (now `Balanced`), and Kick Sauber 2024 and Williams 2024 lost their `Strong defender` label. Part of the old ratings was the DRS-train effect. The tables below are the Phase 6 fit. The current values are in `config/driver_profiles.json` and the README.

**Data.** The model battles of the overtaking model: 14,460 battles within 2.5 s from 45 races, with 1,077 passes. Battles between team-mates (1,467, pass rate 5.4% against 7.7%) are left out of the rating fit, because team orders decide many of them. Each battle's offset is the base model's out-of-fold logit (5-fold grouped by race). The offset already holds gap, DRS, pace advantage, tyre age and circuit, so the ratings cannot pick up car pace or tyres.

**Model.** `logit = offset + attack[attacker] − defence[defender]`. It is a penalised (MAP) logistic regression with a Normal(0, sd) prior on every rating, solved by Newton steps. The standard errors are posterior sds (Laplace approximation). Two kinds of entity were tried:

- **driver**: one attack and one defence rating per driver code.
- **car**: one pair per team lineage and season (AlphaTauri = RB and Alfa Romeo = Kick Sauber, with 2023 and 2024 kept apart). A car rating fitted on 2023 made 2024 worse (log-loss 0.1427 → 0.1457), so car effects do not carry over between seasons. A car rating is set to 0 in a battle between two identical cars.

Each prior sd is the smallest of 0.025–1.0 within 1e-4 of the best CV log-loss. This is the same rule as for the circuit factor.

### 2.1 Cross-validation (grouped 5-fold by race, all 14,460 battles)

| Model | Prior sd | Log-loss | Brier |
|---|---|---|---|
| Base overtake model | | 0.14743 | 0.04325 |
| + driver ratings | 0.05 | 0.14735 | 0.04323 |
| **+ car (team-season) ratings** | **0.3** | **0.14516** | **0.04224** |
| + car + driver ratings (stored) | 0.3, 0.025 | 0.14518 | 0.04225 |
| ablation: + car attack only | 0.3 | 0.14621 | 0.04266 |
| ablation: + car defence only | 0.3 | 0.14644 | 0.04276 |

- The **car** term is clearly supported: −2.3e-3 log-loss and −1.0e-3 Brier. Both its attack and defence sides help.
- A **driver-specific** term is **not** supported. On its own it gains 0.08e-3. On top of the car term the smallest prior (0.025) is best, so the drivers' own parts are about ±0.01 logit. With about 600 battles and about 50 passes per driver, a driver effect would need to be larger than about 0.15 logit (±16% odds) to show up. Smaller differences may exist, but the data cannot see them.
- The stored model keeps the driver term at its CV prior, so a driver's rating is in practice their car's rating. The pipeline stays general: with more seasons, CV will pick a larger driver prior on its own.

### 2.2 Car ratings (prior sd 0.3, logit, ± posterior sd)

| Car | Attack | Defence | Reading |
|---|---|---|---|
| Ferrari 2023 | +0.64 ± 0.19 | −0.04 ± 0.17 | passes more than its pace suggests |
| Red Bull 2023 | +0.39 ± 0.15 | +0.38 ± 0.24 | strong both ways (the "DRS train" year) |
| Mercedes 2024 | −0.43 ± 0.17 | +0.55 ± 0.20 | hard to pass, struggles to pass |
| McLaren 2024 | +0.14 ± 0.17 | +0.38 ± 0.20 | hard to pass |
| Williams 2024 | −0.77 ± 0.18 | +0.17 ± 0.17 | weakest attacker |
| Kick Sauber 2023 | −0.23 ± 0.19 | −0.73 ± 0.16 | easiest to pass |

Attack and defence often have **opposite** signs (Mercedes 2024, Williams). A bias in the expected-pace estimate would push both the same way (a car rated too fast passes less and is passed more). Opposite signs fit a real car trait better, such as straight-line speed against the ability to follow in dirty air. The ratings are relative. Only attack − defence enters a battle, so a common shift between all attack and all defence ratings is pinned by the prior.

### 2.3 Roles

Each driver gets the latest car they raced in the data (for example DEV → RB 2023, BEA → Haas 2024) plus their own part. The role labels use the shrunk rating against its posterior sd, with `ROLE_Z = 1` (about 84% posterior probability of the sign):

- `All-rounder`: attack ≥ 1 se and defence ≥ 1 se
- `Aggressive attacker`: attack ≥ 1 se only
- `Strong defender`: defence ≥ 1 se only
- `Passive`: no strength, and attack or defence ≤ −1 se
- `Balanced`: everything else

The result for 2024 is Ferrari (SAI, LEC) Aggressive attacker. McLaren, Red Bull, Mercedes, Kick Sauber and Williams drivers are Strong defender. Haas is Balanced. Aston Martin, RB and Alpine are Passive. Since the driver parts are about 0, **the roles describe the driver in their car**, not the driver alone. Several cars sit close to the 1 se line (Ferrari attack 0.17 ± 0.17), so a label can flip with new data. The simulator uses the numbers, not the labels.

### 2.4 Comparison with reputations (driver parts with a loose prior, sd 0.3, diagnostic only)

| Reputation | Data (driver's own part beyond the car, z = rating / se) | Agreement |
|---|---|---|
| Sainz best defender [D3] | defence +0.08 (z 0.4). He is the top own-attacker instead (+0.22, z 1.2). | not supported |
| Alonso best defender [D4] | defence +0.03 (z 0.2), attack +0.14 (z 0.8) | not supported |
| Magnussen blocks [D5] | defence −0.06 (z −0.4). Jeddah 2024 is in the data (23 defence battles, 0 passes conceded), but it is one race among 599 defence battles. | not supported |
| Pérez most passes 2023 [D6] | 107 passes made, the most in the data, but explained by Red Bull 2023 pace and the car term. Own attack +0.11 (z 0.8). | count yes, skill no |
| Verstappen top racecraft [D7] | conceded only 10 passes in 512 defence battles, mostly explained by pace. Own defence +0.20 (z 0.9). | same direction, weak |
| — | largest own effects: Russell defence +0.37 (z 2.0), Albon attack −0.37 (z −2.1), Zhou defence −0.26 (z −1.7) | |

With 50 ratings, one or two |z| ≈ 2 values are expected by chance, which is why CV rejects the driver term. Overall the data does not confirm the driver reputations. The car-level picture is plausible: Red Bull 2023 was strong both ways, and Williams was quick on the straights but poor in dirty air.

### 2.5 Risk / incident dimension

Not modelled. The battle data drops incident laps (more than 5 s slow), SC/VSC laps and laps after them by construction. It also has no contact, penalty or "attempt" labels, so a pass attempt cannot be told apart from a lap of following. Any risk number would be invented. Future work: race-control messages (OpenF1 `race_control`: penalties, "incident noted") per driver, as a separate incident-probability model.

## Sources

- [D1] van Kesteren & Bergkamp, "Bayesian analysis of Formula One race results: disentangling driver skill and constructor advantage", JQAS 2023 / arXiv 2203.08489: https://arxiv.org/abs/2203.08489
- [D2] Bell, Smith, Sabel & Jones, "Formula for success: multilevel modelling of Formula One driver and constructor performance, 1950–2014", JQAS 12(2), 2016: https://eprints.whiterose.ac.uk/96995
- [D3] GPFans, "Carlos Sainz best defender in F1 – Anthony Davidson": https://gpfans.com/en/f1-news/1004219/carlos-sainz-best-defender-f1-anthony-davidson
- [D4] F1 Oversteer, "If Fernando Alonso isn't the best defensive driver in F1, then who is?": https://www.f1oversteer.com/talkingpoints/hungarian-grand-prix/if-fernando-alonso-isnt-the-best-defensive-driver-in-f1-then-who-is-f09fa681/
- [D5] Formula1.com, "Hulkenberg praises Magnussen for playing the team game…" (Jeddah 2024): https://www.formula1.com/en/latest/article.hulkenberg-praises-magnussen-for-playing-the-team-game-to-help-haas-get-off.6wbRDA7rcYWRhJOO80jAtn.html, and Autosport: https://www.autosport.com/f1/news/was-magnussens-role-as-hulkenbergs-helper-in-saudi-arabian-gp-unsportsmanlike/10586582/
- [D6] "Overtakes in Formula 1 – the 2023 season update" (via search summary; the PDF returned 404 when fetched): https://259506.selcdn.ru/sites-static/site946310%2FOvertakes%20in%20Formula%201%20%2D%20the%202023%20season%20update%2Epdf
- [D7] Sportskeeda, "F1 24: 10 drivers with the best racecraft" and "…highest awareness": https://www.sportskeeda.com/esports/f1-24-10-drivers-best-racecraft-ranked, https://www.sportskeeda.com/esports/f1-24-10-drivers-highest-awareness-ranked
