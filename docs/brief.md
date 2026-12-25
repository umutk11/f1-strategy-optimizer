# Strategy brief

`python -m src.brief --driver LEC` (from the stored outputs) or **Download brief** at the foot of the dashboard's
recommendation card (from the run on screen; **Preview brief** beside it shows it first).

A one-page Markdown report a strategist can hand over. It says what the
simulator recommends and how sure it is, in plain words and with the same
numbers and rounding as the dashboard.

## Sections

- **Recommendation**: the plan in stint notation, each stint in words (compound,
  laps, the pit lap), the pit rules of a reactive plan, the average finish,
  win / podium / top-10 chances, the average race time and its spread against
  the field. A stint longer than any of its compound in the race data adds a
  caution line (`best_strategy_card`, `extrapolation_note`).
- **Against the next plans**: the second plan's paired gap with its standard
  error, the near-tie verdict (`near_tie_mask`: within 0.5 s or 2 paired SEs)
  and the top 5 as a table.
- **Robustness** (only when a check of this plan exists: the run's own, or the
  stored `outputs/sensitivity_<driver>.csv` at 1x Safety Car): the one-line
  verdict and the plan's rank and gap per assumption.
- **When to stop** (only with a pit window of the driver: the run's own, or the
  stored `outputs/pit_window_<driver>.csv` at 1x): how flat the window is, the
  best lap and the real first stop's cost (`pit_window_lines`).
- **Assumptions**: the Safety Car likelihood and its chance of at least one SC,
  the races per plan and seeds, the ranking rule.
- **Caveats**: short versions of the README's known limitations.

A missing optional input leaves its section out; nothing else changes.

## Code

`src/brief.py` holds pure functions: `brief_markdown(result, circuit_label, ...)`
takes a `MonteCarloResult` and the optional pieces the dashboard already has.
The CLI reads `outputs/mc_table_<driver>_<N>.csv` (`--scenarios`, default
1000) as a result without per-race rows (`stored_result`), adds the stored
check and window through `dashboard.stored_check` / `stored_window`, and writes
`outputs/brief_<driver>.md` (`--outputs`, `--out` to change the paths). The
stored table does not keep the total number of races the search simulated,
so the CLI brief leaves that figure out.
