# Smart-Building-Optimization

Implementation of the four-layer framework from Chapter 3 of the thesis:
sequencing maintenance and renewal interventions over a multi-year horizon to
balance cost, failure risk and carbon under budget, labour, material and access
constraints, robust to uncertain climate trajectories.

This repository is the implementation only. The specification is
[`MaintenanceFramework.sysml`](MaintenanceFramework.sysml) — the system model
with its interfaces and requirement trace — and Chapter 3 of the thesis, held
with the research writing rather than copied here.

## Status

| Layer                       | SysML part             | State                                                                                                                                                                                                                                       |
| --------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Inventory and parameters | `InventoryLayer`       | implemented — `data/case.py`, `model/layers.py::assemble_inventory`                                                                                                                                                                         |
| 2. Condition projection     | `ProjectionLayer`      | implemented — `model/degradation.py`, `model/layers.py::build_projection`                                                                                                                                                                   |
| 3. Intervention selection   | `SelectionLayer`       | implemented — `solve/selection.py`: the MILP, the ε-constraint front, the minimax plan and the minimum-distance plan; `solve/rolling.py` solves the full 25-year case in blocks                                                             |
| 4. Decision support         | `DecisionSupportLayer` | implemented — `report/decision.py` (ranking, cross-scenario table, regret) and `report/plots.py` (trade-off, schedule, one-page dashboard); `run` writes them under `decision/`                                                             |
| Verification                | `VerificationLayer`    | enumeration against the MILP is in `tests/test_selection.py`; the three baselines and the risk-carbon diagnostic are in `solve/baselines.py` and run with `check`; the sensitivity sweep is in `solve/sensitivity.py` and runs with `sweep` |

## Layout

```
smart_building_optimization/
  data/      case.py (the case and the provenance of every value), items.py (the interface items)
  model/     degradation.py (deterioration chain, climate factor), layers.py (inventory and projection)
  solve/     selection.py (programme, front, minimax), rolling.py (block solve),
             rolling_front.py (epsilon front in blocks), parallel.py (scenario fronts),
             baselines.py (B1 to B3, breach rate, risk-carbon correlation),
             network.py (the whole horizon with a proven gap), horizon.py (the full study),
             sensitivity.py (the sweep)
  report/    formatting.py, report.py (tables and CSV writers), csvio.py,
             study.py (the results tables and figures), decision.py (Layer 4 tables), plots.py (figures and dashboard),
             export.py (sample pack)
  workflows.py    the workflows the CLI dispatches to
  cli.py          argument parsing only
tests/       tests across data, model, solve, report and workflows
docs/        case-parameters.md (generated: every value with its provenance)
exports/     sample-data (the pack a building owner fills with sourced data)
```

## Use

```bash
python -m pip install -r requirements.txt
python -m pip install pytest            # development only
python -m pytest -q
python -m smart_building_optimization run --out results/study
```

`run` is the study entry point: it builds the case and the projection, writes
the projection tables, then solves the horizon in rolling blocks for each
objective and writes a summary with the plan, block log and metrics per
objective. Use `--periods` for a quick run and `--objectives cost` for one
objective. The run also writes the decision-support pack under `decision/`:
`dashboard.png` (ranking, trade-off, schedule and regret on one page),
`ranking.csv`, `scenario_metrics.csv`, `regret.csv`, `schedule.csv` and
`decision-support.md`.

The individual steps are also commands:

```bash
python -m smart_building_optimization projection --out results/projection
python -m smart_building_optimization roll --objective cost --block 20 --lookahead 8
python -m smart_building_optimization roll-front --block 20 --lookahead 8
python -m smart_building_optimization select --periods 6 --grid-cost 2 --grid-risk 2
python -m smart_building_optimization select --jobs 3 --gap 0.01
python -m smart_building_optimization horizon --out results/horizon
python -m smart_building_optimization sweep --out results/sweep
python -m smart_building_optimization check --periods 4 --grid-cost 4 --grid-risk 20
python -m smart_building_optimization case-table --write docs/case-parameters.md
python -m smart_building_optimization export-data --out exports/sample-data
```

`projection` prints the roof worked instance, the service-life table under each
scenario, the climate factors with their bounds, and the failure and comfort
vectors, and writes the matrices and diagnostics as CSV. `roll` solves the full
case in blocks. `select` generates the ε-constraint fronts, the minimax robust
plan and the minimum-distance plan; its subproblems are bounded by
`--time-limit` and `--gap`, and a plan the solver could not prove optimal is
counted as unproven rather than silently accepted. With `--jobs` the scenario
fronts run in separate processes; warm start is disabled and each cell still
terminates on its gap target, so the plans match a sequential run — under a
wall-clock limit, contention can change which incumbent a cell reaches, which
the reported gap covers. `case-table` prints the
parameter table with the provenance of every value. `export-data` writes the
sample data pack.

`results/` is not tracked.

## The whole horizon

`horizon` produces the thesis results. It solves all 25 years at once and reports
a proven gap for every plan. Doing nothing and routine maintenance scale the same
deterioration step, so a component's condition between two repairs or replacements
depends only on how many quarters of each it has had. Its schedule is then a path
through a network of exact condition states, solved by column generation and a
final mixed-integer programme. The cheapest 25-year plan is proved optimal in
under a minute.

The full run takes two to three hours with two processes on a four-core laptop. `sweep`
repeats it on a coarser grid for each variation of Section 3.7.4 and takes most of
a day. Both store their results and resume. Change `--out` if the settings or the
case change, because a stored result is reused as it is.

## Rolling horizon

The rolling commands came first and are kept for comparison. Their blocks are not
proved optimal.

At the full 25-year horizon the direct programme cannot prove anything useful: a
two-minute solve leaves a 76% gap, and even a single component over 100 periods
only closes to about 44%. The weakness is inside each component's condition
relaxation, not in the coupling, so decomposing by resource prices does not help
(the check was run and failed).

`roll` therefore solves the horizon in blocks: five years committed per block,
two years of look-ahead solved but discarded, the next block re-solved from the
condition the committed plan leaves behind. Each block's own gap is reported,
and the assembled plan is scored once under the full horizon.

`roll-front` applies the same idea to the ε-constraint front. A cell's cost and
risk allowances are divided between blocks in the proportions the cheapest
rolling plan spends them, and each block's envelope bounds cover only its
committed periods, so the look-ahead is free of the ε constraint. The plans
respect the cell's bounds by construction; the price is that they inherit the
cheapest plan's temporal rhythm.

## Baselines and the risk-carbon diagnostic

`check` compares the framework plan with the three baselines of Section 3.7.2 and
writes `checks.md`, `baselines.csv`, `plans.csv` and `fronts.csv`. B1 repairs a
component once its failure probability passes one half. B2 drops the labour,
material, window and zone constraints. B3 minimises cost alone. The framework and
B2 plans are each the minimum-distance plan of their own front. The breach rate is
the share of a plan's interventions that violate one of the four constraints B2
drops; where a period exceeds a shared limit, every intervention drawing on it
counts.

The same run reports the rank correlation of risk and carbon over the framework's
front. The risk axis runs from zero to the risk of the cheapest plan that meets the
floors. A front with fewer than three plans leaves the correlation undetermined;
raise `--grid-cost` and `--grid-risk` if that happens.

## Sample data pack

`export-data` writes the case as an input template: `sample-data.xlsx` (one
sheet per data family, a data collection map and the provenance of every value),
the same inputs as CSV, and a README for the recipient. It is the pack a building
owner fills with sourced data; the **Collect** sheet names what to collect, the usual
source, the unit and where it goes, and the **Derived output** sheet shows the
matrices and service lives the model fits from the inputs.

The pack is generated from `data/case.py`, so it cannot drift from the code.
Loading a returned pack back into the model is not automated yet: the CSV
headers map one to one onto the fields of the case module.

## The case

The case is synthetic: every value is tagged `chapter3` (fixed by the
methodology), `published` (drawn from a cited source) or `assumed` (a stated
assumption), and the tag and source note are carried in `data/case.py` and
printed in `docs/case-parameters.md`. Nothing is measured, and the results
describe the framework's behaviour rather than any building's future.

Open assumptions to review: the service life of each component, the initial
condition distributions, unit costs and crew hours escalated to 2026 naira, the
shared material quantities and caps, the failure costs, the consequence
weights, and the part-year access windows. The budget, labour and material caps
sit above the largest single intervention so that resourcing couples components
instead of making any one action infeasible.
