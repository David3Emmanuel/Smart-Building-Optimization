# Smart-Building-Optimization

Implementation of the framework in Chapter 3 of the thesis: sequencing maintenance
and renewal interventions over a multi-year horizon to balance cost, failure risk
and carbon under budget, labour, material and access constraints, robust to
uncertain climate trajectories.

The design is [`MaintenanceFramework.sysml`](MaintenanceFramework.sysml) and the
specification is [`Methodology.md`](Methodology.md).

## Status

| Layer | SysML part | State |
|---|---|---|
| 1. Inventory and parameters | `InventoryLayer` | implemented — `smart_building_optimization/layers.py::assemble_inventory` |
| 2. Condition projection | `ProjectionLayer` | implemented — `smart_building_optimization/layers.py::build_projection` |
| 3. Intervention selection | `SelectionLayer` | implemented — `smart_building_optimization/selection.py`: the MILP, the ε-constraint front, the minimax plan and the minimum-distance plan; `smart_building_optimization/rolling.py` solves the full 25-year case in rolling blocks |
| 4. Decision support | `DecisionSupportLayer` | next: rankings, trade-off plots, schedule, regret table and the dashboard (the plan CSVs exist) |
| Verification | `VerificationLayer` | enumeration against the MILP is in `tests/test_selection.py`; the three baselines and the sensitivity sweep are still to come |

## Layout

| Path | What it holds |
|---|---|
| `smart_building_optimization/items.py` | the five interface items of the SysML model, with shape and row-sum checks |
| `smart_building_optimization/case.py` | the Lagos faculty block: components, costs, labour, material, windows, caps, and the provenance of every value |
| `smart_building_optimization/degradation.py` | the Weibull-to-TPM fit, the climate factor and its two bounds, improving and routine-maintenance matrices, the Markov step |
| `smart_building_optimization/layers.py` | Layer 1 (`assemble_inventory`) and Layer 2 (`build_projection`) |
| `smart_building_optimization/selection.py` | Layer 3: `simulate`, `Programme`, `anchors`, `front`, `minimax_plan`, `minimum_distance_plan` |
| `smart_building_optimization/cli.py` | `python -m smart_building_optimization projection`, `select` and `case-table` |
| `docs/case-parameters.md` | generated parameter table — do not edit by hand |
| `tests/` | pytest suite for the fit, the case, the projection, the programme and the front |

## Use

```bash
python -m pip install -r requirements.txt
python -m pip install pytest            # development only
python -m pytest -q
python -m smart_building_optimization projection --out results/projection
python -m smart_building_optimization select --periods 6 --grid-cost 2 --grid-risk 2
python -m smart_building_optimization roll --objective cost --block 20 --lookahead 8
python -m smart_building_optimization case-table --write docs/case-parameters.md
```

`projection` prints the roof worked instance of Section 3.6, the service-life
table under each scenario, the climate factors with their bounds, and the
failure and comfort vectors, and writes four CSVs to `results/projection/`:
the baseline matrices, the scaled matrices, the scenario factors and the
service lives.

`select` generates the ε-constraint front of each requested scenario, the
minimax robust plan and the minimum-distance plan, and writes the fronts, the
two plans and the regret table to `results/selection/`. Subproblems are bounded
by `--time-limit` and `--gap`; a plan the solver could not prove optimal is
counted as unproven in the report rather than silently accepted. A full
100-period, 20 × 20 front is a long run: at six periods the demonstration above
takes about 90 s and every subproblem is proved optimal, while the same
subproblem at 100 periods does not close its gap within a minute. The horizon,
the grid and the time limit are therefore explicit arguments rather than
defaults pretending otherwise.

`results/` is not tracked.

## Rolling horizon

At the full 25-year horizon the direct programme cannot prove anything useful: a
two-minute solve leaves a 76% gap, and even a single component over 100 periods
only closes to about 44%. The weakness is inside each component's condition
relaxation, not in the coupling, so decomposing by resource prices does not help
(the check was run and failed).

`roll` therefore solves the horizon in blocks: five years committed per block,
two years of look-ahead solved but discarded, the next block re-solved from the
condition the committed plan leaves behind. Each block's own gap is reported,
and the assembled plan is scored once under the full horizon
(`results/roll/plan.csv`, `blocks.csv`, `metrics.csv`).

## Sample data pack

`python -m smart_building_optimization export-data --out exports/sample-data`
writes the case as an input template: `sample-data.xlsx` (one sheet per data
family, a data collection map and the provenance of every value), the same
inputs as CSV, and a README for the recipient. It is the pack a client fills
with sourced data; the **Collect** sheet names what to collect, the usual
source, the unit and where it goes, and the **Derived output** sheet shows the
matrices and service lives the model fits from the inputs.

The pack is generated from `smart_building_optimization/case.py`, so it cannot
drift from the code. Loading a returned pack back into the model is not
automated yet: the CSV headers map one to one onto the fields of the case
module.

## The case

The case is synthetic: every value is tagged `chapter3` (fixed by the
methodology), `published` (drawn from a cited source) or `assumed` (a stated
assumption), and the tag and source note are carried in
`smart_building_optimization/case.py` and printed in `docs/case-parameters.md`. Nothing is measured, and the results describe the
framework's behaviour rather than any building's future.

Open assumptions to review before Chapter 4: the Weibull shape of each component,
the initial condition distributions, unit costs and crew hours escalated to 2026
naira, the shared material quantities and caps, the failure costs, the
consequence weights, and the part-year access windows. The budget, labour and
material caps sit above the largest single intervention so that resourcing
couples components instead of making any one action infeasible.
