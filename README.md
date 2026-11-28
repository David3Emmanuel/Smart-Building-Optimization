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
| 1. Inventory and parameters | `InventoryLayer` | implemented — `sbo/layers.py::assemble_inventory` |
| 2. Condition projection | `ProjectionLayer` | implemented — `sbo/layers.py::build_projection` |
| 3. Intervention selection | `SelectionLayer` | next: the MILP, the ε-constraint front and the minimax plan |
| 4. Decision support | `DecisionSupportLayer` | later: rankings, plots, schedule, regret table, dashboard |
| Verification | `VerificationLayer` | projection side only: service-life and factor responses are reported; enumeration and the baselines wait for layer 3 |

## Layout

| Path | What it holds |
|---|---|
| `sbo/items.py` | the five interface items of the SysML model, with shape and row-sum checks |
| `sbo/case.py` | the Lagos faculty block: components, costs, labour, material, windows, caps, and the provenance of every value |
| `sbo/degradation.py` | the Weibull-to-TPM fit, the climate factor and its two bounds, improving and routine-maintenance matrices, the Markov step |
| `sbo/layers.py` | Layer 1 (`assemble_inventory`) and Layer 2 (`build_projection`) |
| `sbo/cli.py` | `python -m sbo projection` and `python -m sbo case-table` |
| `docs/case-parameters.md` | generated parameter table — do not edit by hand |
| `tests/` | pytest suite for the fit, the case and the projection |

## Use

```bash
python -m pip install -r requirements.txt
python -m pip install pytest            # development only
python -m pytest -q
python -m sbo projection --out results/projection
python -m sbo case-table --write docs/case-parameters.md
```

`projection` prints the roof worked instance of Section 3.6, the service-life
table under each scenario, the climate factors with their bounds, and the
failure and comfort vectors, and writes four CSVs to `results/projection/`:
the baseline matrices, the scaled matrices, the scenario factors and the
service lives. `results/` is not tracked.

## The case

The case is synthetic: every value is tagged `chapter3` (fixed by the
methodology), `published` (drawn from a cited source) or `assumed` (a stated
assumption), and the tag and source note are carried in `sbo/case.py` and printed
in `docs/case-parameters.md`. Nothing is measured, and the results describe the
framework's behaviour rather than any building's future.

Open assumptions to review before Chapter 4: the Weibull shape of each component,
the initial condition distributions, unit costs and crew hours escalated to 2026
naira, the shared material quantities and caps, the failure costs, the
consequence weights, and the part-year access windows. The budget, labour and
material caps sit above the largest single intervention so that resourcing
couples components instead of making any one action infeasible.
