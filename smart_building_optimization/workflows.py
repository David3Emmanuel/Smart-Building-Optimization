"""The workflows behind the CLI: projection, roll, selection and the study run.

The CLI only parses arguments; everything that builds, solves or writes happens
here, so the same flow can be called from a notebook or a test.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .data.case import Case
from .model.layers import assemble_inventory, build_projection
from .report.csvio import write_csv
from .report.decision import write_decision_support
from .report.export import export_sample_data
from .report.study import StudyReport, sensitivity_table
from .report.report import (
    format_baselines,
    format_projection,
    format_roll,
    format_selection,
    write_baseline_files,
    write_projection_csvs,
    write_roll_csvs,
    write_selection_csvs,
)
from .solve.baselines import compare_baselines
from .solve.horizon import Settings, conclude
from .solve.network import NetworkProgramme
from .solve.parallel import scenario_fronts
from .solve.rolling import rolling_solve
from .solve.rolling_front import rolling_front
from .solve.sensitivity import Variation, run_stored, variations
from .solve.selection import (
    OBJECTIVES,
    Front,
    InfeasibleInstance,
    SolveOptions,
    anchors,
    minimum_distance_plan,
    minimax_plan,
    simulate,
)


def projection_workflow(case: Case, directory: Path) -> int:
    """Build the projection and write its tables and CSVs."""
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    print(format_projection(projection, case), end="")
    for path in write_projection_csvs(projection, case, directory):
        print(f"wrote {path}")
    return 0


def roll_workflow(
    case: Case,
    *,
    objective: str,
    scenario: str,
    block: int,
    lookahead: int,
    time_limit: float,
    gap: float,
    periods: int | None,
    directory: Path,
) -> int:
    """Solve the horizon in rolling blocks for one objective."""
    if scenario not in case.scenarios:
        print(f"unknown scenario {scenario!r}; choose from {', '.join(case.scenarios)}")
        return 1
    if periods:
        case = case.with_changes(periods=periods)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    options = SolveOptions(time_limit=time_limit, gap_rel=gap)
    try:
        result = rolling_solve(
            inventory,
            projection,
            objective,
            scenario=case.scenarios.index(scenario),
            block=block,
            lookahead=lookahead,
            options=options,
        )
    except InfeasibleInstance as error:
        print(f"infeasible instance: {error}")
        return 1
    print(format_roll(result, case), end="")
    for path in write_roll_csvs(result, case, directory):
        print(f"wrote {path}")
    return 0


def select_workflow(
    case: Case,
    *,
    periods: int | None,
    grid_cost: int,
    grid_risk: int,
    time_limit: float,
    gap: float,
    warm_start: bool,
    fronts: str,
    jobs: int,
    directory: Path,
) -> int:
    """Generate the fronts, the minimax plan and the nearest plan."""
    periods = periods or case.periods
    if jobs > 1 and warm_start:
        print("warm start is disabled when scenario fronts run in parallel")
        warm_start = False
    options = SolveOptions(time_limit=time_limit, gap_rel=gap, warm_start=warm_start)
    if fronts == "all":
        fronts_to_build = tuple(range(len(case.scenarios)))
    else:
        wanted = [name.strip() for name in fronts.split(",") if name.strip()]
        fronts_to_build = tuple(case.scenarios.index(name) for name in wanted)
    projection_scenarios = tuple(
        index for index, name in enumerate(case.scenarios) if name != "reference"
    )
    reference = case.scenarios.index("reference")

    started = time.time()
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    if jobs > 1:
        print(
            f"running {min(jobs, len(fronts_to_build))} scenario fronts in parallel; "
            "warm start disabled and each cell terminated on its gap target"
        )
    try:
        built: dict[int, Front] = scenario_fronts(
            inventory,
            projection,
            fronts_to_build,
            n_cost=grid_cost,
            n_risk=grid_risk,
            periods=periods,
            options=options,
            jobs=jobs,
        )
    except InfeasibleInstance as error:
        print(f"infeasible instance: {error}")
        return 1

    ideal = anchors(inventory, projection, projection_scenarios, periods=periods, options=options)
    nadir = {
        (s, name): built[s].nadir()[name]
        for s in projection_scenarios
        for name in OBJECTIVES
    }
    robust = minimax_plan(
        inventory,
        projection,
        ideal,
        nadir,
        projection_scenarios,
        periods=periods,
        options=options,
    )

    nearest = None
    nearest_metrics: dict[int, dict[str, float]] = {}
    if reference in built and built[reference].plans:
        nearest = minimum_distance_plan(built[reference])
        simulation = simulate(inventory, projection, nearest.decision)
        nearest_metrics = {
            s: {
                "cost": simulation.cost,
                "risk": float(simulation.risk[s]),
                "carbon": float(simulation.carbon[s]),
            }
            for s in range(len(case.scenarios))
        }

    elapsed = time.time() - started
    print(
        format_selection(
            case, built, ideal, nadir, robust, nearest, nearest_metrics, periods, elapsed
        ),
        end="",
    )
    for path in write_selection_csvs(
        case, built, robust, nearest, nearest_metrics, directory
    ):
        print(f"wrote {path}")
    return 0


def roll_front_workflow(
    case: Case,
    *,
    scenario: str,
    periods: int | None,
    block: int,
    lookahead: int,
    grid_cost: int,
    grid_risk: int,
    time_limit: float,
    gap: float,
    directory: Path,
) -> int:
    """The epsilon front solved by rolling blocks, written as CSV and markdown."""
    if scenario not in case.scenarios:
        print(f"unknown scenario {scenario!r}; choose from {', '.join(case.scenarios)}")
        return 1
    if periods:
        case = case.with_changes(periods=periods)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    options = SolveOptions(time_limit=time_limit, gap_rel=gap)
    try:
        result = rolling_front(
            inventory,
            projection,
            case.scenarios.index(scenario),
            n_cost=grid_cost,
            n_risk=grid_risk,
            block=block,
            lookahead=lookahead,
            options=options,
        )
    except InfeasibleInstance as error:
        print(f"infeasible instance: {error}")
        return 1

    print(
        f"Rolling front, scenario {scenario}, blocks of {block} periods "
        f"with {lookahead} look-ahead, {result.solves} block solves "
        f"({result.unproven} unproven)"
    )
    print(f"cost axis {result.cost_low:,.0f} - {result.cost_high:,.0f}; "
          f"cheapest plan's risk {result.risk_high:.3f}; {len(result.plans)} plans")
    print("| plan | cost | risk | carbon |")
    print("|---|---|---|---|")
    for index, plan in enumerate(result.plans, start=1):
        print(f"| {index} | {plan.cost:,.0f} | {plan.risk:.3f} | {plan.carbon:,.0f} |")

    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    front_path = directory / f"front_{scenario}.csv"
    write_csv(
        front_path,
        ["plan", "cost", "risk", "carbon", "failure_cost"],
        [
            [index, f"{plan.cost:.6f}", f"{plan.risk:.10f}", f"{plan.carbon:.6f}",
             f"{plan.failure_cost:.6f}"]
            for index, plan in enumerate(result.plans)
        ],
    )
    written.append(front_path)

    if result.plans:
        nearest = minimum_distance_plan(result)
        plan_path = directory / "nearest_plan.csv"
        write_csv(
            plan_path,
            ["component", "period", "action"],
            [
                [case.component_names[i], t + 1, case.actions[action]]
                for i, row in enumerate(nearest.decision)
                for t, action in enumerate(row)
            ],
        )
        written.append(plan_path)

    summary_path = directory / "front.md"
    lines = [
        f"# Rolling front, {scenario} scenario",
        "",
        f"Blocks of {block} committed periods with {lookahead} look-ahead; "
        f"{result.solves} block solves, {result.unproven} unproven.",
        f"Cost axis {result.cost_low:,.0f} to {result.cost_high:,.0f}; "
        f"cheapest plan's risk {result.risk_high:.3f}.",
        "",
        "| plan | cost | risk | carbon | failure cost |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {index} | {plan.cost:,.0f} | {plan.risk:.3f} | {plan.carbon:,.0f} "
        f"| {plan.failure_cost:,.0f} |"
        for index, plan in enumerate(result.plans)
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(summary_path)
    for path in written:
        print(f"wrote {path}")
    return 0


def check_workflow(
    case: Case,
    *,
    scenario: str,
    periods: int | None,
    block: int,
    lookahead: int,
    grid_cost: int,
    grid_risk: int,
    time_limit: float,
    gap: float,
    threshold: float,
    directory: Path,
) -> int:
    """Compare the framework with B1 to B3 and run the risk-carbon diagnostic."""
    if scenario not in case.scenarios:
        print(f"unknown scenario {scenario!r}; choose from {', '.join(case.scenarios)}")
        return 1
    if periods:
        case = case.with_changes(periods=periods)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    try:
        comparison = compare_baselines(
            inventory,
            projection,
            case.scenarios.index(scenario),
            n_cost=grid_cost,
            n_risk=grid_risk,
            block=block,
            lookahead=lookahead,
            threshold=threshold,
            options=SolveOptions(time_limit=time_limit, gap_rel=gap),
        )
    except InfeasibleInstance as error:
        print(f"infeasible instance: {error}")
        return 1
    print(format_baselines(comparison, case), end="")
    for path in write_baseline_files(comparison, case, directory):
        print(f"wrote {path}")
    return 0


def horizon_workflow(case: Case, settings: Settings, directory: Path) -> int:
    """The study over the whole horizon, with every table and figure of Chapter 4.

    The robust plan and the reference-optimised plan come from the same minimax
    rule, so the difference between them is the effect of the climate alone.
    """
    base = Variation("base", "base", "-", case)
    result = run_stored(base, settings, directory)
    if result.failure:
        print(f"infeasible instance: {result.failure}")
        return 1
    report = StudyReport(result)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    same_rule = conclude(
        inventory, projection, result.study.fronts, projections=(0,),
        settings=replace(settings, store=directory / "parts" / "same-rule"),
    ).robust
    evaluate = NetworkProgramme(
        inventory, projection, scenarios=(0, 1, 2), floor_mode="soft"
    ).evaluate
    robust = result.study.robust.decision
    lines = ["\n## Climate effect under one rule\n"]
    for label, decision in (("reference only", same_rule.decision), ("robust", robust)):
        values = evaluate(decision)
        lines.append(
            f"- {label}: cost {values['cost'] / 1e6:,.1f} M, risk under the high "
            f"scenario {values['risk', 2]:.2f}, carbon {values['carbon', 2] / 1e3:,.0f} t"
        )
    moved = int(np.sum(same_rule.decision != robust))
    lines.append(f"- component-quarters that differ: {moved} of {robust.size}\n")
    text = report.tables() + "\n".join(lines)
    path = directory / "results.md"
    path.write_text(text, encoding="utf-8")
    for written in (path, *report.figures(directory)):
        print(f"wrote {written}")
    return 0


def sweep_workflow(case: Case, settings: Settings, directory: Path) -> int:
    """The sensitivity sweep of Section 3.7.4. A repeated call resumes it."""
    base = run_stored(Variation("base", "base", "-", case), settings, directory)
    if base.failure:
        print(f"infeasible instance: {base.failure}")
        return 1
    rows = [(None, base)]
    for variation in variations(case):
        rows.append((variation, run_stored(variation, settings, directory)))
        print(f"{variation.name}: {rows[-1][1].failure or 'done'}", flush=True)
    path = directory / "sweep.md"
    path.write_text(sensitivity_table(base, rows), encoding="utf-8")
    print(f"wrote {path}")
    return 0


def study_workflow(
    case: Case,
    *,
    objectives: tuple[str, ...],
    block: int,
    lookahead: int,
    time_limit: float,
    gap: float,
    periods: int | None,
    directory: Path,
) -> int:
    """The whole study in one pass: projection, then a rolling plan per objective."""
    if periods:
        case = case.with_changes(periods=periods)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    directory.mkdir(parents=True, exist_ok=True)
    print(format_projection(projection, case), end="")
    for path in write_projection_csvs(projection, case, directory / "projection"):
        print(f"wrote {path}")

    summary = [
        "# Study run",
        "",
        f"Case: {len(case.components)} components, {case.periods} quarterly periods "
        f"({case.periods * case.period_years:g} years), {len(case.scenarios)} scenarios.",
        "",
        "## Rolling plans",
        "",
        "| objective | cost | risk (reference) | carbon (reference) | unproven blocks | block time s |",
        "|---|---|---|---|---|---|",
    ]
    decisions: dict[str, np.ndarray] = {}
    for objective in objectives:
        result = rolling_solve(
            inventory,
            projection,
            objective,
            scenario=0,
            block=block,
            lookahead=lookahead,
            options=SolveOptions(time_limit=time_limit, gap_rel=gap),
        )
        decisions[objective] = result.decision
        print(format_roll(result, case), end="")
        for path in write_roll_csvs(result, case, directory / objective):
            print(f"wrote {path}")
        unproven = sum(1 for run in result.blocks if not run.optimal)
        summary.append(
            f"| {objective} | {result.simulation.cost:,.0f} "
            f"| {float(result.simulation.risk[0]):.3f} "
            f"| {float(result.simulation.carbon[0]):,.0f} "
            f"| {unproven}/{len(result.blocks)} "
            f"| {sum(run.seconds for run in result.blocks):.0f} |"
        )
    summary += [
        "",
        "Block and plan files are under each objective's directory "
        "(`plan.csv`, `blocks.csv`, `metrics.csv`).",
    ]
    summary_path = directory / "summary.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"wrote {summary_path}")

    for path in write_decision_support(
        case, inventory, projection, decisions, directory / "decision"
    ):
        print(f"wrote {path}")
    return 0


def export_workflow(directory: Path) -> int:
    for path in export_sample_data(directory):
        print(f"wrote {path}")
    return 0
