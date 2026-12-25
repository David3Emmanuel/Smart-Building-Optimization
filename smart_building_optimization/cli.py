"""Command line entry point.

``run``
    The whole study in one pass: the projection tables, then a rolling plan for
    each objective, written under one results directory with a summary.

``projection``
    Layers 1-2 only: the fitted matrices, the climate factors and the
    service-life diagnostics.

``roll``
    One rolling-horizon objective over the full case.

``select``
    The epsilon-constraint fronts, the minimax robust plan and the
    minimum-distance plan.

``check``
    The baselines B1 to B3 and the risk-carbon diagnostic of Section 3.7.

``case-table``
    The parameter table with the provenance of every value.

``export-data``
    The sample data pack for sourcing real data.

The workflows live in :mod:`smart_building_optimization.workflows`; this module
only parses arguments and dispatches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data.case import default_case
from .report.report import format_case_table
from .solve.baselines import REPAIR_THRESHOLD
from .solve.selection import OBJECTIVES
from .workflows import (
    check_workflow,
    export_workflow,
    projection_workflow,
    roll_front_workflow,
    roll_workflow,
    select_workflow,
    study_workflow,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smart_building_optimization", description=__doc__
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="the whole study: projection, then a rolling plan per objective"
    )
    run_parser.add_argument("--out", default="results/study")
    run_parser.add_argument(
        "--objectives",
        default=",".join(OBJECTIVES),
        help=f"comma-separated objectives from {', '.join(OBJECTIVES)}",
    )
    run_parser.add_argument("--block", type=int, default=20)
    run_parser.add_argument("--lookahead", type=int, default=8)
    run_parser.add_argument("--time-limit", type=float, default=120.0)
    run_parser.add_argument("--gap", type=float, default=0.05)
    run_parser.add_argument("--periods", type=int, default=None,
                            help="shorten the horizon, for a quick run")

    projection_parser = subparsers.add_parser(
        "projection", help="build the case and report the projection layer"
    )
    projection_parser.add_argument(
        "--out", default="results/projection", help="directory for the CSV output"
    )

    roll_parser = subparsers.add_parser(
        "roll", help="solve the horizon in rolling blocks"
    )
    roll_parser.add_argument("--objective", default="cost", choices=list(OBJECTIVES))
    roll_parser.add_argument("--scenario", default="reference")
    roll_parser.add_argument("--block", type=int, default=20, help="periods committed per block")
    roll_parser.add_argument("--lookahead", type=int, default=8,
                             help="extra periods solved but discarded at each block")
    roll_parser.add_argument("--time-limit", type=float, default=120.0)
    roll_parser.add_argument("--gap", type=float, default=0.05)
    roll_parser.add_argument("--periods", type=int, default=None,
                             help="shorten the horizon, for a quick run")
    roll_parser.add_argument("--out", default="results/roll")

    select_parser = subparsers.add_parser(
        "select", help="generate the fronts, the robust plan and the nearest plan"
    )
    select_parser.add_argument("--out", default="results/selection")
    select_parser.add_argument("--periods", type=int, default=None,
                               help="horizon in periods (default: the case's)")
    select_parser.add_argument("--grid-cost", type=int, default=4)
    select_parser.add_argument("--grid-risk", type=int, default=4)
    select_parser.add_argument("--time-limit", type=float, default=45.0,
                               help="seconds allowed per subproblem")
    select_parser.add_argument("--gap", type=float, default=1e-3,
                               help="relative MIP gap accepted as solved")
    select_parser.add_argument("--warm-start", action="store_true",
                               help="start each grid cell from the previous cell's solution")
    select_parser.add_argument("--fronts", default="all",
                               help="comma-separated scenarios to build fronts for, or all")
    select_parser.add_argument("--jobs", type=int, default=1,
                               help="scenario fronts to run in parallel; warm start is disabled")

    roll_front_parser = subparsers.add_parser(
        "roll-front", help="the epsilon front solved by rolling blocks"
    )
    roll_front_parser.add_argument("--scenario", default="reference")
    roll_front_parser.add_argument("--periods", type=int, default=None)
    roll_front_parser.add_argument("--block", type=int, default=20)
    roll_front_parser.add_argument("--lookahead", type=int, default=8)
    roll_front_parser.add_argument("--grid-cost", type=int, default=4)
    roll_front_parser.add_argument("--grid-risk", type=int, default=4)
    roll_front_parser.add_argument("--time-limit", type=float, default=120.0)
    roll_front_parser.add_argument("--gap", type=float, default=0.05)
    roll_front_parser.add_argument("--out", default="results/roll-front")

    check_parser = subparsers.add_parser(
        "check", help="compare the framework with B1 to B3 and test risk against carbon"
    )
    check_parser.add_argument("--scenario", default="reference")
    check_parser.add_argument("--periods", type=int, default=None)
    check_parser.add_argument("--block", type=int, default=20,
                              help="periods per block; a shorter horizon is solved directly")
    check_parser.add_argument("--lookahead", type=int, default=8)
    check_parser.add_argument("--grid-cost", type=int, default=4)
    check_parser.add_argument("--grid-risk", type=int, default=4)
    check_parser.add_argument("--time-limit", type=float, default=120.0)
    check_parser.add_argument("--gap", type=float, default=0.05)
    check_parser.add_argument("--threshold", type=float, default=REPAIR_THRESHOLD,
                              help="failure probability at which B1 repairs")
    check_parser.add_argument("--out", default="results/check")

    table_parser = subparsers.add_parser(
        "case-table", help="print the parameter table with the provenance of every value"
    )
    table_parser.add_argument("--write", default=None, help="write the table to this file")

    export_parser = subparsers.add_parser(
        "export-data", help="write the sample data pack for sourcing real data"
    )
    export_parser.add_argument("--out", default="exports/sample-data")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case = default_case()

    if args.command == "run":
        objectives = tuple(
            name.strip() for name in args.objectives.split(",") if name.strip()
        )
        unknown = sorted(set(objectives) - set(OBJECTIVES))
        if not objectives or unknown:
            print(f"objectives must be drawn from {', '.join(OBJECTIVES)}")
            return 1
        return study_workflow(
            case,
            objectives=objectives,
            block=args.block,
            lookahead=args.lookahead,
            time_limit=args.time_limit,
            gap=args.gap,
            periods=args.periods,
            directory=Path(args.out),
        )

    if args.command == "projection":
        return projection_workflow(case, Path(args.out))

    if args.command == "roll":
        return roll_workflow(
            case,
            objective=args.objective,
            scenario=args.scenario,
            block=args.block,
            lookahead=args.lookahead,
            time_limit=args.time_limit,
            gap=args.gap,
            periods=args.periods,
            directory=Path(args.out),
        )

    if args.command == "select":
        return select_workflow(
            case,
            periods=args.periods,
            grid_cost=args.grid_cost,
            grid_risk=args.grid_risk,
            time_limit=args.time_limit,
            gap=args.gap,
            warm_start=args.warm_start,
            fronts=args.fronts,
            jobs=args.jobs,
            directory=Path(args.out),
        )

    if args.command == "roll-front":
        return roll_front_workflow(
            case,
            scenario=args.scenario,
            periods=args.periods,
            block=args.block,
            lookahead=args.lookahead,
            grid_cost=args.grid_cost,
            grid_risk=args.grid_risk,
            time_limit=args.time_limit,
            gap=args.gap,
            directory=Path(args.out),
        )

    if args.command == "check":
        return check_workflow(
            case,
            scenario=args.scenario,
            periods=args.periods,
            block=args.block,
            lookahead=args.lookahead,
            grid_cost=args.grid_cost,
            grid_risk=args.grid_risk,
            time_limit=args.time_limit,
            gap=args.gap,
            threshold=args.threshold,
            directory=Path(args.out),
        )

    if args.command == "case-table":
        table = format_case_table(case)
        if args.write:
            path = Path(args.write)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(table, encoding="utf-8")
            print(f"wrote {path}")
        else:
            print(table, end="")
        return 0

    if args.command == "export-data":
        return export_workflow(Path(args.out))

    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
