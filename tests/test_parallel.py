"""Parallel scenario fronts must reproduce the sequential result."""

from __future__ import annotations

import pytest

from smart_building_optimization.data.case import default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.parallel import scenario_fronts
from smart_building_optimization.solve.selection import SolveOptions


def plan_signature(front) -> list[tuple[float, float, float]]:
    return sorted(
        (round(plan.cost, 2), round(plan.risk, 9), round(plan.carbon, 2))
        for plan in front.plans
    )


def test_parallel_fronts_reproduce_the_sequential_result():
    case = default_case().with_changes(periods=4)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    options = SolveOptions(time_limit=45, gap_rel=0.01)
    arguments = dict(
        n_cost=1, n_risk=1, periods=4, options=options
    )
    sequential = scenario_fronts(inventory, projection, (0, 1), jobs=1, **arguments)
    parallel = scenario_fronts(inventory, projection, (0, 1), jobs=2, **arguments)

    assert set(sequential) == set(parallel)
    for scenario in (0, 1):
        assert plan_signature(sequential[scenario]) == plan_signature(parallel[scenario])


def test_a_single_job_takes_the_sequential_path():
    case = default_case().with_changes(periods=2)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    result = scenario_fronts(
        inventory,
        projection,
        (0,),
        n_cost=1,
        n_risk=1,
        periods=2,
        options=SolveOptions(time_limit=30, gap_rel=0.01),
        jobs=1,
    )
    assert set(result) == {0}


def test_jobs_below_one_is_rejected():
    case = default_case().with_changes(periods=2)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    with pytest.raises(ValueError, match="jobs"):
        scenario_fronts(inventory, projection, (0,), n_cost=1, n_risk=1, jobs=0)
