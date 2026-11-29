"""Run independent scenario fronts in separate processes.

Each scenario's front is its own programme: no variables, bounds or state are
shared. Running the scenarios concurrently therefore changes wall-clock cost and
nothing about the model. Two conditions keep the results reproducible:

* warm starts are disabled, because they chain one grid cell to the previous
  one and that chain has no meaning across processes;
* each solve still terminates on its gap target, so the plan found does not
  depend on how much wall-clock time the cell happened to get.

Under a wall-clock limit instead, contention between processes can change which
incumbent a cell reaches; the reported gap still bounds the error.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

from ..data.items import Inventory, Projection
from .selection import Front, SolveOptions, Weights, front


@dataclass(frozen=True)
class FrontRequest:
    """One scenario front, packaged so a worker process can rebuild it."""

    inventory: Inventory
    projection: Projection
    scenario: int
    periods: int | None
    n_cost: int
    n_risk: int
    weights: Weights
    options: SolveOptions


def _solve_front(request: FrontRequest) -> tuple[int, Front]:
    result = front(
        request.inventory,
        request.projection,
        request.scenario,
        n_cost=request.n_cost,
        n_risk=request.n_risk,
        periods=request.periods,
        weights=request.weights,
        options=request.options,
    )
    return request.scenario, result


def scenario_fronts(
    inventory: Inventory,
    projection: Projection,
    scenarios: tuple[int, ...],
    *,
    n_cost: int,
    n_risk: int,
    periods: int | None = None,
    weights: Weights = Weights(),
    options: SolveOptions = SolveOptions(),
    jobs: int = 1,
) -> dict[int, Front]:
    """Build one front per scenario, sequentially or in separate processes."""
    if jobs < 1:
        raise ValueError("jobs must be at least one")
    if jobs == 1 or len(scenarios) == 1:
        return {
            s: front(
                inventory,
                projection,
                s,
                n_cost=n_cost,
                n_risk=n_risk,
                periods=periods,
                weights=weights,
                options=options,
            )
            for s in scenarios
        }

    # Warm starts chain cells together, which parallel execution cannot honour.
    options = replace(options, warm_start=False)
    requests = [
        FrontRequest(
            inventory=inventory,
            projection=projection,
            scenario=s,
            periods=periods,
            n_cost=n_cost,
            n_risk=n_risk,
            weights=weights,
            options=options,
        )
        for s in scenarios
    ]
    with ProcessPoolExecutor(max_workers=min(jobs, len(requests))) as pool:
        results = list(pool.map(_solve_front, requests))
    return dict(results)
