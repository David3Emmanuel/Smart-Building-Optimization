"""Rolling-horizon solution of the selection model.

The full 25-year programme cannot be solved to optimality, and the weakness is
inside each component's propagation rather than in the coupling (see
``decomposition`` notes in the README). The rolling horizon therefore solves the
horizon in blocks: each block is a smaller programme the solver can prove,
started from the condition the previous block leaves behind, with a look-ahead
that discourages spending nothing near the block boundary.

A block covers ``block + lookahead`` periods. The first ``block`` periods are
committed to the plan; the look-ahead is solved but discarded, and the next
block re-solves from the committed state. Every committed decision therefore
satisfies the constraints that applied it its own period, and the assembled plan
is scored once under the full horizon.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..data.items import InitialStateDistribution, Inventory, ParameterSet, Projection
from .selection import (
    InfeasibleInstance,
    Programme,
    Simulation,
    SolveOptions,
    Weights,
    simulate,
)

OBJECTIVES = ("cost", "risk", "carbon")


@dataclass
class BlockRun:
    start: int
    length: int
    committed: int
    status: str
    optimal: bool
    gap: float | None
    value: float
    seconds: float


@dataclass
class RollingResult:
    objective: str
    scenario: int
    decision: np.ndarray
    simulation: Simulation
    blocks: list[BlockRun]

    def value(self) -> float:
        """The objective over the whole horizon, scored by the global simulation."""
        if self.objective == "cost":
            return self.simulation.cost
        if self.objective == "risk":
            return float(self.simulation.risk[self.scenario])
        return float(self.simulation.carbon[self.scenario])


def slice_parameters(parameters: ParameterSet, start: int, length: int) -> ParameterSet:
    """The parameter set restricted to ``length`` periods from ``start``."""
    stop = start + length
    return ParameterSet(
        components=parameters.components,
        actions=parameters.actions,
        states=parameters.states,
        periods=length,
        materials=parameters.materials,
        labels=parameters.labels,
        component_class=parameters.component_class,
        zone=parameters.zone,
        consequence_weight=parameters.consequence_weight,
        restored_state=parameters.restored_state,
        cost=parameters.cost,
        labour_hours=parameters.labour_hours,
        embodied_emissions=parameters.embodied_emissions,
        material_quantity=parameters.material_quantity,
        allowed=parameters.allowed[:, :, start:stop],
        failure_probability=parameters.failure_probability,
        operational_emissions=parameters.operational_emissions,
        comfort_value=parameters.comfort_value,
        comfort_critical=parameters.comfort_critical,
        failure_cost=parameters.failure_cost,
        material_cap=parameters.material_cap[:, start:stop],
        budget=parameters.budget[start:stop],
        labour_cap=parameters.labour_cap[start:stop],
        zone_cap=parameters.zone_cap[start:stop],
        discount_factor=parameters.discount_factor,
        condition_floor=parameters.condition_floor,
        failure_cap=parameters.failure_cap,
        comfort_floor=parameters.comfort_floor,
    )


def _objective_expression(programme: Programme, objective: str, scenario: int):
    if objective == "cost":
        return programme.cost
    if objective == "risk":
        return programme.risk[scenario]
    if objective == "carbon":
        return programme.carbon[scenario]
    raise ValueError(f"objective must be one of {OBJECTIVES}, not {objective!r}")


def rolling_solve(
    inventory: Inventory,
    projection: Projection,
    objective: str,
    *,
    scenario: int,
    block: int,
    lookahead: int,
    options: SolveOptions = SolveOptions(),
    weights: Weights = Weights(),
) -> RollingResult:
    """Solve the horizon block by block and assemble the committed plan."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, not {objective!r}")
    if block < 1:
        raise ValueError("a block needs at least one period")
    if lookahead < 0:
        raise ValueError("the look-ahead cannot be negative")

    parameters = inventory.parameters
    components, periods = parameters.components, parameters.periods
    decision = np.zeros((components, periods), dtype=int)
    state = inventory.initial_state.probability.copy()
    runs: list[BlockRun] = []

    start = 0
    while start < periods:
        committed = min(block, periods - start)
        length = min(committed + lookahead, periods - start)
        block_parameters = slice_parameters(parameters, start, length)
        block_inventory = Inventory(
            parameters=block_parameters,
            initial_state=InitialStateDistribution(
                components=components, probability=state
            ),
        )
        programme = Programme(
            block_inventory,
            projection,
            scenarios=(scenario,),
            periods=length,
            weights=weights,
        )
        programme.set_objective(_objective_expression(programme, objective, scenario))
        started = time.perf_counter()
        outcome = programme.solve(options)
        elapsed = time.perf_counter() - started
        if not outcome.has_solution or outcome.decision is None:
            raise InfeasibleInstance(
                f"no plan for the block starting at period {start + 1} "
                f"({outcome.status}); the instance is infeasible before the roll can continue"
            )

        block_value = {
            "cost": outcome.simulation.cost,
            "risk": float(outcome.simulation.risk[scenario]),
            "carbon": float(outcome.simulation.carbon[scenario]),
        }[objective]
        runs.append(
            BlockRun(
                start=start,
                length=length,
                committed=committed,
                status=outcome.status,
                optimal=outcome.optimal,
                gap=outcome.gap,
                value=block_value,
                seconds=elapsed,
            )
        )

        decision[:, start : start + committed] = outcome.decision[:, :committed]
        committed_simulation = simulate(
            block_inventory, projection, outcome.decision[:, :committed]
        )
        state = committed_simulation.distribution[scenario, committed].copy()
        start += committed

    simulation = simulate(inventory, projection, decision)
    return RollingResult(
        objective=objective,
        scenario=scenario,
        decision=decision,
        simulation=simulation,
        blocks=runs,
    )
