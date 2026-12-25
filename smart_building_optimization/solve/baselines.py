"""The baselines and the risk-carbon diagnostic (Sections 3.7.2 and 3.7.3).

``reactive_plan``
    B1: repair a component once its expected failure probability exceeds one
    half. It is simulated and carries no objective and no constraint.

``compare_baselines``
    The framework plan beside B1, B2 and B3 under one scenario. B2 is the
    framework without the labour, material, window and zone constraints; B3
    minimises cost alone under the full constraint set. The framework and B2
    plans are both the minimum-distance plan of their own front, so the two
    differ in the constraints and in nothing else.

``resource_breaches``
    Scores any plan against the full constraint set. Breaches are reported and
    never repaired.

``risk_carbon_correlation``
    The rank correlation of risk and carbon across a non-dominated set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from ..data.items import Inventory, ParameterSet, Projection
from .rolling import BlockRun, rolling_solve
from .rolling_front import rolling_front
from .selection import (
    NONE,
    REPAIR,
    Front,
    InfeasibleInstance,
    Simulation,
    SolveOptions,
    Weights,
    front,
    minimum_distance_plan,
    simulate,
)

REPAIR_THRESHOLD = 0.5
CORRELATION_THRESHOLD = 0.95
# The constraints B2 removes; the breach rate is counted over these four.
ABLATED = ("labour", "material", "window", "zone")
B2_WEIGHTS = Weights(labour=False, material=False, windows=False, zone=False)


@dataclass(frozen=True)
class Breaches:
    """The interventions of a plan that violate each constraint.

    An intervention violates a window when it falls outside it. It violates a
    shared limit when it draws on that limit in a period where the plan's total
    exceeds it, so every intervention sharing the overrun is counted.
    """

    interventions: int
    counts: dict[str, int]
    violating: int

    @property
    def rate(self) -> float:
        """The share of interventions violating a labour, material, window or zone limit."""
        return self.violating / self.interventions if self.interventions else 0.0


@dataclass
class ScoredPlan:
    name: str
    simulation: Simulation
    breaches: Breaches
    cap_breaches: int

    @property
    def decision(self) -> np.ndarray:
        return self.simulation.decision


@dataclass
class Correlation:
    """Spearman's coefficient; ``None`` where the front is too small or constant."""

    plans: int
    coefficient: float | None

    @property
    def two_dimensional(self) -> bool | None:
        if self.coefficient is None:
            return None
        return self.coefficient > CORRELATION_THRESHOLD


@dataclass
class BaselineComparison:
    scenario: int
    plans: dict[str, ScoredPlan]
    framework_front: Front
    ablated_front: Front
    cost_only_blocks: list[BlockRun]
    correlation: Correlation

    def changed_decisions(self, name: str) -> int:
        """Component-periods where a plan's action differs from the framework's."""
        return int(
            np.sum(self.plans[name].decision != self.plans["framework"].decision)
        )


def resource_breaches(parameters: ParameterSet, decision: np.ndarray) -> Breaches:
    """Count the interventions of a plan that violate the full constraint set."""
    decision = np.asarray(decision, dtype=int)
    components, periods = decision.shape
    index = np.arange(components)
    flags = {
        name: np.zeros((components, periods), dtype=bool)
        for name in ("budget", *ABLATED)
    }
    for t in range(periods):
        actions = decision[:, t]
        active = actions != NONE
        flags["window"][:, t] = active & ~parameters.allowed[index, actions, t]

        for name, demand, cap in (
            ("budget", parameters.cost, parameters.budget[t]),
            ("labour", parameters.labour_hours, parameters.labour_cap[t]),
        ):
            used = demand[index, actions]
            if used.sum() > cap + 1e-6:
                flags[name][:, t] = active & (used > 0.0)

        quantity = parameters.material_quantity[index, actions]
        over = quantity.sum(axis=0) > parameters.material_cap[:, t] + 1e-6
        flags["material"][:, t] = active & np.any(quantity[:, over] > 0.0, axis=1)

        for zone in np.unique(parameters.zone):
            members = active & (parameters.zone == zone)
            if members.sum() > parameters.zone_cap[t]:
                flags["zone"][members, t] = True

    violating = np.logical_or.reduce([flags[name] for name in ABLATED])
    return Breaches(
        interventions=int(np.sum(decision != NONE)),
        counts={name: int(flag.sum()) for name, flag in flags.items()},
        violating=int(violating.sum()),
    )


def score_plan(
    inventory: Inventory,
    projection: Projection,
    name: str,
    decision: np.ndarray,
    scenario: int,
) -> ScoredPlan:
    """Simulate a plan and count its breaches; the cap is read under one scenario."""
    simulation = simulate(inventory, projection, decision)
    parameters = inventory.parameters
    probability = np.einsum(
        "tik,ik->ti",
        simulation.distribution[scenario, 1:],
        parameters.failure_probability,
    )
    return ScoredPlan(
        name=name,
        simulation=simulation,
        breaches=resource_breaches(parameters, decision),
        cap_breaches=int(np.sum(probability > parameters.failure_cap + 1e-9)),
    )


def reactive_plan(
    inventory: Inventory,
    projection: Projection,
    scenario: int,
    *,
    threshold: float = REPAIR_THRESHOLD,
) -> np.ndarray:
    """B1: repair in the period after the expected failure probability passes the threshold.

    The policy sees the condition a period opens with, so a component that
    crosses the threshold during one period is repaired in the next.
    """
    parameters = inventory.parameters
    decision = np.zeros((parameters.components, parameters.periods), dtype=int)
    state = inventory.initial_state.probability.copy()
    for t in range(parameters.periods):
        for i in range(parameters.components):
            if float(state[i] @ parameters.failure_probability[i]) > threshold:
                decision[i, t] = REPAIR
            state[i] = state[i] @ projection.matrices.scaled[scenario, i, decision[i, t]]
    return decision


def risk_carbon_correlation(result: Front) -> Correlation:
    """Rank correlation of risk and carbon over the non-dominated set (Section 3.7.3).

    Two plans always correlate perfectly, so fewer than three are undetermined.
    """
    risk = [plan.risk for plan in result.plans]
    carbon = [plan.carbon for plan in result.plans]
    if len(risk) < 3 or np.ptp(risk) <= 1e-9 or np.ptp(carbon) <= 1e-9:
        return Correlation(plans=len(risk), coefficient=None)
    return Correlation(
        plans=len(risk), coefficient=float(spearmanr(risk, carbon).statistic)
    )


def compare_baselines(
    inventory: Inventory,
    projection: Projection,
    scenario: int = 0,
    *,
    n_cost: int = 4,
    n_risk: int = 4,
    block: int = 20,
    lookahead: int = 8,
    threshold: float = REPAIR_THRESHOLD,
    options: SolveOptions = SolveOptions(),
) -> BaselineComparison:
    """The framework plan beside B1, B2 and B3 (Section 3.7.2).

    A horizon no longer than one block is solved directly; a longer one is
    rolled, for the framework and the ablations alike.
    """
    direct = inventory.parameters.periods <= block

    def build_front(weights: Weights) -> Front:
        if direct:
            result = front(
                inventory, projection, scenario,
                n_cost=n_cost, n_risk=n_risk, weights=weights, options=options,
            )
        else:
            result = rolling_front(
                inventory, projection, scenario,
                n_cost=n_cost, n_risk=n_risk, block=block, lookahead=lookahead,
                weights=weights, options=options,
            )
        if not result.plans:
            raise InfeasibleInstance(
                "no grid cell returned a plan; raise the time limit or refine the grid"
            )
        return result

    framework_front = build_front(Weights())
    ablated_front = build_front(B2_WEIGHTS)
    cost_only = rolling_solve(
        inventory, projection, "cost",
        scenario=scenario, block=block, lookahead=lookahead, options=options,
    )
    decisions = {
        "framework": minimum_distance_plan(framework_front).decision,
        "B1": reactive_plan(inventory, projection, scenario, threshold=threshold),
        "B2": minimum_distance_plan(ablated_front).decision,
        "B3": cost_only.decision,
    }
    return BaselineComparison(
        scenario=scenario,
        plans={
            name: score_plan(inventory, projection, name, decision, scenario)
            for name, decision in decisions.items()
        },
        framework_front=framework_front,
        ablated_front=ablated_front,
        cost_only_blocks=cost_only.blocks,
        correlation=risk_carbon_correlation(framework_front),
    )
