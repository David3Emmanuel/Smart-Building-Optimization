"""The epsilon-constraint front solved by rolling blocks.

Each cell fixes a cost and a risk allowance for the whole horizon. The allowance
is divided between the blocks in the proportions the cheapest rolling plan
spends it: a block receives a share of the cell's allowance equal to the share
of the reference plan's committed cost it accounted for, and the same for risk.
The block's envelope bounds cover only its committed periods, so the look-ahead
is free of the epsilon constraint.

Because each block's committed spend stays under its share of the allowance, the
assembled plan respects the cell's cost and risk bounds by construction. The
price is that the temporal split is inherited from the cheapest plan: a plan
that would rather spend more in one block than the reference did is constrained
to the reference's rhythm.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..data.items import InitialStateDistribution, Inventory, Projection
from .rolling import rolling_solve, slice_parameters
from .selection import (
    Front,
    PlanRecord,
    Programme,
    SolveOptions,
    Weights,
    _non_dominated,
    simulate,
)


def _block_bounds(
    inventory: Inventory,
    projection: Projection,
    decision: np.ndarray,
    scenario: int,
    block: int,
) -> list[dict[str, float]]:
    """The reference plan's committed cost and risk in each rolling block."""
    parameters = inventory.parameters
    periods = parameters.periods
    simulation = simulate(inventory, projection, decision)
    distribution = simulation.distribution[scenario]
    phi = parameters.failure_probability
    weight = parameters.consequence_weight
    bounds: list[dict[str, float]] = []
    start = 0
    while start < periods:
        committed = min(block, periods - start)
        cost = 0.0
        for t in range(start, start + committed):
            for i in range(parameters.components):
                cost += (
                    parameters.discount_factor**t
                    * float(parameters.cost[i, decision[i, t]])
                )
        # period t of the distribution is index t; committed periods are t+1
        risk = 0.0
        for t in range(start + 1, start + committed + 1):
            for i in range(parameters.components):
                risk += float(
                    weight[i]
                    * (distribution[t, i] @ phi[i])
                )
        bounds.append({"start": start, "committed": committed, "cost": cost, "risk": risk})
        start += committed
    return bounds


def _shares(reference: list[dict[str, float]], key: str) -> list[float]:
    total = sum(entry[key] for entry in reference)
    if total <= 1e-12:
        return [1.0 / len(reference) for _ in reference]
    return [entry[key] / total for entry in reference]


def _roll_carbon(
    inventory: Inventory,
    projection: Projection,
    scenario: int,
    *,
    cost_allowance: float,
    risk_allowance: float,
    cost_shares: list[float],
    risk_shares: list[float],
    reference: list[dict[str, float]],
    warm_decision: np.ndarray,
    lookahead: int,
    options: SolveOptions,
    weights: Weights,
) -> tuple[PlanRecord | None, int, int]:
    """Roll a carbon-minimising plan under the remaining allowances.

    Each block receives a share of what is *left* of the allowance, in the
    reference plan's proportions. If a block spends less than its share, the rest
    rolls forward; the assembled cost therefore never exceeds the allowance.
    """
    parameters = inventory.parameters
    components, periods = parameters.components, parameters.periods
    decision = np.zeros((components, periods), dtype=int)
    state = inventory.initial_state.probability.copy()
    spent = 0.0
    risk_used = 0.0
    solved = 0
    unproven = 0

    for index, entry in enumerate(reference):
        start = int(entry["start"])
        committed = int(entry["committed"])
        remaining = index + 1 < len(reference)
        length = min(committed + (lookahead if remaining else 0), periods - start)
        local_scale = parameters.discount_factor**start

        cost_left = max(0.0, cost_allowance - spent)
        risk_left = max(0.0, risk_allowance - risk_used)
        cost_rest = sum(cost_shares[index:])
        risk_rest = sum(risk_shares[index:])
        block_cost = cost_left * (cost_shares[index] / cost_rest) if cost_rest > 0 else 0.0
        block_risk = risk_left * (risk_shares[index] / risk_rest) if risk_rest > 0 else 0.0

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
            floor_mode="hard",
            envelope=True,
            bound_periods=committed,
        )
        programme.bound_cost(block_cost / local_scale)
        programme.bound_risk(scenario, block_risk)
        programme.set_objective(programme.carbon[scenario])
        # The reference plan is feasible at the cheap end of the grid; seeding
        # every block with its actions gives the solver an incumbent to improve.
        for (i, a, t), variable in programme.y.items():
            source = start + t
            action = int(warm_decision[i, source]) if source < periods else 0
            variable.setInitialValue(1.0 if action == a else 0.0)
        outcome = programme.solve(replace(options, warm_start=True))
        if not outcome.has_solution or outcome.decision is None:
            return None, solved, unproven
        solved += 1
        if not outcome.optimal:
            unproven += 1

        decision[:, start : start + committed] = outcome.decision[:, :committed]
        committed_simulation = simulate(
            block_inventory, projection, outcome.decision[:, :committed]
        )
        spent += local_scale * committed_simulation.cost
        risk_used += float(committed_simulation.risk[scenario])
        state = committed_simulation.distribution[scenario, committed].copy()

    simulation = simulate(inventory, projection, decision)
    record = PlanRecord(
        decision=decision,
        cost=float(simulation.cost),
        risk=float(simulation.risk[scenario]),
        carbon=float(simulation.carbon[scenario]),
        failure_cost=float(simulation.failure_cost[scenario]),
    )
    return record, solved, unproven


def rolling_front(
    inventory: Inventory,
    projection: Projection,
    scenario: int,
    *,
    n_cost: int = 4,
    n_risk: int = 4,
    block: int = 20,
    lookahead: int = 8,
    options: SolveOptions = SolveOptions(),
    weights: Weights = Weights(),
) -> Front:
    """The epsilon grid over the horizon, each cell solved in rolling blocks."""
    if n_cost < 1 or n_risk < 1:
        raise ValueError("the grid needs at least one step on each axis")
    parameters = inventory.parameters
    components, periods = parameters.components, parameters.periods

    cheapest = rolling_solve(
        inventory,
        projection,
        "cost",
        scenario=scenario,
        block=block,
        lookahead=lookahead,
        options=options,
        weights=weights,
    )
    cost_low = float(cheapest.simulation.cost)
    cost_high = 2.0 * cost_low
    if cost_high <= cost_low:
        cost_high = cost_low + max(1.0, 0.1 * cost_low)

    idle = simulate(inventory, projection, np.zeros((components, periods), dtype=int))
    risk_high = float(idle.risk[scenario])
    if risk_high <= 0.0:
        risk_high = 1.0

    reference = _block_bounds(inventory, projection, cheapest.decision, scenario, block)
    cost_shares = _shares(reference, "cost")
    risk_shares = _shares(reference, "risk")

    plans: list[PlanRecord] = []
    solves = 0
    feasible = 0
    unproven = 0
    for cost_bound in np.linspace(cost_low, cost_high, n_cost):
        for risk_bound in np.linspace(0.0, risk_high, n_risk):
            record, block_solves, block_unproven = _roll_carbon(
                inventory,
                projection,
                scenario,
                cost_allowance=float(cost_bound),
                risk_allowance=float(risk_bound),
                cost_shares=cost_shares,
                risk_shares=risk_shares,
                reference=reference,
                warm_decision=cheapest.decision,
                lookahead=lookahead,
                options=options,
                weights=weights,
            )
            solves += block_solves
            unproven += block_unproven
            if record is None:
                continue
            # The assembled plan must still sit inside the cell, which the
            # remaining-allowance rule enforces but the post-check verifies.
            if record.cost > float(cost_bound) + 1e-6:
                continue
            if record.risk > float(risk_bound) + 1e-9:
                continue
            feasible += 1
            plans.append(record)

    unique: dict[bytes, PlanRecord] = {}
    for plan in plans:
        unique.setdefault(plan.decision.tobytes(), plan)
    kept = sorted(
        _non_dominated(list(unique.values())),
        key=lambda plan: (plan.cost, plan.risk, plan.carbon, plan.decision.tobytes()),
    )
    return Front(
        scenario=scenario,
        plans=kept,
        cost_low=cost_low,
        cost_high=float(cost_high),
        risk_high=float(risk_high),
        solves=solves,
        feasible_solves=feasible,
        unproven=unproven,
    )
