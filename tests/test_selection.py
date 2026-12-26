"""Tests for Layer 3: propagation, the programme, the front and the robust plan.

The exactness test follows Section 3.7.1: a small instance is solved by
enumeration and the objective vector is compared with the MILP's, not a single
number.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from smart_building_optimization.data.case import HVAC, ROOF, WINDOWS, default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.selection import (
    NONE,
    OBJECTIVES,
    REPAIR,
    REPLACE,
    Front,
    InfeasibleInstance,
    PlanRecord,
    Programme,
    SolveOptions,
    anchors,
    enumerate_decisions,
    front,
    minimum_distance_plan,
    minimax_plan,
    simulate,
)


def tiny_case(components=(ROOF, WINDOWS), periods=2):
    cleared = tuple(replace(component, windows={}) for component in components)
    return default_case().with_changes(components=cleared, periods=periods)


def build(case):
    inventory = assemble_inventory(case)
    return inventory, build_projection(inventory, case)


def plan_feasible(simulation, parameters, scenario: int, periods: int) -> bool:
    if simulation.window_breaches or simulation.cap_breaches:
        return False
    if np.any(simulation.condition_shortfall[scenario] > 1e-9):
        return False
    if np.any(simulation.comfort_shortfall[scenario] > 1e-9):
        return False
    if np.any(simulation.budget_used > parameters.budget[:periods] + 1e-6):
        return False
    if np.any(simulation.labour_used > parameters.labour_cap[:periods] + 1e-6):
        return False
    if np.any(simulation.material_used > parameters.material_cap[:, :periods] + 1e-6):
        return False
    if np.any(simulation.zone_used > parameters.zone_cap[:periods] + 1e-9):
        return False
    return True


def test_simulation_metrics_are_hand_checkable():
    case = tiny_case(components=(ROOF,), periods=1)
    inventory, projection = build(case)
    params = inventory.parameters
    decision = np.zeros((1, 1), dtype=int)
    simulation = simulate(inventory, projection, decision)

    initial = np.array(case.components[0].initial_state)
    after = initial @ projection.matrices.scaled[0, 0, NONE]
    expected_risk = params.consequence_weight[0] * float(
        after @ params.failure_probability[0]
    )
    expected_carbon = float(after @ params.operational_emissions[0])
    assert simulation.cost == 0.0
    assert simulation.risk[0] == pytest.approx(expected_risk)
    assert simulation.carbon[0] == pytest.approx(expected_carbon)
    assert simulation.distribution[0, 1, 0] == pytest.approx(after)


def test_the_milp_propagation_matches_the_simulation():
    case = tiny_case(periods=2)
    inventory, projection = build(case)
    programme = Programme(inventory, projection, scenarios=(0,), periods=2)
    programme.set_objective(programme.cost)
    outcome = programme.solve(SolveOptions())
    assert outcome.optimal
    for i in range(programme.parameters.components):
        for t in range(1, 3):
            model = np.array([programme.pi[0, i, t, k].value() for k in range(4)])
            simulated = outcome.simulation.distribution[0, t, i]
            assert np.allclose(model, simulated, atol=1e-7)


@pytest.fixture(scope="module", params=["open", "windowed"])
def enumerated_instance(request):
    # Section 3.7.1: three components, two periods, all four states, with the
    # access windows cleared and with the case's own.
    components = (ROOF, WINDOWS, HVAC)
    if request.param == "open":
        case = tiny_case(components=components, periods=2)
    else:
        case = default_case().with_changes(components=components, periods=2)
    inventory, projection = build(case)
    vectors = []
    for decision in enumerate_decisions(3, 2, inventory.parameters.actions):
        simulation = simulate(inventory, projection, decision)
        if plan_feasible(simulation, inventory.parameters, 0, 2):
            vectors.append((simulation.cost, simulation.risk[0], simulation.carbon[0]))
    assert 1 < len(vectors) < 4**6, "the constraints should exclude some plans, not all"
    return inventory, projection, np.array(vectors)


def is_enumerated(vector, vectors) -> bool:
    return bool(np.any(np.all(np.isclose(vectors, vector, rtol=1e-6, atol=1e-6), axis=1)))


def test_enumeration_reproduces_the_milp_objective_vector(enumerated_instance):
    inventory, projection, vectors = enumerated_instance
    programme = Programme(inventory, projection, scenarios=(0,), periods=2)
    expressions = (programme.cost, programme.risk[0], programme.carbon[0])
    for axis, expression in enumerate(expressions):
        programme.set_objective(expression)
        outcome = programme.solve(SolveOptions(gap_rel=0.0))
        assert outcome.optimal
        simulation = outcome.simulation
        vector = (simulation.cost, simulation.risk[0], simulation.carbon[0])
        assert vector[axis] == pytest.approx(vectors[:, axis].min(), rel=1e-6, abs=1e-6)
        assert is_enumerated(vector, vectors), OBJECTIVES[axis]


def test_every_front_plan_is_non_dominated_in_the_enumeration(enumerated_instance):
    inventory, projection, vectors = enumerated_instance
    result = front(
        inventory, projection, 0, n_cost=4, n_risk=4, options=SolveOptions(gap_rel=0.0)
    )
    assert result.plans
    tolerance = 1e-6 * np.maximum(1.0, np.abs(vectors).max(axis=0))
    for plan in result.plans:
        vector = np.array([plan.cost, plan.risk, plan.carbon])
        assert is_enumerated(vector, vectors)
        no_worse = np.all(vectors <= vector + tolerance, axis=1)
        better = np.any(vectors < vector - tolerance, axis=1)
        assert not np.any(no_worse & better)


def test_every_grid_cell_matches_the_enumeration(enumerated_instance):
    inventory, projection, vectors = enumerated_instance
    programme = Programme(inventory, projection, scenarios=(0,), periods=2, envelope=True)
    programme.set_objective(programme.carbon[0])
    low = vectors[:, 0].min()
    feasible = 0
    # Bounds sit off the plan values, so solver tolerance cannot decide a cell.
    for cost_bound in np.linspace(1.001, 2.001, 4) * low:
        for risk_bound in np.linspace(0.0, 1.0, 4) * vectors[:, 1].max() + 1e-4:
            programme.bound_cost(cost_bound)
            programme.bound_risk(0, risk_bound)
            outcome = programme.solve(SolveOptions(gap_rel=0.0))
            inside = vectors[(vectors[:, 0] <= cost_bound) & (vectors[:, 1] <= risk_bound)]
            assert outcome.has_solution == bool(len(inside))
            if len(inside):
                feasible += 1
                assert outcome.simulation.carbon[0] == pytest.approx(
                    inside[:, 2].min(), rel=1e-6
                )
    assert feasible


def test_windows_are_enforced_by_the_programme():
    case = default_case().with_changes(components=(HVAC,), periods=4)
    inventory, projection = build(case)
    programme = Programme(inventory, projection, scenarios=(0,), periods=4)
    programme.set_objective(programme.cost)
    outcome = programme.solve(SolveOptions())
    assert outcome.optimal
    allowed_replace = [t for t in range(4) if inventory.parameters.allowed[0, REPLACE, t]]
    assert allowed_replace == [2]  # Q3 only
    for t in range(4):
        if t not in allowed_replace:
            assert outcome.decision[0, t] != REPLACE


def test_an_infeasible_cap_is_reported_and_not_relaxed():
    # A failed component with every improving action blocked: the cap cannot be
    # met in the first period, and the programme must report it (Section 3.4.6).
    blocked = replace(
        HVAC,
        initial_state=(0.0, 0.0, 0.0, 1.0),
        windows={"repair": frozenset(), "replace": frozenset()},
    )
    case = default_case().with_changes(components=(blocked,), periods=2)
    inventory, projection = build(case)
    programme = Programme(inventory, projection, scenarios=(0,), periods=2)
    programme.set_objective(programme.cost)
    outcome = programme.solve(SolveOptions())
    assert not outcome.has_solution
    with pytest.raises(InfeasibleInstance):
        front(inventory, projection, 0, n_cost=1, n_risk=1)


def test_front_bounds_and_non_dominance():
    case = tiny_case(periods=3)
    inventory, projection = build(case)
    result = front(inventory, projection, 0, n_cost=2, n_risk=2)
    assert result.plans
    assert result.feasible_solves >= 1
    for plan in result.plans:
        assert result.cost_low - 1e-6 <= plan.cost <= result.cost_high + 1e-6
        assert 0.0 <= plan.risk <= result.risk_high + 1e-9
    for plan in result.plans:
        for other in result.plans:
            if other is plan:
                continue
            dominates = (
                other.cost <= plan.cost + 1e-6
                and other.risk <= plan.risk + 1e-9
                and other.carbon <= plan.carbon + 1e-6
                and (
                    other.cost < plan.cost - 1e-6
                    or other.risk < plan.risk - 1e-9
                    or other.carbon < plan.carbon - 1e-6
                )
            )
            assert not dominates


def test_the_risk_axis_ends_at_the_cheapest_plan():
    inventory, projection = build(default_case().with_changes(periods=4))
    result = front(
        inventory, projection, 0, n_cost=2, n_risk=4, options=SolveOptions(gap_rel=1e-3)
    )
    programme = Programme(inventory, projection, scenarios=(0,), periods=4)
    programme.set_objective(programme.cost)
    cheapest = programme.solve(SolveOptions(gap_rel=1e-3)).simulation
    idle = simulate(inventory, projection, np.zeros((6, 4), dtype=int))
    assert result.risk_high == pytest.approx(cheapest.risk[0])
    assert result.risk_high < 0.5 * idle.risk[0]
    # The old axis left one plan here, whatever the framework was worth.
    assert len(result.plans) > 1


def test_anchors_are_no_worse_than_the_front():
    case = tiny_case(periods=3)
    inventory, projection = build(case)
    result = front(inventory, projection, 0, n_cost=2, n_risk=2)
    ideal = anchors(inventory, projection, (0,))
    assert ideal[(0, "cost")] <= result.cost_low + 1e-6
    assert ideal[(0, "risk")] <= min(plan.risk for plan in result.plans) + 1e-9


def test_minimax_z_is_the_maximum_regret():
    case = tiny_case(periods=2)
    # Two projection scenarios, both constrained; the front of each gives the nadir.
    inventory, projection = build(case)
    scenarios = (1, 2)
    ideal = anchors(inventory, projection, scenarios)
    fronts = {
        s: front(inventory, projection, s, n_cost=2, n_risk=2) for s in scenarios
    }
    nadir = {}
    for s in scenarios:
        for name in ("cost", "risk", "carbon"):
            nadir[(s, name)] = fronts[s].nadir()[name]

    robust = minimax_plan(inventory, projection, ideal, nadir, scenarios)
    assert robust.regrets
    assert robust.z == pytest.approx(max(robust.regrets.values()), abs=1e-6)
    for regret in robust.regrets.values():
        assert regret <= robust.z + 1e-6


def test_minimum_distance_plan_is_the_nearest_to_the_ideal():
    plans = [
        PlanRecord(decision=np.array([[0]]), cost=10.0, risk=1.0, carbon=100.0),
        PlanRecord(decision=np.array([[1]]), cost=20.0, risk=0.5, carbon=120.0),
        PlanRecord(decision=np.array([[2]]), cost=40.0, risk=0.1, carbon=160.0),
    ]
    result = Front(
        scenario=0,
        plans=plans,
        cost_low=10.0,
        cost_high=40.0,
        risk_high=1.0,
        solves=3,
        feasible_solves=3,
    )
    chosen = minimum_distance_plan(result)
    assert chosen.decision.tolist() == [[1]]


