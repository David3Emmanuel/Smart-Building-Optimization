"""Tests for the baselines and the risk-carbon diagnostic (Sections 3.7.2-3.7.3)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from smart_building_optimization.data.case import FACADE, HVAC, ROOF, WINDOWS, default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.baselines import (
    compare_baselines,
    reactive_plan,
    resource_breaches,
    risk_carbon_correlation,
)
from smart_building_optimization.solve.selection import (
    MINOR,
    NONE,
    REPAIR,
    REPLACE,
    Front,
    PlanRecord,
    SolveOptions,
    simulate,
)


def build(case):
    inventory = assemble_inventory(case)
    return inventory, build_projection(inventory, case)


def front_of(points):
    plans = [
        PlanRecord(decision=np.array([[i]]), cost=float(i), risk=risk, carbon=carbon)
        for i, (risk, carbon) in enumerate(points)
    ]
    return Front(0, plans, 0.0, 1.0, 1.0, len(plans), len(plans))


def test_b1_repairs_only_after_the_threshold_is_passed():
    inventory, projection = build(default_case())
    decision = reactive_plan(inventory, projection, 0)
    assert set(np.unique(decision)) == {NONE, REPAIR}
    parameters = inventory.parameters
    distribution = simulate(inventory, projection, decision).distribution[0]
    opening = np.einsum("tik,ik->it", distribution[:-1], parameters.failure_probability)
    assert np.array_equal(decision == REPAIR, opening > 0.5)


def test_b1_threshold_can_be_varied():
    inventory, projection = build(default_case())
    early = reactive_plan(inventory, projection, 0, threshold=0.1)
    late = reactive_plan(inventory, projection, 0, threshold=0.5)
    assert np.sum(early == REPAIR) > np.sum(late == REPAIR)


def test_breaches_are_counted_per_intervention():
    # Quarters 1 and 2. Period 1: three replacements need 2,400 + 1,600 + 1,200
    # hours and 1,100 + 1,420 + 400 of fabric, over both limits. Period 2: a roof
    # repair in the rains, and a facade minor that breaches nothing.
    case = default_case().with_changes(components=(ROOF, FACADE, WINDOWS), periods=2)
    inventory, _ = build(case)
    decision = np.array([[REPLACE, REPAIR], [REPLACE, MINOR], [REPLACE, NONE]])
    breaches = resource_breaches(inventory.parameters, decision)
    assert breaches.interventions == 5
    assert breaches.counts == {
        "budget": 0, "labour": 3, "material": 3, "window": 1, "zone": 0,
    }
    # An intervention breaching two limits counts once in the rate.
    assert breaches.rate == pytest.approx(4 / 5)


def test_zone_and_budget_breaches():
    case = default_case().with_changes(
        components=(ROOF, FACADE, HVAC), periods=1, zone_cap=1, quarterly_budget=100e6
    )
    inventory, _ = build(case)
    decision = np.array([[REPLACE], [MINOR], [REPLACE]])
    breaches = resource_breaches(inventory.parameters, decision)
    assert breaches.counts["zone"] == 2  # the two envelope components
    assert breaches.counts["budget"] == 3
    # The budget is kept by B2, so it stays out of the rate.
    budget_only = resource_breaches(
        replace(
            inventory.parameters,
            zone_cap=np.array([2]),
            labour_cap=np.array([1e9]),
            allowed=np.ones_like(inventory.parameters.allowed),
        ),
        decision,
    )
    assert budget_only.counts["budget"] == 3
    assert budget_only.rate == 0.0


def test_an_idle_plan_has_no_breach_rate():
    inventory, _ = build(default_case().with_changes(periods=2))
    assert resource_breaches(inventory.parameters, np.zeros((6, 2), dtype=int)).rate == 0.0


def test_risk_carbon_correlation_verdicts():
    together = risk_carbon_correlation(front_of([(1, 10), (2, 50), (3, 51), (4, 900)]))
    assert together.coefficient == pytest.approx(1.0)
    assert together.two_dimensional is True
    opposed = risk_carbon_correlation(front_of([(1, 4), (2, 3), (3, 2), (4, 1)]))
    assert opposed.coefficient == pytest.approx(-1.0)
    assert opposed.two_dimensional is False
    # One adjacent swap in four ranks: rho = 1 - 6 * 2 / (4 * 15) = 0.8.
    mixed = risk_carbon_correlation(front_of([(1, 1), (2, 3), (3, 2), (4, 4)]))
    assert mixed.coefficient == pytest.approx(0.8)
    assert mixed.two_dimensional is False


@pytest.mark.parametrize("points", [[(1, 1), (2, 2)], [(1, 5), (2, 5), (3, 5)]])
def test_correlation_is_undetermined_on_a_degenerate_front(points):
    result = risk_carbon_correlation(front_of(points))
    assert result.coefficient is None
    assert result.two_dimensional is None


@pytest.fixture(scope="module")
def comparison():
    inventory, projection = build(default_case().with_changes(periods=4))
    result = compare_baselines(
        inventory, projection, n_cost=3, n_risk=3,
        options=SolveOptions(time_limit=30, gap_rel=1e-4),
    )
    return inventory, result


def test_framework_and_b3_respect_the_full_constraint_set(comparison):
    inventory, result = comparison
    for name in ("framework", "B3"):
        plan = result.plans[name]
        assert plan.breaches.violating == 0
        assert plan.breaches.counts["budget"] == 0
        assert plan.cap_breaches == 0


def test_b2_keeps_the_budget_and_relaxes_the_rest(comparison):
    inventory, result = comparison
    assert result.plans["B2"].breaches.counts["budget"] == 0
    assert result.plans["B2"].cap_breaches == 0
    # Removing constraints cannot make the cheapest plan dearer.
    assert result.ablated_front.cost_low <= result.framework_front.cost_low * (1 + 1e-4)


def test_b3_is_the_cheapest_plan(comparison):
    _, result = comparison
    cheapest = result.plans["B3"].simulation.cost
    assert cheapest == pytest.approx(result.framework_front.cost_low, rel=1e-4)
    assert cheapest <= result.plans["framework"].simulation.cost * (1 + 1e-4)


def test_a_horizon_longer_than_a_block_is_rolled():
    inventory, projection = build(default_case().with_changes(periods=4))
    result = compare_baselines(
        inventory, projection, n_cost=2, n_risk=2, block=2, lookahead=1,
        options=SolveOptions(time_limit=30, gap_rel=1e-2),
    )
    assert len(result.cost_only_blocks) == 2
    assert result.plans["framework"].breaches.violating == 0
