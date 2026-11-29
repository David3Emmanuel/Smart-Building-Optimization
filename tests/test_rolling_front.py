"""Tests for the epsilon front solved by rolling blocks."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import ROOF, WINDOWS, default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.rolling_front import rolling_front
from smart_building_optimization.solve.selection import SolveOptions


@pytest.fixture(scope="module")
def built():
    case = default_case().with_changes(components=(ROOF, WINDOWS), periods=6)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    return case, inventory, projection


def test_the_front_respects_its_allowances(built):
    _, inventory, projection = built
    result = rolling_front(
        inventory,
        projection,
        0,
        n_cost=1,
        n_risk=2,
        block=3,
        lookahead=1,
        options=SolveOptions(time_limit=30, gap_rel=0.01),
    )
    assert result.plans
    for plan in result.plans:
        assert plan.cost <= result.cost_low + 1e-6
        assert plan.cost <= result.cost_high + 1e-6
        assert plan.risk <= result.risk_high + 1e-9


def test_the_front_is_non_dominated_and_sorted(built):
    _, inventory, projection = built
    result = rolling_front(
        inventory,
        projection,
        0,
        n_cost=2,
        n_risk=2,
        block=3,
        lookahead=1,
        options=SolveOptions(time_limit=30, gap_rel=0.01),
    )
    costs = [plan.cost for plan in result.plans]
    assert costs == sorted(costs)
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


def test_the_plans_are_complete_decisions(built):
    case, inventory, projection = built
    result = rolling_front(
        inventory,
        projection,
        0,
        n_cost=1,
        n_risk=1,
        block=3,
        lookahead=1,
        options=SolveOptions(time_limit=30, gap_rel=0.01),
    )
    for plan in result.plans:
        assert plan.decision.shape == (len(case.components), case.periods)
        assert np.all(plan.decision >= 0)
        assert np.all(plan.decision < len(case.actions))
