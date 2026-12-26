"""The whole-horizon study on a short case."""

from __future__ import annotations

import pytest

from smart_building_optimization.data.case import default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve import horizon
from smart_building_optimization.solve.horizon import Settings, conclude, study_case


@pytest.fixture(scope="module")
def study():
    case = default_case().with_changes(periods=4)
    inventory = assemble_inventory(case)
    settings = Settings(n_cost=3, n_risk=4, gap=1e-3, robust_gap=1e-3)
    return study_case(inventory, build_projection(inventory, case), settings=settings)


def test_every_front_is_proven_and_inside_its_axes(study):
    for front in study.fronts.values():
        assert front.unproven == front.unresolved == 0
        assert len(front.plans) > 1
        for plan in front.plans:
            assert plan.cost <= front.cost_high * (1 + 1e-6)
            assert plan.risk <= front.risk_high * (1 + 1e-6)


def test_the_ideal_is_never_beaten(study):
    for (s, name), value in study.ideal.items():
        assert value <= min(getattr(p, name) for p in study.fronts[s].plans) * (1 + 1e-3)


def test_the_robust_value_is_the_largest_regret(study):
    assert study.robust.status == "optimal"
    assert max(study.robust_regrets.values()) == pytest.approx(study.robust.value, abs=1e-6)
    # No plan on a projection front can do better than the minimax by more than the gap.
    assert study.robust.value <= 1.0


def test_the_nearest_plan_is_on_the_reference_front(study):
    assert any(study.nearest is plan for plan in study.fronts[0].plans)


def test_an_ideal_solve_without_a_plan_falls_back_to_the_front(study, monkeypatch):
    solve_anchor = horizon._solve_anchor

    def without_risk_plans(task):
        plan, outcome = solve_anchor(task)
        return (None if task[3] == "risk" else plan), outcome

    monkeypatch.setattr(horizon, "_solve_anchor", without_risk_plans)
    case = default_case().with_changes(periods=4)
    inventory = assemble_inventory(case)
    again = conclude(
        inventory, build_projection(inventory, case), study.fronts, settings=study.settings
    )
    for s in (1, 2):
        assert again.ideal[s, "risk"] == min(p.risk for p in study.fronts[s].plans)
        assert again.ideal_bounds[s, "risk"] <= again.ideal[s, "risk"] + 1e-9
    assert again.robust.has_solution
