"""Tests for the rolling-horizon solve."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import ROOF, WINDOWS, default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.rolling import rolling_solve, slice_parameters
from smart_building_optimization.solve.selection import Programme, SolveOptions, simulate


def tiny_case(periods=6):
    return default_case().with_changes(components=(ROOF, WINDOWS), periods=periods)


def build(case):
    inventory = assemble_inventory(case)
    return inventory, build_projection(inventory, case)


def reference_ok(simulation, parameters, periods: int) -> bool:
    if simulation.window_breaches:
        return False
    if np.any(simulation.condition_shortfall[0] > 1e-9):
        return False
    if np.any(simulation.comfort_shortfall[0] > 1e-9):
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


def test_one_block_matches_the_direct_programme():
    case = tiny_case(6)
    inventory, projection = build(case)
    options = SolveOptions(gap_rel=1e-9)
    direct = Programme(inventory, projection, scenarios=(0,), periods=6)
    direct.set_objective(direct.cost)
    expected = direct.solve(options)
    assert expected.has_solution

    result = rolling_solve(
        inventory, projection, "cost", scenario=0, block=6, lookahead=0, options=options
    )
    assert result.simulation.cost == pytest.approx(expected.simulation.cost, rel=1e-6)


def test_blocks_cover_the_horizon_exactly():
    case = tiny_case(6)
    inventory, projection = build(case)
    result = rolling_solve(
        inventory,
        projection,
        "cost",
        scenario=0,
        block=2,
        lookahead=1,
        options=SolveOptions(time_limit=60, gap_rel=1e-3),
    )
    assert [(run.start, run.committed, run.length) for run in result.blocks] == [
        (0, 2, 3),
        (2, 2, 3),
        (4, 2, 2),
    ]
    assert result.decision.shape == (2, 6)
    for component in range(2):
        for period in range(6):
            assert result.decision[component, period] in range(4)


def test_the_assembled_plan_meets_the_reference_constraints():
    case = tiny_case(6)
    inventory, projection = build(case)
    result = rolling_solve(
        inventory,
        projection,
        "cost",
        scenario=0,
        block=2,
        lookahead=1,
        options=SolveOptions(time_limit=60, gap_rel=1e-3),
    )
    assert reference_ok(result.simulation, inventory.parameters, 6)


def test_the_rolling_solve_is_deterministic():
    case = tiny_case(6)
    inventory, projection = build(case)
    options = SolveOptions(time_limit=60, gap_rel=1e-3)
    first = rolling_solve(
        inventory, projection, "cost", scenario=0, block=2, lookahead=1, options=options
    )
    second = rolling_solve(
        inventory, projection, "cost", scenario=0, block=2, lookahead=1, options=options
    )
    assert np.array_equal(first.decision, second.decision)
    assert first.simulation.cost == pytest.approx(second.simulation.cost)


def test_an_unknown_objective_is_rejected():
    case = tiny_case(2)
    inventory, projection = build(case)
    with pytest.raises(ValueError, match="objective"):
        rolling_solve(inventory, projection, "emissions", scenario=0, block=2, lookahead=0)


def test_slice_parameters_moves_windows_and_caps_with_the_block():
    case = tiny_case(8)
    inventory, projection = build(case)
    parameters = inventory.parameters
    centre = slice_parameters(parameters, 4, 4)
    assert centre.periods == 4
    assert np.array_equal(centre.allowed, parameters.allowed[:, :, 4:8])
    assert np.array_equal(centre.budget, parameters.budget[4:8])
    assert np.array_equal(centre.material_cap, parameters.material_cap[:, 4:8])
    assert centre.discount_factor == parameters.discount_factor


def test_the_last_block_has_no_lookahead_beyond_the_horizon():
    case = tiny_case(3)
    inventory, projection = build(case)
    result = rolling_solve(
        inventory,
        projection,
        "cost",
        scenario=0,
        block=2,
        lookahead=2,
        options=SolveOptions(time_limit=60, gap_rel=1e-3),
    )
    assert [(run.start, run.committed, run.length) for run in result.blocks] == [
        (0, 2, 3),
        (2, 1, 1),
    ]

