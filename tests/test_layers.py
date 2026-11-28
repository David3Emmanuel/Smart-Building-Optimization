"""Tests for Layers 1 and 2: the parameter set, the projection and its diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection


@pytest.fixture(scope="module")
def case():
    return default_case()


@pytest.fixture(scope="module")
def inventory(case):
    return assemble_inventory(case)


@pytest.fixture(scope="module")
def projection(inventory, case):
    return build_projection(inventory, case)


def test_parameter_set_has_the_shape_of_the_case(inventory, case):
    params = inventory.parameters
    assert (params.components, params.actions, params.states, params.periods) == (6, 4, 4, 100)
    assert params.materials == len(case.materials)
    assert params.cost.shape == (6, 4)
    assert params.labour_hours.shape == (6, 4)
    assert params.material_quantity.shape == (6, 4, 4)
    assert params.allowed.shape == (6, 4, 100)
    assert params.failure_probability.shape == (6, 4)
    assert params.operational_emissions.shape == (6, 4)
    assert params.comfort_value.shape == (6, 4)
    assert params.comfort_critical.tolist() == [False, False, True, True, False, False]


def test_the_nine_constraints_have_their_parameters(inventory):
    # Layer 3 will build nine constraints; each needs its data present and shaped.
    params = inventory.parameters
    assert params.restored_state.tolist() == [
        [-1, -1, 1, 0],
        [-1, -1, 1, 0],
        [-1, -1, 1, 0],
        [-1, -1, 1, 0],
        [-1, -1, 1, 0],
        [-1, -1, 1, 0],
    ]
    assert np.all(params.budget > 0.0) and params.budget.shape == (100,)
    assert np.all(params.labour_cap > 0.0) and params.labour_cap.shape == (100,)
    assert params.material_cap.shape == (4, 100)
    assert np.all(params.zone_cap == 2)
    assert 0.0 < params.failure_cap <= 1.0
    assert 0.0 < params.condition_floor <= 1.0
    assert 0.0 < params.comfort_floor <= 1.0
    assert 0.0 < params.discount_factor <= 1.0
    assert params.zone.tolist() == [0, 0, 2, 1, 3, 1]  # envelope, lab, lecture, services


def test_action_costs_and_hours_follow_the_shares(inventory, case):
    params = inventory.parameters
    for i, component in enumerate(case.components):
        assert params.cost[i, 0] == 0.0
        assert params.cost[i, 1] == pytest.approx(
            component.minor_share * component.replacement_cost
        )
        assert params.cost[i, 2] == pytest.approx(
            component.repair_share * component.replacement_cost
        )
        assert params.cost[i, 3] == pytest.approx(component.replacement_cost)
        assert params.labour_hours[i, 3] == pytest.approx(component.replacement_hours)


def test_initial_state_is_passed_through(inventory, case):
    probability = inventory.initial_state.probability
    assert probability.shape == (6, 4)
    assert np.allclose(probability, [c.initial_state for c in case.components])


def test_projection_shapes(projection, case):
    matrices = projection.matrices
    assert matrices.baseline.shape == (6, 4, 4, 4)
    assert matrices.scaled.shape == (3, 6, 4, 4, 4)
    assert projection.factors.factor.shape == (3, 6)
    assert projection.report.service_life.shape == (3, 6)


def test_the_reference_scenario_leaves_every_matrix_unchanged(projection, case):
    reference = case.scenarios.index("reference")
    assert np.array_equal(projection.matrices.scaled[reference], projection.matrices.baseline)
    assert np.allclose(projection.factors.factor[reference], 1.0)
    assert not projection.factors.binding[reference].any()


def test_improving_actions_are_not_scaled(projection):
    for s in range(projection.matrices.scenarios):
        for i in range(projection.matrices.components):
            for action in (2, 3):
                assert np.array_equal(
                    projection.matrices.scaled[s, i, action],
                    projection.matrices.baseline[i, action],
                )


def test_scaled_matrices_follow_the_applied_factor(projection):
    matrices = projection.matrices
    factors = projection.factors.factor
    for s in range(matrices.scenarios):
        for i in range(matrices.components):
            for action in (0, 1):
                base = matrices.baseline[i, action]
                scaled = matrices.scaled[s, i, action]
                for k in range(matrices.states - 1):
                    assert scaled[k, k + 1] == pytest.approx(factors[s, i] * base[k, k + 1])
                    assert scaled[k, k] == pytest.approx(
                        1.0 - factors[s, i] * (1.0 - base[k, k])
                    )
                assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-12)


def test_service_life_falls_by_the_inverse_of_the_factor(projection):
    report = projection.report
    factors = projection.factors.factor
    for s in range(projection.matrices.scenarios):
        for i in range(projection.matrices.components):
            if factors[s, i] == pytest.approx(1.0):
                assert report.reduction[s, i] == pytest.approx(0.0, abs=1e-12)
            else:
                assert report.reduction[s, i] == pytest.approx(
                    1.0 - 1.0 / factors[s, i], abs=1e-9
                )


def test_factor_report_is_consistent(projection):
    factors = projection.factors
    assert np.all(factors.factor >= 1.0)
    assert np.all(factors.factor <= factors.target + 1e-12)
    assert np.all(factors.factor <= factors.bound + 1e-12)
    assert factors.binding.sum() == 0  # at the case's factors neither bound bites
    kinds = {kind for row in factors.bound_kind for kind in row}
    assert kinds == {"none"}


def test_the_worked_instance_matches_the_documented_numbers(projection):
    # These are the values printed in Methodology.md Section 3.6.
    roof = 0
    high = 2
    baseline = projection.matrices.baseline[roof, 0]
    scaled = projection.matrices.scaled[high, roof, 0]
    assert [round(baseline[k, k + 1], 4) for k in range(3)] == [0.0116, 0.0477, 0.0793]
    assert [round(baseline[k, k], 4) for k in range(3)] == [0.9884, 0.9523, 0.9207]
    assert [round(scaled[k, k + 1], 4) for k in range(3)] == [0.0124, 0.0510, 0.0848]
    assert [round(scaled[k, k], 4) for k in range(3)] == [0.9876, 0.9490, 0.9152]
    assert projection.report.service_life[high, roof] == pytest.approx(28.04, abs=0.01)
    assert projection.report.reduction[high, roof] == pytest.approx(0.0654, abs=1e-3)


def test_the_cdf_deviation_is_reported(projection):
    assert projection.report.cdf_error.shape == (6,)
    assert np.all(projection.report.cdf_error > 0.0)
    # The roof's geometric chain departs from the fitted Weibull by about 0.22.
    assert projection.report.cdf_error[0] == pytest.approx(0.216, abs=0.01)


def test_the_projection_is_deterministic(case, inventory):
    first = build_projection(inventory, case)
    second = build_projection(inventory, case)
    for name in ("baseline", "scaled"):
        assert np.array_equal(getattr(first.matrices, name), getattr(second.matrices, name))
    assert np.array_equal(first.report.service_life, second.report.service_life)


def test_scene_factors_sit_above_one_only_where_the_case_says_so(projection, case):
    high = case.scenarios.index("high")
    names = case.component_names
    for name in ("electrical", "plumbing"):
        assert projection.factors.target[high, names.index(name)] == 1.0
    for name in ("roof", "facade", "windows", "hvac"):
        assert projection.factors.target[high, names.index(name)] > 1.0

