"""Tests for the degradation model: the deterioration chain, the factor bounds and the actions."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import SCENARIOS, default_case
from smart_building_optimization.model.degradation import (
    BOUND_STAY,
    advance_condition,
    comfort_score,
    expected_failure_probability,
    expected_service_life,
    factor_bound,
    fit_transition_matrix,
    improving_matrix,
    minor_maintenance,
    scale_climate,
)
from smart_building_optimization.model.layers import assemble_inventory, build_projection


@pytest.fixture(scope="module")
def case():
    return default_case()


@pytest.fixture(scope="module")
def projection(case):
    return build_projection(assemble_inventory(case), case)


def test_fitted_mean_life_matches_the_published_life(case):
    for component in case.components:
        fit = fit_transition_matrix(
            component.life_years, component.beta, period_years=case.period_years
        )
        assert fit.mean_life == pytest.approx(component.life_years, rel=5e-3)


def test_roof_baseline_matrix_is_the_documented_one():
    # The Section 3.6 instance: a 30-year life over three working states, by quarter.
    fit = fit_transition_matrix(30.0, 3.0)
    expected = np.array(
        [
            [0.975, 0.025, 0.0, 0.0],
            [0.0, 0.975, 0.025, 0.0],
            [0.0, 0.0, 0.975, 0.025],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(fit.matrix, expected, atol=1e-12)
    assert fit.mean_life == pytest.approx(30.0, rel=1e-6)
    assert 0.10 < fit.cdf_error < 0.15


def test_baseline_rows_are_stochastic_and_the_last_row_absorbs():
    fit = fit_transition_matrix(25.0, 4.0)
    assert np.allclose(fit.matrix.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(fit.matrix >= 0.0)
    assert fit.matrix[-1, -1] == 1.0
    assert fit.matrix[-1, :-1].sum() == 0.0


def test_scaling_follows_the_rule_and_restores_the_stay_probability():
    fit = fit_transition_matrix(30.0, 3.0)
    scaled = scale_climate(fit.matrix, 1.07)
    assert scaled.factor == pytest.approx(1.07)
    assert scaled.bound_kind == "none"
    for k in range(3):
        assert scaled.matrix[k, k + 1] == pytest.approx(1.07 * fit.matrix[k, k + 1])
        assert scaled.matrix[k, k] == pytest.approx(1.0 - 1.07 * (1.0 - fit.matrix[k, k]))
    assert np.allclose(scaled.matrix.sum(axis=1), 1.0, atol=1e-12)


def test_a_factor_of_one_recovers_the_baseline():
    fit = fit_transition_matrix(20.0, 2.5)
    scaled = scale_climate(fit.matrix, 1.0)
    assert np.array_equal(scaled.matrix, fit.matrix)


def test_the_stay_bound_clamps_a_large_factor_and_reports_it():
    matrix = np.array(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 0.8, 0.2, 0.0],
            [0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    bound, kind = factor_bound(matrix)
    assert kind == BOUND_STAY
    assert bound == pytest.approx(2.0)
    scaled = scale_climate(matrix, 1000.0)
    assert scaled.factor == pytest.approx(2.0)
    assert scaled.binding
    assert scaled.bound_kind == BOUND_STAY
    assert scaled.matrix[2, 2] == pytest.approx(0.0)
    assert np.allclose(scaled.matrix.sum(axis=1), 1.0, atol=1e-12)


def test_the_cell_bound_cannot_be_tighter_than_the_stay_bound():
    # Every off-diagonal cell is at most 1 - p_kk, so the stay bound implies the
    # cell bound. The check pins that reading of Section 3.3.2 for a general row.
    matrix = np.array(
        [
            [0.6, 0.2, 0.1, 0.1],
            [0.0, 0.7, 0.2, 0.1],
            [0.0, 0.0, 0.8, 0.2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    bound, kind = factor_bound(matrix)
    assert kind == BOUND_STAY
    assert bound == pytest.approx(2.5)  # from the worst stay, 1 - 0.6
    cell = min(
        1.0 / matrix[k, j] for k in range(3) for j in range(k + 1, 4) if matrix[k, j] > 0.0
    )
    assert bound <= cell + 1e-12


def test_shorter_than_a_period_is_rejected():
    with pytest.raises(ValueError, match="cannot be discretized"):
        fit_transition_matrix(0.2, 3.0, period_years=0.25)


def test_improving_actions_are_degenerate_on_the_restored_state():
    repair = improving_matrix(4, 2)
    replacement = improving_matrix(4, 0)
    assert np.array_equal(repair[:, 2], np.ones(4))
    assert np.all(repair[np.arange(4), 2] == 1.0)
    assert repair.sum(axis=1).max() == 1.0
    assert replacement[:, 0].tolist() == [1.0, 1.0, 1.0, 1.0]
    # Any starting state is reset, which is what makes the row degenerate.
    for start in range(4):
        assert repair[start].sum() == 1.0


def test_minor_maintenance_slows_deterioration():
    fit = fit_transition_matrix(30.0, 3.0)
    slowed = minor_maintenance(fit.matrix, 0.75)
    assert np.allclose(slowed.sum(axis=1), 1.0, atol=1e-12)
    for k in range(3):
        assert slowed[k, k + 1] == pytest.approx(0.75 * fit.matrix[k, k + 1])
    assert expected_service_life(slowed, 0.25) > expected_service_life(fit.matrix, 0.25)


def test_advance_condition_equals_repeated_multiplication():
    fit = fit_transition_matrix(30.0, 3.0)
    state = np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(40):
        state = advance_condition(state, fit.matrix)
    assert np.allclose(state, np.linalg.matrix_power(fit.matrix, 40)[0], atol=1e-12)
    assert state.sum() == pytest.approx(1.0)


def test_phi_and_kappa_are_dot_products():
    state = np.array([0.2, 0.4, 0.3, 0.1])
    phi = np.array([0.0, 0.0, 0.15, 1.0])
    kappa = np.array([1.0, 0.9, 0.6, 0.2])
    assert expected_failure_probability(state, phi) == pytest.approx(0.145)
    assert comfort_score(state, kappa) == pytest.approx(0.2 + 0.36 + 0.18 + 0.02)


def test_projection_returns_the_reference_matrix_unchanged(projection, case):
    reference = case.scenarios.index("reference")
    assert np.array_equal(
        projection.matrices.scaled[reference], projection.matrices.baseline
    )


def test_projection_shapes_and_comfort_mask(projection, case):
    matrices = projection.matrices
    assert matrices.baseline.shape == (6, 4, 4, 4)
    assert matrices.scaled.shape == (3, 6, 4, 4, 4)
    assert projection.comfort.value.shape == (6, 4)
    assert projection.comfort.critical.tolist() == [False, False, True, True, False, False]
    assert projection.comfort.floor_value == pytest.approx(0.9)
    assert SCENARIOS == case.scenarios

