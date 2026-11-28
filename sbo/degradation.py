"""Condition states, the transition rule and the climate factor (Sections 3.3.2-3.3.5).

The baseline matrices are fitted to a published service life: a Weibull
distribution is scaled so its mean is that life, the ``K - 1`` interior
condition boundaries are placed at equal intervals of its cumulative
distribution, and the exit probability of each state is the average hazard over
its band, expressed per planning period. The geometric dwell times of a Markov
chain cannot follow a wear-out hazard, so all exit probabilities are then scaled
by one factor so the chain's mean time to failure equals the published life.
That calibration is exact for the mean, and the largest gap between the chain's
failure CDF and the Weibull's is reported with every fit: it is the price of
representing a wear-out process with discrete states.

The climate factor scales every off-diagonal cell by ``theta`` and restores the
row sum on the diagonal. Two bounds keep the row a distribution, and the factor
is the largest value that does not exceed the target and satisfies both:

* every off-diagonal cell stays at or below one;
* the stay probability stays at or above zero.

Improving actions are not scaled: their row is degenerate on the state the
action restores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import weibull_min

FloatArray = NDArray[np.float64]

BOUND_CELL = "cell"
BOUND_STAY = "stay"
BOUND_NONE = "none"


@dataclass(frozen=True)
class BaselineFit:
    """A baseline transition matrix and the construction that produced it."""

    life_years: float
    beta: float
    states: int
    period_years: float
    scale: float
    boundaries: FloatArray
    exit_probability: FloatArray
    matrix: FloatArray
    mean_life: float
    cdf_error: float


@dataclass(frozen=True)
class ScaledMatrix:
    """A transition matrix with a climate factor applied, and the factor bounds.

    ``factor`` is the applied factor, ``target`` what was asked for, ``bound``
    the largest admissible value and ``bound_kind`` the bound that limited it.
    """

    matrix: FloatArray
    factor: float
    target: float
    bound: float
    bound_kind: str

    @property
    def binding(self) -> bool:
        return self.factor < self.target - 1e-12


def _weibull(life_years: float, beta: float, life_as: str) -> tuple[object, float]:
    if life_years <= 0.0:
        raise ValueError("service life must be positive")
    if beta <= 0.0:
        raise ValueError("the Weibull shape must be positive")
    unit = weibull_min(c=beta, scale=1.0)
    if life_as == "mean":
        scale = life_years / float(unit.mean())
    elif life_as == "median":
        scale = life_years / float(unit.median())
    elif life_as == "characteristic":
        scale = life_years
    else:
        raise ValueError(f"life_as must be mean, median or characteristic, not {life_as!r}")
    return weibull_min(c=beta, scale=scale), float(scale)


def fit_transition_matrix(
    life_years: float,
    beta: float,
    states: int = 4,
    period_years: float = 0.25,
    life_as: str = "mean",
) -> BaselineFit:
    """Fit a one-period transition matrix to a published Weibull service life."""
    if states < 2:
        raise ValueError("at least two condition states are needed")
    if period_years <= 0.0:
        raise ValueError("the period length must be positive")
    if life_years <= period_years:
        raise ValueError(
            f"a service life of {life_years:g} y cannot be discretized on a "
            f"{period_years:g} y period"
        )

    rv, scale = _weibull(life_years, beta, life_as)
    boundaries = np.r_[0.0, rv.ppf(np.arange(1, states) / states)]
    widths = np.diff(boundaries)
    bands = -np.diff(rv.logsf(boundaries)) / widths
    exit_probability = -np.expm1(-bands * period_years)
    calibration = period_years * float(np.sum(1.0 / exit_probability)) / life_years
    exit_probability = exit_probability * calibration

    if np.any(exit_probability <= 0.0) or np.any(exit_probability > 1.0):
        worst = float(np.max(exit_probability))
        raise ValueError(
            f"life {life_years:g} y with beta {beta:g} gives an exit probability of "
            f"{worst:.3g} per period; the life is too short for a {period_years:g} y period"
        )

    matrix = np.zeros((states, states))
    index = np.arange(states - 1)
    matrix[index, index] = 1.0 - exit_probability
    matrix[index, index + 1] = exit_probability
    matrix[-1, -1] = 1.0

    mean_life = expected_service_life(matrix, period_years)
    return BaselineFit(
        life_years=life_years,
        beta=beta,
        states=states,
        period_years=period_years,
        scale=scale,
        boundaries=boundaries,
        exit_probability=exit_probability,
        matrix=matrix,
        mean_life=mean_life,
        cdf_error=_cdf_error(matrix, rv, period_years, life_years),
    )


def _cdf_error(matrix: FloatArray, rv, period_years: float, life_years: float) -> float:
    """Largest gap between the chain's failure CDF and the fitted Weibull's."""
    periods = int(2.5 * life_years / period_years)
    mass = np.zeros(matrix.shape[0])
    mass[0] = 1.0
    cdf = np.empty(periods)
    for step in range(periods):
        mass = mass @ matrix
        cdf[step] = mass[-1]
    ages = np.arange(1, periods + 1) * period_years
    return float(np.max(np.abs(cdf - rv.cdf(ages))))


def _require_deterioration_matrix(matrix: FloatArray) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("a transition matrix must be square")
    if np.any(matrix < 0.0):
        raise ValueError("transition probabilities cannot be negative")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-9):
        raise ValueError("transition rows must sum to one")
    if np.any(np.tril(matrix, k=-1) > 1e-12):
        raise ValueError(
            "a non-improvement matrix must not move a component to a better state"
        )


def factor_bound(matrix: FloatArray) -> tuple[float, str]:
    """The largest climate factor that keeps every row a probability distribution.

    Both bounds of Section 3.3.2 are evaluated: the cell bound ``1 / p`` over the
    off-diagonal cells, and the stay bound ``1 / (1 - p_kk)``. For a
    non-negative row the stay bound implies the cell bound, because every
    off-diagonal cell is at most ``1 - p_kk``; so the stay bound is the one that
    can bite and is reported on a tie.
    """
    _require_deterioration_matrix(matrix)
    states = matrix.shape[0]
    cell = np.inf
    stay = np.inf
    for k in range(states - 1):
        own = matrix[k, k]
        if own < 1.0:
            stay = min(stay, 1.0 / (1.0 - own))
        for j in range(k + 1, states):
            if matrix[k, j] > 0.0:
                cell = min(cell, 1.0 / matrix[k, j])
    if cell < stay - 1e-12:
        return float(cell), BOUND_CELL
    return float(stay), BOUND_STAY


def scale_climate(matrix: FloatArray, theta: float) -> ScaledMatrix:
    """Apply a climate acceleration factor to a non-improvement matrix.

    Every off-diagonal cell scales by ``theta`` and the stay probability is
    reduced to keep the row a distribution, unless the factor would breach one
    of the two bounds, in which case it is clamped to the largest admissible
    value for this matrix and the clamp is reported.
    """
    if theta < 1.0:
        raise ValueError("a climate factor must be at least one")
    _require_deterioration_matrix(matrix)
    bound, kind = factor_bound(matrix)
    factor = min(theta, bound)
    if factor != theta and kind == BOUND_NONE:
        raise AssertionError("a clamped factor must name its bound")

    states = matrix.shape[0]
    scaled = np.zeros_like(matrix)
    for k in range(states - 1):
        scaled[k, k + 1 :] = factor * matrix[k, k + 1 :]
        scaled[k, k] = 1.0 - scaled[k, k + 1 :].sum()
    scaled[-1, -1] = 1.0
    if np.any(scaled < -1e-12):
        raise AssertionError("the factor bound did not keep the stay probability non-negative")
    if not np.allclose(scaled.sum(axis=1), 1.0, atol=1e-12):
        raise AssertionError("the scaled rows must sum to one")
    return ScaledMatrix(
        matrix=scaled,
        factor=float(factor),
        target=float(theta),
        bound=float(bound),
        bound_kind=kind if factor < theta else BOUND_NONE,
    )


def minor_maintenance(matrix: FloatArray, factor: float) -> FloatArray:
    """Slow a non-improvement matrix by ``factor`` in (0, 1].

    Routine maintenance is a non-improvement action that does not restore
    condition, so it keeps the shape of the deterioration matrix and scales its
    off-diagonal cells down; the stay probability absorbs the difference.
    """
    if not 0.0 < factor <= 1.0:
        raise ValueError("the minor-maintenance factor must lie in (0, 1]")
    _require_deterioration_matrix(matrix)
    states = matrix.shape[0]
    slowed = np.zeros_like(matrix)
    for k in range(states - 1):
        slowed[k, k + 1 :] = factor * matrix[k, k + 1 :]
        slowed[k, k] = 1.0 - slowed[k, k + 1 :].sum()
    slowed[-1, -1] = 1.0
    if not np.allclose(slowed.sum(axis=1), 1.0, atol=1e-12):
        raise AssertionError("the slowed rows must sum to one")
    return slowed


def improving_matrix(states: int, restored_state: int) -> FloatArray:
    """The degenerate row of an improving action: probability one on the restored state."""
    if not 0 <= restored_state < states:
        raise ValueError("the restored state must index a condition state")
    matrix = np.zeros((states, states))
    matrix[:, restored_state] = 1.0
    return matrix


def advance_condition(probability: FloatArray, matrix: FloatArray) -> FloatArray:
    """One period of the Markov step for a chosen action."""
    return np.asarray(probability, dtype=float) @ matrix


def expected_failure_probability(probability: FloatArray, phi: FloatArray) -> float:
    """Space-weighted expected failure probability of one state distribution."""
    return float(np.dot(probability, phi))


def comfort_score(probability: FloatArray, kappa: FloatArray) -> float:
    """The level-of-service score of one state distribution (Section 3.3.5)."""
    return float(np.dot(probability, kappa))


def expected_service_life(matrix: FloatArray, period_years: float) -> float:
    """Expected time to absorption from the new state, in years.

    Uses the fundamental matrix of the transient states, so it holds for any
    upper-triangular chain, not only the bidiagonal one the fit produces.
    """
    _require_deterioration_matrix(matrix)
    transient = np.flatnonzero(np.diag(matrix) < 1.0 - 1e-15)
    if transient.size == 0:
        return 0.0
    q = matrix[np.ix_(transient, transient)]
    fundamental = np.linalg.inv(np.eye(transient.size) - q)
    return float(period_years * fundamental[0].sum())
