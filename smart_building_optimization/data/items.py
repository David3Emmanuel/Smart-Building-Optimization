"""Interface items passed between the layers of the framework.

The five classes here mirror the ``item def`` declarations of
``MaintenanceFramework.sysml``. They are the contract between the inventory,
projection and selection layers, so each one validates its own shape and
arithmetic on construction rather than trusting its producer.

Index conventions, following the SysML doc strings:

* arrays run component-major, then action, then state (or period);
* condition state 1 is new and state ``K`` is failed, held here zero-based as
  ``0 .. K - 1``;
* money is in 2026 naira, a period is one quarter, emissions are kgCO2e and
  labour is hours.

A value of ``-1`` in :attr:`ParameterSet.restored_state` marks an action that
does not restore condition (do-nothing and minor maintenance); an improving
action carries the zero-based state it restores, 0 for the new state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def _as_float(name: str, value: object, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
    return array


def _as_int(name: str, value: object, shape: tuple[int, ...]) -> IntArray:
    array = np.asarray(value, dtype=np.int64)
    if array.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
    return array


def _as_bool(name: str, value: object, shape: tuple[int, ...]) -> BoolArray:
    array = np.asarray(value, dtype=bool)
    if array.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
    return array


def _non_negative(name: str, array: FloatArray) -> None:
    if np.any(array < 0.0):
        raise ValueError(f"{name}: negative values are not allowed")


@dataclass
class ParameterSet:
    """Everything the projection and the selection need beyond the condition model.

    The scalar caps (``discount_factor``, ``condition_floor``, ``failure_cap``,
    ``comfort_floor``) belong to the case, the per-period arrays to the
    programme: ``budget``, ``labour_cap`` and ``zone_cap`` are indexed by period,
    ``material_cap`` by material type and period.
    """

    components: int
    actions: int
    states: int
    periods: int
    materials: int

    labels: tuple[str, ...]
    component_class: tuple[str, ...]
    zone: IntArray
    consequence_weight: FloatArray

    # per component, action
    restored_state: IntArray
    cost: FloatArray
    labour_hours: FloatArray
    embodied_emissions: FloatArray

    # per component, action, material
    material_quantity: FloatArray

    # per component, action, period
    allowed: BoolArray

    # per component, state
    failure_probability: FloatArray
    operational_emissions: FloatArray
    comfort_value: FloatArray

    # per component
    comfort_critical: BoolArray
    failure_cost: FloatArray

    # per material, period
    material_cap: FloatArray

    # per period
    budget: FloatArray
    labour_cap: FloatArray
    zone_cap: IntArray

    discount_factor: float
    condition_floor: float
    failure_cap: float
    comfort_floor: float

    def __post_init__(self) -> None:
        i, a, k, t, m = (
            self.components,
            self.actions,
            self.states,
            self.periods,
            self.materials,
        )
        if len(self.labels) != i or len(self.component_class) != i:
            raise ValueError("labels and component_class must have one entry per component")
        self.zone = _as_int("zone", self.zone, (i,))
        self.consequence_weight = _as_float("consequence_weight", self.consequence_weight, (i,))
        self.restored_state = _as_int("restored_state", self.restored_state, (i, a))
        self.cost = _as_float("cost", self.cost, (i, a))
        self.labour_hours = _as_float("labour_hours", self.labour_hours, (i, a))
        self.embodied_emissions = _as_float("embodied_emissions", self.embodied_emissions, (i, a))
        self.material_quantity = _as_float("material_quantity", self.material_quantity, (i, a, m))
        self.allowed = _as_bool("allowed", self.allowed, (i, a, t))
        self.failure_probability = _as_float("failure_probability", self.failure_probability, (i, k))
        self.operational_emissions = _as_float(
            "operational_emissions", self.operational_emissions, (i, k)
        )
        self.comfort_value = _as_float("comfort_value", self.comfort_value, (i, k))
        self.comfort_critical = _as_bool("comfort_critical", self.comfort_critical, (i,))
        self.failure_cost = _as_float("failure_cost", self.failure_cost, (i,))
        self.material_cap = _as_float("material_cap", self.material_cap, (m, t))
        self.budget = _as_float("budget", self.budget, (t,))
        self.labour_cap = _as_float("labour_cap", self.labour_cap, (t,))
        self.zone_cap = _as_int("zone_cap", self.zone_cap, (t,))

        for name in (
            "cost",
            "labour_hours",
            "embodied_emissions",
            "material_quantity",
            "failure_probability",
            "operational_emissions",
            "material_cap",
            "budget",
            "labour_cap",
            "consequence_weight",
            "failure_cost",
        ):
            _non_negative(name, getattr(self, name))
        if (self.zone_cap < 0).any():
            raise ValueError("zone_cap: negative values are not allowed")
        if not (0.0 <= self.failure_cap <= 1.0):
            raise ValueError("failure_cap must lie in [0, 1]")
        if not (0.0 <= self.condition_floor <= 1.0):
            raise ValueError("condition_floor must lie in [0, 1]")
        if not (0.0 <= self.comfort_floor <= 1.0):
            raise ValueError("comfort_floor must lie in [0, 1]")
        if not (0.0 < self.discount_factor <= 1.0):
            raise ValueError("discount_factor must lie in (0, 1]")
        if np.any(self.restored_state < -1) or np.any(self.restored_state >= k):
            raise ValueError(
                "restored_state must index a condition state, or -1 for no restoration"
            )
        # The one-action constraint requires every component to have at least one
        # admissible action in every period, and doing nothing is always admissible.
        if not self.allowed[:, 0, :].all():
            raise ValueError("the do-nothing action must be admissible in every period")

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return self.components, self.actions, self.states, self.periods, self.materials


@dataclass
class InitialStateDistribution:
    """Probability of each condition state in the first period, one vector per component."""

    components: int
    probability: FloatArray

    def __post_init__(self) -> None:
        probability = np.asarray(self.probability, dtype=float)
        if probability.ndim != 2 or probability.shape[0] != self.components:
            raise ValueError("probability must carry one row per component")
        self.probability = probability
        _non_negative("probability", self.probability)
        if not np.allclose(self.probability.sum(axis=1), 1.0, atol=1e-9):
            raise ValueError("each initial state row must sum to one")


@dataclass
class TransitionMatrices:
    """One row-stochastic matrix per component, action and scenario.

    The baseline carries the matrices at a factor of one. The scaled version
    applies the scenario factor to the non-improvement rows and leaves the
    improving rows degenerate on the restored state, so a scaled improving row
    is identical across scenarios.
    """

    states: int
    actions: int
    scenarios: int
    components: int
    scenario_names: tuple[str, ...]
    baseline: FloatArray
    scaled: FloatArray

    def __post_init__(self) -> None:
        i, a, k, s = self.components, self.actions, self.states, self.scenarios
        self.baseline = _as_float("baseline", self.baseline, (i, a, k, k))
        self.scaled = _as_float("scaled", self.scaled, (s, i, a, k, k))
        if len(self.scenario_names) != s:
            raise ValueError("scenario_names must have one entry per scenario")
        for name, matrices in (("baseline", self.baseline), ("scaled", self.scaled)):
            if np.any(matrices < -1e-12) or np.any(matrices > 1.0 + 1e-12):
                raise ValueError(f"{name}: transition probabilities must lie in [0, 1]")
            residual = np.abs(matrices.sum(axis=-1) - 1.0)
            if residual.max() > 1e-9:
                raise ValueError(
                    f"{name}: rows must sum to one (largest residual {residual.max():.3e})"
                )


@dataclass
class ScenarioFactors:
    """The climate acceleration factor per component class and scenario.

    ``factor`` is what was applied after the two bounds of Section 3.3.2 were
    enforced; ``target`` is what the case asked for; ``bound`` is the largest
    admissible value and ``bound_kind`` names the bound that limited it
    (``"cell"``, ``"stay"`` or ``"none"``).
    """

    scenarios: int
    components: int
    names: tuple[str, ...]
    factor: FloatArray
    target: FloatArray
    bound: FloatArray
    bound_kind: tuple[tuple[str, ...], ...]
    binding: BoolArray

    def __post_init__(self) -> None:
        s, i = self.scenarios, self.components
        for name in ("factor", "target", "bound"):
            setattr(self, name, _as_float(name, getattr(self, name), (s, i)))
        self.binding = _as_bool("binding", self.binding, (s, i))
        if len(self.names) != s:
            raise ValueError("names must have one entry per scenario")
        if len(self.bound_kind) != s or any(len(row) != i for row in self.bound_kind):
            raise ValueError("bound_kind must be one row per scenario and component")
        if np.any(self.factor < 1.0):
            raise ValueError("a scenario factor must be at least one")
        if np.any(self.factor > self.target + 1e-12):
            raise ValueError("an applied factor cannot exceed its target")


@dataclass
class ComfortScores:
    """Comfort value of each condition state and the floor it is held above."""

    components: int
    states: int
    value: FloatArray
    critical: BoolArray
    floor_value: float

    def __post_init__(self) -> None:
        self.value = _as_float("value", self.value, (self.components, self.states))
        self.critical = _as_bool("critical", self.critical, (self.components,))
        if np.any(self.value < 0.0) or np.any(self.value > 1.0):
            raise ValueError("comfort values must lie in [0, 1]")
        if not (0.0 <= self.floor_value <= 1.0):
            raise ValueError("floor_value must lie in [0, 1]")


@dataclass
class ProjectionReport:
    """Diagnostics for the projection layer, read by the climate-factor check.

    ``service_life`` is indexed scenario by component and holds the expected
    service life of the do-nothing chain in years; ``reduction`` is the fraction
    lost against the baseline. ``cdf_error`` is the largest gap between the
    chain's failure CDF and a Weibull with the same mean life.
    """

    scenario_names: tuple[str, ...]
    labels: tuple[str, ...]
    component_class: tuple[str, ...]
    published_life: FloatArray
    service_life: FloatArray
    reduction: FloatArray
    cdf_error: FloatArray
    exit_probability: FloatArray
    boundaries: FloatArray
    weibull_scale: FloatArray
    mean_life_residual: FloatArray
    failure_vector: FloatArray
    comfort_vector: FloatArray


@dataclass
class Inventory:
    """The two objects the first layer passes to the second (Section 3.2)."""

    parameters: ParameterSet
    initial_state: InitialStateDistribution


@dataclass
class Projection:
    """The three objects the second layer returns to the third (Section 3.2)."""

    matrices: TransitionMatrices
    factors: ScenarioFactors
    comfort: ComfortScores
    report: ProjectionReport = field(repr=False)
