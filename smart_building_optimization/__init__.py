"""Package entry point: ``python -m smart_building_optimization``."""

from .case import Case, default_case
from .degradation import (
    BaselineFit,
    ScaledMatrix,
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
from .items import (
    ComfortScores,
    InitialStateDistribution,
    Inventory,
    ParameterSet,
    Projection,
    ProjectionReport,
    ScenarioFactors,
    TransitionMatrices,
)
from .layers import assemble_inventory, build_projection

__all__ = [
    "BaselineFit",
    "Case",
    "ComfortScores",
    "InitialStateDistribution",
    "Inventory",
    "ParameterSet",
    "Projection",
    "ProjectionReport",
    "ScaledMatrix",
    "ScenarioFactors",
    "TransitionMatrices",
    "advance_condition",
    "assemble_inventory",
    "build_projection",
    "comfort_score",
    "default_case",
    "expected_failure_probability",
    "expected_service_life",
    "factor_bound",
    "fit_transition_matrix",
    "improving_matrix",
    "minor_maintenance",
    "scale_climate",
]
