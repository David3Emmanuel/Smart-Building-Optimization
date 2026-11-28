"""Layers 1 and 2: the inventory and the condition projection (Sections 3.2-3.3).

``assemble_inventory`` is the SysML ``AssembleInventory`` action: it reads the
case into the parameter set and the initial state distribution. ``build_projection``
is ``BuildProjection``: it fits each baseline matrix, applies the climate factor
and returns the transition matrices, the scenario factors and the comfort
scores the selection layer will consume.
"""

from __future__ import annotations

import numpy as np

from ..data.case import Case
from .degradation import (
    BOUND_NONE,
    expected_service_life,
    factor_bound,
    fit_transition_matrix,
    improving_matrix,
    minor_maintenance,
    scale_climate,
)
from ..data.items import (
    ComfortScores,
    InitialStateDistribution,
    Inventory,
    ParameterSet,
    Projection,
    ProjectionReport,
    ScenarioFactors,
    TransitionMatrices,
)

NONE, MINOR, REPAIR, REPLACE = 0, 1, 2, 3


def _quarter(period: int) -> int:
    """The calendar quarter of a zero-based period; period 0 is Q1."""
    return period % 4 + 1


def assemble_inventory(case: Case) -> Inventory:
    """Layer 1: the parameter set and the initial state distribution."""
    components, states, periods = len(case.components), case.states, case.periods
    actions, materials = len(case.actions), len(case.materials)
    zones = sorted(case.zone_weights)
    zone_index = {name: index for index, name in enumerate(zones)}

    restored = np.full((components, actions), -1, dtype=int)
    cost = np.zeros((components, actions))
    hours = np.zeros((components, actions))
    embodied = np.zeros((components, actions))
    quantity = np.zeros((components, actions, materials))
    allowed = np.ones((components, actions, periods), dtype=bool)
    consequences = np.zeros(components)
    operational = np.zeros((components, states))

    for i, c in enumerate(case.components):
        if not np.isclose(c.consequence_weight, case.zone_weights[c.zone]):
            raise ValueError(f"{c.name}: consequence weight disagrees with its zone weight")
        consequences[i] = c.consequence_weight
        operational[i] = c.operational_emissions
        material = case.materials.index(c.material)

        cost[i, NONE] = 0.0
        cost[i, MINOR] = c.minor_share * c.replacement_cost
        cost[i, REPAIR] = c.repair_share * c.replacement_cost
        cost[i, REPLACE] = c.replacement_cost

        hours[i, NONE] = 0.0
        hours[i, MINOR] = c.minor_hours_share * c.replacement_hours
        hours[i, REPAIR] = c.repair_hours_share * c.replacement_hours
        hours[i, REPLACE] = c.replacement_hours

        embodied[i, NONE] = 0.0
        embodied[i, MINOR] = c.minor_embodied_share * c.replacement_embodied
        embodied[i, REPAIR] = c.repair_embodied_share * c.replacement_embodied
        embodied[i, REPLACE] = c.replacement_embodied

        quantity[i, NONE, material] = 0.0
        quantity[i, MINOR, material] = c.minor_quantity_share * c.replacement_quantity
        quantity[i, REPAIR, material] = c.repair_quantity_share * c.replacement_quantity
        quantity[i, REPLACE, material] = c.replacement_quantity

        restored[i, REPAIR] = c.repair_restored_state
        restored[i, REPLACE] = 0

        for a_index, action in enumerate(case.actions):
            quarters = c.windows.get(action)
            if quarters is None:
                continue
            for t in range(periods):
                if _quarter(t) not in quarters:
                    allowed[i, a_index, t] = False

    parameters = ParameterSet(
        components=components,
        actions=actions,
        states=states,
        periods=periods,
        materials=materials,
        labels=case.component_names,
        component_class=tuple(c.component_class for c in case.components),
        zone=np.array([zone_index[c.zone] for c in case.components]),
        consequence_weight=consequences,
        restored_state=restored,
        cost=cost,
        labour_hours=hours,
        embodied_emissions=embodied,
        material_quantity=quantity,
        allowed=allowed,
        failure_probability=np.tile(np.asarray(case.failure_probability), (components, 1)),
        operational_emissions=operational,
        comfort_value=np.tile(np.asarray(case.comfort_values), (components, 1)),
        comfort_critical=np.array([c.comfort_critical for c in case.components]),
        failure_cost=np.array([c.failure_cost for c in case.components]),
        material_cap=np.tile(
            np.array([case.material_caps[m] for m in case.materials])[:, None], (1, periods)
        ),
        budget=np.full(periods, case.quarterly_budget),
        labour_cap=np.full(periods, case.quarterly_labour_cap),
        zone_cap=np.full(periods, case.zone_cap, dtype=int),
        discount_factor=case.discount_factor,
        condition_floor=case.condition_floor,
        failure_cap=case.failure_cap,
        comfort_floor=case.comfort_floor,
    )
    initial = InitialStateDistribution(
        components=components,
        probability=np.array([c.initial_state for c in case.components]),
    )
    return Inventory(parameters=parameters, initial_state=initial)


def build_projection(inventory: Inventory, case: Case) -> Projection:
    """Layer 2: baseline matrices, climate factors and comfort scores."""
    params = inventory.parameters
    components, actions, states = params.components, params.actions, params.states
    scenarios = len(case.scenarios)

    fits = [
        fit_transition_matrix(
            c.life_years,
            c.beta,
            states=states,
            period_years=case.period_years,
        )
        for c in case.components
    ]

    baseline = np.zeros((components, actions, states, states))
    for i, c in enumerate(case.components):
        baseline[i, NONE] = fits[i].matrix
        baseline[i, MINOR] = minor_maintenance(fits[i].matrix, case.minor_deterioration_factor)
        baseline[i, REPAIR] = improving_matrix(states, c.repair_restored_state)
        baseline[i, REPLACE] = improving_matrix(states, 0)

    # The factor is set per component class against the worst row in the class,
    # so it is applied once and used for both non-improvement matrices.
    target = np.zeros((scenarios, components))
    factor = np.zeros((scenarios, components))
    bound = np.zeros((scenarios, components))
    bound_kind: list[tuple[str, ...]] = []
    binding = np.zeros((scenarios, components), dtype=bool)

    for s, scenario in enumerate(case.scenarios):
        kinds: list[str] = []
        for i, c in enumerate(case.components):
            target[s, i] = case.climate_factors[c.component_class][scenario]
            tightest = (np.inf, BOUND_NONE)
            for action in (NONE, MINOR):
                candidate = factor_bound(baseline[i, action])
                if candidate[0] < tightest[0]:
                    tightest = candidate
            bound[s, i] = tightest[0]
            applied = min(target[s, i], bound[s, i])
            factor[s, i] = applied
            binding[s, i] = applied < target[s, i] - 1e-12
            if applied < target[s, i] - 1e-12:
                kinds.append(tightest[1])
            else:
                kinds.append(BOUND_NONE)
        bound_kind.append(tuple(kinds))

    scaled = np.zeros((scenarios, components, actions, states, states))
    for s in range(scenarios):
        for i in range(components):
            scaled[s, i, NONE] = scale_climate(baseline[i, NONE], factor[s, i]).matrix
            scaled[s, i, MINOR] = scale_climate(baseline[i, MINOR], factor[s, i]).matrix
            scaled[s, i, REPAIR] = baseline[i, REPAIR]
            scaled[s, i, REPLACE] = baseline[i, REPLACE]

    matrices = TransitionMatrices(
        states=states,
        actions=actions,
        scenarios=scenarios,
        components=components,
        scenario_names=case.scenarios,
        baseline=baseline,
        scaled=scaled,
    )
    factors = ScenarioFactors(
        scenarios=scenarios,
        components=components,
        names=case.scenarios,
        factor=factor,
        target=target,
        bound=bound,
        bound_kind=tuple(bound_kind),
        binding=binding,
    )
    comfort = ComfortScores(
        components=components,
        states=states,
        value=params.comfort_value,
        critical=params.comfort_critical,
        floor_value=params.comfort_floor,
    )

    service_life = np.zeros((scenarios, components))
    reduction = np.zeros((scenarios, components))
    for s in range(scenarios):
        for i in range(components):
            service_life[s, i] = expected_service_life(
                scaled[s, i, NONE], case.period_years
            )
            reduction[s, i] = 1.0 - service_life[s, i] / fits[i].life_years
    reduction[np.abs(reduction) < 1e-12] = 0.0

    report = ProjectionReport(
        scenario_names=case.scenarios,
        labels=params.labels,
        component_class=params.component_class,
        published_life=np.array([f.life_years for f in fits]),
        service_life=service_life,
        reduction=reduction,
        cdf_error=np.array([f.cdf_error for f in fits]),
        exit_probability=np.array([f.exit_probability for f in fits]),
        boundaries=np.array([f.boundaries for f in fits]),
        weibull_scale=np.array([f.scale for f in fits]),
        mean_life_residual=np.array(
            [f.mean_life / f.life_years - 1.0 for f in fits]
        ),
        failure_vector=params.failure_probability,
        comfort_vector=params.comfort_value,
    )
    return Projection(matrices=matrices, factors=factors, comfort=comfort, report=report)
