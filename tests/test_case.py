"""Tests for the case: provenance, caps and the operation of the building."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import TAG_KINDS, default_case
from smart_building_optimization.model.layers import assemble_inventory


@pytest.fixture(scope="module")
def case():
    return default_case()


def test_the_case_has_the_six_components_and_the_chapter_4_horizon(case):
    assert case.component_names == (
        "roof",
        "facade",
        "windows",
        "hvac",
        "electrical",
        "plumbing",
    )
    assert case.states == 4
    assert case.periods == 100
    assert case.period_years == 0.25
    assert case.periods * case.period_years == 25.0
    assert case.scenarios == ("reference", "moderate", "high")


def test_initial_states_are_distributions(case):
    for component in case.components:
        assert sum(component.initial_state) == pytest.approx(1.0)
        assert all(p >= 0.0 for p in component.initial_state)
        assert len(component.initial_state) == case.states


def test_the_observed_state_does_not_breach_the_failure_cap(case):
    phi = np.array(case.failure_probability)
    for component in case.components:
        state = np.array(component.initial_state)
        assert float(state @ phi) <= case.failure_cap + 1e-12


def test_every_parameter_carries_a_valid_tag(case):
    names = case.component_names
    required = [f"{name}.{field}" for name in names for field in _component_fields()] + [
        "states", "periods", "period_years", "actions", "materials", "scenarios",
        "zone_weights", "failure_probability", "comfort_values", "climate_factors",
        "material_caps", "minor_deterioration_factor", "discount_factor",
        "condition_floor", "failure_cap", "comfort_floor", "quarterly_budget",
        "quarterly_labour_cap", "zone_cap", "grid_factor",
    ]
    assert set(case.tags) == set(required)
    for key, tag in case.tags.items():
        assert tag.kind in TAG_KINDS, key
        assert tag.source.strip(), key


def _component_fields() -> tuple[str, ...]:
    from smart_building_optimization.data.case import _COMPONENT_FIELDS

    return _COMPONENT_FIELDS


def test_untagged_parameters_are_rejected(case):
    tags = {key: value for key, value in case.tags.items() if key != "roof.life_years"}
    with pytest.raises(ValueError, match="untagged"):
        case.with_changes(tags=tags)


def test_caps_admit_the_largest_single_intervention(case):
    largest_cost = max(c.replacement_cost for c in case.components)
    largest_hours = max(c.replacement_hours for c in case.components)
    assert case.quarterly_budget >= largest_cost
    assert case.quarterly_labour_cap >= largest_hours
    for material, cap in case.material_caps.items():
        largest = max(
            (c.replacement_quantity for c in case.components if c.material == material),
            default=0.0,
        )
        assert cap >= largest


def test_a_budget_below_the_largest_action_is_rejected(case):
    with pytest.raises(ValueError, match="below the largest"):
        case.with_changes(quarterly_budget=1_000_000.0)


def test_windows_block_exactly_the_stated_quarters(case):
    inventory = assemble_inventory(case)
    allowed = inventory.parameters.allowed
    names = case.component_names
    roof = names.index("roof")
    hvac = names.index("hvac")
    electrical = names.index("electrical")

    # period 0 is Q1: roof replacement is admissible, Q2 is not.
    assert allowed[roof, 3, 0]
    assert not allowed[roof, 3, 1]
    assert not allowed[roof, 3, 2]
    assert allowed[roof, 3, 3]
    # HVAC plant replacement needs the long vacation (Q3), but a major repair is
    # a unit-level service and is admissible in any quarter.
    assert not allowed[hvac, 3, 0]
    assert allowed[hvac, 3, 2]
    assert allowed[hvac, 2, 0]
    # Windows and HVAC can be repaired in any quarter; roof and facade work waits
    # for the dry season.
    assert allowed[[2, 3], 2, 1].all()
    assert not allowed[[0, 1], 2, 1].any()
    # Electrical work is unrestricted.
    assert allowed[electrical, 3].all()
    # Minor maintenance is never blocked.
    assert allowed[:, 1, :].all()


def test_electrical_and_plumbing_carry_no_climate_factor(case):
    for name in ("electrical", "plumbing"):
        assert case.climate_factors[name] == {
            "reference": 1.0,
            "moderate": 1.0,
            "high": 1.0,
        }


def test_every_component_class_has_factors_for_every_scenario(case):
    for component in case.components:
        factors = case.climate_factors[component.component_class]
        assert set(factors) == set(case.scenarios)
        assert all(value >= 1.0 for value in factors.values())


def test_consequence_weights_follow_their_zone(case):
    for component in case.components:
        assert component.consequence_weight == pytest.approx(case.zone_weights[component.zone])


def test_a_missing_material_cap_is_rejected(case):
    with pytest.raises(ValueError, match="material cap"):
        case.with_changes(material_caps={"fabric": 1_500.0, "cable": 5_000.0, "pipe": 2_800.0})

