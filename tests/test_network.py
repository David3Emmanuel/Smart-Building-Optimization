"""The network programme against the original programme and the simulation."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import HVAC, ROOF, WINDOWS, default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.solve.baselines import B2_WEIGHTS
from smart_building_optimization.solve.network import Limit, NetworkProgramme
from smart_building_optimization.solve.selection import (
    SLACK_PENALTY,
    Programme,
    SolveOptions,
    Weights,
    anchors,
    minimax_plan,
    simulate,
)

EXACT = SolveOptions(gap_rel=1e-6)


def build(periods, **changes):
    inventory = assemble_inventory(default_case().with_changes(periods=periods, **changes))
    case = default_case().with_changes(periods=periods, **changes)
    return inventory, build_projection(inventory, case)


@pytest.fixture(scope="module")
def instance():
    return build(4)


@pytest.mark.parametrize("weights", [Weights(), B2_WEIGHTS])
@pytest.mark.parametrize("scenario", [0, 2])
def test_each_objective_matches_the_original_programme(instance, weights, scenario):
    inventory, projection = instance
    original = Programme(inventory, projection, scenarios=(scenario,), weights=weights)
    network = NetworkProgramme(inventory, projection, scenarios=(scenario,), weights=weights)
    for name, expression in (
        ("cost", original.cost), (("carbon", scenario), original.carbon[scenario]),
    ):
        original.set_objective(expression)
        expected = original.solve(EXACT).objective
        outcome = network.solve({name: 1.0}, gap=1e-6)
        assert outcome.status == "optimal"
        assert outcome.value == pytest.approx(expected, rel=1e-5)
        assert outcome.bound <= outcome.value * (1 + 1e-9)


def test_an_epsilon_cell_matches_the_original_programme(instance):
    inventory, projection = instance
    original = Programme(inventory, projection, scenarios=(0,), envelope=True)
    original.bound_cost(2.2e8)
    original.bound_risk(0, 0.25)
    original.set_objective(original.carbon[0])
    outcome = NetworkProgramme(inventory, projection, scenarios=(0,)).solve(
        {("carbon", 0): 1.0},
        limits=(Limit({"cost": 1.0}, 2.2e8), Limit({("risk", 0): 1.0}, 0.25)),
        gap=1e-6,
    )
    assert outcome.value == pytest.approx(original.solve(EXACT).objective, rel=1e-5)
    assert outcome.simulation.cost <= 2.2e8 * (1 + 1e-6)
    assert outcome.simulation.risk[0] <= 0.25 + 1e-6


def test_evaluation_matches_the_simulation():
    inventory, projection = build(30)
    network = NetworkProgramme(
        inventory, projection, scenarios=(0, 2),
        weights=Weights(failure_cap=False, condition_floor=False, comfort=False),
    )
    decision = np.random.default_rng(1).choice(4, size=(6, 30), p=[0.6, 0.25, 0.1, 0.05])
    simulation = simulate(inventory, projection, decision)
    values = network.evaluate(decision)
    assert values["cost"] == pytest.approx(simulation.cost)
    for s in (0, 2):
        assert values["risk", s] == pytest.approx(simulation.risk[s])
        assert values["carbon", s] == pytest.approx(simulation.carbon[s])


def test_an_unreachable_limit_is_proven_infeasible(instance):
    inventory, projection = instance
    network = NetworkProgramme(inventory, projection, scenarios=(0,))
    outcome = network.solve({"cost": 1.0}, limits=(Limit({("risk", 0): 1.0}, 0.01),))
    assert outcome.status == "infeasible"
    assert not outcome.has_solution


def test_the_minimax_matches_the_original_programme():
    components = tuple(
        c.__class__(**{**c.__dict__, "windows": {}}) for c in (ROOF, WINDOWS, HVAC)
    )
    inventory, projection = build(2, components=components)
    ideal = anchors(inventory, projection, (1, 2), options=EXACT)
    nadir = {key: 1.5 * value + 0.01 for key, value in ideal.items()}
    expected = minimax_plan(inventory, projection, ideal, nadir, (1, 2), options=EXACT)
    limits = tuple(
        Limit(
            {name if name == "cost" else (name, s): 1.0},
            ideal[s, name],
            nadir[s, name] - ideal[s, name],
        )
        for s, name in ideal
    )
    network = NetworkProgramme(inventory, projection, scenarios=(1, 2), floor_mode="soft")
    outcome = network.solve(
        {"breach": SLACK_PENALTY}, limits=limits, regret_weight=1.0, gap=1e-6
    )
    assert outcome.status == "optimal"
    # The original reports the regret alone; both minimise it plus the penalty.
    penalty = SLACK_PENALTY * network.evaluate(expected.decision)["breach"]
    assert outcome.value == pytest.approx(expected.z + penalty, abs=1e-5)


def test_a_ten_year_horizon_is_proven():
    inventory, projection = build(40)
    outcome = NetworkProgramme(inventory, projection, scenarios=(0,)).solve({"cost": 1.0})
    assert outcome.status == "optimal"
    assert outcome.simulation.window_breaches == 0
    assert outcome.simulation.condition_shortfall[0] <= 1e-9
    assert np.all(outcome.simulation.labour_used <= inventory.parameters.labour_cap)
