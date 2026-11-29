"""Tests for Layer 4: ranking, cross-scenario tables and the written pack."""

from __future__ import annotations

import numpy as np
import pytest

from smart_building_optimization.data.case import default_case
from smart_building_optimization.model.layers import assemble_inventory, build_projection
from smart_building_optimization.report.decision import (
    component_ranking,
    cross_scenario_table,
    regret_table,
    schedule_counts,
    write_decision_support,
)


@pytest.fixture(scope="module")
def built():
    case = default_case().with_changes(periods=6)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    return case, inventory, projection


def plans(inventory):
    components, periods = inventory.parameters.components, inventory.parameters.periods
    return {
        "none": np.zeros((components, periods), dtype=int),
        "repair": np.full((components, periods), 2, dtype=int),
        "replace": np.full((components, periods), 3, dtype=int),
    }


def test_ranking_is_sorted_and_bounded(built):
    case, inventory, projection = built
    ranking = component_ranking(inventory, projection, plans(inventory)["none"])
    assert len(ranking) == len(case.components)
    assert [entry.name for entry in ranking] == [
        entry.name for entry in sorted(ranking, key=lambda e: e.mean_failure, reverse=True)
    ]
    for entry in ranking:
        assert 0.0 <= entry.mean_failure <= 1.0
        assert entry.mean_failure <= entry.peak_failure + 1e-12
        assert entry.interventions == 0


def test_cross_scenario_table_covers_every_plan_and_scenario(built):
    case, inventory, projection = built
    table = cross_scenario_table(plans(inventory), inventory, projection)
    assert len(table) == 3 * len(case.scenarios)
    assert {(row["plan"], row["scenario"]) for row in table} == {
        (name, scenario)
        for name in plans(inventory)
        for scenario in range(len(case.scenarios))
    }


def test_regret_is_normalised_between_zero_and_one(built):
    case, inventory, projection = built
    rows = regret_table(plans(inventory), inventory, projection)
    assert len(rows) == 3 * len(case.scenarios) * 3
    for row in rows:
        assert 0.0 <= float(row["regret"]) <= 1.0 + 1e-12


def test_schedule_counts_add_up(built):
    case, inventory, _ = built
    decision = plans(inventory)["repair"]
    counts = schedule_counts(case, decision)
    for row in counts:
        assert sum(row[action] for action in case.actions) == case.periods


def test_decision_support_writes_tables_and_figures(built, tmp_path):
    case, inventory, projection = built
    chosen = plans(inventory)
    paths = write_decision_support(case, inventory, projection, chosen, tmp_path)
    names = {path.name for path in paths}
    assert {"ranking.csv", "scenario_metrics.csv", "regret.csv", "schedule.csv",
            "decision-support.md", "dashboard.png"} <= names
    assert (tmp_path / "ranking.png").exists()
    assert (tmp_path / "tradeoff.png").exists()
    assert (tmp_path / "schedule.png").exists()
    assert (tmp_path / "dashboard.png").stat().st_size > 10_000
    summary = (tmp_path / "decision-support.md").read_text(encoding="utf-8")
    assert "Components ranked by expected failure probability" in summary
    assert "Cross-scenario regret" in summary
