"""The Chapter 4 report built from a stored short study."""

from __future__ import annotations

from smart_building_optimization.data.case import default_case
from smart_building_optimization.report.study import StudyReport, sensitivity_table
from smart_building_optimization.solve.horizon import Settings
from smart_building_optimization.solve.sensitivity import Variation, run_variation


def test_the_report_covers_every_plan_and_writes_the_figures(tmp_path):
    case = default_case().with_changes(periods=4)
    settings = Settings(n_cost=2, n_risk=3, gap=1e-2, robust_gap=1e-2)
    result = run_variation(Variation("base", "base", "-", case), settings)
    report = StudyReport(result)
    assert set(report.plans) == {"Robust", "Nearest", "B1", "B2", "B3"}
    assert report.plans["Nearest"].breaches.violating == 0
    text = report.tables()
    for heading in ("Fronts", "Anchors", "B1 by threshold", "Schedule, Robust"):
        assert f"## {heading}" in text
    assert all(path.stat().st_size > 0 for path in report.figures(tmp_path))
    assert "| base | - |" in sensitivity_table(result, [(None, result)])
