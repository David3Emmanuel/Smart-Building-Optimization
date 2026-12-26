"""Smoke test for the consolidated study workflow."""

from __future__ import annotations

from smart_building_optimization.data.case import default_case
from smart_building_optimization.solve.horizon import Settings
from smart_building_optimization.workflows import (
    check_workflow,
    horizon_workflow,
    study_workflow,
)


def test_the_study_run_writes_a_summary_and_plans(tmp_path, capsys):
    case = default_case()
    status = study_workflow(
        case,
        objectives=("cost",),
        block=2,
        lookahead=1,
        time_limit=30,
        gap=0.01,
        periods=6,
        directory=tmp_path,
    )
    assert status == 0
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "cost" / "plan.csv").exists()
    assert (tmp_path / "cost" / "blocks.csv").exists()
    assert (tmp_path / "cost" / "metrics.csv").exists()
    assert (tmp_path / "projection" / "baseline_matrices.csv").exists()
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Rolling plans" in summary
    assert "cost" in summary
    printed = capsys.readouterr().out
    assert "Rolling horizon" in printed


def test_the_check_run_writes_the_comparison(tmp_path, capsys):
    status = check_workflow(
        default_case(),
        scenario="reference",
        periods=2,
        block=20,
        lookahead=8,
        grid_cost=2,
        grid_risk=2,
        time_limit=30,
        gap=0.01,
        threshold=0.5,
        directory=tmp_path,
    )
    assert status == 0
    for name in ("checks.md", "baselines.csv", "plans.csv", "fronts.csv"):
        assert (tmp_path / name).exists()
    report = (tmp_path / "checks.md").read_text(encoding="utf-8")
    assert "Risk-carbon rank correlation" in report
    assert report in capsys.readouterr().out


def test_the_horizon_run_writes_the_results(tmp_path):
    settings = Settings(n_cost=2, n_risk=2, gap=1e-2, robust_gap=1e-2)
    case = default_case().with_changes(periods=4)
    assert horizon_workflow(case, settings, tmp_path) == 0
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "Climate effect under one rule" in text
    assert (tmp_path / "dashboard.png").exists()
