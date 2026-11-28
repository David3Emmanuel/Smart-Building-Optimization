"""Smoke test for the consolidated study workflow."""

from __future__ import annotations

from smart_building_optimization.data.case import default_case
from smart_building_optimization.workflows import study_workflow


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
