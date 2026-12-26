"""The sensitivity sweep of Section 3.7.4 on short horizons."""

from __future__ import annotations

from smart_building_optimization.data.case import default_case
from smart_building_optimization.solve.horizon import Settings
from smart_building_optimization.solve.sensitivity import (
    Variation,
    run_stored,
    variations,
)

QUICK = Settings(n_cost=2, n_risk=2, gap=1e-2, robust_gap=1e-2)


def test_the_sweep_covers_table_3_5():
    sweep = variations(default_case())
    assert {v.parameter for v in sweep} >= {
        "budget", "labour", "material", "zone cap", "condition floor",
        "discount factor", "access windows", "climate factors", "comfort values",
        "comfort floor", "risk and carbon",
    }
    names = [v.name for v in sweep]
    assert len(set(names)) == len(names)
    for v in sweep:
        assert v.case != default_case() or v.discount_all


def test_a_stored_variation_is_not_solved_again(tmp_path):
    case = default_case().with_changes(periods=3)
    variation = Variation("short", "budget", "base", case)
    first = run_stored(variation, QUICK, tmp_path, ablate=False)
    assert first.failure is None
    again = run_stored(variation, QUICK, tmp_path, ablate=False)
    assert again.seconds == first.seconds


def test_an_infeasible_variation_is_a_result(tmp_path):
    case = default_case().with_changes(periods=3, comfort_floor=0.99)
    result = run_stored(Variation("no", "comfort floor", "0.99", case), QUICK, tmp_path)
    assert result.study is None
    assert "infeasible" in result.failure
