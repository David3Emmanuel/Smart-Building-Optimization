"""Layer 4: the decision-support tables derived from the plans.

The fourth layer turns plans into the four outputs of Section 3.8: components
ranked by expected failure probability, the trade-off between the plans, the
intervention schedule, and a cross-scenario regret table. The figures live in
:mod:`smart_building_optimization.report.plots`; this module builds the tables
and the written summary that go beside them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.case import Case
from ..data.items import Inventory, Projection
from ..solve.selection import simulate
from .csvio import write_csv


@dataclass(frozen=True)
class ComponentRank:
    name: str
    mean_failure: float
    peak_failure: float
    current_score: float
    interventions: int


def condition_score(states: int) -> np.ndarray:
    return np.array([(states - 1 - k) / (states - 1) for k in range(states)])


def component_ranking(
    inventory: Inventory,
    projection: Projection,
    decision: np.ndarray,
    scenario: int = 0,
) -> list[ComponentRank]:
    """Components ranked by mean expected failure probability under the plan."""
    simulation = simulate(inventory, projection, decision)
    params = inventory.parameters
    phi = params.failure_probability
    score = condition_score(params.states)
    initial = inventory.initial_state.probability
    ranked: list[ComponentRank] = []
    for i, name in enumerate(params.labels):
        mass = simulation.distribution[scenario, 1:, i]
        failure = mass @ phi[i]
        ranked.append(
            ComponentRank(
                name=name,
                mean_failure=float(np.mean(failure)),
                peak_failure=float(np.max(failure)),
                current_score=float(initial[i] @ score),
                interventions=int(np.count_nonzero(decision[i])),
            )
        )
    return sorted(ranked, key=lambda entry: entry.mean_failure, reverse=True)


def scenario_metrics(
    inventory: Inventory,
    projection: Projection,
    decision: np.ndarray,
) -> dict[int, dict[str, float]]:
    """The objective values and breaches of one plan under every scenario."""
    simulation = simulate(inventory, projection, decision)
    metrics: dict[int, dict[str, float]] = {}
    for s in range(projection.matrices.scenarios):
        metrics[s] = {
            "cost": simulation.cost,
            "risk": float(simulation.risk[s]),
            "carbon": float(simulation.carbon[s]),
            "failure_cost": float(simulation.failure_cost[s]),
            "condition_shortfall": float(simulation.condition_shortfall[s]),
            "comfort_shortfall": float(simulation.comfort_shortfall[s]),
            "cap_breaches": float(simulation.cap_breaches),
            "window_breaches": float(simulation.window_breaches),
        }
    return metrics


def cross_scenario_table(
    plans: dict[str, np.ndarray],
    inventory: Inventory,
    projection: Projection,
) -> list[dict[str, object]]:
    """What each scenario would cost under the plan chosen for another."""
    rows: list[dict[str, object]] = []
    for name, decision in plans.items():
        metrics = scenario_metrics(inventory, projection, decision)
        for s, values in metrics.items():
            rows.append({"plan": name, "scenario": s, **values})
    return rows


def regret_table(
    plans: dict[str, np.ndarray],
    inventory: Inventory,
    projection: Projection,
) -> list[dict[str, object]]:
    """Normalised regret of every plan under every scenario.

    Without the epsilon front's ideal and nadir, the range is taken across the
    plans compared: the best and worst value each objective reaches among them
    under that scenario. The number therefore reads "how far this plan sits from
    the best of the plans on offer", not from a certified ideal.
    """
    table = cross_scenario_table(plans, inventory, projection)
    rows: list[dict[str, object]] = []
    for scenario in {row["scenario"] for row in table}:
        for objective in ("cost", "risk", "carbon"):
            values = [
                (row["plan"], float(row[objective]))
                for row in table
                if row["scenario"] == scenario
            ]
            best = min(value for _, value in values)
            worst = max(value for _, value in values)
            span = worst - best
            for plan, value in values:
                rows.append(
                    {
                        "scenario": scenario,
                        "objective": objective,
                        "plan": plan,
                        "value": value,
                        "regret": 0.0 if span <= 1e-12 else (value - best) / span,
                    }
                )
    return rows


def schedule_counts(case: Case, decision: np.ndarray) -> list[dict[str, object]]:
    """How many of each action each component receives under the plan."""
    rows: list[dict[str, object]] = []
    for i, name in enumerate(case.component_names):
        counts = {
            action: int(np.count_nonzero(decision[i] == index))
            for index, action in enumerate(case.actions)
        }
        rows.append({"component": name, **counts})
    return rows


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def write_decision_support(
    case: Case,
    inventory: Inventory,
    projection: Projection,
    plans: dict[str, np.ndarray],
    directory: Path,
) -> list[Path]:
    """Write the ranking, the schedule, the regret table and the dashboard."""
    from .plots import dashboard_figure  # local import keeps matplotlib off the data path

    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    recommended = next(iter(plans))
    ranking = component_ranking(inventory, projection, plans[recommended])
    metrics = {name: scenario_metrics(inventory, projection, decision) for name, decision in plans.items()}
    cross = cross_scenario_table(plans, inventory, projection)
    regrets = regret_table(plans, inventory, projection)
    counts = schedule_counts(case, plans[recommended])

    ranking_path = directory / "ranking.csv"
    write_csv(
        ranking_path,
        ["component", "mean_failure", "peak_failure", "current_score", "interventions"],
        [
            [entry.name, f"{entry.mean_failure:.8f}", f"{entry.peak_failure:.8f}",
             f"{entry.current_score:.6f}", entry.interventions]
            for entry in ranking
        ],
    )
    written.append(ranking_path)

    metrics_path = directory / "scenario_metrics.csv"
    write_csv(
        metrics_path,
        ["plan", "scenario", "cost", "risk", "carbon", "failure_cost",
         "condition_shortfall", "comfort_shortfall", "cap_breaches", "window_breaches"],
        [
            [name, case.scenarios[s], f"{values['cost']:.6f}", f"{values['risk']:.10f}",
             f"{values['carbon']:.6f}", f"{values['failure_cost']:.6f}",
             f"{values['condition_shortfall']:.8f}", f"{values['comfort_shortfall']:.8f}",
             int(values["cap_breaches"]), int(values["window_breaches"])]
            for name, per_scenario in metrics.items()
            for s, values in per_scenario.items()
        ],
    )
    written.append(metrics_path)

    regret_path = directory / "regret.csv"
    write_csv(
        regret_path,
        ["scenario", "objective", "plan", "value", "regret"],
        [
            [case.scenarios[int(row["scenario"])], row["objective"], row["plan"],
             f"{row['value']:.6f}", f"{row['regret']:.8f}"]
            for row in regrets
        ],
    )
    written.append(regret_path)

    schedule_path = directory / "schedule.csv"
    write_csv(
        schedule_path,
        ["component", "period", "action"],
        [
            [case.component_names[i], t + 1, case.actions[action]]
            for i, row in enumerate(plans[recommended])
            for t, action in enumerate(row)
        ],
    )
    written.append(schedule_path)

    dashboard_path = directory / "dashboard.png"
    dashboard_figure(
        case,
        ranking,
        plans,
        metrics,
        regrets,
        plans[recommended],
        dashboard_path,
    )
    written.append(dashboard_path)

    summary = [
        "# Decision support",
        "",
        f"Recommended plan: `{recommended}` (the rolling plan for that objective).",
        "",
        "## Components ranked by expected failure probability",
        "",
        _table(
            ["component", "mean failure", "peak failure", "current score", "interventions"],
            [
                [entry.name, f"{entry.mean_failure:.4f}", f"{entry.peak_failure:.4f}",
                 f"{entry.current_score:.3f}", entry.interventions]
                for entry in ranking
            ],
        ),
        "",
        "## Plans under each scenario",
        "",
        _table(
            ["plan", "scenario", "cost", "risk", "carbon", "failure cost"],
            [
                [name, case.scenarios[s], f"{values['cost']:,.0f}", f"{values['risk']:.3f}",
                 f"{values['carbon']:,.0f}", f"{values['failure_cost']:,.0f}"]
                for name, per_scenario in metrics.items()
                for s, values in per_scenario.items()
            ],
        ),
        "",
        "## Cross-scenario regret (normalised across the plans compared)",
        "",
        _table(
            ["scenario", "objective", "plan", "value", "regret"],
            [
                [case.scenarios[int(row["scenario"])], row["objective"], row["plan"],
                 f"{row['value']:,.3f}", f"{row['regret']:.3f}"]
                for row in regrets
            ],
        ),
        "",
        "## Schedule, interventions per component",
        "",
        _table(
            ["component", *case.actions],
            [[row["component"], *[row[action] for action in case.actions]] for row in counts],
        ),
        "",
        "Figures: `dashboard.png`, `ranking.png`, `tradeoff.png`, `schedule.png`.",
    ]
    summary_path = directory / "decision-support.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    written.append(summary_path)
    return written
