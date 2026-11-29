"""Layer 4 figures: ranking, trade-off, schedule and the one-page dashboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from ..data.case import Case  # noqa: E402

ACTION_COLOURS = ("#e6e6e6", "#9ecae1", "#4292c6", "#08519c")


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _schedule_axis(axis, case: Case, decision: np.ndarray, *, with_colourbar: bool) -> None:
    image = axis.imshow(
        np.asarray(decision, dtype=float),
        aspect="auto",
        cmap=matplotlib.colors.ListedColormap(ACTION_COLOURS),
        vmin=-0.5,
        vmax=len(ACTION_COLOURS) - 0.5,
        interpolation="nearest",
    )
    axis.set_yticks(range(len(case.components)))
    axis.set_yticklabels(case.component_names)
    ticks = list(range(0, decision.shape[1], max(1, decision.shape[1] // 8)))
    axis.set_xticks(ticks)
    axis.set_xticklabels([str(tick + 1) for tick in ticks])
    axis.set_xlabel("quarter")
    if with_colourbar:
        colourbar = axis.figure.colorbar(image, ax=axis, ticks=list(range(len(case.actions))))
        colourbar.ax.set_yticklabels(case.actions)


def ranking_figure(ranking) -> plt.Figure:
    """Horizontal bars of expected failure probability, highest first."""
    names = [entry.name for entry in reversed(ranking)]
    means = [entry.mean_failure for entry in reversed(ranking)]
    peaks = [entry.peak_failure for entry in reversed(ranking)]
    figure, axis = plt.subplots(figsize=(7, 3.4))
    axis.barh(names, means, color="#4292c6", label="mean")
    axis.scatter(peaks, names, color="#08519c", zorder=3, label="peak")
    axis.set_xlabel("expected failure probability")
    axis.set_title("Components ranked by expected failure probability")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(axis="x", alpha=0.25)
    return figure


def tradeoff_figure(metrics: dict[str, dict[int, dict[str, float]]], scenario: int = 0) -> plt.Figure:
    """Cost against risk for the plans, carbon carried as colour."""
    figure, axis = plt.subplots(figsize=(7, 3.6))
    points = []
    for name, per_scenario in metrics.items():
        values = per_scenario[scenario]
        points.append((values["cost"], values["risk"], values["carbon"], name))
    carbons = [point[2] for point in points]
    scatter = axis.scatter(
        [point[0] for point in points],
        [point[1] for point in points],
        c=carbons,
        cmap="viridis",
        s=90,
        edgecolor="black",
        linewidth=0.6,
    )
    for cost, risk, _, name in points:
        axis.annotate(name, (cost, risk), textcoords="offset points", xytext=(6, 6), fontsize=8)
    axis.set_xlabel("discounted cost, naira")
    axis.set_ylabel("space-weighted failure risk")
    axis.set_title("Plan trade-off (colour: carbon)")
    axis.grid(alpha=0.25)
    colourbar = figure.colorbar(scatter, ax=axis)
    colourbar.set_label("carbon, kgCO2e")
    return figure


def schedule_figure(case: Case, decision: np.ndarray) -> plt.Figure:
    """The intervention schedule as a component-by-quarter heat map."""
    figure, axis = plt.subplots(figsize=(11, 3.6))
    _schedule_axis(axis, case, decision, with_colourbar=True)
    axis.set_title("Intervention schedule")
    return figure


def regret_figure(regrets: list[dict[str, object]], case: Case, objective: str = "cost") -> plt.Figure:
    """Normalised regret of each plan under each scenario."""
    plans = sorted({str(row["plan"]) for row in regrets})
    scenarios = case.scenarios
    grid = np.zeros((len(plans), len(scenarios)))
    for row in regrets:
        if row["objective"] != objective:
            continue
        grid[plans.index(str(row["plan"])), int(row["scenario"])] = float(row["regret"])
    figure, axis = plt.subplots(figsize=(6, 3.2))
    image = axis.imshow(grid, cmap="Reds", vmin=0.0, vmax=max(1.0, float(grid.max())))
    axis.set_xticks(range(len(scenarios)))
    axis.set_xticklabels(scenarios)
    axis.set_yticks(range(len(plans)))
    axis.set_yticklabels(plans)
    axis.set_xlabel("scenario evaluated under")
    axis.set_title(f"Normalised {objective} regret")
    for i in range(len(plans)):
        for j in range(len(scenarios)):
            axis.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8)
    figure.colorbar(image, ax=axis)
    return figure


def dashboard_figure(
    case: Case,
    ranking,
    plans: dict[str, np.ndarray],
    metrics: dict[str, dict[int, dict[str, float]]],
    regrets: list[dict[str, object]],
    recommended: np.ndarray,
    path: Path,
) -> Path:
    """The single-page dashboard, and the individual figures beside it."""
    directory = path.parent
    _save(ranking_figure(ranking), directory / "ranking.png")
    _save(tradeoff_figure(metrics), directory / "tradeoff.png")
    _save(schedule_figure(case, recommended), directory / "schedule.png")

    figure = plt.figure(figsize=(17, 10))
    grid = GridSpec(2, 2, figure=figure, hspace=0.35, wspace=0.25)

    axis = figure.add_subplot(grid[0, 0])
    names = [entry.name for entry in reversed(ranking)]
    axis.barh(names, [entry.mean_failure for entry in reversed(ranking)], color="#4292c6")
    axis.scatter([entry.peak_failure for entry in reversed(ranking)], names, color="#08519c", zorder=3)
    axis.set_xlabel("expected failure probability")
    axis.set_title("Components ranked by expected failure probability")
    axis.grid(axis="x", alpha=0.25)

    axis = figure.add_subplot(grid[0, 1])
    points = [
        (per_scenario[0]["cost"], per_scenario[0]["risk"], per_scenario[0]["carbon"], name)
        for name, per_scenario in metrics.items()
    ]
    scatter = axis.scatter(
        [point[0] for point in points],
        [point[1] for point in points],
        c=[point[2] for point in points],
        cmap="viridis",
        s=90,
        edgecolor="black",
        linewidth=0.6,
    )
    for cost, risk, _, name in points:
        axis.annotate(name, (cost, risk), textcoords="offset points", xytext=(6, 6), fontsize=8)
    axis.set_xlabel("discounted cost, naira")
    axis.set_ylabel("failure risk")
    axis.set_title("Plan trade-off (colour: carbon)")
    axis.grid(alpha=0.25)
    figure.colorbar(scatter, ax=axis, label="kgCO2e")

    axis = figure.add_subplot(grid[1, 0])
    _schedule_axis(axis, case, recommended, with_colourbar=True)
    axis.set_title("Intervention schedule of the recommended plan")

    axis = figure.add_subplot(grid[1, 1])
    regret_plans = sorted({str(row["plan"]) for row in regrets})
    regret_grid = np.zeros((len(regret_plans), len(case.scenarios)))
    for row in regrets:
        if row["objective"] != "cost":
            continue
        regret_grid[regret_plans.index(str(row["plan"])), int(row["scenario"])] = float(row["regret"])
    image = axis.imshow(regret_grid, cmap="Reds", vmin=0.0, vmax=max(1.0, float(regret_grid.max())))
    axis.set_xticks(range(len(case.scenarios)))
    axis.set_xticklabels(case.scenarios)
    axis.set_yticks(range(len(regret_plans)))
    axis.set_yticklabels(regret_plans)
    axis.set_xlabel("scenario evaluated under")
    axis.set_title("Normalised cost regret")
    for i in range(len(regret_plans)):
        for j in range(len(case.scenarios)):
            axis.text(j, i, f"{regret_grid[i, j]:.2f}", ha="center", va="center", fontsize=9)
    figure.colorbar(image, ax=axis)

    figure.suptitle(
        f"Maintenance decision support — {len(case.components)} components, "
        f"{case.periods} quarters, {len(case.scenarios)} scenarios",
        fontsize=14,
    )
    return _save(figure, path)
