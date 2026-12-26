"""The Chapter 4 tables and figures, built from a stored study.

Every number in the results chapter comes from ``results.md`` as written here,
so the chapter can be checked against one file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..model.layers import assemble_inventory, build_projection  # noqa: E402
from ..solve.baselines import risk_carbon_correlation, score_plan  # noqa: E402
from ..solve.horizon import regrets  # noqa: E402
from ..solve.selection import OBJECTIVES  # noqa: E402
from ..solve.sensitivity import StudyResult  # noqa: E402
from .decision import _table, component_ranking  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
ACCENT = "#eb6834"
CARBON = LinearSegmentedColormap.from_list("carbon", ["#cde2fb", "#3987e5", "#0d366b"])
ACTIONS = ("#efeeea", "#b7d3f6", "#3987e5", "#0d366b")
LABELS = {
    "roof": "Roof", "facade": "Façade", "windows": "Windows",
    "hvac": "HVAC plant", "electrical": "Electrical", "plumbing": "Plumbing",
}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
})


def _million(value: float) -> str:
    return f"{value / 1e6:,.1f}"


def _tonnes(value: float) -> str:
    return f"{value / 1e3:,.0f}"


def _percent(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}%"


class StudyReport:
    """The plans of one stored study, scored once and written out."""

    def __init__(self, result: StudyResult) -> None:
        if result.study is None:
            raise ValueError(f"the study has no plans: {result.failure}")
        self.result, self.study, self.case = result, result.study, result.case
        self.inventory = assemble_inventory(self.case)
        self.projection = build_projection(self.inventory, self.case)
        reference = self.study.fronts[0]
        decisions = {
            "Robust": self.study.robust.decision,
            "Nearest": self.study.nearest.decision,
            "B1": result.reactive[0.5],
            "B2": None,
            "B3": reference.cheapest.decision,
        }
        if result.ablated is not None:
            from ..solve.selection import minimum_distance_plan

            decisions["B2"] = minimum_distance_plan(result.ablated).decision
        self.plans = {
            name: score_plan(self.inventory, self.projection, name, decision, 0)
            for name, decision in decisions.items()
            if decision is not None
        }

    # -- tables -----------------------------------------------------------
    def tables(self) -> str:
        study, scenarios = self.study, self.case.scenarios
        parts = [f"# Study results, {self.case.periods} quarters\n"]

        report = self.projection.report
        rows = [
            [LABELS[name], f"{report.published_life[i]:.0f}",
             *(f"{report.service_life[s, i]:.1f}" for s in (1, 2)),
             _percent(report.reduction[2, i], 1), f"{report.cdf_error[i]:.2f}"]
            for i, name in enumerate(self.case.component_names)
        ]
        parts.append("## Service life\n\n" + _table(
            ["component", "life, years", "moderate", "high", "loss, high", "curve error"], rows))

        rows = []
        fronts = [(scenarios[s], front) for s, front in study.fronts.items()]
        if self.result.ablated is not None:
            fronts.append(("B2, reference", self.result.ablated))
        for name, front in fronts:
            ideal, nadir = front.ideal(), front.nadir()
            correlation = risk_carbon_correlation(front).coefficient
            rows.append([
                name, len(front.plans), front.solves, front.infeasible, front.unresolved,
                front.unproven, _percent(front.worst_gap),
                f"{_million(ideal['cost'])} to {_million(nadir['cost'])}",
                f"{ideal['risk']:.2f} to {nadir['risk']:.2f}",
                f"{_tonnes(ideal['carbon'])} to {_tonnes(nadir['carbon'])}",
                "-" if correlation is None else f"{correlation:.3f}",
            ])
        parts.append("## Fronts\n\n" + _table(
            ["front", "plans", "solves", "infeasible cells", "no plan in time",
             "above gap", "largest gap", "cost, M", "risk", "carbon, t", "rank corr."], rows))

        rows = [
            [index, _million(plan.cost), f"{plan.risk:.2f}", _tonnes(plan.carbon),
             int(np.count_nonzero(plan.decision == 1)), int(np.count_nonzero(plan.decision == 2)),
             int(np.count_nonzero(plan.decision == 3))]
            for index, plan in enumerate(study.fronts[0].plans, start=1)
        ]
        parts.append("## Reference front\n\n" + _table(
            ["plan", "cost, M", "risk", "carbon, t", "minor", "repair", "replace"], rows))

        rows = []
        for name, plan in self.plans.items():
            simulation, counts = plan.simulation, plan.breaches.counts
            decision = plan.decision
            rows.append([
                name, _million(simulation.cost), f"{simulation.risk[0]:.2f}",
                _tonnes(simulation.carbon[0]), _million(simulation.failure_cost[0]),
                *(int(np.count_nonzero(decision == a)) for a in (1, 2, 3)),
                int(np.sum(decision != self.plans["Nearest"].decision)),
                _percent(plan.breaches.rate, 1), counts["budget"], counts["labour"],
                counts["material"], counts["window"], counts["zone"], plan.cap_breaches,
                f"{simulation.condition_shortfall[0]:.3f}",
                f"{simulation.comfort_shortfall[0]:.3f}",
            ])
        parts.append("## Plans under the reference scenario\n\n" + _table(
            ["plan", "cost, M", "risk", "carbon, t", "failure cost, M", "minor", "repair",
             "replace", "differs from nearest", "breach rate", "budget", "labour",
             "material", "window", "zone", "cap breaches", "condition short",
             "comfort short"], rows))

        rows = []
        phi = self.inventory.parameters.failure_probability
        for name in ("Robust", "Nearest", "B3"):
            simulation = self.plans[name].simulation
            for s, scenario in enumerate(scenarios):
                probability = np.einsum("tik,ik->ti", simulation.distribution[s, 1:], phi)
                over = probability > self.inventory.parameters.failure_cap + 1e-9
                values = {"cost": simulation.cost}
                for z in (1, 2):
                    values["risk", z] = simulation.risk[z]
                    values["carbon", z] = simulation.carbon[z]
                worst = "-"
                if s:
                    regret = regrets(values, study.ideal, study.nadir)
                    worst = " / ".join(f"{regret.get((s, m), 0):.3f}" for m in OBJECTIVES)
                rows.append([
                    name, scenario, _million(simulation.cost), f"{simulation.risk[s]:.2f}",
                    _tonnes(simulation.carbon[s]), worst, int(over.sum()),
                    f"{probability.max():.4f}", f"{simulation.condition_shortfall[s]:.4f}",
                    f"{simulation.comfort_shortfall[s]:.4f}",
                ])
        parts.append("## Plans under every scenario\n\n" + _table(
            ["plan", "scenario", "cost, M", "risk", "carbon, t",
             "regret cost / risk / carbon", "cap breaches", "peak probability",
             "condition short", "comfort short"], rows))

        rows = [
            [scenarios[s], name, f"{study.ideal[s, name]:,.3f}",
             f"{study.ideal_bounds[s, name]:,.3f}", f"{study.nadir[s, name]:,.3f}"]
            for s, name in study.ideal
        ]
        parts.append("## Anchors\n\n" + _table(["scenario", "objective", "ideal", "ideal, lower bound", "nadir"], rows))
        robust = study.robust
        parts.append(
            f"Robust plan: {robust.status}, value {robust.value:.4f}, bound {robust.bound:.4f}, "
            f"gap {_percent(robust.gap)}, {robust.seconds:.0f} s; largest anchor gap "
            f"{_percent(study.anchor_shift)} of the range. Differs from the nearest plan in "
            f"{int(np.sum(robust.decision != study.nearest.decision))} component-quarters.\n"
        )

        rows = [
            [rank, LABELS[entry.name], f"{entry.mean_failure:.4f}", f"{entry.peak_failure:.4f}",
             *(int(np.count_nonzero(
                 robust.decision[self.case.component_names.index(entry.name)] == a))
               for a in (1, 2, 3))]
            for rank, entry in enumerate(
                component_ranking(self.inventory, self.projection, robust.decision, 2), 1)
        ]
        parts.append("## Ranking under the robust plan, high scenario\n\n" + _table(
            ["rank", "component", "mean", "peak", "minor", "repair", "replace"], rows))

        for name in ("Robust", "Nearest", "B3"):
            rows = []
            for i, component in enumerate(self.case.component_names):
                row = self.plans[name].decision[i]
                rows.append([LABELS[component], *(
                    ", ".join(str(t + 1) for t in np.flatnonzero(row == a)) or "-"
                    for a in (2, 3))])
            parts.append(f"## Schedule, {name}\n\n" + _table(
                ["component", "repairs, quarter", "replacements, quarter"], rows))

        rows = []
        for threshold, decision in self.result.reactive.items():
            plan = score_plan(self.inventory, self.projection, "B1", decision, 0)
            rows.append([
                threshold, _million(plan.simulation.cost), f"{plan.simulation.risk[0]:.2f}",
                _tonnes(plan.simulation.carbon[0]), _million(plan.simulation.failure_cost[0]),
                plan.breaches.interventions, plan.cap_breaches,
            ])
        parts.append("## B1 by threshold\n\n" + _table(
            ["threshold", "cost, M", "risk", "carbon, t", "failure cost, M",
             "repairs", "cap breaches"], rows))
        return "\n".join(parts)

    # -- figures ----------------------------------------------------------
    def _front(self, axis):
        front = self.study.fronts[0]
        points = axis.scatter(
            [p.cost / 1e6 for p in front.plans], [p.risk for p in front.plans],
            c=[p.carbon / 1e3 for p in front.plans], cmap=CARBON, s=46,
            edgecolor="white", linewidth=1.2, zorder=3,
        )
        for name, marker, label in (
            ("Robust", "D", "Robust plan"), ("Nearest", "s", "Nearest to ideal"),
        ):
            simulation = self.plans[name].simulation
            x, y = simulation.cost / 1e6, simulation.risk[0]
            axis.scatter([x], [y], marker=marker, s=100, facecolor="none",
                         edgecolor=ACCENT, linewidth=1.8, zorder=4)
            axis.annotate(label, (x, y), textcoords="offset points",
                          ha="right" if name == "Robust" else "left",
                          xytext=(-10, -14) if name == "Robust" else (10, 6))
        axis.set_xlabel("Discounted cost, million naira")
        axis.set_ylabel("Weighted failure risk")
        axis.grid(color=GRID, linewidth=0.7)
        axis.set_axisbelow(True)
        bar = axis.figure.colorbar(points, ax=axis)
        bar.set_label("Carbon, t CO$_2$e")
        bar.outline.set_visible(False)

    def _schedule(self, axis, name, legend=True, below=False):
        decision = self.plans[name].decision
        periods = decision.shape[1]
        axis.pcolormesh(
            np.arange(periods + 1) / 4, np.arange(7), decision,
            cmap=matplotlib.colors.ListedColormap(ACTIONS), vmin=-0.5, vmax=3.5,
            edgecolor="white", linewidth=0.5,
        )
        axis.set_yticks(np.arange(6) + 0.5, [LABELS[n] for n in self.case.component_names])
        axis.invert_yaxis()
        axis.set_xlabel("Year")
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_visible(False)
        if legend:
            handles = [
                matplotlib.patches.Patch(facecolor=c, edgecolor=GRID, label=label)
                for c, label in zip(ACTIONS, ("None", "Minor", "Repair", "Replace"))
            ]
            axis.legend(
                handles=handles, ncol=4, frameon=False, fontsize=8,
                loc="upper right" if below else "lower right",
                bbox_to_anchor=(1.0, -0.12 if below else 1.0),
            )

    def _ranking(self, axis):
        entries = component_ranking(
            self.inventory, self.projection, self.study.robust.decision, 2)[::-1]
        names = [LABELS[e.name] for e in entries]
        means, peaks = [e.mean_failure for e in entries], [e.peak_failure for e in entries]
        axis.hlines(names, means, peaks, color=GRID, linewidth=2)
        axis.scatter(means, names, color="#3987e5", s=48, label="Mean", zorder=3)
        axis.scatter(peaks, names, color="#0d366b", marker="D", s=40, label="Peak", zorder=3)
        cap = self.case.failure_cap
        axis.axvline(cap, color=MUTED, linewidth=1, linestyle="--")
        axis.annotate("Cap", (cap, 0.0), textcoords="offset points", xytext=(-4, -2), ha="right")
        axis.set_xlim(0, cap * 1.1)
        axis.set_xlabel("Expected failure probability, high scenario")
        axis.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))

    def _regret(self, axis):
        names, columns = ["Robust", "Nearest", "B3"], []
        table = np.zeros((3, 6))
        for r, name in enumerate(names):
            simulation = self.plans[name].simulation
            values = {"cost": simulation.cost}
            for s in (1, 2):
                values["risk", s], values["carbon", s] = simulation.risk[s], simulation.carbon[s]
            regret = regrets(values, self.study.ideal, self.study.nadir)
            for c, key in enumerate((s, m) for s in (1, 2) for m in OBJECTIVES):
                table[r, c] = regret.get(key, 0.0)
        columns = [f"{m.capitalize()}\n{s}" for s in ("moderate", "high") for m in OBJECTIVES]
        axis.imshow(table, cmap=CARBON, vmin=0, vmax=1.3, aspect="auto")
        for r in range(3):
            for c in range(6):
                axis.text(c, r, f"{table[r, c]:.2f}", ha="center", va="center",
                          color="white" if table[r, c] > 0.55 else INK)
        axis.set_xticks(range(6), columns, fontsize=8)
        axis.set_yticks(range(3), ["Robust", "Nearest", "Cost only"])
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_visible(False)

    def figures(self, directory: Path) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        paths = []

        def save(figure, name):
            path = directory / name
            figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
            plt.close(figure)
            paths.append(path)

        figure, axis = plt.subplots(figsize=(6.3, 3.7))
        self._front(axis)
        save(figure, "front.png")
        figure, axes = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
        self._schedule(axes[0], "Robust")
        axes[0].set_title("Robust plan", loc="left")
        axes[0].set_xlabel("")
        self._schedule(axes[1], "Nearest", legend=False)
        axes[1].set_title("Plan nearest the reference ideal", loc="left")
        save(figure, "schedules.png")
        figure, axis = plt.subplots(figsize=(6.3, 2.8))
        self._ranking(axis)
        save(figure, "ranking.png")

        figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
        figure.subplots_adjust(hspace=0.42, wspace=0.28)
        self._front(axes[0, 0])
        axes[0, 0].set_title("Trade-off between the plans", loc="left")
        self._schedule(axes[0, 1], "Robust", below=True)
        axes[0, 1].xaxis.set_label_coords(0.08, -0.12)
        axes[0, 1].set_title("Recommended schedule", loc="left")
        self._ranking(axes[1, 0])
        axes[1, 0].set_title("Components by risk", loc="left")
        self._regret(axes[1, 1])
        axes[1, 1].set_title("Regret of each plan (0 is best)", loc="left")
        save(figure, "dashboard.png")
        return paths


def sensitivity_table(base: StudyResult, results: list) -> str:
    """One row per variation: how the plans, the front and the baselines move."""
    from ..solve.selection import minimum_distance_plan

    rows = []
    for variation, result in results:
        label = [variation.parameter, variation.level] if variation else ["base", "-"]
        if result.study is None:
            rows.append([*label, *["-"] * 12, result.failure])
            continue
        study, inventory = result.study, assemble_inventory(result.case)
        projection = build_projection(inventory, result.case)
        front = study.fronts[0]
        robust = score_plan(inventory, projection, "r", study.robust.decision, 0)
        nearest = score_plan(inventory, projection, "n", study.nearest.decision, 0)
        ablated = "-"
        if result.ablated is not None:
            plan = minimum_distance_plan(result.ablated)
            scored = score_plan(inventory, projection, "b", plan.decision, 0)
            ablated = (f"{_percent(scored.breaches.rate, 0)}, "
                       f"{100 * (scored.simulation.cost / nearest.simulation.cost - 1):+.1f}%")
        correlation = risk_carbon_correlation(front).coefficient
        moved = int(np.sum(study.robust.decision != base.study.robust.decision))
        rows.append([
            *label, _million(front.cost_low), len(front.plans),
            _million(robust.simulation.cost), f"{robust.simulation.risk[0]:.2f}",
            _tonnes(robust.simulation.carbon[0]), f"{study.robust.value:.3f}",
            _percent(study.robust.gap), moved, _million(nearest.simulation.cost),
            int(np.sum(study.robust.decision != study.nearest.decision)), ablated,
            "-" if correlation is None else f"{correlation:.3f}",
            f"{study.robust.simulation.comfort_shortfall[[1, 2]].max():.3f}; "
            f"unresolved {sum(f.unresolved for f in study.fronts.values())}",
        ])
    return _table(
        ["parameter", "level", "cheapest, M", "front plans", "robust cost, M", "robust risk",
         "robust carbon, t", "robust z", "gap", "moved from base", "nearest cost, M",
         "robust vs nearest", "B2 breach rate, cost", "rank corr.", "notes"], rows)
