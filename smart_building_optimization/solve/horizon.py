"""The study of one case over its whole horizon (Sections 3.4.4 to 3.4.6).

Everything here is solved by :class:`~.network.NetworkProgramme`, so every plan
carries a proven gap. ``study_case`` returns the fronts, the anchors, the robust
plan and the minimum-distance plan of a case in one object.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..data.items import Inventory, Projection
from .network import Limit, NetworkOutcome, NetworkProgramme
from .selection import (
    AUGMENTATION,
    OBJECTIVES,
    SLACK_PENALTY,
    Front,
    InfeasibleInstance,
    PlanRecord,
    Weights,
    _non_dominated,
    minimum_distance_plan,
)

NO_FLOORS = Weights(condition_floor=False, comfort=False)
MEMORY_WAIT = 60.0
MEMORY_ATTEMPTS = 30


@dataclass(frozen=True)
class Settings:
    """The grid and the solver effort of a study.

    With ``store`` set, each finished part is saved there and read back when an
    interrupted study is run again.
    """

    n_cost: int = 10
    n_risk: int = 10
    gap: float = 5e-3
    time_limit: float = 240.0
    robust_gap: float = 1e-2
    robust_time_limit: float = 900.0
    anchor_time_limit: float = 240.0
    jobs: int = 1
    discount_all: bool = False
    store: Path | None = None


@dataclass
class ExactFront(Front):
    """A front with the largest gap among its cells and the cheapest plan."""

    cheapest: PlanRecord | None = None
    worst_gap: float = 0.0
    infeasible: int = 0
    unresolved: int = 0


@dataclass
class CaseStudy:
    fronts: dict[int, ExactFront]
    ideal: dict[tuple[int, str], float]
    nadir: dict[tuple[int, str], float]
    robust: NetworkOutcome
    robust_regrets: dict[tuple[int, str], float]
    nearest: PlanRecord
    ideal_bounds: dict[tuple[int, str], float]
    settings: Settings = field(default_factory=Settings)

    @property
    def anchor_shift(self) -> float:
        """The largest distance from an ideal to its bound, as a share of the range."""
        return max(
            (self.ideal[key] - self.ideal_bounds[key])
            / (self.nadir[key] - self.ideal[key])
            for key in self.robust_regrets
        )


def _metric(name: str, scenario: int):
    return name if name == "cost" else (name, scenario)


def _record(programme: NetworkProgramme, outcome: NetworkOutcome, scenario: int):
    values = programme.evaluate(outcome.decision)
    return PlanRecord(
        decision=outcome.decision,
        cost=values["cost"],
        risk=values["risk", scenario],
        carbon=values["carbon", scenario],
        failure_cost=float(outcome.simulation.failure_cost[scenario]),
    )


def _solve_anchor(task):
    inventory, projection, scenario, name, weights, settings = task
    programme = NetworkProgramme(
        inventory, projection, scenarios=(scenario,), weights=weights,
        discount_all=settings.discount_all,
    )
    outcome = programme.solve(
        {_metric(name, scenario): 1.0}, gap=settings.gap, time_limit=settings.time_limit
    )
    if outcome.status == "infeasible":
        raise InfeasibleInstance(
            f"no plan when minimising {name} under scenario {scenario}: {outcome.status}"
        )
    plan = _record(programme, outcome, scenario) if outcome.has_solution else None
    return plan, outcome


def _solve_column(task):
    """One cost bound, from the loosest risk bound to the tightest.

    A plan that already meets the next bound is optimal there too, and once a
    bound is infeasible every tighter one is, so neither is solved again.
    """
    inventory, projection, scenario, weights, settings, cost_bound, risks, scale = task
    programme = NetworkProgramme(
        inventory, projection, scenarios=(scenario,), weights=weights,
        discount_all=settings.discount_all,
    )
    objective = {
        ("carbon", scenario): 1.0,
        "cost": AUGMENTATION * scale["carbon"] / scale["cost"],
        ("risk", scenario): AUGMENTATION * scale["carbon"] / scale["risk"],
    }
    plans, gaps = [], []
    solves = infeasible = unresolved = 0
    last = None
    for position, risk_bound in enumerate(risks):
        if last is not None and last.risk <= risk_bound:
            continue
        outcome = programme.solve(
            objective,
            limits=(
                Limit({"cost": 1.0}, cost_bound),
                Limit({("risk", scenario): 1.0}, risk_bound),
            ),
            gap=settings.gap,
            time_limit=settings.time_limit,
        )
        solves += 1
        if outcome.status == "infeasible":
            infeasible += len(risks) - position
            break
        if not outcome.has_solution:
            unresolved += 1
            continue
        last = _record(programme, outcome, scenario)
        plans.append(last)
        gaps.append(outcome.gap)
    return plans, gaps, solves, infeasible, unresolved


def _part_name(function, task) -> str:
    """A name that changes with any input of the task."""
    buffer = io.BytesIO()
    pickler = pickle.Pickler(buffer, protocol=5)
    pickler.fast = True  # equal values give equal bytes, shared or not
    pickler.dump(task)
    digest = hashlib.sha256(buffer.getvalue()).hexdigest()[:16]
    return f"{function.__name__.strip('_')}-{digest}.pkl"


def _solve_part(job):
    """One task, read from the store when it is there, retried when memory is short."""
    function, task, store = job
    path = store / _part_name(function, task) if store else None
    if path and path.exists():
        with path.open("rb") as handle:
            return pickle.load(handle)
    for attempt in range(MEMORY_ATTEMPTS):
        try:
            result = function(task)
            break
        except MemoryError:
            if attempt == MEMORY_ATTEMPTS - 1:
                raise
            time.sleep(MEMORY_WAIT)
    if path:
        store.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(result, handle)
        temporary.replace(path)
    return result


def _map(function, tasks, settings: Settings) -> list:
    # The store stays out of the task, so moving it does not change the names.
    jobs = [(function, task, settings.store) for task in tasks]
    if settings.jobs <= 1:
        return [_solve_part(job) for job in jobs]
    with ProcessPoolExecutor(settings.jobs, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_solve_part, jobs))


def exact_fronts(
    inventory: Inventory,
    projection: Projection,
    scenarios: tuple[int, ...],
    *,
    weights: Weights = Weights(),
    settings: Settings = Settings(),
) -> dict[int, ExactFront]:
    """The epsilon-constraint front of each scenario over the whole horizon."""
    plain = replace(settings, store=None)
    anchors = _map(
        _solve_anchor,
        [(inventory, projection, s, "cost", weights, plain) for s in scenarios],
        settings,
    )
    for s, (cheapest, outcome) in zip(scenarios, anchors):
        if cheapest is None:
            raise InfeasibleInstance(
                f"no plan when minimising cost under scenario {s}: {outcome.status}"
            )
    tasks, owners = [], []
    for s, (cheapest, _) in zip(scenarios, anchors):
        scale = {name: max(getattr(cheapest, name), 1e-9) for name in OBJECTIVES}
        # The risk bound carries a hair of slack so the cheapest plan meets it.
        risks = np.linspace(cheapest.risk * (1 + 1e-9), 0.0, settings.n_risk)
        for cost_bound in np.linspace(1.0, 2.0, settings.n_cost) * cheapest.cost:
            tasks.append(
                (inventory, projection, s, weights, plain,
                 float(cost_bound) * (1 + 1e-9), risks, scale)
            )
            owners.append(s)
    columns = _map(_solve_column, tasks, settings)

    fronts = {}
    for s, (cheapest, cheapest_outcome) in zip(scenarios, anchors):
        mine = [column for column, owner in zip(columns, owners) if owner == s]
        unique = {cheapest.decision.tobytes(): cheapest}
        for plans, *_ in mine:
            for plan in plans:
                unique.setdefault(plan.decision.tobytes(), plan)
        gaps = [gap for column in mine for gap in column[1]] + [cheapest_outcome.gap]
        fronts[s] = ExactFront(
            scenario=s,
            plans=sorted(
                _non_dominated(list(unique.values())),
                key=lambda plan: (plan.cost, plan.risk, plan.carbon),
            ),
            cost_low=cheapest.cost,
            cost_high=2.0 * cheapest.cost,
            risk_high=cheapest.risk,
            solves=sum(column[2] for column in mine),
            feasible_solves=sum(len(column[0]) for column in mine),
            unproven=sum(gap > settings.gap + 1e-9 for gap in gaps),
            cheapest=cheapest,
            worst_gap=max(gaps),
            infeasible=sum(column[3] for column in mine),
            unresolved=sum(column[4] for column in mine),
        )
    return fronts


def regrets(values: dict, ideal: dict, nadir: dict) -> dict[tuple[int, str], float]:
    """Normalised regret per scenario and objective; constant objectives drop out."""
    return {
        (s, name): (values[_metric(name, s)] - ideal[s, name])
        / (nadir[s, name] - ideal[s, name])
        for s, name in ideal
        if nadir[s, name] - ideal[s, name] > 1e-9
    }


def study_case(
    inventory: Inventory,
    projection: Projection,
    *,
    reference: int = 0,
    projections: tuple[int, ...] = (1, 2),
    settings: Settings = Settings(),
) -> CaseStudy:
    """The fronts, the robust plan and the minimum-distance plan of one case."""
    fronts = exact_fronts(
        inventory, projection, (reference, *projections), settings=settings
    )
    return conclude(
        inventory, projection, fronts,
        reference=reference, projections=projections, settings=settings,
    )


def conclude(
    inventory: Inventory,
    projection: Projection,
    fronts: dict[int, ExactFront],
    *,
    reference: int = 0,
    projections: tuple[int, ...] = (1, 2),
    settings: Settings = Settings(),
) -> CaseStudy:
    """The anchors, the robust plan and the minimum-distance plan, given the fronts."""
    # The ideal is the minimum under the hard constraints alone (Section 3.4.4).
    keys = [(s, name) for s in projections for name in OBJECTIVES]
    effort = replace(settings, time_limit=settings.anchor_time_limit, store=None)
    solved = _map(
        _solve_anchor,
        [(inventory, projection, s, name, NO_FLOORS, effort) for s, name in keys],
        settings,
    )
    # A solve that ran out of time without a plan takes the best plan on the front,
    # which meets the same constraints; ``ideal_bounds`` shows how loose that is.
    ideal = {
        (s, name): getattr(plan, name)
        if plan is not None
        else min(getattr(p, name) for p in fronts[s].plans)
        for (s, name), (plan, _) in zip(keys, solved)
    }
    nadir = {(s, name): fronts[s].nadir()[name] for s, name in keys}
    programme = NetworkProgramme(
        inventory, projection, scenarios=projections, floor_mode="soft",
        discount_all=settings.discount_all,
    )
    limits = tuple(
        Limit({_metric(name, s): 1.0}, ideal[s, name], nadir[s, name] - ideal[s, name])
        for s, name in keys
        if nadir[s, name] - ideal[s, name] > 1e-9
    )
    robust = programme.solve(
        {"breach": SLACK_PENALTY}, limits=limits, regret_weight=1.0,
        gap=settings.robust_gap, time_limit=settings.robust_time_limit,
    )
    if not robust.has_solution:
        raise InfeasibleInstance(f"no robust plan: {robust.status}")
    return CaseStudy(
        fronts=fronts,
        ideal=ideal,
        nadir=nadir,
        robust=robust,
        robust_regrets=regrets(programme.evaluate(robust.decision), ideal, nadir),
        nearest=minimum_distance_plan(fronts[reference]),
        ideal_bounds={key: outcome.bound for key, (_, outcome) in zip(keys, solved)},
        settings=settings,
    )
