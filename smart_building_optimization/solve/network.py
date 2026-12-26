"""The programme of Section 3.4 restated over exact condition states.

Do-nothing and minor maintenance scale the same deterioration step, so their
transition matrices commute. Between two improving actions the distribution of a
component therefore depends only on where it started (its initial condition,
after a repair, after a replacement) and on how many idle and minor periods have
passed since. Those triples are the nodes of one time-expanded network per
component, and a schedule is a path through it. The failure cap and the floors
remove nodes, so the propagation needs no relaxed product of action and state.

The programme is the same as :class:`~.selection.Programme`: same decisions,
objectives and constraints. Only its linear relaxation is tighter, which is what
lets the 25-year horizon be solved whole. The solve has three steps:

1. Column generation prices the shared limits and finds the best path of each
   component exactly by dynamic programming. It ends with a proven lower bound.
2. The prices also say how far above the bound the best path through each arc
   lies. A mixed-integer programme is solved over the arcs within a small cutoff.
3. The cutoff grows until a plan costs less than the cutoff allows. No arc left
   out can then belong to a better plan, so the plan is optimal within the gap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import product

import highspy
import numpy as np
import scipy.sparse as sparse
from scipy.optimize import linprog

from ..data.items import Inventory, Projection
from .selection import (
    MINOR,
    NONE,
    REPAIR,
    REPLACE,
    Simulation,
    Weights,
    _condition_score,
    simulate,
)

ACTIONS = (NONE, MINOR, REPAIR, REPLACE)
TOLERANCE = 1e-9
# Above this many arcs the final programme is too large to be worth starting.
ARC_LIMIT = 200_000
FIRST_RING = 5e-4


@dataclass(frozen=True)
class Limit:
    """``sum(coefficients * metrics) - regret * z <= bound``."""

    coefficients: dict
    bound: float
    regret: float = 0.0


@dataclass
class NetworkOutcome:
    status: str
    decision: np.ndarray | None
    simulation: Simulation | None
    value: float | None
    bound: float | None
    seconds: float
    iterations: int
    arcs: int = 0

    @property
    def has_solution(self) -> bool:
        return self.decision is not None

    @property
    def gap(self) -> float | None:
        if self.value is None or self.bound is None:
            return None
        return max(0.0, self.value - self.bound) / max(abs(self.value), 1e-12)


@dataclass
class _Network:
    """The nodes of one component: arrays indexed (origin, idle, minor)."""

    allowed: np.ndarray
    metrics: np.ndarray  # metric, origin, idle, minor
    action_metrics: np.ndarray  # metric, action, period
    permitted: np.ndarray  # action, period


class NetworkProgramme:
    """The whole horizon for a set of scenarios, solved with a proven bound.

    Metrics are named ``"cost"``, ``("risk", s)``, ``("carbon", s)`` and
    ``"breach"``, the total floor shortfall, which is zero in hard mode.
    """

    def __init__(
        self,
        inventory: Inventory,
        projection: Projection,
        *,
        scenarios: tuple[int, ...],
        weights: Weights = Weights(),
        floor_mode: str = "hard",
        discount_all: bool = False,
    ) -> None:
        if floor_mode not in ("hard", "soft"):
            raise ValueError("floor_mode must be hard or soft")
        self.inventory = inventory
        self.projection = projection
        self.parameters = inventory.parameters
        self.scenarios = tuple(scenarios)
        self.weights = weights
        self.floor_mode = floor_mode
        self.names = (
            ["cost"]
            + [("risk", s) for s in self.scenarios]
            + [("carbon", s) for s in self.scenarios]
            + ["breach"]
        )
        p = self.parameters
        # Section 3.7.4 repeats the front with risk and carbon discounted too.
        self.flow_discount = (
            p.discount_factor ** np.arange(p.periods)
            if discount_all
            else np.ones(p.periods)
        )
        self.networks = [self._network(i) for i in range(p.components)]
        self.resources = self._resources()
        self._patterns: dict = {}

    # -- construction -----------------------------------------------------
    def _network(self, i: int) -> _Network:
        p, matrices = self.parameters, self.projection.matrices.scaled
        for s in self.scenarios:
            idle, minor = matrices[s, i, NONE], matrices[s, i, MINOR]
            if np.abs(idle @ minor - minor @ idle).max() > 1e-12:
                raise ValueError("idle and minor transitions must commute")
        origins = np.stack(
            [
                self.inventory.initial_state.probability[i],
                np.eye(p.states)[int(p.restored_state[i, REPAIR])],
                np.eye(p.states)[int(p.restored_state[i, REPLACE])],
            ]
        )
        size = p.periods + 1
        score = _condition_score(p.states)
        distribution = np.zeros((len(self.scenarios), 3, size, size, p.states))
        for position, s in enumerate(self.scenarios):
            row = origins
            for idle in range(size):
                cell = row
                for minor in range(size - idle):
                    distribution[position, :, idle, minor] = cell
                    cell = cell @ matrices[s, i, MINOR]
                row = row @ matrices[s, i, NONE]

        allowed = np.add.outer(np.arange(size), np.arange(size)) <= p.periods
        allowed = np.repeat(allowed[None], 3, axis=0)
        breach = np.zeros((3, size, size))
        for position in range(len(self.scenarios)):
            mass = distribution[position]
            if self.weights.failure_cap:
                allowed &= mass @ p.failure_probability[i] <= p.failure_cap + TOLERANCE
            shortfalls = []
            if self.weights.condition_floor:
                shortfalls.append(p.condition_floor - mass @ score)
            if self.weights.comfort and p.comfort_critical[i]:
                shortfalls.append(p.comfort_floor - mass @ p.comfort_value[i])
            for shortfall in shortfalls:
                if self.floor_mode == "hard":
                    allowed &= shortfall <= TOLERANCE
                else:
                    breach += np.where(shortfall > TOLERANCE, shortfall, 0.0)

        # Trim to the admissible box, with one row and column of padding.
        idle_top = int(np.max(np.nonzero(allowed)[1], initial=0)) + 2
        minor_top = int(np.max(np.nonzero(allowed)[2], initial=0)) + 2
        allowed = np.pad(allowed, ((0, 0), (0, 1), (0, 1)))[:, :idle_top, :minor_top]
        breach = np.pad(breach, ((0, 0), (0, 1), (0, 1)))[:, :idle_top, :minor_top]
        distribution = np.pad(
            distribution, ((0, 0), (0, 0), (0, 1), (0, 1), (0, 0))
        )[:, :, :idle_top, :minor_top]

        count = len(self.names)
        metrics = np.zeros((count, *allowed.shape))
        action_metrics = np.zeros((count, p.actions, p.periods))
        discount = p.discount_factor ** np.arange(p.periods)
        action_metrics[0] = np.outer(p.cost[i], discount)
        offset = len(self.scenarios)
        for position in range(offset):
            mass = distribution[position]
            metrics[1 + position] = p.consequence_weight[i] * (
                mass @ p.failure_probability[i]
            )
            metrics[1 + offset + position] = mass @ p.operational_emissions[i]
            action_metrics[1 + offset + position] = np.outer(
                p.embodied_emissions[i], self.flow_discount
            )
        metrics[-1] = breach

        permitted = (
            p.allowed[i].copy()
            if self.weights.windows
            else np.ones((p.actions, p.periods), dtype=bool)
        )
        return _Network(allowed, metrics, action_metrics, permitted)

    def _resources(self) -> list[tuple[int, np.ndarray]]:
        """Shared limits as (period, use per component and action), scaled to one.

        A limit that no combination of actions can reach is left out.
        """
        p, rows = self.parameters, []
        for t in range(p.periods):
            candidates = []
            if self.weights.budget:
                candidates.append((p.cost, p.budget[t]))
            if self.weights.labour:
                candidates.append((p.labour_hours, p.labour_cap[t]))
            if self.weights.material:
                for b in range(p.materials):
                    candidates.append((p.material_quantity[:, :, b], p.material_cap[b, t]))
            if self.weights.zone:
                for zone in np.unique(p.zone):
                    use = np.zeros((p.components, p.actions))
                    use[p.zone == zone, 1:] = 1.0
                    candidates.append((use, p.zone_cap[t]))
            for use, cap in candidates:
                if use.max(axis=1).sum() > cap + TOLERANCE:
                    scale = float(cap) if cap > 0 else 1.0
                    rows.append((t, use / scale, float(cap) / scale))
        return rows

    def patterns(self, t: int) -> np.ndarray:
        """Every maximal set of interventions the shared limits admit in a period."""
        p = self.parameters
        permitted = np.array([network.permitted[:, t] for network in self.networks])
        limits = [(use, cap) for period, use, cap in self.resources if period == t]
        key = (permitted.tobytes(), *((use.tobytes(), cap) for use, cap in limits))
        if key not in self._patterns:
            joint = np.array(list(product(range(p.actions), repeat=p.components)))
            index = np.arange(p.components)
            keep = permitted[index, joint].all(axis=1)
            for use, cap in limits:
                keep &= use[index, joint].sum(axis=1) <= cap + TOLERANCE
            joint = joint[keep]
            # A pattern is maximal when no idle component could still act.
            sets = {tuple(row) for row in joint}
            maximal = [
                row for row in sets
                if not any(
                    row[i] == NONE and row[:i] + (a,) + row[i + 1 :] in sets
                    for i in range(p.components) for a in ACTIONS[1:]
                )
            ]
            matrix = np.zeros((len(maximal), p.components, p.actions))
            for number, row in enumerate(sorted(maximal)):
                matrix[number, index, row] = 1.0
            matrix[:, :, NONE] = 0.0
            self._patterns[key] = matrix
        return self._patterns[key]

    # -- pricing ----------------------------------------------------------
    def _costs(self, i: int, metric_weight, resource_price):
        """Node and action costs; prices come as (price, period, use) triples."""
        network = self.networks[i]
        node = np.tensordot(metric_weight, network.metrics, axes=1)
        node = np.where(network.allowed, node, np.inf)
        action = np.tensordot(metric_weight, network.action_metrics, axes=1)
        for price, t, use in resource_price:
            action[:, t] += price * use[i]
        return node, np.where(network.permitted, action, np.inf)

    def _node_cost(self, i: int, node, metric_weight, t: int):
        """Node cost on arrival at the end of period ``t``."""
        if self.flow_discount[t] == 1.0:
            return node
        network = self.networks[i]
        breach = metric_weight[-1] * network.metrics[-1]
        return np.where(
            network.allowed, (node - breach) * self.flow_discount[t] + breach, np.inf
        )

    def _backward(self, i: int, metric_weight, resource_price, keep: bool = False):
        """The cheapest path of a component, and optionally the value table."""
        node, action = self._costs(i, metric_weight, resource_price)
        periods = self.parameters.periods
        value = np.zeros_like(node)
        choices, table = [], [value]
        options = np.full((4, *node.shape), np.inf)
        for t in range(periods - 1, -1, -1):
            arrival = self._node_cost(i, node, metric_weight, t) + value
            options[NONE, :, :-1, :] = arrival[:, 1:, :] + action[NONE, t]
            options[MINOR, :, :, :-1] = arrival[:, :, 1:] + action[MINOR, t]
            options[REPAIR] = arrival[1, 0, 0] + action[REPAIR, t]
            options[REPLACE] = arrival[2, 0, 0] + action[REPLACE, t]
            choice = options.argmin(axis=0)
            value = np.take_along_axis(options, choice[None], axis=0)[0]
            choices.append(choice)
            if keep:
                table.append(value)
        choices.reverse()
        table.reverse()
        path = np.zeros(periods, dtype=int)
        state = (0, 0, 0)
        for t in range(periods):
            path[t] = choices[t][state]
            state = self._step(state, path[t])
        return float(value[0, 0, 0]), path, table

    @staticmethod
    def _step(state, action):
        origin, idle, minor = state
        if action == NONE:
            return origin, idle + 1, minor
        if action == MINOR:
            return origin, idle, minor + 1
        return (1, 0, 0) if action == REPAIR else (2, 0, 0)

    def _path_metrics(self, i: int, path) -> np.ndarray:
        network = self.networks[i]
        total = np.zeros(len(self.names))
        state = (0, 0, 0)
        for t, action in enumerate(path):
            state = self._step(state, int(action))
            arrival = network.metrics[(slice(None), *state)].copy()
            arrival[:-1] *= self.flow_discount[t]
            total += arrival + network.action_metrics[:, action, t]
        return total

    # -- the solve --------------------------------------------------------
    def _vector(self, coefficients: dict) -> np.ndarray:
        vector = np.zeros(len(self.names))
        for name, value in coefficients.items():
            vector[self.names.index(name)] = value
        return vector

    def evaluate(self, decision: np.ndarray) -> dict:
        total = sum(self._path_metrics(i, row) for i, row in enumerate(decision))
        return dict(zip(self.names, (float(v) for v in total)))

    def solve(
        self,
        objective: dict,
        *,
        limits: tuple[Limit, ...] = (),
        regret_weight: float = 0.0,
        gap: float = 1e-3,
        time_limit: float = 300.0,
    ) -> NetworkOutcome:
        """Minimise ``objective`` plus ``regret_weight * z`` under the limits."""
        started = time.perf_counter()
        weight = self._vector(objective)
        try:
            state = _Master(self, weight, limits, regret_weight)
        except _NoPath:
            return self._empty("infeasible", started, 0)
        feasible = state.generate(started + 0.5 * time_limit, 0.1 * gap)
        if not feasible:
            return self._empty("infeasible", started, state.iterations)

        # A plan that costs less than ``cutoff`` above the bound uses only arcs
        # within that cutoff, so a plan found inside its own ring is proven.
        best, decision = np.inf, None
        bound, arcs_used = state.bound, 0
        unit = max(abs(state.bound), 1e-9 * state.scale)
        cutoff = FIRST_RING * unit
        while True:
            remaining = started + time_limit - time.perf_counter()
            if remaining <= 1.0 or (decision is not None and best - bound <= gap * abs(best)):
                break
            arcs = state.surviving_arcs(cutoff)
            if arcs is None:
                break
            arcs_used = sum(len(a) for a in arcs)
            plan, arc_bound = state.solve_arcs(arcs, 0.6 * remaining, 0.5 * gap)
            if plan is not None:
                value = state.plan_value(plan)
                if value < best:
                    best, decision = value, plan
            bound = max(bound, min(best, arc_bound, state.bound + cutoff))
            if np.isfinite(best) and best - state.bound < 3.0 * cutoff:
                cutoff = max(best - state.bound, 1.2 * cutoff)
            else:
                cutoff *= 3.0
        if decision is None:
            return self._empty("no plan found", started, state.iterations, bound)
        proven = best - bound <= gap * abs(best) + 1e-9
        return NetworkOutcome(
            status="optimal" if proven else "time limit",
            decision=decision,
            simulation=simulate(self.inventory, self.projection, decision),
            value=float(best),
            bound=float(min(bound, best)),
            seconds=time.perf_counter() - started,
            iterations=state.iterations,
            arcs=arcs_used,
        )

    @staticmethod
    def _empty(status, started, iterations, bound=None) -> NetworkOutcome:
        return NetworkOutcome(
            status, None, None, None, bound, time.perf_counter() - started, iterations
        )


class _NoPath(RuntimeError):
    """A component has no admissible path at all."""


def _silent() -> highspy.Highs:
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    return solver


def _run(solver: highspy.Highs) -> None:
    """Run the solver. A run it could not finish must not pass for an answer."""
    status = solver.run()
    if status == highspy.HighsStatus.kError:
        raise MemoryError(f"the solver failed: {solver.getModelStatus()}")


class _Master:
    """The restricted master problem of the column generation."""

    PENALTY = 1e3

    def __init__(self, programme, weight, limits, regret_weight) -> None:
        self.programme = programme
        self.weight = weight
        self.regret_weight = regret_weight
        self.components = programme.parameters.components
        self.iterations = 0
        self.bound = -np.inf
        self.columns: list[tuple[int, np.ndarray]] = []
        self.seen: set = set()

        first = []
        for i in range(self.components):
            value, path, _ = programme._backward(i, weight, [])
            if not np.isfinite(value):
                raise _NoPath
            first.append(path)
        start = programme.evaluate(np.array(first))
        reference = np.array([max(abs(v), 1e-6) for v in start.values()])
        self.scale = max(abs(float(weight @ np.array(list(start.values())))), 1e-6)
        if regret_weight:
            self.scale = max(regret_weight, 1e-6)

        self.limits = []
        for limit in limits:
            vector = programme._vector(limit.coefficients)
            scale = limit.regret or abs(limit.bound) or float(np.abs(vector) @ reference)
            scale = scale or 1.0
            self.limits.append(
                (vector / scale, limit.bound / scale, limit.regret / scale)
            )

        self.resources = list(programme.resources)
        self.first_paths = first
        self._reset(phase_one=False)
        self.price = np.zeros(self.rows)

    def _reset(self, phase_one: bool) -> None:
        """Build the master from the columns found so far."""
        self.phase_one = phase_one
        self.rights = np.array(
            [cap for _, _, cap in self.resources] + [b for _, b, _ in self.limits]
        )
        self.rows = len(self.rights)
        solver = _silent()
        for right in self.rights:
            solver.addRow(-highspy.kHighsInf, float(right), 0, [], [])
        for _ in range(self.components):
            solver.addRow(1.0, 1.0, 0, [], [])
        penalty = 1.0 if phase_one else self.PENALTY
        for row in range(self.rows):
            solver.addCol(penalty, 0.0, highspy.kHighsInf, 1, [row], [-1.0])
        offset = len(self.resources)
        entries = [
            (offset + j, -regret) for j, (_, _, regret) in enumerate(self.limits) if regret
        ]
        solver.addCol(
            0.0 if phase_one else self.regret_weight / self.scale,
            0.0, highspy.kHighsInf, len(entries),
            [r for r, _ in entries], [v for _, v in entries],
        )
        self.solver = solver
        existing = self.columns or [(i, path) for i, path in enumerate(self.first_paths)]
        self.columns, self.seen = [], set()
        for i, path in existing:
            self._add(i, path)

    def _add(self, i: int, path: np.ndarray) -> bool:
        key = (i, path.tobytes())
        if key in self.seen:
            return False
        self.seen.add(key)
        self.columns.append((i, path))
        metrics = self.programme._path_metrics(i, path)
        rows, values = [], []
        for row, (t, use, _) in enumerate(self.resources):
            used = use[i, path[t]]
            if used:
                rows.append(row)
                values.append(float(used))
        offset = len(self.resources)
        for j, (vector, _, _) in enumerate(self.limits):
            used = float(vector @ metrics)
            if used:
                rows.append(offset + j)
                values.append(used)
        rows.append(self.rows + i)
        values.append(1.0)
        cost = 0.0 if self.phase_one else float(self.weight @ metrics) / self.scale
        self.solver.addCol(cost, 0.0, highspy.kHighsInf, len(rows), rows, values)
        return True

    def _weights(self, price):
        """Metric weights and resource prices for the pricing, in scaled units."""
        split = len(self.resources)
        base = np.zeros_like(self.weight) if self.phase_one else self.weight / self.scale
        for multiplier, (vector, _, _) in zip(price[split:], self.limits):
            base = base + multiplier * vector
        priced = [
            (float(value), t, use)
            for value, (t, use, _) in zip(price[:split], self.resources)
            if value
        ]
        return base, priced

    def _price(self, price, columns: bool = True) -> float:
        """The Lagrangian bound at a price, adding the paths that attain it."""
        metric_weight, resource_price = self._weights(price)
        total = -float(price @ self.rights)
        self.added = 0
        for i in range(self.components):
            value, path, _ = self.programme._backward(i, metric_weight, resource_price)
            total += value
            if columns:
                self.added += self._add(i, path)
        return total

    def generate(self, deadline: float, tolerance: float) -> bool:
        """Column generation. False when the instance is proven infeasible."""
        best_price, best_value = np.zeros(self.rows), -np.inf
        smoothing = 0.6
        while True:
            self.iterations += 1
            _run(self.solver)
            solution = self.solver.getSolution()
            master = self.solver.getInfo().objective_function_value
            price = np.maximum(0.0, -np.array(solution.row_dual[: self.rows]))
            trial = smoothing * best_price + (1 - smoothing) * price
            value = self._price(trial)
            if value > best_value:
                best_value, best_price = value, trial
            if not self.added:
                value = self._price(price)
                if value > best_value:
                    best_value, best_price = value, price
            if self.phase_one and best_value > 1e-6:
                return False
            converged = master - best_value <= max(tolerance * abs(master), 1e-9)
            late = time.perf_counter() > deadline
            if (converged or not self.added) and not late and not self.phase_one:
                split = len(self.resources)
                cuts = self._separate(solution)
                if cuts:
                    self.resources += cuts
                    best_price = np.concatenate(
                        [best_price[:split], np.zeros(len(cuts)), best_price[split:]]
                    )
                    self._reset(phase_one=False)
                    continue
            if converged or not self.added or late:
                break
        slack = sum(solution.col_value[: self.rows])
        if self.phase_one:
            return True
        if slack > 1e-7:
            self._reset(phase_one=True)
            if not self.generate(deadline, tolerance):
                return False
            self._reset(phase_one=False)
        self.price = best_price
        self.bound = best_value * self.scale
        return True

    def _separate(self, solution) -> list:
        """Limits every feasible plan obeys but the relaxed plan breaks.

        The relaxed plan mixes schedules. In each period its mix must lie in the
        hull of the feasible intervention sets; where it does not, a small linear
        programme returns the most violated inequality that separates it.
        """
        p = self.programme.parameters
        offset = self.rows + 1  # artificial columns and the regret
        mix = np.zeros((p.periods, p.components, p.actions))
        periods = np.arange(p.periods)
        for (i, path), share in zip(self.columns, solution.col_value[offset:]):
            if share > 1e-9:
                mix[periods, i, path] += share
        mix[:, :, NONE] = 0.0
        cuts = []
        for t in sorted({t for t, _, _ in self.programme.resources}):
            point = mix[t].ravel()
            if np.all((point < 1e-6) | (point > 1 - 1e-6)):
                continue
            patterns = self.programme.patterns(t).reshape(-1, point.size)
            result = linprog(
                -point, A_ub=patterns, b_ub=np.ones(len(patterns)), bounds=(0.0, 1.0)
            )
            if result.success and -result.fun > 1.0 + 1e-4:
                use = np.where(result.x > 1e-9, result.x, 0.0)
                reach = max(1.0, float((patterns @ use).max()))
                cuts.append((t, (use / reach).reshape(p.components, p.actions), 1.0))
        return cuts

    # -- the arc programme ------------------------------------------------
    def surviving_arcs(self, cutoff: float):
        """Arcs whose best path costs at most ``cutoff`` above the bound.

        ``None`` when there are too many to be worth solving over.
        """
        programme = self.programme
        metric_weight, resource_price = self._weights(self.price)
        periods = programme.parameters.periods
        arcs: list[list] = []
        total = 0
        for i in range(self.components):
            found: list = []
            shortest, _, table = programme._backward(
                i, metric_weight, resource_price, keep=True
            )
            node, action = programme._costs(i, metric_weight, resource_price)
            reach = np.full(node.shape, np.inf)
            reach[0, 0, 0] = 0.0
            for t in range(periods):
                arrival = programme._node_cost(i, node, metric_weight, t) + table[t + 1]
                step = programme._node_cost(i, node, metric_weight, t)
                following = np.full(node.shape, np.inf)
                through = np.full((4, *node.shape), np.inf)
                through[NONE, :, :-1, :] = arrival[:, 1:, :] + action[NONE, t]
                through[MINOR, :, :, :-1] = arrival[:, :, 1:] + action[MINOR, t]
                through[REPAIR] = arrival[1, 0, 0] + action[REPAIR, t]
                through[REPLACE] = arrival[2, 0, 0] + action[REPLACE, t]
                excess = (reach[None] + through - shortest) * self.scale
                kept = np.argwhere(excess <= cutoff + 1e-7 * self.scale)
                found += [
                    (t, (int(o), int(n), int(m)), int(a)) for a, o, n, m in kept
                ]
                following[:, 1:, :] = reach[:, :-1, :] + action[NONE, t]
                following[:, :, 1:] = np.minimum(
                    following[:, :, 1:], reach[:, :, :-1] + action[MINOR, t]
                )
                cheapest = reach.min()
                following[1, 0, 0] = min(following[1, 0, 0], cheapest + action[REPAIR, t])
                following[2, 0, 0] = min(following[2, 0, 0], cheapest + action[REPLACE, t])
                reach = following + step
            total += len(found)
            if total > ARC_LIMIT:
                return None
            arcs.append(found)
        return arcs

    def solve_arcs(self, arcs, time_limit: float, gap: float):
        """The mixed-integer programme over a subset of arcs."""
        programme = self.programme
        p = programme.parameters
        costs, uppers, integer = [], [], []
        rows, cols, values = [], [], []
        lower, upper = [], []

        def column(cost, top, whole):
            costs.append(cost)
            uppers.append(top)
            integer.append(whole)
            return len(costs) - 1

        def row(low, high):
            lower.append(low)
            upper.append(high)
            return len(lower) - 1

        def put(r, c, v):
            if v:
                rows.append(r)
                cols.append(c)
                values.append(v)

        limit_rows = [row(-np.inf, bound) for _, bound, _ in self.limits]
        if self.regret_weight:
            z = column(self.regret_weight / self.scale, np.inf, False)
            for r, (_, _, regret) in zip(limit_rows, self.limits):
                put(r, z, -regret)
        weight = self.weight / self.scale
        action_column = {}
        for i in range(self.components):
            network = programme.networks[i]
            by_period: list[list] = [[] for _ in range(p.periods)]
            for t, state, action in arcs[i]:
                by_period[t].append((state, action))
            balance = {(0, 0, 0): row(1.0, 1.0)}
            for t in range(p.periods):
                link = {}
                arrivals: dict = {}
                for state, action in sorted(by_period[t]):
                    if state not in balance:
                        continue
                    target = programme._step(state, action)
                    arrival = network.metrics[(slice(None), *target)].copy()
                    arrival[:-1] *= programme.flow_discount[t]
                    c = column(float(weight @ arrival), np.inf, False)
                    put(balance[state], c, 1.0)
                    arrivals.setdefault(target, []).append(c)
                    for r, (vector, _, _) in zip(limit_rows, self.limits):
                        put(r, c, float(vector @ arrival))
                    if (i, action, t) not in action_column:
                        fixed = network.action_metrics[:, action, t]
                        y = column(float(weight @ fixed), 1.0, True)
                        action_column[i, action, t] = y
                        link[action] = row(0.0, 0.0)
                        put(link[action], y, -1.0)
                        for r, (vector, _, _) in zip(limit_rows, self.limits):
                            put(r, y, float(vector @ fixed))
                    put(link[action], c, 1.0)
                balance = {}
                for target, incoming in arrivals.items():
                    last = t == p.periods - 1
                    r = row(-np.inf if last else 0.0, np.inf if last else 0.0)
                    balance[target] = r
                    for c in incoming:
                        put(r, c, -1.0)
        for t, use, cap in self.resources:
            r = row(-np.inf, cap)
            for i in range(self.components):
                for a in ACTIONS:
                    if (i, a, t) in action_column:
                        put(r, action_column[i, a, t], float(use[i, a]))

        matrix = sparse.csc_matrix(
            (values, (rows, cols)), shape=(len(lower), len(costs))
        )
        model = highspy.HighsLp()
        model.num_col_, model.num_row_ = len(costs), len(lower)
        model.col_cost_ = np.array(costs)
        model.col_lower_ = np.zeros(len(costs))
        model.col_upper_ = np.array(uppers)
        model.row_lower_, model.row_upper_ = np.array(lower), np.array(upper)
        model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        model.a_matrix_.start_ = matrix.indptr
        model.a_matrix_.index_ = matrix.indices
        model.a_matrix_.value_ = matrix.data
        model.integrality_ = [
            highspy.HighsVarType.kInteger if whole else highspy.HighsVarType.kContinuous
            for whole in integer
        ]
        solver = _silent()
        solver.setOptionValue("time_limit", max(1.0, time_limit))
        solver.setOptionValue("mip_rel_gap", gap)
        if solver.passModel(model) == highspy.HighsStatus.kError:
            raise MemoryError("the solver could not load the programme")
        _run(solver)
        info = solver.getInfo()
        status = solver.getModelStatus()
        if status == highspy.HighsModelStatus.kInfeasible:
            return None, np.inf
        bound = info.mip_dual_bound * self.scale
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            return None, bound
        solution = solver.getSolution().col_value
        decision = np.zeros((self.components, p.periods), dtype=int)
        for (i, a, t), c in action_column.items():
            if solution[c] > 0.5:
                decision[i, t] = a
        return decision, bound

    def plan_value(self, decision: np.ndarray) -> float:
        """The objective of a plan, with the regret it actually attains."""
        metrics = np.array(list(self.programme.evaluate(decision).values()))
        value = float(self.weight @ metrics)
        if self.regret_weight:
            regrets = [
                (vector @ metrics - bound) / regret
                for vector, bound, regret in self.limits
                if regret
            ]
            value += self.regret_weight * max(0.0, *regrets)
        return value
