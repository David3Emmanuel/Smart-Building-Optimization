"""Layer 3: intervention selection (Sections 3.4.4-3.4.6).

The programme is the mixed-integer linear programme of Section 3.4: the decision
is one action per component per period, condition propagates through the state
distribution by the auxiliary ``w = y * pi`` variables, and the nine constraints
of Table 3-3 bound the plan. Three objectives — discounted cost, space-weighted
failure risk and carbon — are optimised; resilience enters as the minimax of the
normalized regret over the projection scenarios, carried by a scalar ``z``.

``simulate``
    Runs one decision through the Markov chain under every scenario and reports
    the objective values and every constraint breach. Used by the front, the
    minimax, the verification-by-enumeration check and, later, the baselines.

``Programme``
    Builds the MILP once. Constraints can be ablated by :class:`Weights`, the
    objective can be rebound and the cost and risk bounds moved between solves,
    so a whole epsilon grid runs on one model.

``anchors``
    Per scenario, minimises each objective under the hard constraints to give
    the ideal point (Section 3.4.4). The floors carry slacks but no weight, since
    the ideal is the hard-constrained minimum.

``front``
    The epsilon-constraint grid on the cost and risk axes with carbon minimised
    (Section 3.4.5); only non-dominated plans are kept. The floors are hard here,
    so the cost axis from the cheapest floor-satisfying plan to twice that value
    has a defined lower end. The risk axis runs from zero to that plan's risk.

``minimax_plan``
    One decision, minimising the maximum normalized regret over the projection
    scenarios, with the floor slacks penalised above any attainable regret
    (Sections 3.4.4 and 3.4.6). The penalty sits in the objective rather than in
    ``z``: a slack then costs more than any regret can, which gives the same
    precedence without the big-M coupling that makes the minimax intractable.

``minimum_distance_plan``
    The plan nearest the ideal point of a scenario's front in the normalized
    objective space (Section 3.4.6).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pulp

from ..data.items import Inventory, Projection

NONE, MINOR, REPAIR, REPLACE = 0, 1, 2, 3
OBJECTIVES = ("cost", "risk", "carbon")

# Above any attainable normalized regret, so a floor breach can never be
# preferred to a plan that respects the floor (Section 3.4.6).
SLACK_PENALTY = 10.0
AUGMENTATION = 1e-6
# The cost and risk bounds are variables so the grid can move them; these are
# the non-binding values they start from.
BIG_COST = 1e12
BIG_RISK = 1e6


class InfeasibleInstance(RuntimeError):
    """The hard constraints admit no plan for the instance."""


@dataclass(frozen=True)
class Weights:
    """Which constraints the programme carries, for the verification ablations.

    B2 removes the labour, material, window and zone constraints and keeps the
    budget; B3 changes the objective set, which the caller sets, not here.
    """

    budget: bool = True
    labour: bool = True
    material: bool = True
    windows: bool = True
    zone: bool = True
    failure_cap: bool = True
    condition_floor: bool = True
    comfort: bool = True


@dataclass(frozen=True)
class SolveOptions:
    time_limit: float | None = None
    gap_rel: float | None = None
    warm_start: bool = False
    heuristic_effort: float | None = None
    msg: bool = False


@dataclass
class Simulation:
    decision: np.ndarray
    distribution: np.ndarray
    cost: float
    embodied: float
    operational: np.ndarray
    risk: np.ndarray
    carbon: np.ndarray
    failure_cost: np.ndarray
    budget_used: np.ndarray
    labour_used: np.ndarray
    material_used: np.ndarray
    zone_used: np.ndarray
    window_breaches: int
    cap_breaches: int
    condition_shortfall: np.ndarray
    comfort_shortfall: np.ndarray

    @property
    def floors_ok(self) -> bool:
        return not np.any(self.condition_shortfall > 0.0) and not np.any(
            self.comfort_shortfall > 0.0
        )

    @property
    def feasible(self) -> bool:
        return (
            self.window_breaches == 0 and self.cap_breaches == 0 and self.floors_ok
        )


@dataclass
class SolveOutcome:
    status: str
    has_solution: bool
    optimal: bool
    objective: float | None
    decision: np.ndarray | None
    simulation: Simulation | None
    gap: float | None = None


@dataclass
class PlanRecord:
    """One plan with its three objective values under one scenario."""

    decision: np.ndarray
    cost: float
    risk: float
    carbon: float
    failure_cost: float = 0.0


@dataclass
class Front:
    scenario: int
    plans: list[PlanRecord]
    cost_low: float
    cost_high: float
    risk_high: float
    solves: int
    feasible_solves: int
    unproven: int = 0

    def nadir(self) -> dict[str, float]:
        return {
            name: max(getattr(plan, name) for plan in self.plans) for name in OBJECTIVES
        }

    def ideal(self) -> dict[str, float]:
        return {
            name: min(getattr(plan, name) for plan in self.plans) for name in OBJECTIVES
        }

    def span(self) -> dict[str, float]:
        ideal, nadir = self.ideal(), self.nadir()
        return {name: max(nadir[name] - ideal[name], 1e-12) for name in OBJECTIVES}


@dataclass
class RobustPlan:
    decision: np.ndarray
    simulation: Simulation
    z: float
    regrets: dict[tuple[int, str], float]
    anchors_used: dict


def _condition_score(states: int) -> np.ndarray:
    """The minimum-condition score of each state: one new, zero failed."""
    return np.array([(states - 1 - k) / (states - 1) for k in range(states)])


def simulate(
    inventory: Inventory,
    projection: Projection,
    decision: np.ndarray,
) -> Simulation:
    """Run one decision through the chain under every scenario and score it."""
    params = inventory.parameters
    matrices = projection.matrices
    decision = np.asarray(decision, dtype=int)
    components, periods = decision.shape
    states = params.states
    scenarios = matrices.scenarios

    distribution = np.zeros((scenarios, periods + 1, components, states))
    distribution[:, 0] = inventory.initial_state.probability
    for s in range(scenarios):
        for t in range(periods):
            for i in range(components):
                distribution[s, t + 1, i] = (
                    distribution[s, t, i] @ matrices.scaled[s, i, decision[i, t]]
                )

    cost = 0.0
    embodied = 0.0
    for t in range(periods):
        discount = params.discount_factor**t
        for i in range(components):
            action = decision[i, t]
            cost += discount * float(params.cost[i, action])
            embodied += float(params.embodied_emissions[i, action])

    operational = np.zeros(scenarios)
    risk = np.zeros(scenarios)
    failure_cost = np.zeros(scenarios)
    phi = params.failure_probability
    kappa = params.comfort_value
    score = _condition_score(states)
    condition_shortfall = np.zeros(scenarios)
    comfort_shortfall = np.zeros(scenarios)
    cap_breaches = 0
    for s in range(scenarios):
        for i in range(components):
            weighted_phi = params.consequence_weight[i] * phi[i]
            weighted_gamma = (
                params.consequence_weight[i] * params.failure_cost[i] * phi[i]
            )
            for t in range(1, periods + 1):
                mass = distribution[s, t, i]
                operational[s] += float(mass @ params.operational_emissions[i])
                risk[s] += float(mass @ weighted_phi)
                failure_cost[s] += float(mass @ weighted_gamma)
                if float(mass @ phi[i]) > params.failure_cap + 1e-9:
                    cap_breaches += 1
                condition_shortfall[s] = max(
                    condition_shortfall[s], params.condition_floor - float(mass @ score)
                )
                if params.comfort_critical[i]:
                    comfort_shortfall[s] = max(
                        comfort_shortfall[s],
                        params.comfort_floor - float(mass @ kappa[i]),
                    )

    budget_used = np.zeros(periods)
    labour_used = np.zeros(periods)
    material_used = np.zeros((params.materials, periods))
    zone_used = np.zeros((int(params.zone.max()) + 1, periods))
    window_breaches = 0
    for t in range(periods):
        for i in range(components):
            action = decision[i, t]
            budget_used[t] += float(params.cost[i, action])
            labour_used[t] += float(params.labour_hours[i, action])
            material_used[:, t] += params.material_quantity[i, action]
            if action != NONE:
                zone_used[params.zone[i], t] += 1
                if not params.allowed[i, action, t]:
                    window_breaches += 1

    return Simulation(
        decision=decision,
        distribution=distribution,
        cost=float(cost),
        embodied=float(embodied),
        operational=operational,
        risk=risk,
        carbon=embodied + operational,
        failure_cost=failure_cost,
        budget_used=budget_used,
        labour_used=labour_used,
        material_used=material_used,
        zone_used=zone_used,
        window_breaches=window_breaches,
        cap_breaches=cap_breaches,
        condition_shortfall=condition_shortfall,
        comfort_shortfall=comfort_shortfall,
    )


class Programme:
    """One mixed-integer programme over a horizon and a set of scenarios.

    The model is kept as small as the formulation allows, because the solve
    dominates the runtime:

    * do-nothing is the complement of the other actions, so it carries no binary
      of its own — three binaries per component and period instead of four, with
      the same feasible set;
    * the ``w`` auxiliaries serve only the two non-improvement actions, since an
      improving action maps all mass to its restored state;
    * floor slacks exist only in soft mode, where the minimax uses them, and the
      cost and risk envelopes only when the caller asks for them, which is only
      the epsilon-constraint front.
    """

    def __init__(
        self,
        inventory: Inventory,
        projection: Projection,
        *,
        scenarios: tuple[int, ...] | list[int],
        periods: int | None = None,
        weights: Weights = Weights(),
        floor_mode: str = "hard",
        envelope: bool = False,
        bound_periods: int | None = None,
    ) -> None:
        if floor_mode not in ("hard", "soft"):
            raise ValueError("floor_mode must be hard or soft")
        self.inventory = inventory
        self.projection = projection
        self.parameters = inventory.parameters
        self.matrices = projection.matrices
        self.scenarios = tuple(scenarios)
        self.periods = periods or self.parameters.periods
        self.weights = weights
        self.floor_mode = floor_mode
        self.envelope = envelope
        self.bound_periods = bound_periods or self.periods
        if not 1 <= self.bound_periods <= self.periods:
            raise ValueError("bound_periods must lie within the horizon")
        self.initial = inventory.initial_state.probability
        self.problem = pulp.LpProblem("maintenance", pulp.LpMinimize)

        self.y: dict[tuple[int, int, int], pulp.LpVariable] = {}
        self.pi: dict[tuple[int, int, int, int], pulp.LpVariable] = {}
        self.w: dict[tuple[int, int, int, int, int], pulp.LpVariable] = {}
        self.slack_condition: dict[tuple[int, int, int], pulp.LpVariable] = {}
        self.slack_comfort: dict[tuple[int, int, int], pulp.LpVariable] = {}
        self._build()
        self._build_expressions()

    # -- construction -----------------------------------------------------
    def _build(self) -> None:
        p = self.parameters
        components, actions, states = p.components, p.actions, p.states
        periods = self.periods

        # Do-nothing is the complement of the other actions, so it carries no
        # binary of its own: one fewer per component and period, and the same
        # feasible set.
        for i in range(components):
            for a in range(1, actions):
                for t in range(periods):
                    upper = 1 if (not self.weights.windows or p.allowed[i, a, t]) else 0
                    self.y[i, a, t] = self.problem.add_variable(
                        f"y_{i}_{a}_{t}", 0, upper, cat="Binary"
                    )
        for i in range(components):
            for t in range(periods):
                self.problem.addConstraint(
                    pulp.lpSum(self.y[i, a, t] for a in range(1, actions)) <= 1,
                    name=f"one_action_{i}_{t}",
                )

        if self.weights.budget:
            for t in range(periods):
                self.problem.addConstraint(
                    pulp.lpSum(
                        float(p.cost[i, a]) * self.y[i, a, t]
                        for i in range(components)
                        for a in range(1, actions)
                    )
                    <= float(p.budget[t]),
                    name=f"budget_{t}",
                )
        if self.weights.labour:
            for t in range(periods):
                self.problem.addConstraint(
                    pulp.lpSum(
                        float(p.labour_hours[i, a]) * self.y[i, a, t]
                        for i in range(components)
                        for a in range(1, actions)
                    )
                    <= float(p.labour_cap[t]),
                    name=f"labour_{t}",
                )
        if self.weights.material:
            for b in range(p.materials):
                for t in range(periods):
                    self.problem.addConstraint(
                        pulp.lpSum(
                            float(p.material_quantity[i, a, b]) * self.y[i, a, t]
                            for i in range(components)
                            for a in range(1, actions)
                        )
                        <= float(p.material_cap[b, t]),
                        name=f"material_{b}_{t}",
                    )
        if self.weights.zone:
            for zone in np.unique(p.zone):
                members = [i for i in range(components) if p.zone[i] == zone]
                for t in range(periods):
                    self.problem.addConstraint(
                        pulp.lpSum(
                            self.y[i, a, t]
                            for i in members
                            for a in range(1, actions)
                        )
                        <= int(p.zone_cap[t]),
                        name=f"zone_{int(zone)}_{t}",
                    )

        for s in self.scenarios:
            for i in range(components):
                for t in range(1, periods + 1):
                    for k in range(states):
                        self.pi[s, i, t, k] = self.problem.add_variable(
                            f"pi_{s}_{i}_{t}_{k}", 0, 1
                        )

        for s in self.scenarios:
            for i in range(components):
                for t in range(periods):
                    for a in (NONE, MINOR):
                        for k in range(states):
                            self.w[s, i, a, t, k] = self.problem.add_variable(
                                f"w_{s}_{i}_{a}_{t}_{k}", 0, 1
                            )

        # w carries the product of the chosen action and the state probability.
        # An improving action maps all mass to its restored state, so its
        # propagation term is the binary itself and no w is carried for it; the
        # auxiliary variables serve the two non-improvement actions only.
        for s in self.scenarios:
            for i in range(components):
                for t in range(periods):
                    for k in range(states):
                        source = (
                            float(self.initial[i, k])
                            if t == 0
                            else self.pi[s, i, t, k]
                        )
                        self.problem.addConstraint(
                            pulp.lpSum(self.w[s, i, a, t, k] for a in (NONE, MINOR))
                            <= source,
                            name=f"wsum_{s}_{i}_{t}_{k}",
                        )
                    self.problem.addConstraint(
                        pulp.lpSum(
                            self.w[s, i, MINOR, t, k] for k in range(states)
                        )
                        <= self.y[i, MINOR, t],
                        name=f"wlink_{s}_{i}_minor_{t}",
                    )
                    # w for do-nothing is bounded by its complement: the binary
                    # sum plus the do-nothing mass cannot exceed one.
                    self.problem.addConstraint(
                        pulp.lpSum(
                            self.w[s, i, NONE, t, k] for k in range(states)
                        )
                        + pulp.lpSum(self.y[i, a, t] for a in range(1, actions))
                        <= 1,
                        name=f"wlink_{s}_{i}_none_{t}",
                    )
                    improving = [
                        a
                        for a in range(actions)
                        if int(p.restored_state[i, a]) >= 0
                    ]
                    # Mass is conserved: the non-improvement states carry what the
                    # improving action does not, since exactly one action is chosen.
                    self.problem.addConstraint(
                        pulp.lpSum(
                            self.w[s, i, a, t, k]
                            for a in (NONE, MINOR)
                            for k in range(states)
                        )
                        == 1.0
                        - pulp.lpSum(self.y[i, a, t] for a in improving),
                        name=f"wmass_{s}_{i}_{t}",
                    )
                    improving_terms: dict[int, list] = {k: [] for k in range(states)}
                    for a in range(actions):
                        restored = int(p.restored_state[i, a])
                        if restored >= 0:
                            improving_terms[restored].append(self.y[i, a, t])
                    for k_next in range(states):
                        terms = list(improving_terms[k_next])
                        for a in (NONE, MINOR):
                            for k in range(states):
                                coefficient = float(
                                    self.matrices.scaled[s, i, a, k, k_next]
                                )
                                if coefficient:
                                    terms.append(coefficient * self.w[s, i, a, t, k])
                        self.problem.addConstraint(
                            self.pi[s, i, t + 1, k_next] == pulp.lpSum(terms),
                            name=f"prop_{s}_{i}_{t}_{k_next}",
                        )

        score = _condition_score(states)
        for s in self.scenarios:
            for i in range(components):
                for t in range(1, periods + 1):
                    if self.weights.failure_cap:
                        self.problem.addConstraint(
                            pulp.lpSum(
                                float(p.failure_probability[i, k])
                                * self.pi[s, i, t, k]
                                for k in range(states)
                            )
                            <= float(p.failure_cap),
                            name=f"cap_{s}_{i}_{t}",
                        )
                    if self.weights.condition_floor:
                        body = pulp.lpSum(
                            float(score[k]) * self.pi[s, i, t, k]
                            for k in range(states)
                        )
                        if self.floor_mode == "hard":
                            self.problem.addConstraint(
                                body >= float(p.condition_floor),
                                name=f"floor_{s}_{i}_{t}",
                            )
                        else:
                            self.slack_condition[s, i, t] = self.problem.add_variable(
                                f"sc_{s}_{i}_{t}", 0, 1
                            )
                            self.problem.addConstraint(
                                body + self.slack_condition[s, i, t]
                                >= float(p.condition_floor),
                                name=f"floor_{s}_{i}_{t}",
                            )
                    if self.weights.comfort and p.comfort_critical[i]:
                        body = pulp.lpSum(
                            float(p.comfort_value[i, k]) * self.pi[s, i, t, k]
                            for k in range(states)
                        )
                        if self.floor_mode == "hard":
                            self.problem.addConstraint(
                                body >= float(p.comfort_floor),
                                name=f"comfort_{s}_{i}_{t}",
                            )
                        else:
                            self.slack_comfort[s, i, t] = self.problem.add_variable(
                                f"sf_{s}_{i}_{t}", 0, 1
                            )
                            self.problem.addConstraint(
                                body + self.slack_comfort[s, i, t]
                                >= float(p.comfort_floor),
                                name=f"comfort_{s}_{i}_{t}",
                            )

        if self.envelope:
            self.cost_bound = self.problem.add_variable("cost_bound", 0, BIG_COST)
            self.risk_bound = {
                s: self.problem.add_variable(f"risk_bound_{s}", 0, BIG_RISK)
                for s in self.scenarios
            }
        else:
            self.cost_bound = None
            self.risk_bound = {}
        self.z = self.problem.add_variable("z", 0, 1e6)

    def _build_expressions(self) -> None:
        p = self.parameters
        components, actions = p.components, p.actions
        periods = self.periods

        self.cost = pulp.lpSum(
            float(p.discount_factor**t) * float(p.cost[i, a]) * self.y[i, a, t]
            for t in range(periods)
            for i in range(components)
            for a in range(1, actions)
        )
        self.embodied = pulp.lpSum(
            float(p.embodied_emissions[i, a]) * self.y[i, a, t]
            for t in range(periods)
            for i in range(components)
            for a in range(1, actions)
        )
        # The envelope bounds cover the first ``bound_periods`` periods only, so
        # a rolling block can bound its committed part while its look-ahead is
        # free of the epsilon constraint.
        bound_periods = self.bound_periods
        self.cost_envelope = pulp.lpSum(
            float(p.discount_factor**t) * float(p.cost[i, a]) * self.y[i, a, t]
            for t in range(bound_periods)
            for i in range(components)
            for a in range(1, actions)
        )
        if self.envelope:
            self.problem.addConstraint(
                self.cost_envelope <= self.cost_bound, name="cost_envelope"
            )

        self.risk: dict[int, pulp.LpAffineExpression] = {}
        self.operational: dict[int, pulp.LpAffineExpression] = {}
        self.failure: dict[int, pulp.LpAffineExpression] = {}
        for s in self.scenarios:
            self.risk[s] = pulp.lpSum(
                float(p.consequence_weight[i])
                * float(p.failure_probability[i, k])
                * self.pi[s, i, t, k]
                for t in range(1, periods + 1)
                for i in range(components)
                for k in range(p.states)
            )
            self.operational[s] = pulp.lpSum(
                float(p.operational_emissions[i, k]) * self.pi[s, i, t, k]
                for t in range(1, periods + 1)
                for i in range(components)
                for k in range(p.states)
            )
            self.risk_envelope = pulp.lpSum(
                float(p.consequence_weight[i])
                * float(p.failure_probability[i, k])
                * self.pi[s, i, t, k]
                for t in range(1, bound_periods + 1)
                for i in range(components)
                for k in range(p.states)
            )
            if self.envelope:
                self.problem.addConstraint(
                    self.risk_envelope <= self.risk_bound[s],
                    name=f"risk_envelope_{s}",
                )
            self.failure[s] = pulp.lpSum(
                float(p.consequence_weight[i])
                * float(p.failure_cost[i])
                * float(p.failure_probability[i, k])
                * self.pi[s, i, t, k]
                for t in range(1, periods + 1)
                for i in range(components)
                for k in range(p.states)
            )
        self.carbon = {s: self.embodied + self.operational[s] for s in self.scenarios}
        self.breach = {
            s: pulp.lpSum(
                var
                for (scenario, _, _), var in self.slack_condition.items()
                if scenario == s
            )
            + pulp.lpSum(
                var
                for (scenario, _, _), var in self.slack_comfort.items()
                if scenario == s
            )
            for s in self.scenarios
        }

    # -- solving ----------------------------------------------------------
    def set_objective(self, expression) -> None:
        self.problem.setObjective(expression)

    def bound_cost(self, value: float) -> None:
        if self.cost_bound is None:
            raise RuntimeError("the programme was built without envelope bounds")
        self.cost_bound.lowBound = 0.0
        self.cost_bound.upBound = max(0.0, float(value))

    def bound_risk(self, scenario: int, value: float) -> None:
        if scenario not in self.risk_bound:
            raise RuntimeError("the programme was built without envelope bounds")
        self.risk_bound[scenario].lowBound = 0.0
        self.risk_bound[scenario].upBound = max(0.0, float(value))

    def solve(self, options: SolveOptions = SolveOptions()) -> SolveOutcome:
        extra: dict[str, float] = {}
        if options.heuristic_effort is not None:
            extra["mip_heuristic_effort"] = float(options.heuristic_effort)
        solver = pulp.HiGHS(
            msg=options.msg,
            timeLimit=options.time_limit,
            gapRel=options.gap_rel,
            warmStart=options.warm_start,
            **extra,
        )
        stats = self.problem.solve(solver)
        optimal = stats.status == pulp.LpSolveStatus.Optimal
        decision = self._decision() if stats.has_solution else None
        simulation = (
            simulate(self.inventory, self.projection, decision)
            if decision is not None
            else None
        )
        return SolveOutcome(
            status=str(stats.status_str),
            has_solution=bool(stats.has_solution),
            optimal=optimal,
            objective=float(stats.objective) if stats.objective is not None else None,
            decision=decision,
            simulation=simulation,
            gap=float(stats.gap_rel) if stats.gap_rel is not None else None,
        )

    def _decision(self) -> np.ndarray:
        decision = np.zeros((self.parameters.components, self.periods), dtype=int)
        for key, var in self.y.items():
            i, a, t = key
            value = var.value()
            if value is not None and value > 0.5:
                decision[i, t] = a
        return decision


# -- anchors ---------------------------------------------------------------
def anchors(
    inventory: Inventory,
    projection: Projection,
    scenarios: tuple[int, ...] | list[int],
    *,
    periods: int | None = None,
    weights: Weights = Weights(),
    options: SolveOptions = SolveOptions(),
) -> dict[tuple[int, str], float]:
    """Per scenario, the value of each objective minimised under the hard constraints."""
    values: dict[tuple[int, str], float] = {}
    for s in scenarios:
        # The ideal point is the hard-constrained minimum, so the floors are not
        # carried here at all: keeping them as free slacks would only add
        # variables and constraints.
        programme = Programme(
            inventory,
            projection,
            scenarios=(s,),
            periods=periods,
            weights=replace(weights, condition_floor=False, comfort=False),
            floor_mode="hard",
        )
        for name in OBJECTIVES:
            expression = {
                "cost": programme.cost,
                "risk": programme.risk[s],
                "carbon": programme.carbon[s],
            }[name]
            programme.set_objective(expression)
            outcome = programme.solve(options)
            if not outcome.has_solution or outcome.simulation is None:
                raise InfeasibleInstance(
                    f"no hard-feasible plan under scenario {s} when minimising {name}"
                )
            values[(s, name)] = {
                "cost": outcome.simulation.cost,
                "risk": outcome.simulation.risk[s],
                "carbon": outcome.simulation.carbon[s],
            }[name]
    return values


# -- the epsilon-constraint front -----------------------------------------
def _non_dominated(plans: list[PlanRecord]) -> list[PlanRecord]:
    kept: list[PlanRecord] = []
    for plan in plans:
        dominated = False
        for other in plans:
            if other is plan:
                continue
            no_worse = (
                other.cost <= plan.cost + 1e-9
                and other.risk <= plan.risk + 1e-9
                and other.carbon <= plan.carbon + 1e-9
            )
            better = (
                other.cost < plan.cost - 1e-9
                or other.risk < plan.risk - 1e-9
                or other.carbon < plan.carbon - 1e-9
            )
            if no_worse and better:
                dominated = True
                break
        if not dominated:
            kept.append(plan)
    return kept


def front(
    inventory: Inventory,
    projection: Projection,
    scenario: int,
    *,
    n_cost: int = 20,
    n_risk: int = 20,
    periods: int | None = None,
    weights: Weights = Weights(),
    options: SolveOptions = SolveOptions(),
) -> Front:
    """The epsilon-constraint front of one scenario (Section 3.4.5)."""
    if n_cost < 1 or n_risk < 1:
        raise ValueError("the grid needs at least one step on each axis")
    programme = Programme(
        inventory,
        projection,
        scenarios=(scenario,),
        periods=periods,
        weights=weights,
        floor_mode="hard",
        envelope=True,
    )
    period_count = programme.periods
    components = programme.parameters.components

    programme.set_objective(programme.cost)
    cheapest = programme.solve(options)
    if not cheapest.has_solution or cheapest.simulation is None:
        raise InfeasibleInstance(
            f"no floor-satisfying plan under scenario {scenario}"
        )
    cost_low = cheapest.simulation.cost
    cost_high = 2.0 * cost_low
    if cost_high <= cost_low:
        cost_high = cost_low + max(1.0, 0.1 * cost_low)

    do_nothing = np.zeros((components, period_count), dtype=int)
    idle = simulate(inventory, projection, do_nothing)
    # The do-nothing risk is far above that of any plan meeting the floors, so
    # the axis ends at the cheapest plan's risk, where the trade-off starts.
    risk_high = float(cheapest.simulation.risk[scenario])
    if risk_high <= 0.0:
        risk_high = 1.0

    carbon_reference = max(float(idle.carbon[scenario]), 1.0)
    cost_values = np.linspace(cost_low, cost_high, n_cost)
    risk_values = np.linspace(0.0, risk_high, n_risk)

    plans: list[PlanRecord] = []
    solves = 0
    feasible = 0
    unproven = 0
    first_solve = True
    for cost_bound in cost_values:
        for risk_bound in risk_values:
            programme.bound_cost(cost_bound)
            programme.bound_risk(scenario, risk_bound)
            programme.set_objective(
                programme.carbon[scenario]
                + AUGMENTATION
                * (
                    programme.cost / max(cost_high, 1e-9)
                    + programme.risk[scenario] / max(risk_high, 1e-9)
                    + programme.carbon[scenario] / carbon_reference
                )
            )
            # A grid cell starts from the previous cell's solution when warm
            # starting is asked for: adjacent cells have similar optima, and
            # this buys a better incumbent even where it cannot close the gap.
            cell_options = options
            if options.warm_start and not first_solve:
                cell_options = replace(options, warm_start=True)
            outcome = programme.solve(cell_options)
            first_solve = False
            solves += 1
            if not outcome.has_solution or outcome.simulation is None:
                continue
            feasible += 1
            if not outcome.optimal:
                unproven += 1
            plans.append(
                PlanRecord(
                    decision=outcome.decision,
                    cost=float(outcome.simulation.cost),
                    risk=float(outcome.simulation.risk[scenario]),
                    carbon=float(outcome.simulation.carbon[scenario]),
                    failure_cost=float(outcome.simulation.failure_cost[scenario]),
                )
            )

    unique: dict[bytes, PlanRecord] = {}
    for plan in plans:
        unique.setdefault(plan.decision.tobytes(), plan)
    kept = sorted(
        _non_dominated(list(unique.values())),
        key=lambda plan: (plan.cost, plan.risk, plan.carbon, plan.decision.tobytes()),
    )
    return Front(
        scenario=scenario,
        plans=kept,
        cost_low=float(cost_low),
        cost_high=float(cost_high),
        risk_high=float(risk_high),
        solves=solves,
        feasible_solves=feasible,
        unproven=unproven,
    )


# -- the robust plan -------------------------------------------------------
def minimax_plan(
    inventory: Inventory,
    projection: Projection,
    ideal: dict[tuple[int, str], float],
    nadir: dict[tuple[int, str], float],
    scenarios: tuple[int, ...] | list[int],
    *,
    periods: int | None = None,
    weights: Weights = Weights(),
    options: SolveOptions = SolveOptions(),
) -> RobustPlan:
    """Minimise the maximum normalized regret over the projection scenarios."""
    programme = Programme(
        inventory,
        projection,
        scenarios=scenarios,
        periods=periods,
        weights=weights,
        floor_mode="soft",
    )
    expressions = {
        "cost": programme.cost,
        "risk": {s: programme.risk[s] for s in scenarios},
        "carbon": {s: programme.carbon[s] for s in scenarios},
    }

    for s in scenarios:
        for name in OBJECTIVES:
            expression = (
                expressions[name] if name == "cost" else expressions[name][s]
            )
            best = ideal[(s, name)]
            worst = nadir[(s, name)]
            span = worst - best
            if span <= 1e-9:
                continue
            programme.problem.addConstraint(
                span * programme.z - expression >= -best,
                name=f"regret_{name}_{s}",
            )

    slack_total = sum(programme.breach.values())
    programme.set_objective(programme.z + SLACK_PENALTY * slack_total)
    outcome = programme.solve(options)
    if not outcome.has_solution or outcome.simulation is None:
        raise InfeasibleInstance(
            "the robust programme is infeasible under the hard constraints"
        )

    simulation = outcome.simulation
    regrets: dict[tuple[int, str], float] = {}
    for s in scenarios:
        values = {
            "cost": simulation.cost,
            "risk": float(simulation.risk[s]),
            "carbon": float(simulation.carbon[s]),
        }
        for name in OBJECTIVES:
            span = nadir[(s, name)] - ideal[(s, name)]
            if span <= 1e-9:
                continue
            regrets[(s, name)] = (values[name] - ideal[(s, name)]) / span
    z = max(regrets.values()) if regrets else 0.0
    return RobustPlan(
        decision=outcome.decision,
        simulation=simulation,
        z=float(z),
        regrets=regrets,
        anchors_used={"ideal": dict(ideal), "nadir": dict(nadir)},
    )


# -- the minimum-distance plan --------------------------------------------
def minimum_distance_plan(front_result: Front) -> PlanRecord:
    """The plan nearest the ideal point of the front in the normalised space."""
    if not front_result.plans:
        raise ValueError("the front carries no plans")
    ideal = front_result.ideal()
    span = front_result.span()

    def distance(plan: PlanRecord) -> float:
        return float(
            np.sqrt(
                sum(
                    ((getattr(plan, name) - ideal[name]) / span[name]) ** 2
                    for name in OBJECTIVES
                )
            )
        )

    return min(front_result.plans, key=distance)


# -- verification by enumeration -----------------------------------------
def enumerate_decisions(
    components: int, periods: int, actions: int = 4
):
    """Every assignment of one action per component and period."""
    for choice in product(range(actions), repeat=components * periods):
        yield np.array(choice, dtype=int).reshape(components, periods)
