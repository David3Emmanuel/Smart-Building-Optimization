"""The study run and the sensitivity sweep of Section 3.7.4 (Table 3-5).

Each variation changes one parameter of the case and repeats the study. Results
are stored one file per variation, so an interrupted sweep resumes where it
stopped. A variation with no feasible plan is a result and is stored as one.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ..data.case import Case
from ..model.layers import assemble_inventory, build_projection
from .baselines import B2_WEIGHTS, REPAIR_THRESHOLD, reactive_plan
from .horizon import CaseStudy, ExactFront, Settings, exact_fronts, study_case
from .selection import InfeasibleInstance

SLACK = 10.0


@dataclass(frozen=True)
class Variation:
    name: str
    parameter: str
    level: str
    case: Case
    discount_all: bool = False


@dataclass
class StudyResult:
    variation: str
    case: Case
    study: CaseStudy | None
    ablated: ExactFront | None
    reactive: dict | None
    failure: str | None
    seconds: float


def _windows(case: Case, tightened: bool) -> Case:
    """Dry-season work limited to the first quarter, or every window opened."""
    components = []
    for component in case.components:
        windows = {}
        if tightened:
            windows = {
                action: frozenset({1}) if quarters == {1, 4} else quarters
                for action, quarters in component.windows.items()
            }
        components.append(replace(component, windows=windows))
    return case.with_changes(components=tuple(components))


def _climate(case: Case, scale: float) -> Case:
    return case.with_changes(
        climate_factors={
            name: {s: 1.0 + scale * (value - 1.0) for s, value in factors.items()}
            for name, factors in case.climate_factors.items()
        }
    )


def _plant_climate(case: Case, high: float) -> Case:
    """Faster climate wear on the HVAC plant alone, other classes unchanged.

    The moderate factor keeps its base proportion of the high scenario's effect.
    """
    base = case.climate_factors["hvac"]
    scale = (high - 1.0) / (base["high"] - 1.0)
    factors = {s: 1.0 + scale * (value - 1.0) for s, value in base.items()}
    return case.with_changes(climate_factors={**case.climate_factors, "hvac": factors})


def variations(case: Case) -> list[Variation]:
    """Table 3-5, one parameter at a time around the base case."""
    fabric = case.material_caps["fabric"]
    smallest = max(
        c.replacement_quantity for c in case.components if c.material == "fabric"
    )
    good, fair, poor, failed = case.comfort_values
    rows = [
        ("budget", "100 M", {"quarterly_budget": 100e6}),
        ("budget", "160 M", {"quarterly_budget": 160e6}),
        ("budget", "slack", {"quarterly_budget": SLACK * case.quarterly_budget}),
        ("labour", "3,000 h", {"quarterly_labour_cap": 3000.0}),
        ("labour", "5,000 h", {"quarterly_labour_cap": 5000.0}),
        ("labour", "slack", {"quarterly_labour_cap": SLACK * case.quarterly_labour_cap}),
        ("material", "tight", {"material_caps": {**case.material_caps, "fabric": smallest}}),
        ("material", "slack",
         {"material_caps": {k: SLACK * v for k, v in case.material_caps.items()}}),
        ("zone cap", "1", {"zone_cap": 1}),
        ("zone cap", "3", {"zone_cap": 3}),
        ("failure cap", "0.10", {"failure_cap": 0.10}),
        ("failure cap", "0.20", {"failure_cap": 0.20}),
        ("condition floor", "0.55", {"condition_floor": 0.55}),
        ("condition floor", "0.65", {"condition_floor": 0.65}),
        ("discount factor", "0.975", {"discount_factor": 0.975}),
        ("discount factor", "0.995", {"discount_factor": 0.995}),
        ("comfort floor", "0.75", {"comfort_floor": 0.75}),
        ("comfort floor", "0.85", {"comfort_floor": 0.85}),
        ("comfort values", "good state 0.85",
         {"comfort_values": (good, fair - 0.05, poor, failed)}),
        ("comfort values", "good state 0.95",
         {"comfort_values": (good, fair + 0.05, poor, failed)}),
        ("all resources", "slack",
         {"quarterly_budget": SLACK * case.quarterly_budget,
          "quarterly_labour_cap": SLACK * case.quarterly_labour_cap,
          "material_caps": {k: SLACK * v for k, v in case.material_caps.items()}}),
    ]
    assert fabric >= smallest
    built = [
        Variation(f"{p} {level}".replace(" ", "-").replace(",", ""), p, level,
                  case.with_changes(**changes))
        for p, level, changes in rows
    ]
    built += [
        Variation("windows-tight", "access windows", "tightened", _windows(case, True)),
        Variation("windows-open", "access windows", "open", _windows(case, False)),
        Variation("climate-half", "climate factors", "half", _climate(case, 0.5)),
        Variation("climate-double", "climate factors", "double", _climate(case, 2.0)),
        Variation("hvac-climate-1.35", "HVAC climate factor", "1.35",
                  _plant_climate(case, 1.35)),
        Variation("hvac-climate-1.69", "HVAC climate factor", "1.69",
                  _plant_climate(case, 1.69)),
        Variation("discount-all", "risk and carbon", "discounted", case, True),
    ]
    return built


def run_variation(variation: Variation, settings: Settings, ablate: bool = True) -> StudyResult:
    """One variation: the study, the B2 front and the reactive policy B1."""
    started = time.time()
    case = variation.case
    settings = replace(settings, discount_all=variation.discount_all)
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    study = ablated = reactive = failure = None
    try:
        study = study_case(inventory, projection, settings=settings)
        if ablate:
            ablated = exact_fronts(
                inventory, projection, (0,), weights=B2_WEIGHTS, settings=settings
            )[0]
        reactive = {
            threshold: reactive_plan(inventory, projection, 0, threshold=threshold)
            for threshold in (0.15, 0.25, REPAIR_THRESHOLD, 0.75)
        }
    except InfeasibleInstance as error:
        failure = str(error)
    return StudyResult(
        variation.name, case, study, ablated, reactive, failure, time.time() - started
    )


def load(path: Path) -> StudyResult:
    """Read a stored result. Only open files this package wrote: they are pickles."""
    with path.open("rb") as handle:
        return pickle.load(handle)


def run_stored(
    variation: Variation, settings: Settings, directory: Path, ablate: bool = True
) -> StudyResult:
    """Run a variation unless its result is already on disk."""
    path = directory / f"{variation.name}.pkl"
    if path.exists():
        return load(path)
    parts = directory / "parts" / variation.name
    result = run_variation(variation, replace(settings, store=parts), ablate)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(result, handle)
    temporary.replace(path)
    return result
