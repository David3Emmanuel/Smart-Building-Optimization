"""Export the synthetic case as a data-collection pack.

The pack is what a client fills in to replace the assumed values with sourced
data: one workbook with a sheet per data family, a short guide, the data
collection map and the provenance of every value, plus the same inputs as CSV.
The derived matrices are included for reference; they are model output, not
inputs.

Nothing here changes the case: the pack is generated from
:func:`smart_building_optimization.case.default_case`.
"""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from .case import Case, default_case
from .formatting import render_value
from .items import Projection
from .layers import assemble_inventory, build_projection

STATE_LABELS = ("new", "good", "fair", "failed")

ASSET_HEADERS = (
    "component",
    "component_class",
    "zone",
    "consequence_weight",
    "service_life_years",
    "weibull_beta",
    "state_1_new",
    "state_2_good",
    "state_3_fair",
    "state_4_failed",
    "failure_cost_naira",
    "comfort_critical",
    "repair_restores_state",
)
INTERVENTION_HEADERS = (
    "component",
    "action",
    "cost_naira",
    "labour_hours",
    "material",
    "material_quantity",
    "embodied_kgCO2e",
)
CONDITION_HEADERS = (
    "state",
    "label",
    "condition_score",
    "failure_probability",
    "comfort_value",
)
WINDOW_HEADERS = ("component", "action", "allowed_quarters")
RESOURCE_HEADERS = ("parameter", "value", "unit", "note")
PERIOD_HEADERS = (
    "period",
    "year",
    "quarter",
    "budget_naira",
    "labour_cap_hours",
    "zone_cap",
    "material_fabric",
    "material_mechanical",
    "material_cable",
    "material_pipe",
)
CLIMATE_HEADERS = ("component_class", "scenario", "factor", "note")
PROVENANCE_HEADERS = ("parameter", "value", "tag", "source")
COLLECT_HEADERS = (
    "Parameter group",
    "What to collect",
    "Typical source",
    "Unit",
    "Where it goes",
)

DATA_COLLECTION = (
    (
        "Components and zones",
        "Element list for the building, the floor area or quantity of each, and the "
        "space each serves",
        "Asset register, BIM model, drawings",
        "count, m2",
        "Assets: component, component_class, zone",
    ),
    (
        "Consequence weights",
        "Criticality or service importance of each zone, from the owner's perspective",
        "Stakeholder survey, facilities policy",
        "index, 1.0 critical",
        "Assets: consequence_weight",
    ),
    (
        "Service life",
        "Expected replacement interval, or observed age at replacement",
        "Manufacturer data, durability guidance, maintenance history",
        "years",
        "Assets: service_life_years",
    ),
    (
        "Deterioration shape",
        "Distribution of time to failure or replacement for the element class",
        "Replacement records, survival analysis",
        "Weibull beta",
        "Assets: weibull_beta",
    ),
    (
        "Current condition",
        "Latest inspection rating per component, mapped to new, good, fair or failed",
        "Condition survey, defect log, inspections",
        "probability per state",
        "Assets: state_1_new .. state_4_failed",
    ),
    (
        "Intervention cost",
        "Unit rate or recent contract price for each action, escalated to the base year",
        "Tenders, quotations, price guides",
        "naira, base year stated",
        "Interventions: cost_naira",
    ),
    (
        "Labour",
        "Crew hours or productivity per intervention",
        "Work orders, contractor schedules, productivity rates",
        "hours",
        "Interventions: labour_hours",
    ),
    (
        "Materials",
        "Bill of quantities per intervention, grouped into the shared supply lines",
        "BoQ, drawings, procurement records",
        "m2, m, units",
        "Interventions: material, material_quantity",
    ),
    (
        "Embodied carbon",
        "Emission factor per intervention, from the materials it consumes",
        "Environmental product declarations, carbon factor inventories",
        "kgCO2e",
        "Interventions: embodied_kgCO2e",
    ),
    (
        "Operational emissions",
        "Metered energy per system, by condition state where sub-metering allows",
        "Utility bills, sub-meters, building management logs",
        "kWh converted to kgCO2e",
        "Condition: operational contribution per state",
    ),
    (
        "Failure consequences",
        "Cost of a failure event: emergency repair, downtime, collateral damage",
        "Incident reports, insurance claims, work orders",
        "naira",
        "Assets: failure_cost_naira",
    ),
    (
        "Failure probability by state",
        "Share of components in each condition state that have failed",
        "Failure logs, condition surveys, maintenance records",
        "probability, 0 to 1",
        "Condition: failure_probability",
    ),
    (
        "Comfort values",
        "Level-of-service score of each condition state for comfort-critical systems",
        "Facilities standards, occupant survey",
        "index, 0 to 1",
        "Condition: comfort_value",
    ),
    (
        "Climate factors",
        "Projected effect of each climate scenario on the service life of each class",
        "Downscaled climate projections, durability studies",
        "multiplier, 1.0 = no effect",
        "Climate: factor",
    ),
    (
        "Budget",
        "Maintenance or renewal budget available per quarter for the component set",
        "Finance records, operating budget",
        "naira per quarter",
        "Resources, Period caps: budget_naira",
    ),
    (
        "Labour cap",
        "Maintenance crew hours available per quarter",
        "Staffing plan, rosters, contractor availability",
        "hours per quarter",
        "Resources, Period caps: labour_cap_hours",
    ),
    (
        "Material caps",
        "Quarterly procurement or supply limit for each material line",
        "Procurement plan, supplier agreements",
        "quantity per quarter",
        "Resources, Period caps: material_*",
    ),
    (
        "Zone capacity",
        "How many interventions a zone can absorb in one quarter without disruption",
        "Operations and facilities judgement",
        "count per quarter",
        "Resources, Period caps: zone_cap",
    ),
    (
        "Access windows",
        "Quarters in which each action is physically possible: academic calendar, "
        "rainy season, plant shutdowns, access restrictions",
        "Academic calendar, maintenance plan, facilities constraints",
        "quarter numbers 1 to 4",
        "Windows: allowed_quarters",
    ),
    (
        "Policy floors",
        "Minimum acceptable condition, maximum tolerated failure probability, and "
        "minimum comfort service level",
        "Owner policy, national standards, insurer requirements",
        "index, 0 to 1",
        "Resources: condition_floor, failure_cap, comfort_floor",
    ),
    (
        "Discount rate",
        "Client's real discount rate, converted to a quarterly factor",
        "Finance policy, treasury guidance",
        "factor per quarter",
        "Resources: discount_factor",
    ),
    (
        "Routine maintenance effect",
        "How much routine servicing slows deterioration, from trials or judgement",
        "Maintenance trials, expert judgement",
        "multiplier, 0 to 1",
        "Resources: minor_deterioration_factor",
    ),
    (
        "Grid factor",
        "Carbon intensity of the electricity the building uses",
        "Utility disclosure, grid operator data",
        "kgCO2e per kWh",
        "Resources: grid_factor",
    ),
)


def asset_rows(case: Case) -> list[list[object]]:
    return [
        [
            component.name,
            component.component_class,
            component.zone,
            component.consequence_weight,
            component.life_years,
            component.beta,
            *component.initial_state,
            component.failure_cost,
            "yes" if component.comfort_critical else "no",
            component.repair_restored_state + 1,
        ]
        for component in case.components
    ]


def _shares(component, action: str) -> tuple[float, float, float, float]:
    cost = {
        "none": 0.0,
        "minor": component.minor_share,
        "repair": component.repair_share,
        "replace": 1.0,
    }[action]
    hours = {
        "none": 0.0,
        "minor": component.minor_hours_share,
        "repair": component.repair_hours_share,
        "replace": 1.0,
    }[action]
    quantity = {
        "none": 0.0,
        "minor": component.minor_quantity_share,
        "repair": component.repair_quantity_share,
        "replace": 1.0,
    }[action]
    embodied = {
        "none": 0.0,
        "minor": component.minor_embodied_share,
        "repair": component.repair_embodied_share,
        "replace": 1.0,
    }[action]
    return cost, hours, quantity, embodied


def intervention_rows(case: Case) -> list[list[object]]:
    rows: list[list[object]] = []
    for component in case.components:
        for action in case.actions:
            cost_share, hour_share, quantity_share, embodied_share = _shares(component, action)
            rows.append(
                [
                    component.name,
                    action,
                    component.replacement_cost * cost_share,
                    component.replacement_hours * hour_share,
                    component.material,
                    component.replacement_quantity * quantity_share,
                    component.replacement_embodied * embodied_share,
                ]
            )
    return rows


def condition_rows(case: Case) -> list[list[object]]:
    last = case.states - 1
    rows = []
    for index in range(case.states):
        rows.append(
            [
                index + 1,
                STATE_LABELS[index] if index < len(STATE_LABELS) else f"state_{index + 1}",
                (last - index) / last,
                case.failure_probability[index],
                case.comfort_values[index],
            ]
        )
    return rows


def window_rows(case: Case) -> list[list[object]]:
    rows = []
    for component in case.components:
        for action in case.actions:
            quarters = component.windows.get(action)
            rows.append(
                [
                    component.name,
                    action,
                    "all"
                    if quarters is None
                    else ", ".join(str(q) for q in sorted(quarters)),
                ]
            )
    return rows


def resource_rows(case: Case) -> list[list[object]]:
    rows: list[list[object]] = [
        ["states", case.states, "count", "condition states, 1 new to K failed"],
        ["periods", case.periods, "quarters", "planning horizon"],
        ["period_years", case.period_years, "years", "length of one period"],
        ["scenarios", ", ".join(case.scenarios), "names", "reference plus projections"],
        ["actions", ", ".join(case.actions), "names", "one per component per period"],
        ["materials", ", ".join(case.materials), "names", "shared supply lines"],
        ["discount_factor", case.discount_factor, "per quarter", "about 6% a year"],
        ["condition_floor", case.condition_floor, "index 0-1", "minimum acceptable condition"],
        ["failure_cap", case.failure_cap, "probability", "maximum expected failure probability"],
        ["comfort_floor", case.comfort_floor, "index 0-1", "minimum comfort service level"],
        ["zone_cap", case.zone_cap, "count per quarter", "interventions a zone can absorb"],
        ["quarterly_budget", case.quarterly_budget, "naira per quarter", "operating budget"],
        ["quarterly_labour_cap", case.quarterly_labour_cap, "hours per quarter", "crew hours"],
        [
            "minor_deterioration_factor",
            case.minor_deterioration_factor,
            "multiplier 0-1",
            "how much routine maintenance slows deterioration",
        ],
        ["grid_factor", case.grid_factor, "kgCO2e per kWh", "operational emissions"],
        [
            "comfort_critical_components",
            ", ".join(
                component.name for component in case.components if component.comfort_critical
            ),
            "names",
            "the components the comfort floor covers",
        ],
    ]
    for material, cap in case.material_caps.items():
        rows.append([f"material_cap:{material}", cap, "quantity per quarter", "supply limit"])
    for zone, weight in case.zone_weights.items():
        rows.append([f"zone_weight:{zone}", weight, "index 0-1", "consequence of the zone"])
    return rows


def period_rows(case: Case) -> list[list[object]]:
    rows = []
    for period in range(case.periods):
        year = 2026 + period // 4
        quarter = period % 4 + 1
        rows.append(
            [
                period + 1,
                year,
                quarter,
                case.quarterly_budget,
                case.quarterly_labour_cap,
                case.zone_cap,
                case.material_caps["fabric"],
                case.material_caps["mechanical"],
                case.material_caps["cable"],
                case.material_caps["pipe"],
            ]
        )
    return rows


def climate_rows(case: Case) -> list[list[object]]:
    rows = []
    for component_class, factors in case.climate_factors.items():
        for scenario in case.scenarios:
            rows.append(
                [
                    component_class,
                    scenario,
                    factors[scenario],
                    "1.0 is no acceleration; above 1 shortens service life"
                    if factors[scenario] > 1.0
                    else "held at the baseline: no climate-driven acceleration",
                ]
            )
    return rows


def provenance_rows(case: Case) -> list[list[object]]:
    rows = []
    for key in sorted(case.tags):
        tag = case.tags[key]
        if "." in key:
            component_name, field = key.split(".", 1)
            value = getattr(case.component(component_name), field)
        else:
            value = getattr(case, key)
        rows.append([key, render_value(value), tag.kind, tag.source])
    return rows


def _write_table(
    sheet: Worksheet,
    headers: tuple[str, ...],
    rows: list[list[object]],
    formats: dict[int, str] | None = None,
) -> None:
    sheet.append(list(headers))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = "A2"
    for column, short in (formats or {}).items():
        for cell in sheet.iter_cols(
            min_col=column, max_col=column, min_row=2, max_row=sheet.max_row
        ):
            for each in cell:
                each.number_format = short


def _guide_sheet(sheet: Worksheet) -> None:
    paragraphs = [
        ("Sample data pack", True),
        ("", False),
        (
            "This workbook holds the synthetic case used by the maintenance "
            "scheduling framework. It is a template for sourcing real data: replace "
            "the values in each sheet with measured or quoted values from the "
            "building, keeping the column names and units.",
            False,
        ),
        ("", False),
        (
            "None of the values is measured. They describe a fictional faculty block "
            "with lecture theatres and laboratories in Lagos and are stated "
            "assumptions of the case, as the methodology requires.",
            False,
        ),
        ("", False),
        ("Units", True),
        ("Money is in 2026 naira. One period is one quarter. Emissions are kgCO2e. "
         "Labour is in hours. Condition states run from 1 (new) to 4 (failed).",
         False),
        ("", False),
        ("Sheets", True),
        ("Collect: what to collect for each parameter, the usual source, and where it goes.", False),
        ("Assets: components, zones, service lives, deterioration shape and current condition.", False),
        ("Interventions: cost, labour, material and embodied carbon per action.", False),
        ("Condition: failure probability and comfort value of each condition state.", False),
        ("Windows: the quarters in which each action is possible.", False),
        ("Resources: policy settings, caps and weights.", False),
        ("Period caps: the same caps laid out quarter by quarter, editable.", False),
        ("Climate: the service-life factor per class and scenario.", False),
        ("Provenance: every value with its tag and source note.", False),
        ("Derived output: the transition matrices and service lives the model fits "
         "from the inputs; these are output, not data to collect.", False),
        ("", False),
        ("How to return the data", True),
        ("Fill the Assets, Interventions, Condition, Windows, Resources, Period caps "
         "and Climate sheets, and keep the Provenance sheet updated with the source "
         "of each replaced value. The CSV folder holds the same inputs for use in a "
         "database or script.", False),
    ]
    for text, bold in paragraphs:
        sheet.append([text])
        if bold and text:
            sheet.cell(row=sheet.max_row, column=1).font = Font(bold=True)
    sheet.column_dimensions["A"].width = 118
    for row in sheet.iter_rows():
        row[0].alignment = Alignment(wrap_text=True, vertical="top")


def _derived_sheet(sheet: Worksheet, case: Case, projection: Projection) -> None:
    sheet.append(["Fitted baseline transition matrices, do-nothing action"])
    sheet.cell(row=sheet.max_row, column=1).font = Font(bold=True)
    sheet.append([])
    matrix = projection.matrices.baseline
    for index, component in enumerate(case.components):
        sheet.append([f"{component.name} (class {component.component_class})"])
        sheet.cell(row=sheet.max_row, column=1).font = Font(bold=True)
        sheet.append(["from \\ to", *[str(k + 1) for k in range(case.states)]])
        for source in range(case.states):
            sheet.append(
                [str(source + 1), *[round(float(value), 6) for value in matrix[index, 0, source]]]
            )
        sheet.append([])

    sheet.append(["Service life by scenario, years"])
    sheet.cell(row=sheet.max_row, column=1).font = Font(bold=True)
    sheet.append(
        ["component", "published_life", *case.scenarios, "high_pathway_loss", "cdf_error"]
    )
    for index, component in enumerate(case.components):
        sheet.append(
            [
                component.name,
                projection.report.published_life[index],
                *[round(float(projection.report.service_life[s, index]), 3) for s in range(len(case.scenarios))],
                round(float(projection.report.reduction[-1, index]), 4),
                round(float(projection.report.cdf_error[index]), 4),
            ]
        )
    sheet.column_dimensions["A"].width = 26
    for column in "BCDEFG":
        sheet.column_dimensions[column].width = 16


def build_workbook(case: Case, projection: Projection) -> Workbook:
    """The pack as an openpyxl workbook, before it is saved."""
    workbook = Workbook()
    guide = workbook.active
    guide.title = "Guide"
    _guide_sheet(guide)

    collect = workbook.create_sheet("Collect")
    _write_table(collect, COLLECT_HEADERS, [list(row) for row in DATA_COLLECTION])

    assets = workbook.create_sheet("Assets")
    _write_table(
        assets,
        ASSET_HEADERS,
        asset_rows(case),
        formats={4: "0.00", 5: "0", 6: "0.0", 7: "0.000", 8: "0.000", 9: "0.000",
                 10: "0.000", 11: "#,##0"},
    )

    interventions = workbook.create_sheet("Interventions")
    _write_table(
        interventions,
        INTERVENTION_HEADERS,
        intervention_rows(case),
        formats={3: "#,##0", 4: "#,##0", 6: "#,##0.0", 7: "#,##0"},
    )

    condition = workbook.create_sheet("Condition")
    _write_table(
        condition,
        CONDITION_HEADERS,
        condition_rows(case),
        formats={3: "0.00", 4: "0.00", 5: "0.00"},
    )

    windows = workbook.create_sheet("Windows")
    _write_table(windows, WINDOW_HEADERS, window_rows(case))

    resources = workbook.create_sheet("Resources")
    _write_table(resources, RESOURCE_HEADERS, resource_rows(case))

    periods = workbook.create_sheet("Period caps")
    _write_table(
        periods,
        PERIOD_HEADERS,
        period_rows(case),
        formats={4: "#,##0", 5: "#,##0", 7: "#,##0", 8: "#,##0", 9: "#,##0", 10: "#,##0"},
    )

    climate = workbook.create_sheet("Climate")
    _write_table(climate, CLIMATE_HEADERS, climate_rows(case), formats={3: "0.00"})

    provenance = workbook.create_sheet("Provenance")
    _write_table(provenance, PROVENANCE_HEADERS, provenance_rows(case))

    derived = workbook.create_sheet("Derived output")
    _derived_sheet(derived, case, projection)

    widths = {
        "Collect": (30, 62, 40, 20, 38),
        "Assets": (14, 14, 12, 16, 14, 12, 12, 12, 12, 12, 18, 14, 16),
        "Interventions": (14, 10, 16, 14, 12, 18, 16),
        "Condition": (8, 10, 14, 18, 14),
        "Windows": (14, 10, 18),
        "Resources": (32, 24, 22, 48),
        "Period caps": (8, 8, 8, 16, 16, 10, 14, 16, 14, 14),
        "Climate": (18, 12, 10, 46),
        "Provenance": (30, 26, 12, 56),
    }
    for name, columns in widths.items():
        sheet = workbook[name]
        for index, width in enumerate(columns, start=1):
            sheet.column_dimensions[get_column_letter(index)].width = width
    return workbook


def _csv(path: Path, headers: tuple[str, ...], rows: list[list[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def _readme(case: Case) -> str:
    return f"""# Sample data pack

The synthetic case behind the maintenance scheduling framework, packaged as a
template for sourcing real data. Replace the values in the workbook and the CSV
files with measured or quoted values for the building, keeping the column names
and units.

Nothing here is measured. It describes a fictional faculty block with lecture
theatres and laboratories in Lagos: {len(case.components)} components, four
condition states, a {case.periods * case.period_years:g}-year horizon in
{case.periods} quarterly periods and {len(case.scenarios)} climate scenarios.
Values are stated assumptions of the case, as the methodology requires.

## What is inside

- `sample-data.xlsx` — one sheet per data family. The **Collect** sheet says
  what to collect for each parameter and where it goes; the **Guide** sheet
  explains the units; the **Derived output** sheet shows the transition matrices
  and service lives the model fits, which are output rather than data to collect.
- `csv/` — the same inputs as flat files: assets, interventions, condition,
  windows, resources, period-caps, climate, data-collection-map and provenance.

## Units

Money is in 2026 naira. One period is one quarter. Emissions are kgCO2e. Labour
is in hours. Condition states run from 1 (new) to 4 (failed). A climate factor of
1.0 means no acceleration; above 1 shortens service life.

## How the case is loaded today

The model reads its values from `smart_building_optimization/case.py`; the CSV
headers map one to one onto the fields there. Loading the pack directly is not
automated yet, so a returned pack is transcribed into the case module (or a
loader is added) before the model runs on it.
"""


def export_sample_data(directory: Path) -> list[Path]:
    """Write the workbook, the CSVs and the README into ``directory``."""
    case = default_case()
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    directory.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    tables = {
        "assets": (ASSET_HEADERS, asset_rows(case)),
        "interventions": (INTERVENTION_HEADERS, intervention_rows(case)),
        "condition": (CONDITION_HEADERS, condition_rows(case)),
        "windows": (WINDOW_HEADERS, window_rows(case)),
        "resources": (RESOURCE_HEADERS, resource_rows(case)),
        "period-caps": (PERIOD_HEADERS, period_rows(case)),
        "climate": (CLIMATE_HEADERS, climate_rows(case)),
        "data-collection-map": (COLLECT_HEADERS, [list(row) for row in DATA_COLLECTION]),
        "provenance": (PROVENANCE_HEADERS, provenance_rows(case)),
    }
    for name, (headers, rows) in tables.items():
        written.append(_csv(directory / "csv" / f"{name}.csv", headers, rows))

    workbook_path = directory / "sample-data.xlsx"
    build_workbook(case, projection).save(workbook_path)
    written.append(workbook_path)

    readme_path = directory / "README.md"
    readme_path.write_text(_readme(case), encoding="utf-8")
    written.append(readme_path)
    return written
