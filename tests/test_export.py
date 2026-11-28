"""Tests for the sample data pack: workbook sheets, table contents and CSV pack."""

from __future__ import annotations

import csv

import pytest
from openpyxl import load_workbook

from smart_building_optimization.data.case import default_case
from smart_building_optimization.report.export import (
    ASSET_HEADERS,
    COLLECT_HEADERS,
    PERIOD_HEADERS,
    build_workbook,
    climate_rows,
    export_sample_data,
    intervention_rows,
    period_rows,
)
from smart_building_optimization.model.layers import assemble_inventory, build_projection

SHEETS = (
    "Guide",
    "Collect",
    "Assets",
    "Interventions",
    "Condition",
    "Windows",
    "Resources",
    "Period caps",
    "Climate",
    "Provenance",
    "Derived output",
)


@pytest.fixture(scope="module")
def built():
    case = default_case()
    inventory = assemble_inventory(case)
    projection = build_projection(inventory, case)
    return case, projection, build_workbook(case, projection)


def test_the_workbook_has_one_sheet_per_data_family(built):
    _, _, workbook = built
    assert workbook.sheetnames == list(SHEETS)


def test_assets_sheet_carries_every_component(built):
    case, _, workbook = built
    sheet = workbook["Assets"]
    assert sheet.max_row == len(case.components) + 1
    assert [cell.value for cell in sheet[1]] == list(ASSET_HEADERS)
    assert sheet["A2"].value == "roof"
    assert sheet["E2"].value == 30  # the roof's published service life
    assert sheet["M2"].value == 2  # repair restores the good state, one-based


def test_interventions_cover_every_action(built):
    case, _, workbook = built
    sheet = workbook["Interventions"]
    assert sheet.max_row == len(case.components) * len(case.actions) + 1
    rows = intervention_rows(case)
    roof_replace = next(
        row for row in rows if row[0] == "roof" and row[1] == "replace"
    )
    assert roof_replace[2] == pytest.approx(case.component("roof").replacement_cost)
    hvac_minor = next(
        row for row in rows if row[0] == "hvac" and row[1] == "minor"
    )
    assert hvac_minor[2] == pytest.approx(
        case.component("hvac").minor_share * case.component("hvac").replacement_cost
    )


def test_period_caps_cover_the_horizon(built):
    case, _, workbook = built
    sheet = workbook["Period caps"]
    assert [cell.value for cell in sheet[1]] == list(PERIOD_HEADERS)
    assert sheet.max_row == case.periods + 1
    assert sheet["B2"].value == 2026
    assert sheet["C2"].value == 1


def test_the_collection_map_names_a_source_and_a_destination(built):
    _, _, workbook = built
    sheet = workbook["Collect"]
    assert [cell.value for cell in sheet[1]] == list(COLLECT_HEADERS)
    for row in sheet.iter_rows(min_row=2, values_only=True):
        assert all(row), row
    source_column = [row[2] for row in sheet.iter_rows(min_row=2, values_only=True)]
    assert any("survey" in str(value).lower() for value in source_column)


def test_climate_rows_cover_every_class_and_scenario(built):
    case, _, _ = built
    rows = climate_rows(case)
    assert len(rows) == len(case.climate_factors) * len(case.scenarios)
    assert {(row[0], row[1]) for row in rows} == {
        (component_class, scenario)
        for component_class in case.climate_factors
        for scenario in case.scenarios
    }


def test_the_pack_writes_files_and_reopens(tmp_path):
    paths = export_sample_data(tmp_path)
    names = {path.relative_to(tmp_path).as_posix() for path in paths}
    assert "sample-data.xlsx" in names
    assert "README.md" in names
    assert "csv/assets.csv" in names
    assert "csv/provenance.csv" in names

    workbook = load_workbook(tmp_path / "sample-data.xlsx")
    assert workbook.sheetnames == list(SHEETS)
    assert workbook["Assets"]["A2"].value == "roof"

    with (tmp_path / "csv" / "assets.csv").open(encoding="utf-8") as handle:
        reader = list(csv.reader(handle))
    assert reader[0] == list(ASSET_HEADERS)
    assert len(reader) == 7

