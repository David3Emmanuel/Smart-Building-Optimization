# Sample data pack

The synthetic case behind the maintenance scheduling framework, packaged as a
template for sourcing real data. Replace the values in the workbook and the CSV
files with measured or quoted values for the building, keeping the column names
and units.

Nothing here is measured. It describes a fictional faculty block with lecture
theatres and laboratories in Lagos: 6 components, four
condition states, a 25-year horizon in
100 quarterly periods and 3 climate scenarios.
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

The model reads its values from `smart_building_optimization/data/case.py`; the CSV
headers map one to one onto the fields there. Loading the pack directly is not
automated yet, so a returned pack is transcribed into the case module (or a
loader is added) before the model runs on it.
