"""The single CSV writer used by the report layer."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


def write_csv(path: Path, header: list[str], rows: Iterable[list[object]]) -> None:
    """Write one table, creating the parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
