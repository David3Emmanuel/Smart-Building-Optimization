"""Value rendering shared by the CLI reports and the data export."""

from __future__ import annotations


def render_value(value: object) -> str:
    """A compact, human-readable rendering of one parameter value."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != 0.0 and abs(value) >= 1000.0:
            return f"{value:,.0f}"
        return f"{value:g}"
    if isinstance(value, tuple):
        return " / ".join(render_value(item) for item in value)
    if isinstance(value, frozenset):
        return "Q" + ", Q".join(str(q) for q in sorted(value))
    if isinstance(value, dict):
        return "; ".join(f"{key}: {render_value(item)}" for key, item in value.items())
    return str(value)
