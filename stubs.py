"""Fake data and a fake web app, so the agent runs with no RI. Phase 5 replaces them with the real services."""
from values import load_values

# Months that "have data": Jan 2023 to Oct 2024.
AVAILABLE_MONTHS = [y * 100 + m for y in (2023, 2024) for m in range(1, 13) if y * 100 + m <= 202410]

_NUMBERS = {
    "denial_rate": [12.84, 8.1, 15.37, 9.5, 11.2],
    "denied_dollars": [1250000.5, 730000.0, 410250.75, 520000.0, 98000.25],
    "gross_charges": [9800000.0, 7200000.0, 2600000.0, 4100000.0, 1500000.0],
}
# The app's own overall figure for a measure whose rows do not add up.
_OVERALL = {"denial_rate": 11.38}


def fake_rows(measures: list[str], dimension: str) -> list[dict] | None:
    """One row per value of the dimension, with a fixed number per measure. None when there is no sample."""
    values = load_values().get(dimension)
    if not values:
        return None
    return [
        {dimension: value, **{m: _NUMBERS[m][i % len(_NUMBERS[m])] for m in measures}}
        for i, value in enumerate(values)
    ]


def web_app_apply(draft: dict) -> dict:
    """What the web app sends back after it applies the staged screen and reloads: its new data request.
    The real request has another shape; this one holds the same facts."""
    period = draft.get("period")
    return {
        "sheet": draft["sheet"],
        "measures": draft["measures"],
        "dimensions": draft["dimensions"],
        "filters": draft.get("filters", {}),
        "months": period["months"] if period else [],
    }


def load_data(request: dict) -> dict | None:
    """Run a data request. None when there is no sample for its dimension.
    The numbers do not change with the months, and a filter only narrows rows on the grouped dimension."""
    dimension = request["dimensions"][0]
    rows = fake_rows(request["measures"], dimension)
    if rows is None:
        return None
    chosen = request["filters"].get(dimension)
    if chosen:
        rows = [r for r in rows if r[dimension] in chosen]
    return {"columns": [dimension, *request["measures"]], "rows": rows}


def overall_figure(metric: str, request: dict) -> float | None:
    """The app's own overall figure. Only known for an unfiltered table."""
    return None if request["filters"] else _OVERALL.get(metric)
