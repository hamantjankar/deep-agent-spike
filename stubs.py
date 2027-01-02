"""Fake data, so the skeleton runs with no RI. Phase 4 replaces it with real data."""
from values import load_values

# Months that "have data": Jan 2023 to Oct 2024.
AVAILABLE_MONTHS = [y * 100 + m for y in (2023, 2024) for m in range(1, 13) if y * 100 + m <= 202410]

_NUMBERS = {
    "denial_rate": [12.84, 8.1, 15.37, 9.5, 11.2],
    "denied_dollars": [1250000.5, 730000.0, 410250.75, 520000.0, 98000.25],
    "gross_charges": [9800000.0, 7200000.0, 2600000.0, 4100000.0, 1500000.0],
}


def fake_rows(measures: list[str], dimension: str) -> list[dict] | None:
    """One row per value of the dimension, with a fixed number per measure. None when there is no sample."""
    values = load_values().get(dimension)
    if not values:
        return None
    return [
        {dimension: value, **{m: _NUMBERS[m][i % len(_NUMBERS[m])] for m in measures}}
        for i, value in enumerate(values)
    ]
