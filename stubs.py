"""Fake catalog and fake data, so phase 1 runs with no OpenMetadata and no RI.

Phase 2 replaces CATALOG with real lookups; phase 4 replaces `fake_rows` with real data.
"""

SHEETS = ("Denials", "Charges")

CATALOG = {
    "denial_rate": {"label": "Denial Rate", "kind": "measure", "sheets": ["Denials"],
                    "synonyms": ["denial rate", "denials rate"]},
    "denied_dollars": {"label": "Denied Dollars", "kind": "measure", "sheets": ["Denials"],
                       "synonyms": ["denied dollars", "denied amount"]},
    "gross_charges": {"label": "Gross Charges", "kind": "measure", "sheets": ["Charges"],
                      "synonyms": ["gross charges", "charges"]},
    "payer_group": {"label": "Primary Payer Group", "kind": "dimension", "sheets": ["Denials", "Charges"],
                    "synonyms": ["payer group", "payer", "primary payer group"]},
    "facility": {"label": "Facility", "kind": "dimension", "sheets": ["Denials", "Charges"],
                 "synonyms": ["facility", "facilities"]},
}

_VALUES = {
    "payer_group": ["Medicare", "Commercial", "Medicaid"],
    "facility": ["Facility 1", "Facility 2", "Facility 3"],
}

_NUMBERS = {
    "denial_rate": [12.84, 8.1, 15.37],
    "denied_dollars": [1250000.5, 730000.0, 410250.75],
    "gross_charges": [9800000.0, 7200000.0, 2600000.0],
}


def fake_rows(measures: list[str], dimension: str) -> list[dict]:
    """One row per value of the dimension, with a fixed number per measure."""
    rows = []
    for i, value in enumerate(_VALUES[dimension]):
        row = {dimension: value}
        for measure in measures:
            row[measure] = _NUMBERS[measure][i]
        rows.append(row)
    return rows
