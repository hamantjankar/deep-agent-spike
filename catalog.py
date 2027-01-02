"""The field catalog: words -> fields. Pure logic over a dictionary loaded from a JSON file.

The file has the shape of the app's data dictionary, keyed by field key:
    {"denial_rate": {"label": ..., "type": "Measure" | "Dimension", "subject_area": "Sheet A, Sheet B",
                     "synonyms": [...], "definition": "..."}}
`synonyms`, `definition` and `additive` (false for a measure whose rows do not add up) are optional. By default the small fake `catalog_sample.json` is used.
Point CATALOG_FILE at a real dictionary to run on real fields; never commit one.
"""
import difflib
import json
import os
import re
from pathlib import Path

DEFAULT_FILE = Path(__file__).with_name("catalog_sample.json")


def normalise(text: str) -> str:
    """Lower case, punctuation to spaces, one space between words."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


class Catalog:
    def __init__(self, entries: dict):
        self.fields = {}
        self._names: dict[str, set[str]] = {}
        for key, entry in entries.items():
            self.fields[key] = {
                "key": key,
                "label": entry.get("label", key),
                "kind": entry.get("type", "Dimension").lower(),
                "sheets": [s.strip() for s in entry.get("subject_area", "").split(",") if s.strip()],
                "synonyms": entry.get("synonyms", []),
                "definition": entry.get("definition"),
                # False for a rate, an average or a distinct count: its rows do not add up.
                "additive": entry.get("additive", True),
            }
            for name in {key, self.fields[key]["label"], *self.fields[key]["synonyms"]}:
                self._names.setdefault(normalise(name), set()).add(key)

    @property
    def sheets(self) -> list[str]:
        return sorted({s for f in self.fields.values() for s in f["sheets"]})

    def get(self, key: str) -> dict | None:
        return self.fields.get(key)

    def find(self, term: str) -> list[str]:
        """Keys whose key, label or synonym equals the term, ignoring case and punctuation."""
        return sorted(self._names.get(normalise(term), ()))

    def suggestions(self, term: str, limit: int = 3) -> list[str]:
        """Labels of the closest names, for a term that found nothing."""
        close = difflib.get_close_matches(normalise(term), list(self._names), n=limit, cutoff=0.6)
        labels = []
        for name in close:
            for key in sorted(self._names[name]):
                label = self.fields[key]["label"]
                if label not in labels:
                    labels.append(label)
        return labels[:limit]

    def on_sheet(self, sheet: str) -> list[dict]:
        return [f for f in self.fields.values() if sheet in f["sheets"]]


def load_catalog() -> Catalog:
    path = Path(os.environ.get("CATALOG_FILE") or DEFAULT_FILE)
    return Catalog(json.loads(path.read_text(encoding="utf-8")))
