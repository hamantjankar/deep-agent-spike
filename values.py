"""Filter values: words -> values a field holds. Phase 2 reads a small fake file; phase 5 calls RI's value search."""
import json
from pathlib import Path

from catalog import normalise

VALUES_FILE = Path(__file__).with_name("values_sample.json")
MAX_MATCHES = 10


def load_values() -> dict[str, list[str]]:
    return json.loads(VALUES_FILE.read_text(encoding="utf-8"))


def search(values: list[str], text: str) -> dict:
    """The values that match `text`. An exact match wins; several partial matches are ambiguous."""
    wanted = normalise(text)
    exact = [v for v in values if normalise(v) == wanted]
    if exact:
        return {"matches": exact, "ambiguous": False}
    partial = [v for v in values if wanted and wanted in normalise(v)][:MAX_MATCHES]
    return {"matches": partial, "ambiguous": len(partial) > 1}
