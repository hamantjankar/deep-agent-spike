"""Metric families: a topic (denials, charges) with its sheet, measures, dimensions and default period.

The file is a list of families. By default the small fake `families_sample.json` is used.
Point FAMILIES_FILE at a real one to run on real families; never commit one.
"""
import json
import os
from pathlib import Path

DEFAULT_FILE = Path(__file__).with_name("families_sample.json")


def load_families() -> list[dict]:
    path = Path(os.environ.get("FAMILIES_FILE") or DEFAULT_FILE)
    return json.loads(path.read_text(encoding="utf-8"))
