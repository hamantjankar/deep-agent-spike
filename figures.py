"""The figure check: every number in an answer must appear in this turn's tool output.

Pure logic, no model calls. A skeleton rule for phase 1: small whole numbers (0 to 12)
and numbers the user typed themselves are not checked.
"""
import re

_NUMBER = re.compile(r"(-?\$?\d[\d,]*(?:\.\d+)?)(%?)([KMB]?)(?!\w)")
_MULTIPLIER = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9}


def _parse(token: str) -> float | None:
    try:
        return float(token.replace("$", "").replace(",", ""))
    except ValueError:
        return None


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def figures(text: str) -> list[tuple[str, float, bool, str]]:
    """(token, value, has_percent, suffix) for each number in the text."""
    found = []
    for match in _NUMBER.finditer(text):
        token, percent, suffix = match.group(1), match.group(2), match.group(3)
        value = _parse(token)
        if value is not None:
            found.append((token, value, bool(percent), suffix))
    return found


def unsupported_figures(message: str, tool_text: str, user_text: str = "") -> list[str]:
    """The figures in `message` that no number in `tool_text` supports, to rounding."""
    tool_values = [value for _, value, _, _ in figures(tool_text)]
    user_values = {value for _, value, _, _ in figures(user_text)}
    bad = []
    for token, value, percent, suffix in figures(message):
        if value in user_values or (value == int(value) and 0 <= abs(value) <= 12):
            continue
        places = _decimals(token)
        scale = _MULTIPLIER[suffix]
        candidates = [t / scale for t in tool_values]
        if percent:
            candidates += [t * 100 / scale for t in tool_values]
        if not any(round(c, places) == round(value, places) for c in candidates):
            bad.append(token + ("%" if percent else "") + suffix)
    return bad
