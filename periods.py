"""Periods: words like "last quarter" -> months that have data. Pure logic, no model calls.

Months are YYYYMM numbers. They come from the data (`available`), and the current month, from the
user's date, is always left out because it is not complete.
"""
import re
from datetime import date

_NAMES = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]

SUPPORTED = (
    "none (the latest 6 complete months)",
    "last N months",
    "this month or last month (the latest complete month)",
    "last quarter",
    "last year",
    "a year, such as 2024",
    "a month, such as March or Mar 2024 (no year means this year)",
)


def label(rv: int) -> str:
    return f"{_NAMES[rv % 100 - 1][:3].capitalize()} {rv // 100}"


def _rv(year: int, month: int) -> int:
    return year * 100 + month


def _month_number(word: str) -> int | None:
    if len(word) >= 3:
        for i, name in enumerate(_NAMES, start=1):
            if name.startswith(word):
                return i
    return None


def resolve_period(period: str | None, available: list[int], today: date) -> tuple[list[int] | None, str | None]:
    """(months, None) when the period is read, or (None, what is wrong)."""
    complete = sorted(m for m in set(available) if m < _rv(today.year, today.month))
    if not complete:
        return None, "The data has no complete months."
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", (period or "").lower()).split())
    in_data = f"Months with data run from {label(complete[0])} to {label(complete[-1])}."

    if text in ("", "latest", "default", "recent"):
        return complete[-6:], None

    if m := re.fullmatch(r"(?:last|past|previous) (\d+) months?", text):
        n = int(m.group(1))
        return (complete[-n:], None) if n >= 1 else (None, "N must be at least 1.")

    if text in ("this month", "last month", "latest month", "current month", "previous month"):
        return [complete[-1]], None

    if text in ("last quarter", "previous quarter", "latest quarter"):
        have = set(complete)
        quarters = sorted({(m // 100, (m % 100 - 1) // 3) for m in complete}, reverse=True)
        for year, q in quarters:
            months = [_rv(year, q * 3 + i) for i in (1, 2, 3)]
            if all(x in have for x in months):
                return months, None
        return None, "No complete calendar quarter has data. " + in_data

    if text in ("last year", "previous year"):
        months = [m for m in complete if m // 100 == today.year - 1]
        return (months, None) if months else (None, f"No data for {today.year - 1}. {in_data}")

    if m := re.fullmatch(r"(?:(?:in|for|year) )?(\d{4})", text):
        months = [x for x in complete if x // 100 == int(m.group(1))]
        return (months, None) if months else (None, f"No complete months with data in {m.group(1)}. {in_data}")

    if m := re.fullmatch(r"(?:(?:in|for) )?([a-z]+)(?: (\d{4}))?", text):
        number = _month_number(m.group(1))
        if number:
            year = int(m.group(2)) if m.group(2) else today.year
            rv = _rv(year, number)
            return ([rv], None) if rv in complete else (None, f"No complete data for {label(rv)}. {in_data}")

    return None, f"Could not read the period {period!r}. Supported: " + "; ".join(SUPPORTED) + "."
