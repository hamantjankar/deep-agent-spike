"""Plain-assert tests for the catalog, values and periods. Run: python test_phase2.py"""
from datetime import date

import periods
from catalog import Catalog, load_catalog, normalise
from values import search

TODAY = date(2024, 11, 15)  # the current month, Nov 2024, is left out
AVAILABLE = [y * 100 + m for y in (2023, 2024) for m in range(1, 13) if y * 100 + m <= 202410]


def months(period):
    result, problem = periods.resolve_period(period, AVAILABLE, TODAY)
    assert problem is None, problem
    return result


def problem(period):
    result, text = periods.resolve_period(period, AVAILABLE, TODAY)
    assert result is None
    return text


# ---- catalog

def test_normalise():
    assert normalise("  Denial-Rate, % ") == "denial rate"


def test_find_by_label_key_and_synonym():
    c = load_catalog()
    assert c.find("Denial Rate") == ["denial_rate"]
    assert c.find("denial_rate") == ["denial_rate"]
    assert c.find("Percent Denied") == ["denial_rate"]
    assert c.find("835 post month") == ["835_post_month"]


def test_ambiguous_synonym_returns_every_candidate():
    assert load_catalog().find("payer") == ["payer_group", "payer_sub_group"]


def test_unknown_term_gets_suggestions():
    c = load_catalog()
    assert c.find("Zzyzx") == []
    assert "Denial Rate" in c.suggestions("denial rat")


def test_fields_on_sheet_and_sheets():
    c = load_catalog()
    assert "Charge Analysis" in c.sheets
    assert {f["key"] for f in c.on_sheet("Charge Analysis")} >= {"gross_charges", "facility"}


def test_kind_and_sheets_are_read_from_the_dictionary_shape():
    c = Catalog({"x": {"label": "X", "type": "Measure", "subject_area": "A, B"}})
    assert c.get("x")["kind"] == "measure" and c.get("x")["sheets"] == ["A", "B"]


# ---- values

def test_exact_value_wins():
    r = search(["Facility 1", "Facility 10"], "facility 1")
    assert r == {"matches": ["Facility 1"], "ambiguous": False}


def test_several_partial_matches_are_ambiguous():
    r = search(["Medicare", "Medicare Managed Care", "Medicaid"], "medi")
    assert r["ambiguous"] and len(r["matches"]) == 3


def test_no_match():
    assert search(["Medicare"], "zzyzx") == {"matches": [], "ambiguous": False}


# ---- periods

def test_no_period_is_the_latest_six_complete_months():
    assert months("") == [202405, 202406, 202407, 202408, 202409, 202410]


def test_current_month_is_left_out():
    assert 202411 not in months("last 3 months") and months("last 3 months") == [202408, 202409, 202410]


def test_last_month_is_the_latest_complete_month():
    assert months("last month") == [202410] and months("this month") == [202410]


def test_last_quarter_is_the_latest_complete_calendar_quarter():
    assert months("last quarter") == [202407, 202408, 202409]


def test_year_and_last_year():
    assert months("2024") == [202401, 202402, 202403, 202404, 202405, 202406, 202407, 202408, 202409, 202410]
    assert months("last year") == [y for y in AVAILABLE if y // 100 == 2023]


def test_month_without_year_is_this_year():
    assert months("March") == [202403]
    assert months("Mar 2023") == [202303]


def test_month_with_no_data_says_where_the_data_runs():
    assert "Jan 2023 to Oct 2024" in problem("December")


def test_unreadable_period_lists_what_is_supported():
    assert "last quarter" in problem("whenever")


def test_labels():
    assert periods.label(202408) == "Aug 2024"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
