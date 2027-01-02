"""Plain-assert tests for set_filters, open_export and get_data with filters. Run: python test_phase3.py

The tools are called directly with a small stand-in for the runtime, so no model or AWS is needed."""
import json
from types import SimpleNamespace

from langgraph.types import Command

import tools
from state import TurnContext


class Turn:
    """One turn's private state. call() runs a tool and applies what it writes to the state."""

    def __init__(self, has_screen_data=False):
        self.state = {}
        self.context = TurnContext(has_screen_data=has_screen_data)

    def call(self, tool, **args):
        runtime = SimpleNamespace(state=self.state, context=self.context, tool_call_id="t")
        result = tool.func(**args, runtime=runtime)
        if isinstance(result, Command):
            update = dict(result.update)
            text = update.pop("messages")[0].content
            self.state.update(update)
            return json.loads(text)
        return json.loads(result)


def view(turn, sheet="Account Analysis", dims=("payer_group",)):
    return turn.call(tools.set_view, view="Chart", sheet=sheet, measures=["denial_rate"], dimensions=list(dims))


# ---- set_filters

def test_value_must_come_from_search_values():
    t = Turn()
    r = t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})
    assert not r["ok"] and "search_values" in r["errors"][0]


def test_value_seen_this_turn_is_accepted():
    t = Turn()
    assert t.call(tools.search_values, field="payer_group", text="Medicare")["ok"]
    r = t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})
    assert r["ok"] and t.state["screen_draft"]["filters"] == {"payer_group": ["Medicare"]}


def test_value_for_a_different_field_is_not_accepted():
    t = Turn()
    t.call(tools.search_values, field="payer_group", text="Medicare")
    assert not t.call(tools.set_filters, filters={"facility": ["Medicare"]})["ok"]


def test_months_must_come_from_resolve_period():
    t = Turn()
    r = t.call(tools.set_filters, time_field="service_month", months=[202407])
    assert not r["ok"] and "resolve_period" in r["errors"][0]


def test_period_months_are_staged_sorted():
    t = Turn()
    t.call(tools.resolve_period, time_field="service_month", period="last quarter")
    r = t.call(tools.set_filters, time_field="service_month", months=[202409, 202407, 202408])
    assert r["ok"] and t.state["screen_draft"]["period"] == {"time_field": "service_month", "months": [202407, 202408, 202409]}


def test_a_month_outside_what_was_resolved_is_rejected():
    t = Turn()
    t.call(tools.resolve_period, time_field="service_month", period="last quarter")
    assert not t.call(tools.set_filters, time_field="service_month", months=[202407, 202410])["ok"]


def test_nothing_to_filter_and_empty_values_are_rejected():
    t = Turn()
    assert not t.call(tools.set_filters)["ok"]
    assert not t.call(tools.set_filters, filters={"payer_group": []})["ok"]


def test_filters_only_once_per_turn():
    t = Turn()
    t.call(tools.search_values, field="payer_group", text="Medicare")
    assert t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})["ok"]
    assert not t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})["ok"]


def test_filter_on_a_measure_is_rejected():
    t = Turn()
    assert not t.call(tools.set_filters, filters={"denial_rate": ["1"]})["ok"]


def test_filter_field_must_be_on_the_staged_sheet():
    # service_month is not on Remit Analysis
    t = Turn()
    t.call(tools.resolve_period, time_field="service_month", period="last quarter")
    t.call(tools.set_filters, time_field="service_month", months=[202407, 202408, 202409])
    r = view(t, sheet="Remit Analysis")
    assert not r["ok"] and "service_month" in r["errors"][0]
    # and the other order: view first, then the period
    t = Turn()
    view(t, sheet="Remit Analysis")
    t.call(tools.resolve_period, time_field="service_month", period="last quarter")
    r = t.call(tools.set_filters, time_field="service_month", months=[202407, 202408, 202409])
    assert not r["ok"] and "service_month" in r["errors"][0]


# ---- set_view keeps working with filters

def test_set_view_keeps_filters_staged_before_it():
    t = Turn()
    t.call(tools.search_values, field="payer_group", text="Medicare")
    t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})
    assert view(t)["ok"]
    assert t.state["screen_draft"]["filters"] and t.state["screen_draft"]["view"] == "Chart"


def test_one_view_per_turn():
    t = Turn()
    assert view(t)["ok"]
    assert not view(t)["ok"]


# ---- open_export

def test_export_needs_a_view_or_data_on_screen():
    assert not Turn().call(tools.open_export)["ok"]
    assert Turn(has_screen_data=True).call(tools.open_export)["ok"]


def test_export_after_view_and_only_once():
    t = Turn()
    view(t)
    assert t.call(tools.open_export)["ok"] and t.state["screen_draft"]["export"] is True
    assert not t.call(tools.open_export)["ok"]


# ---- get_data

def test_get_data_applies_filters_and_reports_them():
    t = Turn()
    t.call(tools.search_values, field="payer_group", text="Medicaid")
    t.call(tools.resolve_period, time_field="service_month", period="last quarter")
    t.call(tools.set_filters, filters={"payer_group": ["Medicaid"]}, time_field="service_month", months=[202407, 202408, 202409])
    view(t)
    r = t.call(tools.get_data, source="draft")
    assert r["ok"] and [row["payer_group"] for row in r["rows"]] == ["Medicaid"]
    assert r["applied"]["period"] == ["Jul 2024", "Aug 2024", "Sep 2024"]


def test_get_data_needs_a_view_even_if_filters_are_staged():
    t = Turn()
    t.call(tools.search_values, field="payer_group", text="Medicare")
    t.call(tools.set_filters, filters={"payer_group": ["Medicare"]})
    assert not t.call(tools.get_data, source="draft")["ok"]


# ---- two tools in the same step

def test_get_data_must_be_alone_in_its_step():
    from langchain_core.messages import AIMessage

    t = Turn()
    view(t)
    calls = [{"name": "get_data", "args": {}, "id": "1"}, {"name": "set_filters", "args": {}, "id": "2"}]
    t.state["messages"] = [AIMessage(content="", tool_calls=calls)]
    r = t.call(tools.get_data, source="draft")
    assert not r["ok"] and "on its own" in r["errors"][0]
    t.state["messages"] = [AIMessage(content="", tool_calls=calls[:1])]
    assert t.call(tools.get_data, source="draft")["ok"]


def test_parallel_writes_are_merged_not_lost():
    from state import _merge_dicts, _union

    assert _merge_dicts({"view": "Chart"}, {"filters": {"a": ["b"]}}) == {"view": "Chart", "filters": {"a": ["b"]}}
    assert _merge_dicts({"view": "Chart"}, None) is None
    old = [{"field": "f", "value": "x"}]
    assert _union(old, old + [{"field": "f", "value": "y"}]) == old + [{"field": "f", "value": "y"}]
    assert _union(old, [{"field": "f", "value": "z"}]) == old + [{"field": "f", "value": "z"}]
    assert _union(old, None) is None


def test_answer_rejects_a_draft_whose_filters_are_off_the_sheet():
    # set_view and set_filters ran in the same step, so neither could see the other
    t = Turn()
    t.state["messages"] = []
    t.state["screen_draft"] = {
        "view": "Chart", "sheet": "Remit Analysis", "measures": ["denial_rate"], "dimensions": ["payer_group"],
        "period": {"time_field": "service_month", "months": [202407]},
    }
    r = t.call(tools.answer, message="Here it is.", kind="answer")
    assert not r["ok"] and "service_month" in r["errors"][0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
