"""Plain-assert tests for the pause, metric_by and run_python. Run: python test_phase4.py

The agent runs with a scripted model that makes fixed tool calls, so no AWS is needed."""
import json
import warnings
from types import SimpleNamespace

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command

import sandbox
import tools
from agent import build_agent, resume_turn, run_turn
from state import TurnContext
from stubs import load_data, overall_figure, web_app_apply

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")


class ScriptedModel(BaseChatModel):
    """Answers each model call with the next scripted step: a list of (tool name, args)."""

    script: list
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = self.script[self.calls]
        self.calls += 1
        tool_calls = [{"name": n, "args": a, "id": f"call_{self.calls}_{i}"} for i, (n, a) in enumerate(step)]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=tool_calls))])


VIEW = {"view": "Chart", "sheet": "Account Analysis", "measures": ["denial_rate"], "dimensions": ["payer_group"]}
LOOKUPS = [
    ("find_fields", {"terms": ["denial rate", "payer group"]}),
    ("search_values", {"field": "payer_group", "text": "Medicaid"}),
    ("resolve_period", {"time_field": "service_month", "period": "last quarter"}),
]
STAGE = [
    ("set_view", VIEW),
    ("set_filters", {"filters": {"payer_group": ["Medicaid"]}, "time_field": "service_month", "months": [202407, 202408, 202409]}),
]
GET = [("get_data", {"source": "draft"})]


def agent_for(*steps):
    return build_agent(ScriptedModel(script=list(steps)))


def state_of(agent, thread):
    return agent.get_state({"configurable": {"thread_id": thread}}).values


# ---- the pause

def test_get_data_pauses_and_resumes_into_an_answer():
    agent = agent_for(
        LOOKUPS, STAGE, GET,
        [("metric_by", {"metric": "denial_rate", "by": ["payer_group"]}), ("run_python", {"code": "print(DF.to_string())"})],
        [("answer", {"message": "Medicaid's denial rate was 15.37%.", "kind": "answer"})],
    )
    event = run_turn(agent, "Denial rate for Medicaid last quarter", "t")
    assert event["type"] == "pause" and event["screen"]["filters"] == {"payer_group": ["Medicaid"]}
    # the notes from before the pause are still there: a resume does not reset the turn
    assert state_of(agent, "t")["values_seen"]
    event = resume_turn(agent, "t", web_app_apply(event["screen"]))
    assert event["status"] == "success" and "15.37%" in event["message"]
    assert event["screen"]["period"]["months"] == [202407, 202408, 202409]


def test_a_request_that_does_not_match_the_draft_goes_back_to_the_model():
    agent = agent_for(LOOKUPS, STAGE, GET, [("answer", {"message": "The screen changed.", "kind": "question"})])
    event = run_turn(agent, "Denial rate for Medicaid last quarter", "t")
    wrong = {**web_app_apply(event["screen"]), "filters": {"payer_group": ["Medicare"]}}
    event = resume_turn(agent, "t", wrong)
    rejected = [m.text for m in state_of(agent, "t")["messages"] if m.type == "tool" and m.name == "get_data"]
    assert "screen changed while loading" in rejected[-1] and event["status"] == "clarification_needed"


def test_data_on_screen_needs_no_pause():
    request = {"sheet": "Account Analysis", "measures": ["denial_rate"], "dimensions": ["payer_group"], "filters": {}, "months": []}
    agent = agent_for(
        [("get_data", {"source": "screen"})],
        [("run_python", {"code": "print(DF['denial_rate'].max())"})],
        [("answer", {"message": "The highest denial rate is 15.37%.", "kind": "answer"})],
    )
    context = TurnContext(has_screen_data=True, screen_request=request)
    assert run_turn(agent, "Which is highest?", "t", context)["status"] == "success"


def test_a_figure_not_printed_by_a_tool_is_rejected_after_the_pause():
    agent = agent_for(
        LOOKUPS, STAGE, GET,
        [("run_python", {"code": "print(len(DF))"})],
        [("answer", {"message": "The rate was 99.9%.", "kind": "answer"})],
        [("answer", {"message": "One row came back.", "kind": "answer"})],
    )
    event = run_turn(agent, "Denial rate for Medicaid last quarter", "t")
    event = resume_turn(agent, "t", web_app_apply(event["screen"]))
    rejected = [m.text for m in state_of(agent, "t")["messages"] if m.type == "tool" and m.name == "answer"]
    assert "99.9%" in rejected[0] and event["message"] == "One row came back."


# ---- the stand-in data

def test_load_data_applies_filters():
    data = load_data(web_app_apply({**VIEW, "filters": {"payer_group": ["Medicaid"]}}))
    assert [r["payer_group"] for r in data["rows"]] == ["Medicaid"]
    assert data["columns"] == ["payer_group", "denial_rate"]


def test_no_sample_for_a_dimension_gives_none():
    assert load_data({**web_app_apply(VIEW), "dimensions": ["service_month"]}) is None


# ---- metric_by

def _loaded(filters=None):
    class T:
        state = {"data": {"request": {**web_app_apply({**VIEW, "filters": filters or {}}), "filters": filters or {}}}}
    request = T.state["data"]["request"]
    T.state["data"].update(load_data(request))
    return SimpleNamespace(state=T.state, context=TurnContext(), tool_call_id="t")


def call(tool, runtime, **args):
    return json.loads(tool.func(**args, runtime=runtime))


def test_metric_by_gives_the_overall_figure_and_the_rows():
    r = call(tools.metric_by, _loaded(), metric="denial_rate", by=["payer_group"])
    assert r["ok"] and r["overall"] == 11.38 and len(r["rows"]) == 5
    assert call(tools.metric_by, _loaded(), metric="denial_rate", by=[])["overall"] == 11.38


def test_metric_by_has_no_overall_for_a_filtered_table():
    assert call(tools.metric_by, _loaded({"payer_group": ["Medicaid"]}), metric="denial_rate", by=[])["overall"] is None
    assert overall_figure("denial_rate", {"filters": {"a": ["b"]}}) is None


def test_metric_by_refuses_a_measure_that_adds_up():
    request = web_app_apply({**VIEW, "measures": ["denied_dollars"]})
    runtime = SimpleNamespace(state={"data": {"request": request, **load_data(request)}}, context=TurnContext(), tool_call_id="t")
    r = call(tools.metric_by, runtime, metric="denied_dollars", by=[])
    assert not r["ok"] and "adds up" in r["errors"][0]


def test_metric_by_needs_loaded_data_and_a_loaded_dimension():
    assert not call(tools.metric_by, SimpleNamespace(state={}, context=None, tool_call_id="t"), metric="denial_rate", by=[])["ok"]
    assert not call(tools.metric_by, _loaded(), metric="denial_rate", by=["facility"])["ok"]


# ---- run_python

def test_run_python_returns_what_was_printed():
    out, problems = sandbox.run("print(DF['x'].sum())", ["x"], [{"x": 2}, {"x": 3}])
    assert out == "5" and problems == []


def test_run_python_rejects_imports_and_names_it_should_not_need():
    for code in ("import os", "from subprocess import run", "open('f')", "eval('1')", "DF.__class__", "__import__('os')"):
        out, problems = sandbox.run(code, ["x"], [{"x": 1}])
        assert out is None and problems, code


def test_run_python_reports_errors_and_silence():
    assert "failed" in sandbox.run("print(DF['nope'])", ["x"], [{"x": 1}])[1][0]
    assert "printed nothing" in sandbox.run("y = 1", ["x"], [{"x": 1}])[1][0]
    assert "Syntax" in sandbox.run("print(", ["x"], [{"x": 1}])[1][0]


def test_run_python_times_out():
    assert "longer than" in sandbox.run("while True: pass", ["x"], [{"x": 1}], timeout=2)[1][0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
