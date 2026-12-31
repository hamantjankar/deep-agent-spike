"""The phase 1 tools. Each checks its input in Python and returns {"ok": false, "errors": [...]} for the model to fix."""
import json
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

from figures import unsupported_figures
from stubs import CATALOG, SHEETS, fake_rows


def _ok(**data) -> str:
    return json.dumps({"ok": True, **data})


def _errors(*errors: str) -> str:
    return json.dumps({"ok": False, "errors": list(errors)})


def _update(runtime: ToolRuntime, content: str, **state) -> Command:
    """A tool result that also writes private state."""
    return Command(update={**state, "messages": [ToolMessage(content=content, tool_call_id=runtime.tool_call_id)]})


def _this_turn(messages) -> tuple[str, str]:
    """(the user's message, the text of this turn's tool results other than answer)."""
    start = 0
    user_text = ""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and not m.additional_kwargs.get("gate"):
            start, user_text = i, m.text
            break
    tool_text = "\n".join(
        m.text for m in messages[start:] if isinstance(m, ToolMessage) and m.name != "answer"
    )
    return user_text, tool_text


@tool
def find_fields(terms: list[str]) -> str:
    """Map the user's words (a metric or dimension) to catalog fields. Returns each field's key, label, kind and sheets."""
    found, missing = {}, []
    for term in terms:
        t = term.strip().lower()
        hits = [key for key, f in CATALOG.items() if t in f["synonyms"] or t == f["label"].lower()]
        if hits:
            found[term] = [{"key": k, **{x: CATALOG[k][x] for x in ("label", "kind", "sheets")}} for k in hits]
        else:
            missing.append(term)
    return _ok(found=found, not_found=missing)


@tool
def set_view(
    view: Literal["Chart", "Data"], sheet: str, measures: list[str], dimensions: list[str], runtime: ToolRuntime
) -> Command | str:
    """Stage a chart or data view on the screen. Use field keys from find_fields. One screen per turn."""
    problems = []
    if runtime.state.get("screen_draft"):
        problems.append("A screen is already staged this turn. One screen per turn.")
    if sheet not in SHEETS:
        problems.append(f"Unknown sheet {sheet!r}. Sheets: {list(SHEETS)}.")
    for key, kind in [(k, "measure") for k in measures] + [(k, "dimension") for k in dimensions]:
        field = CATALOG.get(key)
        if field is None:
            problems.append(f"Unknown field key {key!r}. Use keys from find_fields.")
        elif field["kind"] != kind:
            problems.append(f"{key!r} is a {field['kind']}, not a {kind}.")
        elif sheet in SHEETS and sheet not in field["sheets"]:
            problems.append(f"{key!r} is not on sheet {sheet!r}. It is on {field['sheets']}.")
    if not measures or not dimensions:
        problems.append("A view needs at least one measure and one dimension.")
    if problems:
        return _errors(*problems)
    draft = {"view": view, "sheet": sheet, "measures": measures, "dimensions": dimensions}
    return _update(runtime, _ok(staged=draft), screen_draft=draft)


@tool
def get_data(source: Literal["screen", "draft"], runtime: ToolRuntime) -> str:
    """Load data for analysis. 'screen' is the data already on screen. 'draft' is the view staged with set_view."""
    if source == "screen":
        if not runtime.context.has_screen_data:
            return _errors("No data is on screen. Stage a view with set_view, then call get_data with source 'draft'.")
        return _errors("Screen data is not available in phase 1.")
    draft = runtime.state.get("screen_draft")
    if not draft:
        return _errors("No view is staged. Call set_view first.")
    rows = fake_rows(draft["measures"], draft["dimensions"][0])
    return _ok(columns=list(rows[0]), rows=rows)


@tool
def answer(message: str, kind: Literal["answer", "question"], runtime: ToolRuntime) -> Command | str:
    """End the turn. Every turn must end here. kind is 'answer', or 'question' when you need the user to clarify.
    Every figure in the message must appear in this turn's tool output."""
    if not message.strip():
        return _errors("The message is empty.")
    user_text, tool_text = _this_turn(runtime.state["messages"])
    bad = unsupported_figures(message, tool_text, user_text)
    if bad:
        return _errors(
            f"These figures are not in this turn's tool output: {', '.join(bad)}.",
            "Use only figures the tools returned, or call a tool to get them.",
        )
    return _update(runtime, "Answer accepted.", answer={"message": message, "kind": kind})
