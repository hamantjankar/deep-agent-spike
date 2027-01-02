"""The tools. Each checks its input in Python and returns {"ok": false, "errors": [...]} for the model to fix."""
import json
from datetime import date
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command, interrupt

import families
import periods
import sandbox
import values
from catalog import load_catalog, normalise
from figures import unsupported_figures
from stubs import AVAILABLE_MONTHS, load_data, overall_figure

CATALOG = load_catalog()
VALUES = values.load_values()
FAMILIES = families.load_families()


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


def _brief(field: dict) -> dict:
    return {"key": field["key"], "label": field["label"], "kind": field["kind"], "sheets": field["sheets"]}


# ---- Catalog: what words mean --------------------------------------------------------------------

@tool
def find_fields(terms: list[str]) -> str:
    """Map the user's words (metrics or dimensions) to catalog fields. For each term returns the matching fields
    with key, label, kind and sheets. A term with several fields is ambiguous: ask the user which one."""
    found, not_found = {}, []
    for term in terms:
        keys = CATALOG.find(term)
        if keys:
            found[term] = {"ambiguous": len(keys) > 1, "fields": [_brief(CATALOG.get(k)) for k in keys]}
        else:
            not_found.append({"term": term, "did_you_mean": CATALOG.suggestions(term)})
    return _ok(found=found, not_found=not_found)


@tool
def describe_field(key: str) -> str:
    """What a field means: its label, kind, sheets, synonyms and definition. Also answers "what does X mean?"."""
    field = CATALOG.get(key)
    if field is None:
        return _errors(f"Unknown field key {key!r}. Use a key from find_fields.")
    return _ok(**_brief(field), synonyms=field["synonyms"], definition=field["definition"] or "No definition on file.")


@tool
def fields_on_sheet(sheet: str) -> str:
    """List every field on one sheet, with key, label and kind."""
    if sheet not in CATALOG.sheets:
        return _errors(f"Unknown sheet {sheet!r}. Sheets: {CATALOG.sheets}.")
    return _ok(sheet=sheet, fields=[{k: f[k] for k in ("key", "label", "kind")} for f in CATALOG.on_sheet(sheet)])


@tool
def list_metric_families() -> str:
    """The metric families: each topic (such as denials) with its sheet, measures, dimensions and default period.
    Use it for a vague question ("how are denials doing?") to pick a sensible view without asking."""
    return _ok(families=FAMILIES)


# ---- Values and periods ---------------------------------------------------------------------------

@tool
def search_values(field: str, text: str, runtime: ToolRuntime) -> Command | str:
    """Find the filter values of a dimension that match the user's words, such as "Medicare" for Primary Payer Group.
    Only values returned here can be used as filters. If several match and none is exact, ask the user which one."""
    entry = CATALOG.get(field)
    if entry is None or entry["kind"] != "dimension":
        return _errors(f"{field!r} is not a dimension key. Use a dimension key from find_fields.")
    if field not in VALUES:
        return _errors(f"No values are available for {entry['label']}.")
    result = values.search(VALUES[field], text)
    seen = list(runtime.state.get("values_seen") or [])
    seen += [{"field": field, "value": v} for v in result["matches"]]
    content = _ok(field=field, **result) if result["matches"] else _errors(f"No {entry['label']} value matches {text!r}.")
    return _update(runtime, content, values_seen=seen)


@tool
def resolve_period(time_field: str, runtime: ToolRuntime, period: str = "") -> Command | str:
    """Turn a period into months that have data, for a month dimension such as Service Month.
    period: empty (the latest 6 complete months), "last quarter", "last 3 months", "last month", "2024",
    "March" or "Mar 2024". The current month is never included. Only months returned here can be used."""
    entry = CATALOG.get(time_field)
    if entry is None or entry["kind"] != "dimension" or "month" not in normalise(entry["label"]):
        return _errors(f"{time_field!r} is not a month dimension. Use a key such as service_month.")
    today = date.fromisoformat(runtime.context.user_date)
    months, problem = periods.resolve_period(period, AVAILABLE_MONTHS, today)
    if problem:
        return _errors(problem)
    seen = list(runtime.state.get("periods_seen") or [])
    seen.append({"time_field": time_field, "months": months})
    content = _ok(time_field=time_field, months=[{"rv": m, "fv": periods.label(m)} for m in months])
    return _update(runtime, content, periods_seen=seen)


# ---- Screen draft and data -----------------------------------------------------------------------

def _off_sheet(sheet: str, draft: dict) -> list[str]:
    """Problems for filter and period fields that are not on the sheet."""
    keys = list(draft.get("filters", {})) + ([draft["period"]["time_field"]] if "period" in draft else [])
    return [
        f"{k!r} is not on sheet {sheet!r}. It is on {CATALOG.get(k)['sheets']}."
        for k in keys
        if sheet not in CATALOG.get(k)["sheets"]
    ]


@tool
def set_view(
    view: Literal["Chart", "Data"], sheet: str, measures: list[str], dimensions: list[str], runtime: ToolRuntime
) -> Command | str:
    """Stage a chart or data view on the screen. Use field keys from find_fields. One view per turn.
    Filters and the period are staged separately with set_filters."""
    problems = []
    draft = dict(runtime.state.get("screen_draft") or {})
    if "view" in draft:
        problems.append("A view is already staged this turn. One view per turn.")
    elif sheet in CATALOG.sheets:
        problems += _off_sheet(sheet, draft)
    if sheet not in CATALOG.sheets:
        problems.append(f"Unknown sheet {sheet!r}. Sheets: {CATALOG.sheets}.")
    for key, kind in [(k, "measure") for k in measures] + [(k, "dimension") for k in dimensions]:
        field = CATALOG.get(key)
        if field is None:
            problems.append(f"Unknown field key {key!r}. Use keys from find_fields.")
        elif field["kind"] != kind:
            problems.append(f"{key!r} is a {field['kind']}, not a {kind}.")
        elif sheet in CATALOG.sheets and sheet not in field["sheets"]:
            problems.append(f"{key!r} is not on sheet {sheet!r}. It is on {field['sheets']}.")
    if not measures or not dimensions:
        problems.append("A view needs at least one measure and one dimension.")
    if problems:
        return _errors(*problems)
    draft.update(view=view, sheet=sheet, measures=measures, dimensions=dimensions)
    return _update(runtime, _ok(staged=draft), screen_draft=draft)


@tool
def set_filters(
    runtime: ToolRuntime,
    filters: dict[str, list[str]] | None = None,
    time_field: str = "",
    months: list[int] | None = None,
) -> Command | str:
    """Stage filters on the screen. Call once per turn, before or after set_view.
    filters: dimension key -> values, e.g. {"payer_group": ["Medicare"]}. Every value must come from search_values.
    time_field and months: a period, e.g. "service_month" and the "rv" numbers from resolve_period."""
    filters, months = filters or {}, months or []
    draft = dict(runtime.state.get("screen_draft") or {})
    problems = []
    if "filters" in draft or "period" in draft:
        problems.append("Filters are already staged this turn.")
    if not filters and not months:
        problems.append("Nothing to filter. Give filters, or a time_field with months.")
    seen = {(s["field"], s["value"]) for s in runtime.state.get("values_seen") or []}
    for key, chosen in filters.items():
        field = CATALOG.get(key)
        if field is None or field["kind"] != "dimension":
            problems.append(f"{key!r} is not a dimension key. Use a dimension key from find_fields.")
        elif not chosen:
            problems.append(f"No values given for {key!r}.")
        problems += [
            f"{v!r} was not returned by search_values for {key!r} this turn. Call search_values first."
            for v in chosen
            if (key, v) not in seen
        ]
    if months or time_field:
        allowed = {m for p in runtime.state.get("periods_seen") or [] if p["time_field"] == time_field for m in p["months"]}
        if not months:
            problems.append("A period needs months. Call resolve_period first.")
        problems += [
            f"Month {m} was not returned by resolve_period for {time_field!r} this turn."
            for m in months
            if m not in allowed
        ]
    if "view" in draft and not problems:
        problems += _off_sheet(draft["sheet"], {"filters": filters, **({"period": {"time_field": time_field}} if months else {})})
    if problems:
        return _errors(*problems)
    if filters:
        draft["filters"] = filters
    if months:
        draft["period"] = {"time_field": time_field, "months": sorted(months)}
    return _update(runtime, _ok(staged={k: draft[k] for k in ("filters", "period") if k in draft}), screen_draft=draft)


@tool
def open_export(runtime: ToolRuntime) -> Command | str:
    """Open the export dialog for what is on the screen. Use when the user asks to export or download the data."""
    draft = dict(runtime.state.get("screen_draft") or {})
    if draft.get("export"):
        return _errors("Export is already staged this turn.")
    if "view" not in draft and not runtime.context.has_screen_data:
        return _errors("Nothing to export. Stage a view with set_view first.")
    draft["export"] = True
    return _update(runtime, _ok(staged={"export": True}), screen_draft=draft)


def _mismatch(request: dict, draft: dict) -> list[str]:
    """Differences between the request the web app came back with and the screen that was staged."""
    period = draft.get("period")
    expected = {
        "sheet": draft["sheet"],
        "measures": draft["measures"],
        "dimensions": draft["dimensions"],
        "filters": draft.get("filters", {}),
        "months": period["months"] if period else [],
    }
    return [
        f"The screen changed while loading: {key} is {request.get(key)!r}, expected {want!r}."
        for key, want in expected.items()
        if request.get(key) != want
    ]


@tool
def get_data(source: Literal["screen", "draft"], runtime: ToolRuntime) -> Command | str:
    """Load data for analysis. 'screen' is the data already on screen. 'draft' is the view staged with set_view:
    the turn pauses until the app has applied it. Returns the columns, row count and filters applied, not the rows:
    use run_python on DF to read numbers. Call it alone, after the view and filters are staged."""
    last = (runtime.state.get("messages") or [None])[-1]
    if len(getattr(last, "tool_calls", None) or []) > 1:
        return _errors("Call get_data on its own, after the view and filters are staged. Other calls ran in this step.")
    if source == "screen":
        if not runtime.context.has_screen_data:
            return _errors("No data is on screen. Stage a view with set_view, then call get_data with source 'draft'.")
        request = runtime.context.screen_request
        if request is None:
            return _errors("The screen's data request was not sent with this message.")
    else:
        draft = runtime.state.get("screen_draft")
        if not draft or "view" not in draft:
            return _errors("No view is staged. Call set_view first.")
        # The turn pauses here. The app applies the screen and resumes with its data request.
        # On resume this tool runs again from its start, so everything above must be safe to repeat.
        request = interrupt({"screen": draft})
        if problems := _mismatch(request, draft):
            return _errors(*problems)
    data = load_data(request)
    if data is None:
        return _errors(f"No sample data for {request['dimensions'][0]!r}. Try payer_group, payer_sub_group or facility.")
    months = request["months"]
    content = _ok(
        columns=data["columns"],
        row_count=len(data["rows"]),
        applied={"filters": request["filters"], "period": [periods.label(m) for m in months] if months else None},
        note="Loaded as DF. Use run_python to read the numbers; use metric_by for rates.",
    )
    return _update(runtime, content, data={"request": request, **data})


@tool
def metric_by(metric: str, by: list[str], runtime: ToolRuntime) -> str:
    """The app's own figure for a rate, an average or a distinct count, overall (by empty) or by a dimension of the
    loaded data. Use it for a measure whose rows do not add up. Never add or average such rows yourself."""
    data = runtime.state.get("data")
    if not data:
        return _errors("No data is loaded. Call get_data first.")
    field = CATALOG.get(metric)
    if field is None or field["kind"] != "measure":
        return _errors(f"{metric!r} is not a measure key. Use a measure key from find_fields.")
    if field["additive"]:
        return _errors(f"{field['label']} adds up: sum its rows with run_python instead.")
    if metric not in data["columns"]:
        return _errors(f"{field['label']} is not in the loaded data. Stage a view that includes it.")
    dimensions = data["request"]["dimensions"]
    if by not in ([], dimensions):
        return _errors(f"by must be empty or the loaded dimensions {dimensions}.")
    result = {"metric": metric, "by": by, "overall": overall_figure(metric, data["request"])}
    if by:
        result["rows"] = [{by[0]: r[by[0]], metric: r[metric]} for r in data["rows"]]
    return _ok(**result)


@tool
def run_python(code: str, runtime: ToolRuntime) -> str:
    """Run pandas code on the loaded data, a DataFrame named DF (pd and np are ready). Only what you print() is
    returned. Use it to read and compare numbers, sums, shares and top N. Only pandas, numpy and the standard
    maths modules can be imported."""
    data = runtime.state.get("data")
    if not data:
        return _errors("No data is loaded. Call get_data first.")
    output, problems = sandbox.run(code, data["columns"], data["rows"])
    if problems:
        return _errors(*problems)
    return _ok(output=output)


# ---- Answer --------------------------------------------------------------------------------------

@tool
def answer(message: str, kind: Literal["answer", "question"], runtime: ToolRuntime) -> Command | str:
    """End the turn. Every turn must end here. kind is 'answer', or 'question' when you need the user to clarify.
    Every figure in the message must appear in this turn's tool output."""
    if not message.strip():
        return _errors("The message is empty.")
    draft = runtime.state.get("screen_draft") or {}
    if "view" in draft and (off := _off_sheet(draft["sheet"], draft)):
        return _errors(*off)
    user_text, tool_text = _this_turn(runtime.state["messages"])
    bad = unsupported_figures(message, tool_text, user_text)
    if bad:
        return _errors(
            f"These figures are not in this turn's tool output: {', '.join(bad)}.",
            "Use only figures the tools returned, or call a tool to get them.",
        )
    return _update(runtime, "Answer accepted.", answer={"message": message, "kind": kind})
