"""Build the agent: one create_deep_agent call, the tools, and the CHESSA middleware."""
from deepagents import (
    FilesystemMiddleware,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_aws import ChatBedrockConverse
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from middleware import AnswerGate, TurnReset
from state import ChessaState, TurnContext
from tools import (
    answer,
    describe_field,
    fields_on_sheet,
    find_fields,
    get_data,
    metric_by,
    open_export,
    resolve_period,
    run_python,
    search_values,
    set_filters,
    set_view,
)

MODEL_ID = "us.anthropic.claude-opus-5-5"
REGION = "us-east-1"

SYSTEM_PROMPT = """You are CHESSA, an assistant inside a healthcare revenue-cycle analytics app.
Rules:
- Find fields with find_fields before using them. Use field keys, not labels, in set_view.
- If find_fields marks a term ambiguous, ask the user which field they mean. If it finds nothing, ask or offer its suggestions.
- "What does X mean?" is answered from describe_field.
- Values the user names (a payer, a facility) go through search_values. If several match and none is exact, ask which one.
- A period the user names ("last quarter", "2024") goes through resolve_period. With none named, the period is the latest 6 months.
- Filters and periods are staged with set_filters, using only values from search_values and months from resolve_period. Call it once.
- "Export" or "download" is open_export, after the view is staged. It opens the dialog; do not say the file is ready.
- To answer a data question: find_fields, set_view for the data you need, set_filters if the user named any, get_data with source 'draft', then read the numbers, then answer.
- Call get_data on its own, in a step after set_view and set_filters. It returns the shape of the data, not the rows. If the data is already on screen and the user asks about it, use source 'screen' and stage nothing.
- Read numbers with run_python: print() what you need from DF. Do sums, shares, rankings and comparisons there, never in your head.
- A rate or an average (Denial Rate) cannot be added or averaged from rows. Use metric_by for its figure, overall or by the loaded dimension.
- Stage at most one view per turn.
- Every figure you state must come from tool output. Never compute or estimate figures yourself.
- If tools return errors, fix the input and retry, or ask the user.
- Greetings and out-of-scope messages need no tools: reply by calling answer.
- Always end the turn by calling the answer tool. Plain text is never shown to the user."""

# Turn off most of the harness: no subagents, no summarisation, no file tools.
register_harness_profile(
    "amazon_bedrock",
    HarnessProfile(
        excluded_middleware={"SummarizationMiddleware"},
        excluded_tools=frozenset({"ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute", "task"}),
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)


def build_agent(model=None):
    """model is for tests; by default it is Opus on Bedrock."""
    model = model or ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=4000)
    return create_deep_agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        tools=[
            find_fields, describe_field, fields_on_sheet,
            search_values, resolve_period,
            set_view, set_filters, open_export, get_data, metric_by, run_python, answer,
        ],
        middleware=[
            FilesystemMiddleware(tools=["read_file"]),  # replaces the built-in: read_file is for skills later
            TurnReset(),
            AnswerGate(),
            ModelCallLimitMiddleware(run_limit=15),
        ],
        state_schema=ChessaState,
        context_schema=TurnContext,
        checkpointer=InMemorySaver(),
    )


def run_turn(agent, prompt: str, thread_id: str, context: TurnContext | None = None) -> dict:
    """Run one turn. Returns a final event, or a pause event when get_data needs the screen applied."""
    return _run(agent, {"messages": [("user", prompt)]}, thread_id, context)


def resume_turn(agent, thread_id: str, data_request: dict, context: TurnContext | None = None) -> dict:
    """Continue a paused turn with the data request the web app came back with."""
    return _run(agent, Command(resume=data_request), thread_id, context)


def _run(agent, turn, thread_id: str, context: TurnContext | None) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(turn, config, context=context or TurnContext())
    if result.get("__interrupt__"):
        return {"type": "pause", "status": "needs_screen", "screen": result["__interrupt__"][0].value["screen"]}
    state = agent.get_state(config).values
    answer_state = state.get("answer")
    if not answer_state:
        return {"type": "final", "status": "error", "message": "No answer was produced.", "screen": None}
    status = "clarification_needed" if answer_state["kind"] == "question" else "success"
    return {
        "type": "final",
        "status": status,
        "message": answer_state["message"],
        "screen": state.get("screen_draft") if status == "success" else None,
    }
