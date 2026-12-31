"""Build the phase 1 agent: one create_deep_agent call, four stub tools, two middleware classes."""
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

from middleware import AnswerGate, TurnReset
from state import ChessaState, TurnContext
from tools import answer, find_fields, get_data, set_view

MODEL_ID = "us.anthropic.claude-opus-5-5"
REGION = "us-east-1"

SYSTEM_PROMPT = """You are CHESSA, an assistant inside a healthcare revenue-cycle analytics app.
Rules:
- Find fields with find_fields before using them. Use field keys, not labels, in set_view.
- To answer a data question: find_fields, set_view for the data you need, get_data with source 'draft', then answer.
- Stage at most one screen per turn.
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


def build_agent():
    model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=4000)
    return create_deep_agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        tools=[find_fields, set_view, get_data, answer],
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
    """Run one turn and build a small final event from the private state."""
    config = {"configurable": {"thread_id": thread_id}}
    agent.invoke({"messages": [("user", prompt)]}, config, context=context or TurnContext())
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
