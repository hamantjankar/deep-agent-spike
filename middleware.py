"""The two CHESSA-specific middleware classes of phase 1."""
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import HumanMessage

from state import ChessaState


class TurnReset(AgentMiddleware):
    """State persists between turns in the checkpoint, so clear last turn's draft and answer."""

    state_schema = ChessaState

    def before_agent(self, state, runtime):
        return {"screen_draft": None, "answer": None, "values_seen": None, "periods_seen": None, "data": None}


class AnswerGate(AgentMiddleware):
    """The turn ends only when the answer tool has accepted an answer."""

    state_schema = ChessaState

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if state.get("answer"):
            return {"jump_to": "end"}
        return None

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            nudge = HumanMessage("End the turn by calling the answer tool.", additional_kwargs={"gate": True})
            return {"messages": [nudge], "jump_to": "model"}
        return None
