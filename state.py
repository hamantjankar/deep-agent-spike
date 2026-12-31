"""State the model never sees, and the per-turn context tools can read."""
from dataclasses import dataclass
from typing import Annotated, NotRequired

from deepagents import DeepAgentState
from langchain.agents.middleware.types import PrivateStateAttr


class ChessaState(DeepAgentState):
    # The screen change staged this turn. Applied by the web app, not by the model.
    screen_draft: NotRequired[Annotated[dict | None, PrivateStateAttr]]
    # The checked answer. Set only by the answer tool, once its checks pass.
    answer: NotRequired[Annotated[dict | None, PrivateStateAttr]]


@dataclass(frozen=True)
class TurnContext:
    """App context for one turn. Tools read it; the model never supplies it."""

    client: str = "demo"
    app: str = "ri"
    page_name: str = ""
    has_screen_data: bool = False
