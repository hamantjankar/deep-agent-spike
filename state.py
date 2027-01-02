"""State the model never sees, and the per-turn context tools can read."""
from dataclasses import dataclass
from typing import Annotated, NotRequired

from deepagents import DeepAgentState
from langchain.agents.middleware.types import PrivateStateAttr


def _merge_dicts(old: dict | None, new: dict | None) -> dict | None:
    """Two tools in the same step may both write the draft. None clears it."""
    return None if new is None else {**(old or {}), **new}


def _union(old: list | None, new: list | None) -> list | None:
    """Two tools in the same step may both add to a list. None clears it."""
    if new is None:
        return None
    return (old or []) + [item for item in new if item not in (old or [])]


class ChessaState(DeepAgentState):
    # The screen change staged this turn. Applied by the web app, not by the model.
    screen_draft: NotRequired[Annotated[dict | None, PrivateStateAttr, _merge_dicts]]
    # The checked answer. Set only by the answer tool, once its checks pass.
    answer: NotRequired[Annotated[dict | None, PrivateStateAttr]]
    # Values search_values returned this turn: [{"field", "value"}]. Only these can become filters.
    values_seen: NotRequired[Annotated[list | None, PrivateStateAttr, _union]]
    # Months resolve_period returned this turn: [{"time_field", "months"}]. Only these can become a period.
    periods_seen: NotRequired[Annotated[list | None, PrivateStateAttr, _union]]
    # The data get_data loaded: {"request", "columns", "rows"}. run_python and metric_by read it. Cleared each turn.
    data: NotRequired[Annotated[dict | None, PrivateStateAttr]]


@dataclass(frozen=True)
class TurnContext:
    """App context for one turn. Tools read it; the model never supplies it."""

    client: str = "demo"
    app: str = "ri"
    page_name: str = ""
    has_screen_data: bool = False
    # The data request that produced what is on screen. get_data("screen") runs it.
    screen_request: dict | None = None
    # The user's date. Fixed here so demo answers do not change from day to day.
    user_date: str = "2024-11-15"
