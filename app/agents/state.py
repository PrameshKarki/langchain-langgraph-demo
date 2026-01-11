"""LangGraph agent state schema."""

from typing import Annotated, Literal, Optional

from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State schema for LangGraph agent."""

    query: str
    intent: Optional[Literal["constitution", "fakestore", "general"]]
    context: Optional[str]
    tool_results: Optional[dict]
    response: Optional[str]
    source: Optional[Literal["constitution", "tool", "direct"]]
    error: Optional[str]

