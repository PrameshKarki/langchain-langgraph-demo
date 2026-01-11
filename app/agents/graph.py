"""LangGraph agent workflow definition."""

import logging
from functools import partial

from langgraph.graph import END, StateGraph
from typing import Any

from app.agents.nodes import (
    classify_intent_node,
    format_response_node,
    handle_constitution_query_node,
    handle_direct_query_node,
    handle_tool_query_node,
    route_query_node,
)
from app.agents.state import AgentState
from app.services.constitution_service import ConstitutionService
from app.services.fakestore_tools import FakeStoreTools
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)


def create_agent_graph(
    llm_service: LLMService,
    constitution_service: ConstitutionService,
    fakestore_tools: FakeStoreTools,
) -> Any:
    """
    Create and configure the LangGraph agent workflow.

    Args:
        llm_service: LLM service instance
        constitution_service: Constitution service instance
        fakestore_tools: FakeStore tools instance

    Returns:
        Configured StateGraph instance
    """
    # Create partial functions with dependencies
    classify_intent = partial(classify_intent_node, llm_service=llm_service)
    handle_constitution = partial(
        handle_constitution_query_node,
        constitution_service=constitution_service,
    )
    handle_tool = partial(
        handle_tool_query_node,
        fakestore_tools=fakestore_tools,
        llm_service=llm_service,
    )
    handle_direct = partial(handle_direct_query_node, llm_service=llm_service)

    # Create the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("constitution", handle_constitution)
    workflow.add_node("tool", handle_tool)
    workflow.add_node("direct", handle_direct)
    workflow.add_node("format_response", format_response_node)

    # Set entry point
    workflow.set_entry_point("classify_intent")

    # Add edges
    workflow.add_conditional_edges(
        "classify_intent",
        route_query_node,
        {
            "constitution": "constitution",
            "tool": "tool",
            "direct": "direct",
        },
    )

    # All handler nodes go to format_response
    workflow.add_edge("constitution", "format_response")
    workflow.add_edge("tool", "format_response")
    workflow.add_edge("direct", "format_response")

    # format_response is the end
    workflow.add_edge("format_response", END)

    # Compile the graph
    app = workflow.compile()

    logger.info("LangGraph agent workflow created and compiled")
    return app

