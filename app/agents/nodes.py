"""LangGraph node implementations."""

import json
import logging
from typing import Literal

from app.agents.state import AgentState
from app.services.constitution_service import ConstitutionService
from app.services.fakestore_tools import FakeStoreTools
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)


async def classify_intent_node(
    state: AgentState,
    llm_service: LLMService,
) -> AgentState:
    """
    Classify the intent of the user query.

    Args:
        state: Current agent state
        llm_service: LLM service instance

    Returns:
        Updated state with intent classification
    """
    try:
        intent = await llm_service.classify_intent(state["query"])
        state["intent"] = intent
        logger.info(f"Classified intent: {intent} for query: {state['query'][:50]}")
    except Exception as e:
        logger.error(f"Error classifying intent: {e}")
        state["intent"] = "general"
        state["error"] = str(e)

    return state


def route_query_node(state: AgentState) -> Literal["constitution", "tool", "direct"]:
    """
    Route query to appropriate handler based on intent.

    Args:
        state: Current agent state

    Returns:
        Next node to execute
    """
    intent = state.get("intent")

    if intent == "constitution":
        return "constitution"
    elif intent == "fakestore":
        return "tool"
    else:
        return "direct"


async def handle_constitution_query_node(
    state: AgentState,
    constitution_service: ConstitutionService,
) -> AgentState:
    """
    Handle constitution-related queries using RAG.

    Args:
        state: Current agent state
        constitution_service: Constitution service instance

    Returns:
        Updated state with response
    """
    try:
        answer = await constitution_service.answer_question(state["query"])
        state["response"] = answer
        state["source"] = "constitution"
        logger.info("Generated constitution response")
    except Exception as e:
        logger.error(f"Error handling constitution query: {e}")
        state["response"] = "I apologize, but I encountered an error while searching the Constitution. Please try again."
        state["source"] = "constitution"
        state["error"] = str(e)

    return state


async def handle_tool_query_node(
    state: AgentState,
    fakestore_tools: FakeStoreTools,
    llm_service: LLMService,
) -> AgentState:
    """
    Handle FakeStore-related queries using tools.

    Args:
        state: Current agent state
        fakestore_tools: FakeStore tools instance
        llm_service: LLM service instance

    Returns:
        Updated state with response
    """
    try:
        query = state["query"].lower()
        tool_results = {}

        # Determine which tool to use based on query
        if "category" in query or "categories" in query:
            if "product" in query or "list" in query:
                # Get products by category
                categories = await fakestore_tools.get_categories()
                # Try to extract category from query
                category = None
                for cat in categories:
                    if cat.lower() in query:
                        category = cat
                        break

                if category:
                    products = await fakestore_tools.get_products_by_category(category)
                    tool_results = {
                        "tool": "get_products_by_category",
                        "category": category,
                        "products": products,
                    }
                else:
                    categories_list = await fakestore_tools.get_categories()
                    tool_results = {
                        "tool": "get_categories",
                        "categories": categories_list,
                    }
            else:
                categories_list = await fakestore_tools.get_categories()
                tool_results = {
                    "tool": "get_categories",
                    "categories": categories_list,
                }

        elif "cart" in query:
            # Try to extract cart ID
            import re

            cart_id_match = re.search(r"cart\s*[#:]?\s*(\d+)", query)
            if cart_id_match:
                cart_id = int(cart_id_match.group(1))
                cart = await fakestore_tools.get_cart(cart_id)
                tool_results = {
                    "tool": "get_cart",
                    "cart_id": cart_id,
                    "cart": cart,
                }
            else:
                tool_results = {
                    "tool": "get_cart",
                    "error": "Cart ID not found in query",
                }

        elif any(char.isdigit() for char in query):
            # Try to extract product ID
            import re

            product_id_match = re.search(r"product\s*[#:]?\s*(\d+)", query)
            if product_id_match:
                product_id = int(product_id_match.group(1))
                product = await fakestore_tools.get_product(product_id)
                tool_results = {
                    "tool": "get_product",
                    "product_id": product_id,
                    "product": product,
                }
            else:
                # Default to all products
                products = await fakestore_tools.get_products()
                tool_results = {
                    "tool": "get_products",
                    "products": products,
                }
        else:
            # Default to all products
            products = await fakestore_tools.get_products()
            tool_results = {
                "tool": "get_products",
                "products": products,
            }

        state["tool_results"] = tool_results

        # Generate natural language response from tool results
        tool_results_str = json.dumps(tool_results, indent=2)
        prompt = f"""The user asked: {state['query']}

I retrieved the following information from the FakeStore API:
{tool_results_str}

Please provide a helpful, natural language response based on this information. Be concise and friendly."""

        response = await llm_service.generate_response(prompt)
        state["response"] = response
        state["source"] = "tool"
        logger.info(f"Generated tool response using {tool_results.get('tool')}")

    except Exception as e:
        logger.error(f"Error handling tool query: {e}")
        state["response"] = "I apologize, but I encountered an error while fetching information from the store. Please try again."
        state["source"] = "tool"
        state["error"] = str(e)

    return state


async def handle_direct_query_node(
    state: AgentState,
    llm_service: LLMService,
) -> AgentState:
    """
    Handle general queries directly with LLM.

    Args:
        state: Current agent state
        llm_service: LLM service instance

    Returns:
        Updated state with response
    """
    try:
        system_message = "You are a helpful AI assistant. Answer the user's question in a friendly and informative manner."
        response = await llm_service.generate_response(
            state["query"],
            system_message=system_message,
        )
        state["response"] = response
        state["source"] = "direct"
        logger.info("Generated direct response")
    except Exception as e:
        logger.error(f"Error handling direct query: {e}")
        state["response"] = "I apologize, but I encountered an error. Please try again."
        state["source"] = "direct"
        state["error"] = str(e)

    return state


async def format_response_node(state: AgentState) -> AgentState:
    """
    Format the final response (placeholder for any final processing).

    Args:
        state: Current agent state

    Returns:
        Updated state
    """
    # Response is already formatted in previous nodes
    # This node can be used for final validation or formatting if needed
    if not state.get("response"):
        state["response"] = "I apologize, but I couldn't generate a response. Please try again."
        state["source"] = state.get("source", "direct")

    return state

