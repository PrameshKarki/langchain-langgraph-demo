"""Chat endpoint router."""

import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException

from app.agents.graph import create_agent_graph
from app.agents.state import AgentState
from app.core.dependencies import get_config
from app.models.schemas import ChatRequest, ChatResponse
from app.services.constitution_service import ConstitutionService
from app.services.embedding_service import EmbeddingService
from app.services.fakestore_tools import FakeStoreTools
from app.services.llm_service import LLMService
from app.services.vector_store import VectorStoreService
from app.config import Settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_config),
) -> ChatResponse:
    """
    Chat endpoint that routes queries to appropriate handlers.

    Args:
        request: Chat request with user query
        settings: Application settings

    Returns:
        Chat response with AI answer and source
    """
    try:
        # Initialize services
        llm_service = LLMService(settings)
        embedding_service = EmbeddingService(settings)
        vector_store = VectorStoreService(settings)
        await vector_store.initialize()

        constitution_service = ConstitutionService(
            vector_store,
            embedding_service,
            llm_service,
        )
        fakestore_tools = FakeStoreTools()

        # Create agent graph
        agent_graph = create_agent_graph(
            llm_service,
            constitution_service,
            fakestore_tools,
        )

        # Initialize state
        initial_state: AgentState = {
            "query": request.query,
            "intent": None,
            "context": None,
            "tool_results": None,
            "response": None,
            "source": None,
            "error": None,
        }

        # Run the agent
        result = await agent_graph.ainvoke(initial_state)

        # Clean up
        await fakestore_tools.close()

        # Extract response
        response_text = result.get("response", "I apologize, but I couldn't generate a response.")
        source = result.get("source", "direct")

        return ChatResponse(
            response=response_text,
            source=source,
            conversation_id=request.conversation_id or str(uuid4()),
        )

    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}",
        ) from e

