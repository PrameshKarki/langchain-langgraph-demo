"""Health check endpoint router."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.dependencies import get_config
from app.models.schemas import HealthResponse
from app.services.vector_store import VectorStoreService
from app.config import Settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_config),
) -> HealthResponse:
    """
    Health check endpoint to verify service status.

    Args:
        settings: Application settings

    Returns:
        Health status of the application and services
    """
    services_status = {}
    overall_healthy = True

    # Check Qdrant connection
    try:
        vector_store = VectorStoreService(settings)
        await vector_store.initialize()
        await vector_store.get_collection_info()
        services_status["qdrant"] = True
    except Exception as e:
        logger.warning(f"Qdrant health check failed: {e}")
        services_status["qdrant"] = False
        overall_healthy = False

    # Check OpenAI (basic check - just verify API key is set)
    services_status["openai"] = bool(settings.openai_api_key)
    if not services_status["openai"]:
        overall_healthy = False

    return HealthResponse(
        status="healthy" if overall_healthy else "unhealthy",
        services=services_status,
    )

