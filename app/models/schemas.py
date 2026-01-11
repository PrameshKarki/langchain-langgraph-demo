"""Pydantic schemas for request/response models."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    query: str = Field(..., description="User query", min_length=1, max_length=5000)
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation ID for context",
    )


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    response: str = Field(..., description="AI response")
    source: Literal["constitution", "tool", "direct"] = Field(
        ...,
        description="Source of the response",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Conversation ID for tracking",
    )


class IngestionResponse(BaseModel):
    """Response model for ingestion endpoint."""

    status: Literal["success", "error"] = Field(..., description="Ingestion status")
    chunks_processed: Optional[int] = Field(
        default=None,
        description="Number of chunks processed",
    )
    message: str = Field(..., description="Status message")
    error: Optional[str] = Field(default=None, description="Error message if any")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: Literal["healthy", "unhealthy"] = Field(..., description="Health status")
    services: dict[str, bool] = Field(
        ...,
        description="Status of individual services",
    )

