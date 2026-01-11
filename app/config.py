"""Application configuration management."""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # OpenAI Configuration
    openai_api_key: str = Field(..., description="OpenAI API key")
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model name",
    )
    llm_model: str = Field(
        default="gpt-4-turbo-preview",
        description="OpenAI chat model name",
    )

    # Qdrant Configuration
    qdrant_host: str = Field(
        default="localhost",
        description="Qdrant host address",
    )
    qdrant_port: int = Field(
        default=6333,
        description="Qdrant port number",
    )
    qdrant_collection_name: str = Field(
        default="constitution_nepal",
        description="Qdrant collection name for constitution embeddings",
    )

    # Application Configuration
    log_level: str = Field(
        default="INFO",
        description="Logging level",
    )
    pdf_path: str = Field(
        default="Constitution-of-Nepal_2072_Eng_www.moljpa.gov_.npDate-72_11_16.pdf",
        description="Path to Constitution PDF file",
    )

    # Chunking Configuration
    chunk_size: int = Field(
        default=1000,
        description="Text chunk size for embeddings",
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap between chunks",
    )

    # RAG Configuration
    top_k_results: int = Field(
        default=5,
        description="Number of top results to retrieve from vector search",
    )

    @property
    def qdrant_url(self) -> str:
        """Get Qdrant connection URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

