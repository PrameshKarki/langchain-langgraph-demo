"""FastAPI dependency injection."""

from functools import lru_cache

from app.config import Settings, get_settings


def get_config() -> Settings:
    """Get application configuration."""
    return get_settings()

