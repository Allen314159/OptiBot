"""Provider factory."""

from __future__ import annotations

from src.config import Settings
from src.providers.base import VectorStoreProvider
from src.providers.dry_run_provider import DryRunProvider
from src.providers.gemini_provider import GeminiProvider
from src.providers.openai_provider import OpenAIProvider


def create_provider(settings: Settings) -> VectorStoreProvider:
    """Instantiate the VectorStoreProvider corresponding to settings.provider."""
    if settings.provider == "openai":
        return OpenAIProvider(api_key=settings.api_key, model=settings.openai_model)
    if settings.provider == "gemini":
        return GeminiProvider(api_key=settings.api_key, model=settings.gemini_model)
    if settings.provider == "dry_run":
        return DryRunProvider()
    raise ValueError(f"Unsupported provider: {settings.provider}")
