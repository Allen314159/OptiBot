"""Chunking configuration helpers and local chunk count estimation."""

from __future__ import annotations

import math
from typing import Any

from src.config import ChunkConfig

__all__ = ["ChunkConfig", "to_openai_chunking", "to_gemini_chunking", "estimate_chunk_count"]


def to_openai_chunking(config: ChunkConfig) -> dict[str, Any]:
    """Return OpenAI Vector Store static chunking_strategy payload."""
    return {
        "type": "static",
        "static": {
            "max_chunk_size_tokens": config.openai_max_tokens,
            "chunk_overlap_tokens": config.openai_overlap_tokens,
        },
    }


def to_gemini_chunking(config: ChunkConfig) -> dict[str, Any]:
    """Return Gemini File Search Store chunking_config payload."""
    return {
        "white_space_config": {
            "max_tokens_per_chunk": config.gemini_max_words,
            "max_overlap_tokens": config.gemini_overlap_words,
        }
    }


def estimate_chunk_count(
    markdown_text: str,
    provider: str,
    config: ChunkConfig | None = None,
) -> int:
    """Estimate embedded chunk count for logging.

    Uses whitespace words for Gemini (matching white_space_config semantics)
    and ~1.3 tokens/word approximation for OpenAI BPE tokens.
    """
    cfg = config or ChunkConfig()
    words = markdown_text.split()
    if not words:
        return 0

    word_count = len(words)
    if provider == "gemini":
        size = cfg.gemini_max_words
        overlap = cfg.gemini_overlap_words
        units = word_count
    else:
        size = cfg.openai_max_tokens
        overlap = cfg.openai_overlap_tokens
        units = math.ceil(word_count * 1.3)

    if units <= size:
        return 1

    step = max(1, size - overlap)
    return 1 + math.ceil((units - size) / step)
