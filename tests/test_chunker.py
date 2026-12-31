"""Unit tests for chunking validation, payloads, and chunk count estimation."""

from __future__ import annotations

import pytest

from src.chunker import ChunkConfig, estimate_chunk_count, to_gemini_chunking, to_openai_chunking


def test_chunk_config_validation() -> None:
    with pytest.raises(ValueError, match="512"):
        ChunkConfig(gemini_max_words=600)
    with pytest.raises(ValueError, match="openai_max_tokens"):
        ChunkConfig(openai_max_tokens=50)
    with pytest.raises(ValueError, match="openai_overlap_tokens"):
        ChunkConfig(openai_max_tokens=200, openai_overlap_tokens=200)
    with pytest.raises(ValueError, match="gemini_overlap_words"):
        ChunkConfig(gemini_max_words=100, gemini_overlap_words=100)


def test_provider_chunking_payloads() -> None:
    cfg = ChunkConfig(
        openai_max_tokens=700,
        openai_overlap_tokens=120,
        gemini_max_words=350,
        gemini_overlap_words=70,
    )
    assert to_openai_chunking(cfg) == {
        "type": "static",
        "static": {"max_chunk_size_tokens": 700, "chunk_overlap_tokens": 120},
    }
    assert to_gemini_chunking(cfg) == {
        "white_space_config": {"max_tokens_per_chunk": 350, "max_overlap_tokens": 70}
    }


def test_estimate_chunk_count() -> None:
    cfg = ChunkConfig(gemini_max_words=100, gemini_overlap_words=20)
    assert estimate_chunk_count("", "gemini", cfg) == 0
    assert estimate_chunk_count("word " * 50, "gemini", cfg) == 1
    assert estimate_chunk_count("word " * 250, "gemini", cfg) == 3
    assert estimate_chunk_count("word " * 1000, "openai", ChunkConfig()) >= 2
