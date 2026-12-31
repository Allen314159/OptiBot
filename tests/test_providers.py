"""Unit tests for config auto-detection and OpenAI/Gemini provider adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.cleaner import CleanedArticle
from src.config import SYSTEM_PROMPT, ChunkConfig, detect_provider
from src.providers.gemini_provider import GeminiProvider
from src.providers.openai_provider import OpenAIProvider
from src.state import ArticleState


def test_detect_provider() -> None:
    assert detect_provider("sk-proj-123") == "openai"
    assert detect_provider("AIzaSyABC123") == "gemini"
    assert detect_provider("AQ.Ab8RN6TestKey") == "gemini"
    assert detect_provider("", dry_run=False) == "dry_run"
    assert detect_provider("sk-proj-123", dry_run=True) == "dry_run"
    assert detect_provider("custom-key", explicit_provider="openai") == "openai"
    with pytest.raises(ValueError):
        detect_provider("unknown-prefix")
    with pytest.raises(ValueError):
        detect_provider("sk-123", explicit_provider="invalid")


def test_system_prompt_matches_spec_verbatim() -> None:
    assert "You are OptiBot, the customer-support bot for OptiSigns.com." in SYSTEM_PROMPT
    assert "Tone: helpful, factual, concise." in SYSTEM_PROMPT
    assert "Only answer using the uploaded docs." in SYSTEM_PROMPT
    assert "Max 5 bullet points; else link to the doc." in SYSTEM_PROMPT
    assert 'Cite up to 3 "Article URL:" lines per reply.' in SYSTEM_PROMPT


def test_openai_provider_upload_and_ask(tmp_path: Path) -> None:
    md_path = tmp_path / "youtube.md"
    md_path.write_text("# YouTube\nAdd a YouTube video.", encoding="utf-8")
    article = CleanedArticle(
        article_id=10,
        title="YouTube",
        slug="youtube",
        filename="youtube.md",
        html_url="https://support.optisigns.com/hc/en-us/articles/10",
        updated_at="2026-01-01T00:00:00Z",
        markdown="# YouTube\nAdd a YouTube video.",
        path=md_path,
    )

    client = MagicMock()
    client.vector_stores.list.return_value = SimpleNamespace(data=[])
    client.vector_stores.create.return_value = SimpleNamespace(id="vs_new")
    client.files.create.return_value = SimpleNamespace(id="file_123")
    client.vector_stores.files.retrieve.return_value = SimpleNamespace(status="completed")
    client.beta.assistants.create.return_value = SimpleNamespace(id="asst_1")
    client.responses.create.return_value = SimpleNamespace(
        output_text="- Open Apps\n- Select YouTube\nArticle URL: https://support.optisigns.com/hc/en-us/articles/10"
    )

    provider = OpenAIProvider(api_key="sk-test", client=client, poll_interval_seconds=0.0)
    store_id = provider.ensure_store("kb")
    assert store_id == "vs_new"

    upload = provider.upload_article(store_id, article, "hash123", ChunkConfig())
    assert upload.remote_file_id == "file_123"
    assert upload.chunks_estimated >= 1

    kwargs = client.vector_stores.files.create.call_args.kwargs
    assert kwargs["chunking_strategy"]["type"] == "static"
    assert kwargs["attributes"]["content_hash"] == "hash123"

    asst_id = provider.ensure_assistant(store_id, SYSTEM_PROMPT)
    assert asst_id == "asst_1"

    answer = provider.ask(store_id, "How do I add a YouTube video?", SYSTEM_PROMPT)
    assert answer.citations == ["https://support.optisigns.com/hc/en-us/articles/10"]

    provider.delete_article(
        store_id,
        ArticleState(
            article_id=10,
            slug="youtube",
            filename="youtube.md",
            html_url=article.html_url,
            updated_at=article.updated_at,
            content_hash="hash123",
            remote_file_id="file_123",
        ),
    )
    client.vector_stores.files.delete.assert_called_once_with(
        vector_store_id="vs_new",
        file_id="file_123",
    )


def test_gemini_provider_upload_and_ask(tmp_path: Path) -> None:
    md_path = tmp_path / "youtube.md"
    md_path.write_text("# YouTube\nPaste URL.", encoding="utf-8")
    article = CleanedArticle(
        article_id=20,
        title="YouTube",
        slug="youtube",
        filename="youtube.md",
        html_url="https://support.optisigns.com/hc/en-us/articles/20",
        updated_at="2026-01-01T00:00:00Z",
        markdown="# YouTube\nPaste URL.",
        path=md_path,
    )

    client = MagicMock()
    client.file_search_stores.list.return_value = []
    client.file_search_stores.create.return_value = SimpleNamespace(name="fileSearchStores/kb1")
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        name="operations/op1",
        done=True,
        error=None,
        response=SimpleNamespace(document_name="fileSearchStores/kb1/documents/doc20"),
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text="- Click YouTube App\nArticle URL: https://support.optisigns.com/hc/en-us/articles/20"
    )

    provider = GeminiProvider(api_key="AIza-test", client=client, poll_interval_seconds=0.0)
    store_id = provider.ensure_store("kb")
    assert store_id == "fileSearchStores/kb1"

    upload = provider.upload_article(store_id, article, "hash456", ChunkConfig())
    assert upload.remote_doc_id == "fileSearchStores/kb1/documents/doc20"
    cfg = client.file_search_stores.upload_to_file_search_store.call_args.kwargs["config"]
    assert cfg["chunking_config"]["white_space_config"]["max_tokens_per_chunk"] <= 512

    answer = provider.ask(store_id, "How do I add a YouTube video?", SYSTEM_PROMPT)
    assert answer.citations == ["https://support.optisigns.com/hc/en-us/articles/20"]


def test_gemini_metadata_precision_and_grounding_citations() -> None:
    client = MagicMock()
    rounded_doc = SimpleNamespace(
        name="fileSearchStores/kb1/documents/doc1",
        display_name="youtube.md",
        custom_metadata=[
            SimpleNamespace(key="article_id", string_value=None, numeric_value=360051000000.0),
            SimpleNamespace(key="slug", string_value="youtube", numeric_value=None),
            SimpleNamespace(key="filename", string_value="youtube.md", numeric_value=None),
            SimpleNamespace(
                key="html_url",
                string_value="https://support.optisigns.com/hc/en-us/articles/360051014713-YouTube",
                numeric_value=None,
            ),
            SimpleNamespace(key="updated_at", string_value="2026-01-01T00:00:00Z", numeric_value=None),
            SimpleNamespace(key="content_hash", string_value="abc123", numeric_value=None),
        ],
    )
    string_id_doc = SimpleNamespace(
        name="fileSearchStores/kb1/documents/doc2",
        display_name="other.md",
        custom_metadata=[
            SimpleNamespace(key="article_id", string_value="59128338772755", numeric_value=None),
            SimpleNamespace(key="slug", string_value="other", numeric_value=None),
            SimpleNamespace(key="filename", string_value="other.md", numeric_value=None),
            SimpleNamespace(key="html_url", string_value="https://example.com/other", numeric_value=None),
            SimpleNamespace(key="updated_at", string_value="2026-01-01T00:00:00Z", numeric_value=None),
            SimpleNamespace(key="content_hash", string_value="def456", numeric_value=None),
        ],
    )
    client.file_search_stores.documents.list.return_value = [rounded_doc, string_id_doc]
    client.models.generate_content.return_value = SimpleNamespace(
        text="- Open Files/Assets -> Apps\n- Pick YouTube",
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(
                            retrieved_context=SimpleNamespace(
                                custom_metadata=rounded_doc.custom_metadata
                            )
                        )
                    ]
                )
            )
        ],
    )

    provider = GeminiProvider(api_key="AQ.test", client=client, poll_interval_seconds=0.0)
    records = provider.list_remote_state("fileSearchStores/kb1")
    assert [r.article_id for r in records] == [360051014713, 59128338772755]

    answer = provider.ask("fileSearchStores/kb1", "How do I add a YouTube video?", SYSTEM_PROMPT)
    assert answer.citations == [
        "https://support.optisigns.com/hc/en-us/articles/360051014713-YouTube"
    ]
    assert (
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-YouTube"
        in answer.text
    )
