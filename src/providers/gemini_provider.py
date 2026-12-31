"""Google Gemini File Search Store provider implementation."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from src.chunker import estimate_chunk_count, to_gemini_chunking
from src.cleaner import CleanedArticle
from src.config import ChunkConfig
from src.providers.base import AssistantAnswer, RemoteRecord, UploadResult, VectorStoreProvider
from src.state import ArticleState

logger = logging.getLogger(__name__)

ARTICLE_URL_LINE_RE = re.compile(r"Article URL:\s*(https?://\S+)", re.IGNORECASE)
ZENDESK_ARTICLE_ID_RE = re.compile(r"/articles/(\d+)")


def _extract_article_urls(text: str) -> list[str]:
    seen: list[str] = []
    for match in ARTICLE_URL_LINE_RE.finditer(text):
        url = match.group(1).rstrip(").,;]>")
        if url not in seen:
            seen.append(url)
    return seen


def _extract_grounding_urls(response: Any, limit: int = 3) -> list[str]:
    """Extract unique article html_url values from Gemini File Search grounding metadata."""
    seen: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            ctx = getattr(chunk, "retrieved_context", None)
            if ctx is None:
                continue
            parsed = _parse_metadata_list(getattr(ctx, "custom_metadata", None))
            url = parsed.get("html_url")
            if isinstance(url, str) and url.startswith(("http://", "https://")) and url not in seen:
                seen.append(url)
                if len(seen) >= limit:
                    return seen
    return seen


def _resolve_article_id(meta: dict[str, Any]) -> int | None:
    """Resolve lossless article_id (string_value or html_url) before float32 numeric_value."""
    raw_id = meta.get("article_id")
    if isinstance(raw_id, str) and raw_id.isdigit():
        return int(raw_id)
    html_url = str(meta.get("html_url", ""))
    match = ZENDESK_ARTICLE_ID_RE.search(html_url)
    if match:
        return int(match.group(1))
    if isinstance(raw_id, (int, float)):
        return int(raw_id)
    return None


def _build_gemini_metadata(article: CleanedArticle, content_hash: str) -> list[dict[str, Any]]:
    return [
        {"key": "article_id", "string_value": str(article.article_id)},
        {"key": "slug", "string_value": article.slug[:256]},
        {"key": "filename", "string_value": article.filename[:256]},
        {"key": "html_url", "string_value": article.html_url[:256]},
        {"key": "updated_at", "string_value": (article.updated_at or "")[:128]},
        {"key": "content_hash", "string_value": content_hash[:256]},
    ]


def _parse_metadata_list(metadata_list: Any) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in metadata_list or []:
        key = getattr(item, "key", None) or (item.get("key") if isinstance(item, dict) else None)
        if not key:
            continue
        if isinstance(item, dict):
            if "string_value" in item and item["string_value"] is not None:
                parsed[key] = item["string_value"]
            elif "numeric_value" in item and item["numeric_value"] is not None:
                parsed[key] = item["numeric_value"]
        else:
            sval = getattr(item, "string_value", None)
            nval = getattr(item, "numeric_value", None)
            if sval is not None:
                parsed[key] = sval
            elif nval is not None:
                parsed[key] = nval
    return parsed


class GeminiProvider(VectorStoreProvider):
    """Uploads Markdown files to Google Gemini File Search Stores."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        client: Any | None = None,
        poll_interval_seconds: float = 2.0,
        poll_timeout_seconds: float = 180.0,
    ) -> None:
        self.model = model
        self.poll_interval_seconds = poll_interval_seconds
        self.poll_timeout_seconds = poll_timeout_seconds
        if client is not None:
            self.client = client
        else:
            from google import genai

            self.client = genai.Client(api_key=api_key)

    def ensure_store(self, store_name: str, existing_store_id: str | None = None) -> str:
        if existing_store_id:
            logger.info("Reusing configured Gemini File Search Store: %s", existing_store_id)
            return existing_store_id

        try:
            for store in self.client.file_search_stores.list():
                if getattr(store, "display_name", None) == store_name:
                    logger.info(
                        "Found existing Gemini File Search Store '%s': %s",
                        store_name,
                        store.name,
                    )
                    return str(store.name)
        except Exception as exc:
            logger.warning("Could not list existing Gemini File Search Stores: %s", exc)

        created = self.client.file_search_stores.create(config={"display_name": store_name})
        logger.info("Created Gemini File Search Store '%s': %s", store_name, created.name)
        return str(created.name)

    def list_remote_state(self, store_id: str) -> list[RemoteRecord]:
        records: list[RemoteRecord] = []
        try:
            docs = self.client.file_search_stores.documents.list(parent=store_id)
        except Exception as exc:
            logger.warning("Could not list remote Gemini store documents: %s", exc)
            return records

        for doc in docs:
            meta = _parse_metadata_list(getattr(doc, "custom_metadata", None))
            article_id = _resolve_article_id(meta)
            content_hash = meta.get("content_hash")
            if article_id is None or not content_hash:
                continue
            doc_name = str(getattr(doc, "name", ""))
            records.append(
                RemoteRecord(
                    article_id=article_id,
                    slug=str(meta.get("slug", "")),
                    filename=str(meta.get("filename", getattr(doc, "display_name", ""))),
                    html_url=str(meta.get("html_url", "")),
                    updated_at=str(meta.get("updated_at", "")),
                    content_hash=str(content_hash),
                    remote_file_id=None,
                    remote_doc_id=doc_name or None,
                )
            )
        return records

    def _poll_operation(self, operation: Any) -> Any:
        deadline = time.monotonic() + self.poll_timeout_seconds
        current = operation
        while not getattr(current, "done", False):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Gemini operation: {getattr(current, 'name', '')}")
            time.sleep(self.poll_interval_seconds)
            current = self.client.operations.get(current)

        error = getattr(current, "error", None)
        if error:
            raise RuntimeError(f"Gemini upload operation failed: {error}")
        return current

    def upload_article(
        self,
        store_id: str,
        article: CleanedArticle,
        content_hash: str,
        chunk_config: ChunkConfig,
    ) -> UploadResult:
        if article.path is None or not article.path.exists():
            raise ValueError(f"Article '{article.filename}' must be saved to disk before upload.")

        operation = self.client.file_search_stores.upload_to_file_search_store(
            file=str(article.path),
            file_search_store_name=store_id,
            config={
                "display_name": article.filename,
                "chunking_config": to_gemini_chunking(chunk_config),
                "custom_metadata": _build_gemini_metadata(article, content_hash),
            },
        )
        completed = self._poll_operation(operation)
        response = getattr(completed, "response", None)
        doc_name = getattr(response, "document_name", None) or getattr(response, "name", None)
        chunks = estimate_chunk_count(article.markdown, self.name, chunk_config)
        return UploadResult(
            remote_file_id=None,
            remote_doc_id=str(doc_name) if doc_name else None,
            chunks_estimated=chunks,
        )

    def delete_article(self, store_id: str, record: ArticleState) -> None:
        if not record.remote_doc_id:
            return
        try:
            self.client.file_search_stores.documents.delete(
                name=record.remote_doc_id,
                config={"force": True},
            )
        except Exception as exc:
            logger.warning("Ignoring error deleting Gemini document %s: %s", record.remote_doc_id, exc)

    def ask(
        self,
        store_id: str,
        question: str,
        system_prompt: str,
        assistant_id: str | None = None,
    ) -> AssistantAnswer:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[{"file_search": {"file_search_store_names": [store_id]}}],
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        citations = _extract_article_urls(text)
        if not citations:
            grounded = _extract_grounding_urls(response, limit=3)
            if grounded:
                citation_block = "\n".join(f"Article URL: {url}" for url in grounded)
                text = f"{text}\n\n{citation_block}" if text else citation_block
                citations = grounded
        return AssistantAnswer(
            provider=self.name,
            model=self.model,
            question=question,
            text=text,
            citations=citations,
        )
