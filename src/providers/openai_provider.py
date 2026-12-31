"""OpenAI Vector Store & Assistant provider implementation."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from src.chunker import estimate_chunk_count, to_openai_chunking
from src.cleaner import CleanedArticle
from src.config import ChunkConfig
from src.providers.base import AssistantAnswer, RemoteRecord, UploadResult, VectorStoreProvider
from src.state import ArticleState

logger = logging.getLogger(__name__)

ARTICLE_URL_LINE_RE = re.compile(r"Article URL:\s*(https?://\S+)", re.IGNORECASE)


def _extract_article_urls(text: str) -> list[str]:
    seen: list[str] = []
    for match in ARTICLE_URL_LINE_RE.finditer(text):
        url = match.group(1).rstrip(").,;]>")
        if url not in seen:
            seen.append(url)
    return seen


def _build_openai_attributes(article: CleanedArticle, content_hash: str) -> dict[str, str | float | bool]:
    return {
        "article_id": float(article.article_id),
        "slug": article.slug[:512],
        "filename": article.filename[:512],
        "html_url": article.html_url[:512],
        "updated_at": (article.updated_at or "")[:512],
        "content_hash": content_hash[:512],
    }


class OpenAIProvider(VectorStoreProvider):
    """Uploads Markdown files to OpenAI Vector Stores with static chunking."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        client: Any | None = None,
        poll_interval_seconds: float = 1.0,
        poll_timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.poll_interval_seconds = poll_interval_seconds
        self.poll_timeout_seconds = poll_timeout_seconds
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            self.client = OpenAI(api_key=api_key)

    def ensure_store(self, store_name: str, existing_store_id: str | None = None) -> str:
        if existing_store_id:
            logger.info("Reusing configured OpenAI Vector Store: %s", existing_store_id)
            return existing_store_id

        try:
            stores = self.client.vector_stores.list(limit=100)
            for store in getattr(stores, "data", stores):
                if getattr(store, "name", None) == store_name:
                    logger.info("Found existing OpenAI Vector Store '%s': %s", store_name, store.id)
                    return str(store.id)
        except Exception as exc:
            logger.warning("Could not list existing OpenAI Vector Stores: %s", exc)

        created = self.client.vector_stores.create(name=store_name)
        logger.info("Created OpenAI Vector Store '%s': %s", store_name, created.id)
        return str(created.id)

    def list_remote_state(self, store_id: str) -> list[RemoteRecord]:
        records: list[RemoteRecord] = []
        try:
            items = self.client.vector_stores.files.list(vector_store_id=store_id, limit=100)
        except Exception as exc:
            logger.warning("Could not list remote OpenAI vector store files: %s", exc)
            return records

        for item in getattr(items, "data", items):
            attrs = getattr(item, "attributes", None) or {}
            article_id = attrs.get("article_id")
            content_hash = attrs.get("content_hash")
            if article_id is None or not content_hash:
                continue
            file_id = str(getattr(item, "id", ""))
            records.append(
                RemoteRecord(
                    article_id=int(article_id),
                    slug=str(attrs.get("slug", "")),
                    filename=str(attrs.get("filename", "")),
                    html_url=str(attrs.get("html_url", "")),
                    updated_at=str(attrs.get("updated_at", "")),
                    content_hash=str(content_hash),
                    remote_file_id=file_id or None,
                    remote_doc_id=file_id or None,
                )
            )
        return records

    def _poll_file(self, store_id: str, file_id: str) -> None:
        deadline = time.monotonic() + self.poll_timeout_seconds
        while time.monotonic() < deadline:
            status_obj = self.client.vector_stores.files.retrieve(
                vector_store_id=store_id,
                file_id=file_id,
            )
            status = getattr(status_obj, "status", "completed")
            if status == "completed":
                return
            if status in {"failed", "cancelled"}:
                last_error = getattr(status_obj, "last_error", None)
                raise RuntimeError(f"OpenAI vector store indexing {status} for {file_id}: {last_error}")
            time.sleep(self.poll_interval_seconds)
        raise TimeoutError(f"Timed out waiting for OpenAI vector store file {file_id} to index.")

    def upload_article(
        self,
        store_id: str,
        article: CleanedArticle,
        content_hash: str,
        chunk_config: ChunkConfig,
    ) -> UploadResult:
        if article.path is None or not article.path.exists():
            raise ValueError(f"Article '{article.filename}' must be saved to disk before upload.")

        with article.path.open("rb") as fh:
            uploaded = self.client.files.create(file=fh, purpose="assistants")
        file_id = str(uploaded.id)

        chunking_strategy = to_openai_chunking(chunk_config)
        attributes = _build_openai_attributes(article, content_hash)

        try:
            self.client.vector_stores.files.create(
                vector_store_id=store_id,
                file_id=file_id,
                chunking_strategy=chunking_strategy,
                attributes=attributes,
            )
        except TypeError:
            logger.warning("OpenAI SDK rejected attributes param; retrying without attributes.")
            self.client.vector_stores.files.create(
                vector_store_id=store_id,
                file_id=file_id,
                chunking_strategy=chunking_strategy,
            )

        self._poll_file(store_id, file_id)
        chunks = estimate_chunk_count(article.markdown, self.name, chunk_config)
        return UploadResult(remote_file_id=file_id, remote_doc_id=file_id, chunks_estimated=chunks)

    def delete_article(self, store_id: str, record: ArticleState) -> None:
        file_id = record.remote_file_id or record.remote_doc_id
        if not file_id:
            return
        try:
            self.client.vector_stores.files.delete(vector_store_id=store_id, file_id=file_id)
        except Exception as exc:
            logger.warning("Ignoring error detaching OpenAI file %s from %s: %s", file_id, store_id, exc)
        try:
            self.client.files.delete(file_id=file_id)
        except Exception as exc:
            logger.warning("Ignoring error deleting OpenAI file %s: %s", file_id, exc)

    def ensure_assistant(
        self,
        store_id: str,
        system_prompt: str,
        existing_assistant_id: str | None = None,
    ) -> str:
        payload = {
            "name": "OptiBot",
            "instructions": system_prompt,
            "model": self.model,
            "tools": [{"type": "file_search"}],
            "tool_resources": {"file_search": {"vector_store_ids": [store_id]}},
        }
        if existing_assistant_id:
            assistant = self.client.beta.assistants.update(assistant_id=existing_assistant_id, **payload)
            logger.info("Updated OpenAI Assistant: %s", assistant.id)
        else:
            assistant = self.client.beta.assistants.create(**payload)
            logger.info("Created OpenAI Assistant: %s", assistant.id)
        return str(assistant.id)

    def ask(
        self,
        store_id: str,
        question: str,
        system_prompt: str,
        assistant_id: str | None = None,
    ) -> AssistantAnswer:
        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=question,
            tools=[{"type": "file_search", "vector_store_ids": [store_id]}],
        )
        text = (getattr(response, "output_text", None) or "").strip()
        return AssistantAnswer(
            provider=self.name,
            model=self.model,
            question=question,
            text=text,
            citations=_extract_article_urls(text),
        )
