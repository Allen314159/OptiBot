"""Abstract provider interface for vector store ingestion and OptiBot querying."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.cleaner import CleanedArticle
from src.config import ChunkConfig
from src.state import ArticleState


@dataclass(frozen=True)
class RemoteRecord:
    """Metadata reconstructed from a remote vector store object."""

    article_id: int
    slug: str
    filename: str
    html_url: str
    updated_at: str
    content_hash: str
    remote_file_id: str | None = None
    remote_doc_id: str | None = None


@dataclass(frozen=True)
class UploadResult:
    """Identifiers returned after embedding an article into a remote vector store."""

    remote_file_id: str | None = None
    remote_doc_id: str | None = None
    chunks_estimated: int = 0


@dataclass(frozen=True)
class AssistantAnswer:
    """Structured answer returned by the configured AI assistant."""

    provider: str
    model: str
    question: str
    text: str
    citations: list[str] = field(default_factory=list)


class VectorStoreProvider(ABC):
    """Unified interface implemented by OpenAI, Gemini, and DryRun providers."""

    name: str

    @abstractmethod
    def ensure_store(self, store_name: str, existing_store_id: str | None = None) -> str:
        """Return an existing store ID or create a new vector store."""

    @abstractmethod
    def list_remote_state(self, store_id: str) -> list[RemoteRecord]:
        """Inspect remote store metadata to bootstrap delta detection."""

    @abstractmethod
    def upload_article(
        self,
        store_id: str,
        article: CleanedArticle,
        content_hash: str,
        chunk_config: ChunkConfig,
    ) -> UploadResult:
        """Upload and index a cleaned Markdown article into the vector store."""

    @abstractmethod
    def delete_article(self, store_id: str, record: ArticleState) -> None:
        """Remove a stale article version before or after uploading an update."""

    def ensure_assistant(
        self,
        store_id: str,
        system_prompt: str,
        existing_assistant_id: str | None = None,
    ) -> str | None:
        """Optionally create or update an assistant bound to store_id."""
        return existing_assistant_id

    @abstractmethod
    def ask(
        self,
        store_id: str,
        question: str,
        system_prompt: str,
        assistant_id: str | None = None,
    ) -> AssistantAnswer:
        """Query the assistant grounded in store_id and return text + citations."""
