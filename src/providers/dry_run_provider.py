"""Local dry-run provider for offline scraping and delta-sync verification."""

from __future__ import annotations

import logging

from src.chunker import estimate_chunk_count
from src.cleaner import CleanedArticle
from src.config import ChunkConfig
from src.providers.base import AssistantAnswer, RemoteRecord, UploadResult, VectorStoreProvider
from src.state import ArticleState

logger = logging.getLogger(__name__)


class DryRunProvider(VectorStoreProvider):
    """Simulates a remote vector store without making any AI API calls."""

    name = "dry_run"

    def __init__(self) -> None:
        self.uploaded: list[str] = []
        self.deleted: list[str] = []

    def ensure_store(self, store_name: str, existing_store_id: str | None = None) -> str:
        store_id = existing_store_id or f"dry-run:{store_name}"
        logger.info("[DRY RUN] Using simulated store: %s", store_id)
        return store_id

    def list_remote_state(self, store_id: str) -> list[RemoteRecord]:
        return []

    def upload_article(
        self,
        store_id: str,
        article: CleanedArticle,
        content_hash: str,
        chunk_config: ChunkConfig,
    ) -> UploadResult:
        chunks = estimate_chunk_count(article.markdown, "openai", chunk_config)
        fake_id = f"dry-{article.article_id}-{content_hash[:8]}"
        self.uploaded.append(fake_id)
        logger.info(
            "[DRY RUN] Would upload %s (%d est. chunk(s)) -> %s",
            article.filename,
            chunks,
            fake_id,
        )
        return UploadResult(remote_file_id=fake_id, remote_doc_id=fake_id, chunks_estimated=chunks)

    def delete_article(self, store_id: str, record: ArticleState) -> None:
        target = record.remote_doc_id or record.remote_file_id or str(record.article_id)
        self.deleted.append(target)
        logger.info("[DRY RUN] Would delete stale remote object %s", target)

    def ask(
        self,
        store_id: str,
        question: str,
        system_prompt: str,
        assistant_id: str | None = None,
    ) -> AssistantAnswer:
        return AssistantAnswer(
            provider=self.name,
            model="dry-run",
            question=question,
            text=(
                "Dry-run mode is active. Set API_KEY (OpenAI sk-... or Gemini AIza.../AQ....) "
                "to query the live OptiBot assistant.\n"
                "Article URL: https://support.optisigns.com/hc/en-us"
            ),
            citations=["https://support.optisigns.com/hc/en-us"],
        )
