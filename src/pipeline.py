"""End-to-end daily scrape, clean, delta-detect, and vector-store upload pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.cleaner import CleanedArticle, clean_article, save_cleaned_article
from src.config import Settings
from src.providers import create_provider
from src.providers.base import VectorStoreProvider
from src.scraper import ZendeskScraper
from src.state import (
    ArticleState,
    compute_content_hash,
    compute_delta,
    resolve_manifest,
    save_manifest,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunReport:
    """Structured summary persisted to data/last_run.json after each sync."""

    run_at: str
    provider: str
    store_id: str
    assistant_id: str | None
    scraped_count: int
    added: int
    updated: int
    skipped: int
    files_embedded: int
    chunks_embedded: int
    articles_dir: str
    state_file: str


def _write_last_run(report: RunReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def run_sync(
    settings: Settings,
    scraper: ZendeskScraper | None = None,
    provider: VectorStoreProvider | None = None,
) -> RunReport:
    """Run one complete sync cycle and return the structured RunReport."""
    active_scraper = scraper or ZendeskScraper(
        base_url=settings.zendesk_base_url,
        locale=settings.zendesk_locale,
        timeout=settings.request_timeout_seconds,
    )
    active_provider = provider or create_provider(settings)

    raw_articles = active_scraper.fetch_articles(max_articles=settings.max_articles)
    used_filenames: set[str] = set()
    cleaned_articles: list[CleanedArticle] = []
    for raw in raw_articles:
        cleaned = clean_article(raw, used_filenames=used_filenames)
        saved = save_cleaned_article(cleaned, settings.articles_dir)
        cleaned_articles.append(saved)

    store_id = active_provider.ensure_store(
        settings.vector_store_name,
        existing_store_id=settings.vector_store_id,
    )
    remote_records = active_provider.list_remote_state(store_id)
    manifest = resolve_manifest(
        path=settings.state_file,
        provider_name=active_provider.name,
        store_id=store_id,
        remote_records=remote_records,
    )

    delta = compute_delta(cleaned_articles, manifest)
    files_embedded = 0
    chunks_embedded = 0

    for article in delta.added:
        digest = compute_content_hash(article.markdown)
        result = active_provider.upload_article(store_id, article, digest, settings.chunk_config)
        manifest.articles[str(article.article_id)] = ArticleState(
            article_id=article.article_id,
            slug=article.slug,
            filename=article.filename,
            html_url=article.html_url,
            updated_at=article.updated_at,
            content_hash=digest,
            remote_file_id=result.remote_file_id,
            remote_doc_id=result.remote_doc_id,
            chunks_estimated=result.chunks_estimated,
        )
        files_embedded += 1
        chunks_embedded += result.chunks_estimated
        logger.info("Added: %s (%d est. chunk(s))", article.filename, result.chunks_estimated)

    for article, old_state in delta.updated:
        active_provider.delete_article(store_id, old_state)
        digest = compute_content_hash(article.markdown)
        result = active_provider.upload_article(store_id, article, digest, settings.chunk_config)
        manifest.articles[str(article.article_id)] = ArticleState(
            article_id=article.article_id,
            slug=article.slug,
            filename=article.filename,
            html_url=article.html_url,
            updated_at=article.updated_at,
            content_hash=digest,
            remote_file_id=result.remote_file_id,
            remote_doc_id=result.remote_doc_id,
            chunks_estimated=result.chunks_estimated,
        )
        files_embedded += 1
        chunks_embedded += result.chunks_estimated
        logger.info("Updated: %s (%d est. chunk(s))", article.filename, result.chunks_estimated)

    assistant_id = manifest.assistant_id or settings.openai_assistant_id
    if settings.ensure_assistant:
        assistant_id = active_provider.ensure_assistant(
            store_id=store_id,
            system_prompt=settings.system_prompt,
            existing_assistant_id=assistant_id,
        )
        manifest.assistant_id = assistant_id

    save_manifest(manifest, settings.state_file)

    report = RunReport(
        run_at=datetime.now(UTC).isoformat(),
        provider=active_provider.name,
        store_id=store_id,
        assistant_id=assistant_id,
        scraped_count=len(cleaned_articles),
        added=len(delta.added),
        updated=len(delta.updated),
        skipped=len(delta.skipped),
        files_embedded=files_embedded,
        chunks_embedded=chunks_embedded,
        articles_dir=str(settings.articles_dir),
        state_file=str(settings.state_file),
    )
    _write_last_run(report, settings.last_run_file)

    logger.info(
        "Sync complete | provider=%s store=%s scraped=%d added=%d updated=%d skipped=%d "
        "files_embedded=%d chunks_embedded=%d",
        report.provider,
        report.store_id,
        report.scraped_count,
        report.added,
        report.updated,
        report.skipped,
        report.files_embedded,
        report.chunks_embedded,
    )
    return report
