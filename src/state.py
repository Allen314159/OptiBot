"""Manifest tracking, SHA-256 hashing, delta detection, and remote bootstrap."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.cleaner import CleanedArticle
    from src.providers.base import RemoteRecord

logger = logging.getLogger(__name__)


def compute_content_hash(markdown_text: str) -> str:
    """Return deterministic SHA-256 hex digest of normalized Markdown content."""
    normalized = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class ArticleState:
    """Persisted sync state for a single Help Center article."""

    article_id: int
    slug: str
    filename: str
    html_url: str
    updated_at: str
    content_hash: str
    remote_file_id: str | None = None
    remote_doc_id: str | None = None
    chunks_estimated: int = 0


@dataclass
class SyncManifest:
    """Full sync state tied to a specific provider and vector store."""

    provider: str = ""
    store_id: str = ""
    assistant_id: str | None = None
    articles: dict[str, ArticleState] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "store_id": self.store_id,
            "assistant_id": self.assistant_id,
            "articles": {key: asdict(val) for key, val in self.articles.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SyncManifest:
        articles: dict[str, ArticleState] = {}
        for key, item in (data.get("articles") or {}).items():
            articles[str(key)] = ArticleState(
                article_id=int(item["article_id"]),
                slug=str(item.get("slug", "")),
                filename=str(item.get("filename", "")),
                html_url=str(item.get("html_url", "")),
                updated_at=str(item.get("updated_at", "")),
                content_hash=str(item.get("content_hash", "")),
                remote_file_id=item.get("remote_file_id"),
                remote_doc_id=item.get("remote_doc_id"),
                chunks_estimated=int(item.get("chunks_estimated", 0)),
            )
        return cls(
            provider=str(data.get("provider", "")),
            store_id=str(data.get("store_id", "")),
            assistant_id=data.get("assistant_id"),
            articles=articles,
        )


@dataclass
class DeltaPlan:
    """Categorized delta between freshly scraped articles and the previous manifest."""

    added: list[CleanedArticle] = field(default_factory=list)
    updated: list[tuple[CleanedArticle, ArticleState]] = field(default_factory=list)
    skipped: list[CleanedArticle] = field(default_factory=list)


def load_manifest(path: Path) -> SyncManifest | None:
    """Load manifest JSON if present and valid; otherwise return None."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SyncManifest.from_dict(data)
    except Exception as exc:
        logger.warning("Could not parse manifest %s (%s); starting fresh.", path, exc)
        return None


def save_manifest(manifest: SyncManifest, path: Path) -> None:
    """Persist manifest JSON atomically via UTF-8 temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def manifest_from_remote(
    provider: str,
    store_id: str,
    remote_records: list[RemoteRecord],
) -> SyncManifest:
    """Build a SyncManifest from remote vector store metadata (ephemeral run bootstrap)."""
    articles: dict[str, ArticleState] = {}
    for rec in remote_records:
        key = str(rec.article_id)
        articles[key] = ArticleState(
            article_id=rec.article_id,
            slug=rec.slug,
            filename=rec.filename,
            html_url=rec.html_url,
            updated_at=rec.updated_at,
            content_hash=rec.content_hash,
            remote_file_id=rec.remote_file_id,
            remote_doc_id=rec.remote_doc_id,
        )
    return SyncManifest(provider=provider, store_id=store_id, articles=articles)


def resolve_manifest(
    path: Path,
    provider_name: str,
    store_id: str,
    remote_records: list[RemoteRecord] | None = None,
) -> SyncManifest:
    """Load local manifest if compatible with provider/store, else bootstrap from remote."""
    manifest = load_manifest(path)
    if manifest is not None and manifest.provider == provider_name and manifest.store_id == store_id:
        return manifest

    if manifest is not None:
        logger.info(
            "Local manifest belongs to %s/%s; resetting for %s/%s.",
            manifest.provider,
            manifest.store_id,
            provider_name,
            store_id,
        )

    if remote_records:
        logger.info(
            "Bootstrapped %d existing article(s) from remote store %s.",
            len(remote_records),
            store_id,
        )
        return manifest_from_remote(provider_name, store_id, remote_records)

    return SyncManifest(provider=provider_name, store_id=store_id)


def compute_delta(articles: list[CleanedArticle], manifest: SyncManifest) -> DeltaPlan:
    """Compare scraped CleanedArticles against SyncManifest using SHA-256 content hashes."""
    plan = DeltaPlan()
    for article in articles:
        key = str(article.article_id)
        digest = compute_content_hash(article.markdown)
        existing = manifest.articles.get(key)
        if existing is None:
            plan.added.append(article)
        elif existing.content_hash != digest:
            plan.updated.append((article, existing))
        else:
            plan.skipped.append(article)
    return plan
