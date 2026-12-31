"""Unit tests for SHA-256 delta detection, manifest persistence, and remote bootstrap."""

from __future__ import annotations

from pathlib import Path

from src.cleaner import CleanedArticle
from src.providers.base import RemoteRecord
from src.state import (
    ArticleState,
    SyncManifest,
    compute_content_hash,
    compute_delta,
    load_manifest,
    resolve_manifest,
    save_manifest,
)


def _article(article_id: int, markdown: str) -> CleanedArticle:
    return CleanedArticle(
        article_id=article_id,
        title=f"Title {article_id}",
        slug=f"title-{article_id}",
        filename=f"title-{article_id}.md",
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        updated_at="2026-01-01T00:00:00Z",
        markdown=markdown,
    )


def test_compute_delta_added_updated_skipped() -> None:
    unchanged = _article(1, "same body")
    changed = _article(2, "new body")
    brand_new = _article(3, "fresh body")

    manifest = SyncManifest(
        provider="openai",
        store_id="vs_123",
        articles={
            "1": ArticleState(
                article_id=1,
                slug="title-1",
                filename="title-1.md",
                html_url=unchanged.html_url,
                updated_at=unchanged.updated_at,
                content_hash=compute_content_hash("same body"),
                remote_file_id="file_1",
            ),
            "2": ArticleState(
                article_id=2,
                slug="title-2",
                filename="title-2.md",
                html_url=changed.html_url,
                updated_at=changed.updated_at,
                content_hash=compute_content_hash("old body"),
                remote_file_id="file_2",
            ),
        },
    )

    plan = compute_delta([unchanged, changed, brand_new], manifest)
    assert [a.article_id for a in plan.added] == [3]
    assert [a.article_id for a, _ in plan.updated] == [2]
    assert [a.article_id for a in plan.skipped] == [1]


def test_resolve_manifest_resets_on_provider_mismatch_and_bootstraps_remote(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    save_manifest(SyncManifest(provider="dry_run", store_id="dry-run:kb"), manifest_path)
    assert load_manifest(manifest_path) is not None

    remote = [
        RemoteRecord(
            article_id=42,
            slug="youtube",
            filename="youtube.md",
            html_url="https://support.optisigns.com/hc/en-us/articles/42",
            updated_at="2026-01-01T00:00:00Z",
            content_hash=compute_content_hash("remote content"),
            remote_file_id="file_42",
        )
    ]
    resolved = resolve_manifest(manifest_path, "openai", "vs_real", remote_records=remote)
    assert resolved.provider == "openai"
    assert resolved.store_id == "vs_real"
    assert "42" in resolved.articles
    assert resolved.articles["42"].remote_file_id == "file_42"
