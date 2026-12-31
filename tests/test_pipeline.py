"""End-to-end pipeline and assistant validation tests."""

from __future__ import annotations

import json
from pathlib import Path

from src.assistant import validate_reply
from src.config import Settings
from src.pipeline import run_sync
from src.providers.base import AssistantAnswer
from src.providers.dry_run_provider import DryRunProvider
from src.scraper import RawArticle


class _FakeScraper:
    def __init__(self, articles: list[RawArticle]) -> None:
        self._articles = articles

    def fetch_articles(self, max_articles: int = 50) -> list[RawArticle]:
        return self._articles


def test_pipeline_delta_lifecycle_added_skipped_updated(tmp_path: Path) -> None:
    settings = Settings(
        provider="dry_run",
        articles_dir=tmp_path / "articles",
        state_file=tmp_path / "data" / "manifest.json",
        last_run_file=tmp_path / "data" / "last_run.json",
        log_file=tmp_path / "data" / "sync.log",
    )

    art1_v1 = RawArticle(
        id=1,
        title="Getting Started",
        html_url="https://support.optisigns.com/hc/en-us/articles/1",
        body_html="<p>Initial content</p>",
        updated_at="2026-01-01T00:00:00Z",
    )
    art2 = RawArticle(
        id=2,
        title="Add YouTube Video",
        html_url="https://support.optisigns.com/hc/en-us/articles/2",
        body_html="<p>Open YouTube app</p>",
        updated_at="2026-01-01T00:00:00Z",
    )

    p1 = DryRunProvider()
    r1 = run_sync(settings, scraper=_FakeScraper([art1_v1, art2]), provider=p1)
    assert (r1.added, r1.updated, r1.skipped) == (2, 0, 0)
    assert r1.files_embedded == 2
    assert r1.chunks_embedded >= 2
    assert (settings.articles_dir / "add-youtube-video.md").exists()

    # Second run unchanged -> all skipped
    p2 = DryRunProvider()
    r2 = run_sync(settings, scraper=_FakeScraper([art1_v1, art2]), provider=p2)
    assert (r2.added, r2.updated, r2.skipped) == (0, 0, 2)
    assert r2.files_embedded == 0
    assert p2.uploaded == []

    # Third run updates art1 -> 1 updated, 1 skipped, old doc deleted
    art1_v2 = RawArticle(
        id=1,
        title="Getting Started",
        html_url="https://support.optisigns.com/hc/en-us/articles/1",
        body_html="<p>Updated content with new steps</p>",
        updated_at="2026-01-02T00:00:00Z",
    )
    p3 = DryRunProvider()
    r3 = run_sync(settings, scraper=_FakeScraper([art1_v2, art2]), provider=p3)
    assert (r3.added, r3.updated, r3.skipped) == (0, 1, 1)
    assert len(p3.deleted) == 1
    assert len(p3.uploaded) == 1

    last_run = json.loads(settings.last_run_file.read_text(encoding="utf-8"))
    assert last_run["updated"] == 1
    assert last_run["skipped"] == 1


def test_validate_reply_constraints() -> None:
    good = AssistantAnswer(
        provider="openai",
        model="gpt-4o-mini",
        question="How do I add a YouTube video?",
        text=(
            "- Go to Files/Assets -> Apps\n"
            "- Choose YouTube and paste the URL\n"
            "Article URL: https://support.optisigns.com/hc/en-us/articles/1"
        ),
        citations=["https://support.optisigns.com/hc/en-us/articles/1"],
    )
    assert validate_reply(good).ok is True

    too_many_bullets = AssistantAnswer(
        provider="openai",
        model="gpt-4o-mini",
        question="q",
        text="\n".join(f"- Step {i}" for i in range(6))
        + "\nArticle URL: https://support.optisigns.com/hc/en-us/articles/1",
        citations=["https://support.optisigns.com/hc/en-us/articles/1"],
    )
    assert validate_reply(too_many_bullets).ok is False

    no_citation = AssistantAnswer(
        provider="openai",
        model="gpt-4o-mini",
        question="q",
        text="- Just a step",
        citations=[],
    )
    assert validate_reply(no_citation).ok is False
