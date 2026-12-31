"""Unit tests for ZendeskScraper pagination, filtering, retries, and YouTube seeding."""

from __future__ import annotations

import httpx

from src.scraper import ZendeskScraper


def test_scraper_pagination_filters_and_youtube_seed() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "search.json" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 999,
                            "title": "How to Add a YouTube Video",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/999",
                            "body": "<p>Paste the YouTube URL.</p>",
                            "updated_at": "2026-02-01T00:00:00Z",
                            "draft": False,
                        }
                    ]
                },
            )
        if "page=2" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "id": 3,
                            "title": "Article Three",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/3",
                            "body": "<p>Third body</p>",
                            "updated_at": "2026-01-03T00:00:00Z",
                            "draft": False,
                        }
                    ],
                    "next_page": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "id": 1,
                        "title": "Draft Article",
                        "html_url": "https://support.optisigns.com/hc/en-us/articles/1",
                        "body": "<p>Draft</p>",
                        "draft": True,
                    },
                    {
                        "id": 2,
                        "title": "Empty Article",
                        "html_url": "https://support.optisigns.com/hc/en-us/articles/2",
                        "body": "   ",
                        "draft": False,
                    },
                    {
                        "id": 10,
                        "title": "Article Ten",
                        "html_url": "https://support.optisigns.com/hc/en-us/articles/10",
                        "body": "<p>Body ten</p>",
                        "updated_at": "2026-01-10T00:00:00Z",
                        "draft": False,
                    },
                ],
                "next_page": "https://support.optisigns.com/api/v2/help_center/en-us/articles.json?page=2",
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        scraper = ZendeskScraper(client=client, backoff_seconds=0.0)
        articles = scraper.fetch_articles(max_articles=2, include_youtube_seed=True)

    ids = [a.id for a in articles]
    assert ids == [10, 3, 999]
    assert any("search.json" in c for c in calls)


def test_scraper_retries_on_429() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "id": 7,
                        "title": "Retry Success",
                        "html_url": "https://support.optisigns.com/hc/en-us/articles/7",
                        "body": "<p>Recovered</p>",
                        "draft": False,
                    }
                ],
                "next_page": None,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        scraper = ZendeskScraper(client=client, backoff_seconds=0.0)
        articles = scraper.fetch_articles(max_articles=0, include_youtube_seed=False)

    assert len(articles) == 1
    assert attempts["count"] == 2
