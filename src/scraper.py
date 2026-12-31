"""Zendesk Help Center API v2 scraper with pagination, retries, and YouTube seeding."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class RawArticle:
    """Normalized representation of a published Zendesk Help Center article."""

    id: int
    title: str
    html_url: str
    body_html: str
    updated_at: str
    created_at: str = ""
    section_id: int | None = None
    locale: str = "en-us"
    draft: bool = False


class ZendeskScraper:
    """Fetches published articles from a Zendesk Help Center instance."""

    def __init__(
        self,
        base_url: str = "https://support.optisigns.com",
        locale: str = "en-us",
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.locale = locale
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._external_client = client

    def _get_json(self, client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.get(url, params=params)
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else self.backoff_seconds * (2**attempt)
                    )
                    logger.warning(
                        "Zendesk returned %s for %s; retrying in %.1fs (attempt %d/%d)",
                        response.status_code,
                        url,
                        delay,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = self.backoff_seconds * (2**attempt)
                logger.warning(
                    "Transport error for %s: %s; retrying in %.1fs (attempt %d/%d)",
                    url,
                    exc,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
        raise RuntimeError(f"Failed to fetch {url} after retries: {last_error}")

    @staticmethod
    def _parse_article(item: dict[str, Any], default_locale: str) -> RawArticle | None:
        if item.get("draft") is True:
            return None
        body = (item.get("body") or "").strip()
        if not body:
            return None
        article_id = item.get("id")
        title = (item.get("title") or "").strip()
        html_url = (item.get("html_url") or "").strip()
        if not article_id or not title or not html_url:
            return None

        return RawArticle(
            id=int(article_id),
            title=title,
            html_url=html_url,
            body_html=body,
            updated_at=(item.get("updated_at") or item.get("edited_at") or "").strip(),
            created_at=(item.get("created_at") or "").strip(),
            section_id=item.get("section_id"),
            locale=(item.get("locale") or default_locale).strip(),
            draft=False,
        )

    def _fetch_youtube_articles(self, client: httpx.Client, limit: int = 5) -> list[RawArticle]:
        """Seed YouTube setup docs so sanity checks always have relevant coverage."""
        url = f"{self.base_url}/api/v2/help_center/articles/search.json"
        params = {"query": "YouTube", "locale": self.locale, "per_page": limit}
        try:
            payload = self._get_json(client, url, params=params)
        except Exception as exc:
            logger.warning("YouTube seed search failed (continuing with main list): %s", exc)
            return []

        results: list[RawArticle] = []
        for item in payload.get("results", []):
            parsed = self._parse_article(item, self.locale)
            if parsed is not None:
                results.append(parsed)
        return results

    def fetch_articles(self, max_articles: int = 50, include_youtube_seed: bool = True) -> list[RawArticle]:
        """Fetch published articles up to max_articles (0 means fetch all pages)."""
        if max_articles < 0:
            raise ValueError("max_articles must be >= 0 (0 means unlimited).")

        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": "OptiBot-KB-Sync/1.0 (+https://support.optisigns.com)"},
            follow_redirects=True,
        )

        try:
            seen_ids: set[int] = set()
            articles: list[RawArticle] = []

            next_url: str | None = (
                f"{self.base_url}/api/v2/help_center/{self.locale}/articles.json"
            )
            params: dict[str, Any] | None = {"per_page": 100}

            while next_url:
                payload = self._get_json(client, next_url, params=params)
                params = None  # next_page already includes query parameters
                page_items = payload.get("articles", [])
                for item in page_items:
                    parsed = self._parse_article(item, self.locale)
                    if parsed is None or parsed.id in seen_ids:
                        continue
                    seen_ids.add(parsed.id)
                    articles.append(parsed)
                    if max_articles > 0 and len(articles) >= max_articles:
                        break

                if max_articles > 0 and len(articles) >= max_articles:
                    break
                next_url = payload.get("next_page")

            if max_articles > 0 and include_youtube_seed:
                seeded = self._fetch_youtube_articles(client, limit=5)
                has_youtube = any("youtube" in a.title.lower() for a in articles)
                for art in seeded:
                    if art.id not in seen_ids:
                        seen_ids.add(art.id)
                        articles.append(art)
                if not has_youtube and seeded:
                    logger.info("Seeded %d YouTube article(s) into capped scrape.", len(seeded))

            logger.info("Fetched %d published article(s) from %s", len(articles), self.base_url)
            return articles
        finally:
            if owns_client:
                client.close()
