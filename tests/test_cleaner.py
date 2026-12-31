"""Unit tests for HTML cleaning, Markdown conversion, and slug generation."""

from __future__ import annotations

from pathlib import Path

from src.cleaner import clean_article, html_to_markdown, save_cleaned_article, slugify
from src.scraper import RawArticle


def test_slugify_basic_and_collision_fallback() -> None:
    assert slugify("How do I add a YouTube Video? (2026!)") == "how-do-i-add-a-youtube-video-2026"
    assert slugify("!!!") == "article"
    assert slugify("!!!", article_id=42) == "article-42"
    long_slug = slugify("a " * 100)
    assert len(long_slug) <= 80


def test_html_to_markdown_strips_noise_preserves_content() -> None:
    html = """
    <div class="navbar">Top Nav</div>
    <script>alert('bad')</script>
    <style>.x { color: red; }</style>
    <div class="article-body download-section upload-box">
      <h2>Setup Steps</h2>
      <p>Read the <a href="/hc/en-us/articles/123-guide">setup guide</a> or <a href="../faq">FAQ</a>.</p>
      <p><a href="javascript:void(0)">Ignore link</a></p>
      <div class="ad-banner">Buy now!</div>
      <div class="promo">Special offer</div>
      <img src="https://track.example/pixel.gif" width="1" height="1" />
      <pre><code class="language-python">print("hello world")</code></pre>
      <iframe src="https://www.youtube.com/embed/abc123" title="Demo Video"></iframe>
      <iframe src="https://ads.example/frame"></iframe>
      <footer>Site footer</footer>
    </div>
    <div class="cookie-banner">Accept cookies</div>
    """
    md = html_to_markdown(html)

    assert "## Setup Steps" in md
    assert "[setup guide](/hc/en-us/articles/123-guide)" in md
    assert "[FAQ](../faq)" in md
    assert "javascript:" not in md
    assert "Ignore link" in md
    assert "Top Nav" not in md
    assert "Buy now!" not in md
    assert "Special offer" not in md
    assert "Site footer" not in md
    assert "Accept cookies" not in md
    assert "alert('bad')" not in md
    assert "pixel.gif" not in md
    assert "```python\nprint(\"hello world\")\n```" in md
    assert "[Embedded Video: Demo Video](https://www.youtube.com/embed/abc123)" in md
    assert "ads.example" not in md


def test_clean_article_header_and_collision_dedup(tmp_path: Path) -> None:
    a1 = RawArticle(
        id=101,
        title="Add YouTube Video",
        html_url="https://support.optisigns.com/hc/en-us/articles/101",
        body_html="<p>Step 1: Open Apps.</p>",
        updated_at="2026-01-01T00:00:00Z",
    )
    a2 = RawArticle(
        id=202,
        title="Add YouTube Video",
        html_url="https://support.optisigns.com/hc/en-us/articles/202",
        body_html="<p>Step 1: Click YouTube.</p>",
        updated_at="2026-01-02T00:00:00Z",
    )
    used: set[str] = set()
    c1 = clean_article(a1, used_filenames=used)
    c2 = clean_article(a2, used_filenames=used)

    assert c1.filename == "add-youtube-video.md"
    assert c2.filename == "add-youtube-video-202.md"
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/101" in c1.markdown
    assert "# Add YouTube Video" in c1.markdown

    saved = save_cleaned_article(c1, tmp_path)
    assert saved.path is not None and saved.path.exists()
    assert saved.path.read_text(encoding="utf-8") == c1.markdown
