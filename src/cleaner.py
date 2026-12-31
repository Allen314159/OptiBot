"""HTML cleanup, Markdown normalization, and safe slug generation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

if TYPE_CHECKING:
    from src.scraper import RawArticle

NOISE_TAGS = ("script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "svg")
NOISE_TOKEN_PATTERN = re.compile(
    r"(?:^|[-_\s])("
    r"nav|navbar|sidebar|breadcrumb|breadcrumbs|footer|header|menu|"
    r"cookie|cookies|consent|banner|advert|adsense|ad|ads|promo|"
    r"share|social|comment|comments|feedback|vote|votes|article-votes|"
    r"related-articles|recently-viewed|pagination|toc-toggle|widget"
    r")(?:$|[-_\s])",
    re.IGNORECASE,
)
LANG_CLASS_PATTERN = re.compile(r"(?:language|lang)-([a-zA-Z0-9_+#.-]+)")
SLUG_CLEAN_PATTERN = re.compile(r"[^a-z0-9]+")
VIDEO_IFRAME_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com", "vimeo.com", "player.vimeo.com")
MULTI_BLANK_LINES = re.compile(r"\n{3,}")
TRAILING_SPACES = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class CleanedArticle:
    """Normalized Markdown article ready for persistence and vector store upload."""

    article_id: int
    title: str
    slug: str
    filename: str
    html_url: str
    updated_at: str
    markdown: str
    path: Path | None = None


def slugify(title: str, article_id: int | None = None, max_length: int = 80) -> str:
    """Convert an article title to a safe lowercase ASCII slug."""
    normalized = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = SLUG_CLEAN_PATTERN.sub("-", normalized.lower()).strip("-")
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    if not slug:
        slug = f"article-{article_id}" if article_id is not None else "article"
    return slug


def _is_noise_element(tag: Tag) -> bool:
    """Return True if a tag carries explicit nav/ad/widget class or id tokens."""
    if tag.name in {"html", "body", "article", "main"}:
        return False
    tokens: list[str] = []
    class_attr = tag.get("class")
    if isinstance(class_attr, list):
        tokens.extend(str(c) for c in class_attr)
    elif isinstance(class_attr, str):
        tokens.append(class_attr)
    id_attr = tag.get("id")
    if id_attr:
        tokens.append(str(id_attr))
    role_attr = tag.get("role")
    if isinstance(role_attr, str) and role_attr.lower() in {"navigation", "banner", "contentinfo", "complementary"}:
        return True
    return any(NOISE_TOKEN_PATTERN.search(tok) for tok in tokens)


def _is_tracking_pixel(tag: Tag) -> bool:
    width = str(tag.get("width") or "").strip().lower().removesuffix("px")
    height = str(tag.get("height") or "").strip().lower().removesuffix("px")
    return width in {"0", "1"} or height in {"0", "1"}


def _extract_code_language(pre_tag: Tag) -> str:
    """Extract fenced code language from <pre> or its nested <code> element."""
    candidates: list[str] = []
    for node in (pre_tag, pre_tag.find("code")):
        if not isinstance(node, Tag):
            continue
        for attr in ("data-language", "data-lang"):
            val = node.get(attr)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
        classes = node.get("class") or []
        if isinstance(classes, str):
            classes = [classes]
        candidates.extend(str(c) for c in classes)

    for cls in candidates:
        match = LANG_CLASS_PATTERN.search(cls)
        if match:
            return match.group(1).lower()
    return ""


class _OptiBotMarkdownConverter(MarkdownConverter):
    """MarkdownConverter tuned for ATX headings, preserved links, and fenced code languages."""

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:  # type: ignore[override]
        code_el = el.find("code")
        raw_code = code_el.get_text() if isinstance(code_el, Tag) else el.get_text()
        raw_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if not raw_code:
            return ""
        lang = el.get("data-optibot-lang") or ""
        return f"\n\n```{lang}\n{raw_code}\n```\n\n"

    def convert_a(self, el: Tag, text: str, parent_tags: set[str]) -> str:  # type: ignore[override]
        href = (el.get("href") or "").strip()
        if href.lower().startswith("javascript:"):
            return text
        if not href:
            return text
        label = text.strip() or href
        return f"[{label}]({href})"


def html_to_markdown(html: str) -> str:
    """Clean messy Help Center HTML and convert it to clean Markdown."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # Remove script/style/nav/chrome tags outright
    for tag_name in NOISE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    # Remove elements matching nav/ad/widget tokens (collect first to avoid mutating while iterating)
    for node in list(soup.find_all(True)):
        if getattr(node, "attrs", None) is None:
            continue
        if _is_noise_element(node):
            node.decompose()

    # Convert video iframes into readable links; drop all other iframes
    for iframe in list(soup.find_all("iframe")):
        src = (iframe.get("src") or "").strip()
        if any(host in src.lower() for host in VIDEO_IFRAME_HOSTS):
            if src.startswith("//"):
                src = f"https:{src}"
            title = (iframe.get("title") or "Embedded Video").strip() or "Embedded Video"
            link = soup.new_tag("a", href=src)
            link.string = f"Embedded Video: {title}"
            p = soup.new_tag("p")
            p.append(link)
            iframe.replace_with(p)
        else:
            iframe.decompose()

    # Drop 1x1 tracking pixels and javascript: hrefs
    for img in list(soup.find_all("img")):
        if _is_tracking_pixel(img):
            img.decompose()

    for anchor in soup.find_all("a"):
        href = (anchor.get("href") or "").strip()
        if href.lower().startswith("javascript:"):
            anchor.unwrap()

    # Preserve code block language hints on <pre> before conversion
    for pre in soup.find_all("pre"):
        lang = _extract_code_language(pre)
        if lang:
            pre["data-optibot-lang"] = lang

    converter = _OptiBotMarkdownConverter(heading_style="ATX", bullets="-", strip=["span"])
    markdown = converter.convert_soup(soup)
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
    markdown = TRAILING_SPACES.sub("\n", markdown)
    markdown = MULTI_BLANK_LINES.sub("\n\n", markdown)
    return markdown.strip()


def clean_article(raw: RawArticle, used_filenames: set[str] | None = None) -> CleanedArticle:
    """Convert a RawArticle into a CleanedArticle with citation-friendly header."""
    base_slug = slugify(raw.title, article_id=raw.id)
    slug = base_slug
    filename = f"{slug}.md"

    if used_filenames is not None:
        if filename in used_filenames:
            slug = f"{base_slug}-{raw.id}"
            filename = f"{slug}.md"
        used_filenames.add(filename)

    body_md = html_to_markdown(raw.body_html)
    header_lines = [
        f"# {raw.title}",
        "",
        f"Article URL: {raw.html_url}",
        f"Article ID: {raw.id}",
        f"Last Updated: {raw.updated_at or 'unknown'}",
        "",
        "---",
    ]
    full_markdown = "\n".join(header_lines) + (f"\n\n{body_md}\n" if body_md else "\n")

    return CleanedArticle(
        article_id=raw.id,
        title=raw.title,
        slug=slug,
        filename=filename,
        html_url=raw.html_url,
        updated_at=raw.updated_at,
        markdown=full_markdown,
    )


def save_cleaned_article(article: CleanedArticle, output_dir: Path) -> CleanedArticle:
    """Write a CleanedArticle to disk as UTF-8 Markdown and return updated instance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / article.filename
    target.write_text(article.markdown, encoding="utf-8", newline="\n")
    return CleanedArticle(
        article_id=article.article_id,
        title=article.title,
        slug=article.slug,
        filename=article.filename,
        html_url=article.html_url,
        updated_at=article.updated_at,
        markdown=article.markdown,
        path=target,
    )
