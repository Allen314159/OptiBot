"""Assistant query helper and response format validator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import Settings
from src.providers import create_provider
from src.providers.base import AssistantAnswer

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+\S")


@dataclass(frozen=True)
class ValidationResult:
    """Validation outcome against OptiBot system prompt constraints."""

    ok: bool
    bullet_count: int
    citation_count: int
    issues: list[str] = field(default_factory=list)


def validate_reply(answer: AssistantAnswer) -> ValidationResult:
    """Verify answer is non-empty, <= 5 bullet points, and has 1..3 Article URL lines."""
    issues: list[str] = []
    if not answer.text.strip():
        issues.append("Response text is empty.")

    bullet_count = sum(1 for line in answer.text.splitlines() if BULLET_LINE_RE.match(line))
    citation_count = len(answer.citations)

    if bullet_count > 5:
        issues.append(f"Response has {bullet_count} bullet points (max allowed: 5).")
    if citation_count == 0:
        issues.append('Response is missing "Article URL:" citations.')
    elif citation_count > 3:
        issues.append(f"Response has {citation_count} citations (max allowed: 3).")

    return ValidationResult(
        ok=len(issues) == 0,
        bullet_count=bullet_count,
        citation_count=citation_count,
        issues=issues,
    )


def query_optibot(
    settings: Settings,
    question: str,
    store_id: str | None = None,
    assistant_id: str | None = None,
) -> AssistantAnswer:
    """Query the configured OptiBot assistant against the vector store."""
    provider = create_provider(settings)
    resolved_store = provider.ensure_store(
        settings.vector_store_name,
        existing_store_id=store_id or settings.vector_store_id,
    )
    return provider.ask(
        store_id=resolved_store,
        question=question,
        system_prompt=settings.system_prompt,
        assistant_id=assistant_id or settings.openai_assistant_id,
    )
