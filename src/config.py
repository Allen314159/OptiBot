"""Configuration, environment parsing, and verbatim OptiBot system prompt."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "\u2022 Tone: helpful, factual, concise.\n"
    "\u2022 Only answer using the uploaded docs.\n"
    "\u2022 Max 5 bullet points; else link to the doc.\n"
    '\u2022 Cite up to 3 "Article URL:" lines per reply.'
)

VALID_PROVIDERS = {"openai", "gemini", "dry_run"}


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    return int(value.strip())


def detect_provider(api_key: str, explicit_provider: str | None = None, dry_run: bool = False) -> str:
    """Resolve provider from explicit override, dry_run flag, or API key prefix."""
    if dry_run:
        return "dry_run"

    if explicit_provider:
        normalized = explicit_provider.strip().lower()
        if normalized not in VALID_PROVIDERS:
            raise ValueError(
                f"Unsupported AI_PROVIDER='{explicit_provider}'. Expected one of: {sorted(VALID_PROVIDERS)}"
            )
        return normalized

    key = api_key.strip()
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    if key.startswith("sk-"):
        return "openai"

    if key:
        raise ValueError(
            "Could not auto-detect AI provider from API_KEY prefix. "
            "Set AI_PROVIDER=openai or AI_PROVIDER=gemini explicitly."
        )
    return "dry_run"


@dataclass(frozen=True)
class ChunkConfig:
    """Chunking parameters validated for both OpenAI and Gemini vector stores."""

    openai_max_tokens: int = 800
    openai_overlap_tokens: int = 150
    gemini_max_words: int = 400
    gemini_overlap_words: int = 80

    def __post_init__(self) -> None:
        if not (100 <= self.openai_max_tokens <= 4096):
            raise ValueError("openai_max_tokens must be between 100 and 4096.")
        if not (0 <= self.openai_overlap_tokens < self.openai_max_tokens):
            raise ValueError("openai_overlap_tokens must be >= 0 and < openai_max_tokens.")
        if not (1 <= self.gemini_max_words <= 512):
            raise ValueError(
                "gemini_max_words must be between 1 and 512 (Gemini white_space_config limit)."
            )
        if not (0 <= self.gemini_overlap_words < self.gemini_max_words):
            raise ValueError("gemini_overlap_words must be >= 0 and < gemini_max_words.")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and CLI overrides."""

    api_key: str = ""
    provider: str = "dry_run"
    zendesk_base_url: str = "https://support.optisigns.com"
    zendesk_locale: str = "en-us"
    max_articles: int = 50
    request_timeout_seconds: float = 30.0
    articles_dir: Path = field(default_factory=lambda: Path("articles"))
    state_file: Path = field(default_factory=lambda: Path("data/manifest.json"))
    last_run_file: Path = field(default_factory=lambda: Path("data/last_run.json"))
    log_file: Path = field(default_factory=lambda: Path("data/sync.log"))
    vector_store_name: str = "optibot-knowledge-base"
    vector_store_id: str | None = None
    openai_assistant_id: str | None = None
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-3.5-flash-lite"
    chunk_config: ChunkConfig = field(default_factory=ChunkConfig)
    ensure_assistant: bool = False
    system_prompt: str = SYSTEM_PROMPT

    @property
    def dry_run(self) -> bool:
        return self.provider == "dry_run"


def load_settings(
    *,
    dry_run_override: bool | None = None,
    max_articles_override: int | None = None,
    articles_dir_override: Path | None = None,
    state_file_override: Path | None = None,
    ensure_assistant_override: bool | None = None,
    env_file: Path | str | None = ".env",
) -> Settings:
    """Load Settings from environment (.env supported) with optional CLI overrides."""
    if env_file:
        load_dotenv(env_file, override=False)

    api_key = (
        os.getenv("API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()

    explicit_provider = os.getenv("AI_PROVIDER") or None
    if explicit_provider is None and not os.getenv("API_KEY"):
        if os.getenv("OPENAI_API_KEY") and not os.getenv("GEMINI_API_KEY"):
            explicit_provider = "openai"
        elif (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) and not os.getenv(
            "OPENAI_API_KEY"
        ):
            explicit_provider = "gemini"

    env_dry_run = _parse_bool(os.getenv("DRY_RUN"), default=False)
    is_dry_run = env_dry_run if dry_run_override is None else dry_run_override

    provider = detect_provider(api_key, explicit_provider=explicit_provider, dry_run=is_dry_run)
    if provider != "dry_run" and not api_key:
        raise ValueError(
            f"Provider '{provider}' requires an API key. Set API_KEY (or provider-specific key)."
        )

    chunk_config = ChunkConfig(
        openai_max_tokens=_parse_int(os.getenv("OPENAI_MAX_CHUNK_TOKENS"), 800),
        openai_overlap_tokens=_parse_int(os.getenv("OPENAI_CHUNK_OVERLAP_TOKENS"), 150),
        gemini_max_words=_parse_int(os.getenv("GEMINI_MAX_WORDS_PER_CHUNK"), 400),
        gemini_overlap_words=_parse_int(os.getenv("GEMINI_OVERLAP_WORDS"), 80),
    )

    max_articles = (
        _parse_int(os.getenv("MAX_ARTICLES"), 50)
        if max_articles_override is None
        else max_articles_override
    )

    return Settings(
        api_key=api_key,
        provider=provider,
        zendesk_base_url=(os.getenv("ZENDESK_BASE_URL") or "https://support.optisigns.com").rstrip(
            "/"
        ),
        zendesk_locale=(os.getenv("ZENDESK_LOCALE") or "en-us").strip(),
        max_articles=max_articles,
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS") or "30"),
        articles_dir=articles_dir_override or Path(os.getenv("ARTICLES_DIR") or "articles"),
        state_file=state_file_override or Path(os.getenv("STATE_FILE") or "data/manifest.json"),
        last_run_file=Path(os.getenv("LAST_RUN_FILE") or "data/last_run.json"),
        log_file=Path(os.getenv("LOG_FILE") or "data/sync.log"),
        vector_store_name=(os.getenv("VECTOR_STORE_NAME") or "optibot-knowledge-base").strip(),
        vector_store_id=(os.getenv("VECTOR_STORE_ID") or "").strip() or None,
        openai_assistant_id=(os.getenv("OPENAI_ASSISTANT_ID") or "").strip() or None,
        openai_model=(os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip(),
        gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
        chunk_config=chunk_config,
        ensure_assistant=(
            False if ensure_assistant_override is None else ensure_assistant_override
        ),
    )
