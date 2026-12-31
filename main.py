"""CLI entrypoint for OptiBot daily scrape, clean, delta-detect, and vector store sync."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.assistant import query_optibot, validate_reply
from src.config import load_settings
from src.pipeline import run_sync


def _configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scrape OptiSigns Help Center docs, normalize to Markdown, and sync delta to an AI Vector Store."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scrape, clean, and compute delta without calling any AI API.",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=None,
        help="Max articles to scrape (0 = all pages). Defaults to MAX_ARTICLES env or 50.",
    )
    parser.add_argument(
        "--articles-dir",
        type=Path,
        default=None,
        help="Directory to save cleaned Markdown files.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Path to delta-sync manifest JSON.",
    )
    parser.add_argument(
        "--ensure-assistant",
        action="store_true",
        help="Create or update the OpenAI Assistant linked to the vector store.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Query OptiBot instead of running the sync job.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(
        dry_run_override=True if args.dry_run else None,
        max_articles_override=args.max_articles,
        articles_dir_override=args.articles_dir,
        state_file_override=args.state_file,
        ensure_assistant_override=args.ensure_assistant,
    )
    _configure_logging(settings.log_file)
    logger = logging.getLogger("main")

    if args.ask:
        answer = query_optibot(settings, question=args.ask)
        validation = validate_reply(answer)
        print(answer.text)
        logger.info(
            "Query complete | provider=%s model=%s bullets=%d citations=%d ok=%s",
            answer.provider,
            answer.model,
            validation.bullet_count,
            validation.citation_count,
            validation.ok,
        )
        if not validation.ok:
            logger.warning("Reply format warnings: %s", "; ".join(validation.issues))
        return 0

    report = run_sync(settings)
    print(
        f"DONE provider={report.provider} store={report.store_id} "
        f"scraped={report.scraped_count} added={report.added} updated={report.updated} "
        f"skipped={report.skipped} files_embedded={report.files_embedded} "
        f"chunks_embedded={report.chunks_embedded}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
