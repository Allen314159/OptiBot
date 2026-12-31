"""Sanity-check OptiBot against the spec question and render a transcript screenshot."""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant import query_optibot, validate_reply  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.providers.base import AssistantAnswer  # noqa: E402

DEFAULT_QUESTION = "How do I add a YouTube video?"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_screenshot(answer: AssistantAnswer, output_path: Path) -> Path:
    """Render a clean, readable chat transcript card to PNG."""
    width = 1040
    padding = 40
    inner_width = width - padding * 2
    wrap_chars = 92

    title_font = _load_font(24, bold=True)
    meta_font = _load_font(15, bold=False)
    label_font = _load_font(15, bold=True)
    body_font = _load_font(17, bold=False)

    q_lines = textwrap.wrap(answer.question, width=wrap_chars) or [answer.question]
    a_lines: list[tuple[str, bool]] = []
    for raw_line in answer.text.splitlines():
        if not raw_line.strip():
            a_lines.append(("", False))
        else:
            is_citation = raw_line.lstrip().lower().startswith("article url:")
            wrapped = textwrap.wrap(raw_line, width=wrap_chars) or [raw_line]
            a_lines.extend((segment, is_citation) for segment in wrapped)

    line_h = 26
    q_box_h = 56 + len(q_lines) * line_h
    a_box_h = 56 + max(1, len(a_lines)) * line_h
    height = padding + 76 + 24 + q_box_h + 24 + a_box_h + padding

    img = Image.new("RGB", (width, height), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, width, 76], fill=(24, 34, 53))
    draw.text((padding, 18), "OptiBot Sanity Check Transcript", font=title_font, fill=(255, 255, 255))
    draw.text(
        (padding, 48),
        f"Provider: {answer.provider}   |   Model: {answer.model}",
        font=meta_font,
        fill=(186, 200, 224),
    )

    y = padding + 76
    # User bubble
    draw.rounded_rectangle(
        [padding, y, padding + inner_width, y + q_box_h],
        radius=12,
        fill=(224, 238, 255),
        outline=(165, 200, 245),
        width=1,
    )
    draw.text((padding + 20, y + 16), "USER", font=label_font, fill=(28, 78, 156))
    qy = y + 42
    for line in q_lines:
        draw.text((padding + 20, qy), line, font=body_font, fill=(20, 32, 52))
        qy += line_h

    y += q_box_h + 24
    # Assistant bubble
    draw.rounded_rectangle(
        [padding, y, padding + inner_width, y + a_box_h],
        radius=12,
        fill=(255, 255, 255),
        outline=(212, 218, 228),
        width=1,
    )
    draw.text((padding + 20, y + 16), "OPTIBOT", font=label_font, fill=(17, 118, 84))
    ay = y + 42
    for line, is_citation in a_lines:
        color = (22, 92, 178) if is_citation else (30, 36, 46)
        draw.text((padding + 20, ay), line, font=body_font, fill=color)
        ay += line_h

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OptiBot sanity check and save PNG transcript.")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="Question to ask OptiBot.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assistant-screenshot.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate a dry-run preview without calling an AI API.",
    )
    args = parser.parse_args(argv)

    settings = load_settings(dry_run_override=True if args.dry_run else None)
    answer = query_optibot(settings, question=args.question)
    validation = validate_reply(answer)
    saved_path = render_screenshot(answer, args.output)

    print(f"Question: {answer.question}")
    print(f"Provider: {answer.provider} ({answer.model})")
    print("--- Reply ---")
    print(answer.text)
    print("-------------")
    print(
        f"Validation ok={validation.ok} bullets={validation.bullet_count} "
        f"citations={validation.citation_count}"
    )
    if validation.issues:
        for issue in validation.issues:
            print(f"Warning: {issue}")
    print(f"Saved screenshot: {saved_path}")
    return 0 if validation.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
