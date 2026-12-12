"""Split source text into passages while keeping citation metadata attached."""

from dataclasses import dataclass
from pathlib import Path
import re

import httpx

from .sources import SOURCE_USER_AGENT, Source, load_sources, read_source_page


@dataclass(frozen=True)
class EvidencePassage:
    """A small piece of source text with enough detail to cite its origin."""

    passage_id: str
    source_id: str
    source_title: str
    source_url: str
    source_publisher: str
    page_reviewed: str
    section: str
    text: str


def chunk_page(
    source: Source,
    page_text: str,
    max_characters: int = 1_000,
    overlap_characters: int = 150,
) -> list[EvidencePassage]:
    """Make paragraph-aware chunks and keep each chunk's heading as metadata."""
    if max_characters <= 0:
        raise ValueError("max_characters must be greater than zero.")
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError("overlap_characters must be between zero and max_characters.")

    blocks = [block.strip() for block in page_text.split("\n\n") if block.strip()]
    section = source.title
    section_blocks: list[tuple[str, str]] = []

    for block in blocks:
        if _is_heading(block):
            section = block.removeprefix("## ")
        else:
            section_blocks.append((section, block))

    passage_texts: list[tuple[str, str]] = []
    current_section = ""
    current_parts: list[str] = []
    current_length = 0

    for block_section, block_text in section_blocks:
        pieces = _split_long_text(block_text, max_characters, overlap_characters)

        for piece in pieces:
            extra_length = len(piece) + (2 if current_parts else 0)
            if current_parts and (
                block_section != current_section
                or current_length + extra_length > max_characters
            ):
                passage_texts.append((current_section, "\n\n".join(current_parts)))
                current_parts = []
                current_length = 0

            if not current_parts:
                current_section = block_section
            current_parts.append(piece)
            current_length += len(piece) + (2 if len(current_parts) > 1 else 0)

    if current_parts:
        passage_texts.append((current_section, "\n\n".join(current_parts)))

    return [
        EvidencePassage(
            passage_id=f"{source.id}:{index:04d}",
            source_id=source.id,
            source_title=source.title,
            source_url=source.url,
            source_publisher=source.publisher,
            page_reviewed=source.page_reviewed,
            section=passage_section,
            text=text,
        )
        for index, (passage_section, text) in enumerate(passage_texts, start=1)
    ]


def _is_heading(block: str) -> bool:
    """Recognize headings emitted by the HTML reader."""
    return block.startswith("## ")


def _split_long_text(text: str, limit: int, overlap: int) -> list[str]:
    """Split unusually long paragraphs without cutting through a word."""
    if len(text) <= limit:
        return [text]

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        pieces.append(text[start:end].strip())
        if end == len(text):
            break

        next_start = max(end - overlap, start + 1)
        while next_start < end and not text[next_start].isspace():
            next_start += 1
        start = next_start

    return [re.sub(r"\s+", " ", piece) for piece in pieces if piece]


def ingest_catalog(
    catalog_path: Path,
    cache_dir: Path | None = None,
) -> list[EvidencePassage]:
    """Read cached pages when available, otherwise fetch each catalog page."""
    passages = []
    sources = load_sources(catalog_path)
    page_cache = cache_dir or catalog_path.parent / "cache"
    with httpx.Client(
        follow_redirects=True,
        timeout=20.0,
        headers={"User-Agent": SOURCE_USER_AGENT},
    ) as client:
        for source in sources:
            cache_path = _find_cached_page(page_cache, source.id)
            page_text = read_source_page(source, client, cache_path)
            passages.extend(chunk_page(source, page_text))
    return passages


def _find_cached_page(cache_dir: Path, source_id: str) -> Path:
    """Accept the .htm extension used by some browsers' Save As dialogs."""
    html_path = cache_dir / f"{source_id}.html"
    htm_path = cache_dir / f"{source_id}.htm"

    for candidate in (html_path, htm_path):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    return html_path
