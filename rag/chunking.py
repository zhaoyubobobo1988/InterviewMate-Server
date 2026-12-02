"""Turn parsed pages into retrieval chunks.

This module deliberately has no database, object-store or MinerU imports.  The
ordinary ingestion worker and the manual export command both use it, so the
Markdown that is exported is chunked with exactly the same rules that the RAG
worker uses.
"""

import os
import re

from .errors import InvalidDocument

MAX_CHUNK_CHARS = 700
MAX_ATOMIC_CHARS = 16384
MAX_CHUNKS = int(os.environ.get("RAG_MAX_CHUNKS", "800"))

MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
HEADING_EMPHASIS = re.compile(r"^(\*{1,3}|_{1,3})(.+)\1$")
PDF_TEXT_HEADING = re.compile(r"^(?:第.{1,10}[章节]|\d+(?:\.\d+)*[ .、])")
BREAKS = re.compile(r"(?<=[。！？!?；;])\s*|\n+")


class ChunkLimitExceeded(InvalidDocument):
    """Raised instead of silently dropping a document at the chunk ceiling."""

    def __init__(self, limit: int, produced: int):
        self.limit = limit
        self.produced = produced
        super().__init__(f"too_many_chunks:{produced}>{limit}")


def markdown_sections(pages):
    for page_number, markdown in pages:
        page_title = f"第 {page_number} 页" if page_number is not None else ""
        section = page_title or "正文"
        for line in markdown.splitlines():
            heading = MARKDOWN_HEADING.match(line)
            if heading:
                title = HEADING_EMPHASIS.sub(r"\2", heading[1].strip())[:100]
                section = f"{page_title} · {title}" if page_title else title
            elif page_title and len(line) <= 80 and PDF_TEXT_HEADING.match(line):
                section = f"{page_title} · {line}"
            yield section, line


def extract_pages(pages, max_chunks=MAX_CHUNKS):
    """Chunk page Markdown exactly as the document worker does.

    ``max_chunks=None`` means unlimited (the export path).  A configured
    ceiling raises a visible error carrying the produced count; it never
    returns an empty list for an otherwise valid document.
    """
    chunks = []
    section, current = "", ""

    def flush():
        nonlocal current
        if current:
            chunks.append((section, current))
            current = ""
            if max_chunks is not None and len(chunks) > max_chunks:
                raise ChunkLimitExceeded(max_chunks, len(chunks))

    for title, block in markdown_sections(pages):
        if title != section:
            flush()
            section = title
        for part in BREAKS.split(block.replace("\x00", "")):
            part = part.strip()
            for start in range(0, len(part), MAX_CHUNK_CHARS):
                piece = part[start:start + MAX_CHUNK_CHARS]
                if len(current) + 1 + len(piece) > MAX_CHUNK_CHARS:
                    flush()
                current = f"{current}\n{piece}" if current else piece
    flush()
    if not chunks:
        raise InvalidDocument("no_extractable_text")
    return chunks
