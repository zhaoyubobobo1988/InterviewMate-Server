"""Convert documents to Markdown and split them for the retrieval index."""

from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .models import MAX_CHUNK_CHARS
from .storage import MAX_FILE_BYTES

MAX_PAGES = 300
MAX_CHUNKS = 400
MAX_EXPANDED_DOCX_BYTES = 64 * 1024 * 1024
CONVERSION_TIMEOUT_SECONDS = 180
MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
HEADING_EMPHASIS = re.compile(r"^(\*{1,3}|_{1,3})(.+)\1$")
PDF_TEXT_HEADING = re.compile(r"^(?:第.{1,10}[章节]|\d+(?:\.\d+)*[ .、])")
BREAKS = re.compile(r"(?<=[。！？!?；;])\s*|\n+")


class InvalidDocument(Exception):
    pass


def markdown_pages(data: bytes, file_type: str) -> list[tuple[int | None, str]]:
    try:
        if file_type == "md":
            return [(None, data.decode("utf-8-sig"))]
        if file_type == "pdf":
            pdf = PdfReader(BytesIO(data))
            if pdf.is_encrypted:
                # Many publishing PDFs only carry an owner password; an empty
                # user password still opens them.
                try:
                    unlocked = bool(pdf.decrypt(""))
                except Exception:
                    unlocked = False
                if not unlocked:
                    raise InvalidDocument("pdf_encrypted")
            if len(pdf.pages) > MAX_PAGES:
                raise InvalidDocument("too_many_pages")
        else:
            with ZipFile(BytesIO(data)) as archive:
                files = archive.infolist()
                if len(files) > 4096 or sum(file.file_size for file in files) > MAX_EXPANDED_DOCX_BYTES:
                    raise InvalidDocument("document_too_large")
                archive.getinfo("word/document.xml")
    except (PdfReadError, BadZipFile, KeyError, ValueError) as error:
        raise InvalidDocument("invalid_document") from error

    with TemporaryDirectory(prefix="interviewmate-mineru-") as directory:
        source = Path(directory) / f"document.{file_type}"
        target = Path(directory) / "markdown-pages.json"
        source.write_bytes(data)
        subprocess.run(
            [os.environ.get("RAG_MINERU_PYTHON", sys.executable),
             str(Path(__file__).with_name("mineru_convert.py")), str(source), str(target)],
            check=True, capture_output=True, timeout=CONVERSION_TIMEOUT_SECONDS,
        )
        return json.loads(target.read_text(encoding="utf-8"))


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


def extract(data: bytes, file_type: str) -> list[tuple[str, str]]:
    if not data or len(data) > MAX_FILE_BYTES:
        raise InvalidDocument("document_too_large")
    chunks = []
    section, current = "", ""

    def flush():
        nonlocal current
        if current:
            chunks.append((section, current))
            current = ""
            if len(chunks) > MAX_CHUNKS:
                raise InvalidDocument("document_too_large")

    for title, block in markdown_sections(markdown_pages(data, file_type)):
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
