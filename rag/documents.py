"""Validate document uploads and build revision-scoped evidence for the index.

The worker uses extract_revision. The pair-based extract API remains available
to older offline benchmarks that reproduce earlier runs.
"""

from io import BytesIO
import hashlib
import json
import logging
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .chunking import MAX_ATOMIC_CHARS, MAX_CHUNKS, extract_pages, markdown_sections
from .evidence import read_lines
from .errors import InvalidDocument, TransientDocumentError
from .storage import MAX_FILE_BYTES

logger = logging.getLogger(__name__)

PARSER_BUILD = "mineru-4.2.3-manual-vision-20261201"
MAX_PAGES = int(os.environ.get("RAG_MAX_PAGES", "300"))
MAX_EXPANDED_DOCX_BYTES = 64 * 1024 * 1024
CONVERSION_TIMEOUT_SECONDS = 180


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    source_root = str(Path(__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = source_root + (os.pathsep + existing if existing else "")
    env.setdefault("RAG_VISION_CACHE_DIR", str(Path(source_root) / "vision-cache"))
    return env


def _vision_mode_for(data: bytes) -> str:
    """Only explicitly allow-listed PDF content may use the vision credential.

    The allow-list is a deployment setting (``RAG_VISION_ALLOWED_SHA256``), not
    a filename test.  With no allow-list, ordinary uploads stay on the local
    MinerU path and never call the external vision endpoint.
    """
    configured = os.environ.get("RAG_VISION_MODE", "auto")
    if configured == "off":
        return "off"
    allowed = {
        token.lower() for token in re.split(r"[,\s]+", os.environ.get("RAG_VISION_ALLOWED_SHA256", ""))
        if token
    }
    if not allowed:
        return "off"
    return configured if hashlib.sha256(data).hexdigest() in allowed else "off"


def _pdf_markdown_pages(data: bytes, vision_mode: str, directory: str) -> list[tuple[int, str]]:
    source = Path(directory) / "document.pdf"
    out = Path(directory) / "out"
    out.mkdir(parents=True, exist_ok=True)
    source.write_bytes(data)
    logger.info("PDF vision mode: %s (sha256 allow-list enforced)", vision_mode)
    command = [
        os.environ.get("RAG_MINERU_PYTHON", sys.executable),
        "-m", "rag.pdf_pipeline",
        "--input", str(source),
        "--out", str(out),
        "--mode", "ingest",
        "--vision", vision_mode,
    ]
    correction_path = os.environ.get("RAG_PDF_CORRECTIONS", "").strip()
    if correction_path:
        if not Path(correction_path).is_file():
            raise TransientDocumentError("pdf_corrections_missing")
        command.extend(["--corrections", correction_path])
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=int(os.environ.get("RAG_PDF_TIMEOUT_SECONDS", "7200")), env=_subprocess_env(),
        )
    except subprocess.TimeoutExpired as error:
        raise TransientDocumentError("pdf_conversion_timeout") from error
    manifest_path = out / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            manifest = {}
    missing = manifest.get("missing_pages") or []
    if missing:
        # Never index a silently shortened PDF.  The worker sees a visible
        # failure instead of a partial knowledge base.
        raise TransientDocumentError(f"pdf_pages_missing:{','.join(map(str, missing[:20]))}")
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()[-12:]
        logger.warning("PDF pipeline failed (%s): %s", completed.returncode, " | ".join(tail))
        raise TransientDocumentError("pdf_conversion_failed")
    target = out / "pages.json"
    if not target.is_file():
        raise TransientDocumentError("pdf_conversion_missing_output")
    failures = int((manifest.get("summary") or {}).get("vision_failures") or 0)
    if manifest and (manifest.get("status") != "complete" or failures):
        # A page that could not be read by the vision model must be retried,
        # not indexed as if the figure were empty.
        raise TransientDocumentError(f"pdf_vision_incomplete:{failures}")
    pages = json.loads(target.read_text(encoding="utf-8"))
    return [(int(number), str(markdown)) for number, markdown in pages]


def validate_document(data: bytes, file_type: str):
    if not data or len(data) > MAX_FILE_BYTES:
        raise InvalidDocument("document_too_large")
    if file_type not in {"pdf","docx","md"}:
        raise InvalidDocument("unsupported_file_type")
    try:
        if file_type == "md":
            data.decode("utf-8-sig")
            return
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

def markdown_pages(data: bytes, file_type: str) -> list[tuple[int | None, str]]:
    validate_document(data,file_type)
    if file_type=="md":
        return [(None,data.decode("utf-8-sig"))]
    with TemporaryDirectory(prefix="interviewmate-mineru-") as directory:
        if file_type == "pdf":
            vision_mode = _vision_mode_for(data)
            if vision_mode != "off":
                return _pdf_markdown_pages(data, vision_mode, directory)
        source = Path(directory) / f"document.{file_type}"
        target = Path(directory) / "markdown-pages.json"
        source.write_bytes(data)
        subprocess.run(
            [os.environ.get("RAG_MINERU_PYTHON", sys.executable),
             str(Path(__file__).with_name("mineru_convert.py")), str(source), str(target)],
            check=True, capture_output=True, timeout=CONVERSION_TIMEOUT_SECONDS,
        )
        return json.loads(target.read_text(encoding="utf-8"))


def extract(data: bytes, file_type: str) -> list[tuple[str, str]]:
    return extract_pages(markdown_pages(data, file_type))


def extract_revision(data, job, directory):
    """Build the source bundle consumed by the publication transaction."""
    kind=job["file_type"]
    validate_document(data,kind)
    directory=Path(directory)
    source=directory/("source."+kind)
    source.write_bytes(data)
    target=directory/"evidence"
    command=[os.environ.get("RAG_MINERU_PYTHON",sys.executable),"-m","rag.preprocess",
             "--input",str(source),"--out",str(target),"--filename="+job["filename"],
             "--document-id",str(job["document_id"]),"--revision-id",str(job["revision_id"]),
             "--limit",str(MAX_CHUNKS)]
    personal_vision = job.get("local_upload") and os.environ.get("RAG_UPLOAD_VISION") == "1"
    if personal_vision or (not job.get("local_upload") and _vision_mode_for(data)!="off"):
        command.append("--vision")
    if kind=="pdf" and not job.get("local_upload") and os.environ.get("RAG_PDF_CORRECTIONS"):
        command.extend(["--corrections",os.environ["RAG_PDF_CORRECTIONS"]])
    env = _subprocess_env()
    if job.get("local_upload"):
        command.append("--report-chunking")
        # Scope image descriptions to this private revision, including temporary files.
        env["RAG_VISION_CACHE_DIR"] = str(directory / "vision-cache")
    try:
        result=subprocess.run(command,env=env,capture_output=True,
                              timeout=int(os.environ.get("RAG_PDF_TIMEOUT_SECONDS","7200")))
    except subprocess.TimeoutExpired as exc:
        raise TransientDocumentError("preprocessing_timeout") from exc
    if result.returncode==3:
        raise InvalidDocument((target/"error.txt").read_text(encoding="utf8"))
    if result.returncode:
        raise TransientDocumentError("preprocessing_failed")
    chunks=read_lines(target/"chunks.jsonl")
    if not chunks:
        raise InvalidDocument("empty_document")
    if any(len(c["content"])>MAX_ATOMIC_CHARS for c in chunks):
        raise InvalidDocument("indivisible_block_exceeds_embedding_input")
    return target,chunks
