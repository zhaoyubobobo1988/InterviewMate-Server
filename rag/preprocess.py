"""Shared revision builder for ingestion, isolated QA and manual export."""

import argparse
import gzip
import json
from pathlib import Path

from .chunking import MAX_CHUNK_CHARS
from .corrections import load_corrections
from .evidence import Evidence, jsonl, make_chunks
from .section_chunks import configured_overlap
from .vision import CONTEXT_PROMPT_VERSION, VisionClient, VisionConfig

SCHEMA = "source-blocks-v1"
PDF_INDEX_CLEANING_VERSION = 1
SECTION_CHUNK_VERSION = 2


def build(
    source,
    out,
    *,
    middle=None,
    raw_markdown=None,
    pages=None,
    target=MAX_CHUNK_CHARS,
    overlap=None,
    limit=None,
    document_id=None,
    revision_id=None,
    filename=None,
    client=None,
    corrections=None,
    jobs=6,
    on_chunking=None,
):
    source = Path(source)
    data = source.read_bytes()
    kind = source.suffix.lower().lstrip(".")
    e = Evidence(out, filename or source.name, data, kind, document_id, revision_id)
    if overlap is None:
        overlap = min(configured_overlap(), target - 1)
    e.document.update(schema=SCHEMA, chunk_target=target, chunk_overlap=overlap,
                      section_chunk_version=SECTION_CHUNK_VERSION)
    if kind == "pdf":
        e.document["back_index_cleaning_version"] = PDF_INDEX_CLEANING_VERSION
        from importlib.metadata import version
        from .evidence_pdf import prepare_pdf

        e.document["parser_version"] = version("mineru")
        if middle is None:
            from mineru import parse

            result = parse(str(source), tier="flash", ocr_mode="txt", page_range="all")
            middle = result.middle_json.model_dump(mode="json", by_alias=True)
            if raw_markdown is None:
                raw_markdown = result.markdown().encode()
        prepare_pdf(e, data, middle, pages=pages, client=client, jobs=jobs)
        if raw_markdown is not None:
            e.document["book_md_asset_id"] = e.asset(
                raw_markdown, "text/markdown", "raw_book", ".md"
            )
        for pg, c in (corrections or {}).get(e.document["document_hash"], {}).items():
            if pages and pg not in pages:
                continue
            for find, replacement in c.replacements:
                matches = [
                    b
                    for b in e.blocks
                    if b["pdf_page_number"] == pg and find in b["content"]
                ]
                if not matches:
                    e.audit.append(
                        dict(
                            reason="historical_review_requires_reconciliation",
                            page=pg,
                            find=find,
                            replacement=replacement,
                            reviewed_at=c.reviewed_at,
                        )
                    )
                    continue
                for b in matches:
                    b.setdefault("reviewed_from", b["content"])
                    b["content"] = b["content"].replace(find, replacement)
                    b["extraction_method"] = "reviewed_" + b["extraction_method"]
    else:
        from .evidence_office import prepare_office

        prepare_office(e, data, kind, client)
    if on_chunking is not None:
        on_chunking()
    chunks = make_chunks(e.blocks, target, limit, overlap=overlap, audit=e.audit)
    e.save()
    jsonl(e.folder / "chunks.jsonl", chunks)
    return e, chunks


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--filename")
    p.add_argument("--middle", type=Path)
    p.add_argument("--book", type=Path)
    p.add_argument("--pages", type=int, nargs="+")
    p.add_argument("--target", type=int, default=MAX_CHUNK_CHARS)
    p.add_argument("--overlap", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--document-id")
    p.add_argument("--revision-id")
    p.add_argument("--corrections")
    p.add_argument("--vision", action="store_true")
    p.add_argument("--report-chunking", action="store_true")
    args = p.parse_args()
    config = VisionConfig.from_env()
    config.prompt_version = CONTEXT_PROMPT_VERSION
    with VisionClient(config) as v:
        e, _ = build(
            args.input,
            args.out,
            middle=json.loads(gzip.decompress(args.middle.read_bytes()))
            if args.middle
            else None,
            raw_markdown=args.book.read_bytes() if args.book else None,
            pages=args.pages,
            target=args.target,
            overlap=args.overlap,
            limit=args.limit,
            document_id=args.document_id,
            revision_id=args.revision_id,
            filename=args.filename,
            client=v if args.vision else None,
            corrections=load_corrections(args.corrections),
            on_chunking=(args.input.parent / ".chunking").touch if args.report_chunking else None,
        )
    if any(
        x["reason"]
        in {
            "image_vision_failed",
            "image_vision_invalid",
            "cell_vision_failed",
            "cell_vision_invalid",
            "historical_review_requires_reconciliation",
        }
        for x in e.audit
    ):
        raise RuntimeError("incomplete visual extraction; inspect audit.jsonl")


if __name__ == "__main__":
    import sys
    from .errors import InvalidDocument

    try:
        main()
    except InvalidDocument as exc:
        target = Path(sys.argv[sys.argv.index("--out") + 1])
        target.mkdir(exist_ok=True, parents=True)
        (target / "error.txt").write_text(str(exc), encoding="utf8")
        sys.exit(3)
