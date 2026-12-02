"""Batch export of the five supplied manuals with MinerU + figure vision.

Run this from the RAG virtual environment (it only needs the standard library
plus ``rag`` itself; the actual parser runs in the isolated MinerU Python).  It
never scans the existing knowledge base: it only reads ``input/*.pdf`` and
writes under ``output/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MINERU = SOURCE_ROOT.parent / "mineru-flash-preflight" / ".venv" / "bin" / "python"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_slug(name: str) -> str:
    stem = Path(name).stem
    slug = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", stem, flags=re.UNICODE).strip("-._")
    return slug[:120] or "manual"


def read_vision_env(path: Path | None) -> dict[str, str]:
    if path is None:
        return {
            key: os.environ[key]
            for key in ("RAG_VISION_BASE_URL", "RAG_VISION_MODEL", "RAG_VISION_API_KEY")
            if os.environ.get(key)
        }
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in {"RAG_VISION_BASE_URL", "RAG_VISION_MODEL", "RAG_VISION_API_KEY"}:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def command_summary(manifest: dict) -> dict:
    summary = manifest.get("summary", {})
    return {
        "book_id": manifest.get("book_id"),
        "status": manifest.get("status", "unknown"),
        "pages": summary.get("pages", 0),
        "pdf_pages": summary.get("pdf_pages", summary.get("pages", 0)),
        "expected_pages": summary.get("expected_pages", summary.get("pages", 0)),
        "missing_pages": summary.get("missing_pages", []),
        "visual_blocks": summary.get("visual_blocks", 0),
        "images": summary.get("images", 0),
        "tables": summary.get("tables", 0),
        "embedded_bitmaps": summary.get("embedded_bitmaps", 0),
        "vector_paths": summary.get("vector_paths", 0),
        "uncovered_clusters": summary.get("uncovered_clusters", 0),
        "full_page_scans": summary.get("full_page_scans", 0),
        "vision_calls": summary.get("vision_calls", 0),
        "vision_cache_hits": summary.get("vision_cache_hits", 0),
        "vision_failures": summary.get("vision_failures", 0),
        "uncertain_pages": summary.get("uncertain_pages", 0),
        "chunks": summary.get("chunks", 0),
        "vision_chunks": summary.get("vision_chunks", 0),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export the supplied PDF manuals with figure vision")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vision-env", default="")
    parser.add_argument("--expect", type=int, default=0)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--vision-mode", choices=("auto", "off", "figures", "full"), default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit-pages", type=int, default=0)
    parser.add_argument("--mineru-python", default=os.environ.get("RAG_MINERU_PYTHON", ""))
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--corrections", default=os.environ.get("RAG_PDF_CORRECTIONS", ""))
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    vision_env_path = Path(args.vision_env).expanduser() if args.vision_env else None
    if vision_env_path is not None and not vision_env_path.is_file():
        print(f"ERROR: vision env file not found: {vision_env_path}", file=sys.stderr)
        return 2
    vision = read_vision_env(vision_env_path)
    missing = [
        key for key in ("RAG_VISION_BASE_URL", "RAG_VISION_MODEL", "RAG_VISION_API_KEY")
        if not vision.get(key)
    ]
    if missing:
        print(f"WARNING: vision endpoint incomplete ({', '.join(missing)}); vision will be off", file=sys.stderr)
        args.vision_mode = "off"

    mineru_python = Path(args.mineru_python).expanduser() if args.mineru_python else DEFAULT_MINERU
    if not mineru_python.is_file():
        print(f"ERROR: MinerU Python not found: {mineru_python}", file=sys.stderr)
        return 2
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else output_dir.parent / "state" / "vision-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(path for path in input_dir.glob("*.pdf") if path.is_file())
    if args.only:
        wanted = [item.lower() for item in args.only]
        pdfs = [path for path in pdfs if any(token in path.name.lower() for token in wanted)]
    if not pdfs:
        print(f"ERROR: no PDF files under {input_dir}", file=sys.stderr)
        return 2
    if args.expect and len(pdfs) != args.expect:
        print(f"WARNING: expected {args.expect} PDFs, found {len(pdfs)}", file=sys.stderr)

    env = os.environ.copy()
    env.update({key: value for key, value in vision.items() if value})
    env["PYTHONPATH"] = str(SOURCE_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["RAG_VISION_CACHE_DIR"] = str(cache_dir)

    batch = {
        "schema": "interviewmate.manual-vision-batch.v1",
        "started_at": utc_now(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "vision": {
            "enabled": args.vision_mode != "off" and not missing,
            "model": vision.get("RAG_VISION_MODEL", ""),
            "mode": args.vision_mode,
            "cache_dir": str(cache_dir),
        },
        "pipeline": {
            "mineru_python": str(mineru_python),
            "source": str(SOURCE_ROOT),
            "pdf_pipeline_sha256": sha256_file(SOURCE_ROOT / "rag" / "pdf_pipeline.py"),
            "vision_sha256": sha256_file(SOURCE_ROOT / "rag" / "vision.py"),
        },
        "books": [],
        "failures": [],
    }
    used_slugs = set()
    for pdf in pdfs:
        slug = safe_slug(pdf.name)
        candidate, suffix = slug, 2
        while candidate in used_slugs:
            candidate = f"{slug}-{suffix}"
            suffix += 1
        slug = candidate
        used_slugs.add(slug)
        book_out = output_dir / slug
        log_path = logs_dir / f"{slug}.log"
        command = [
            str(mineru_python), "-m", "rag.pdf_pipeline",
            "--input", str(pdf), "--out", str(book_out),
            "--mode", "both", "--vision", args.vision_mode,
            "--book-id", slug,
        ]
        if not args.force:
            command.append("--resume")
        if args.force:
            command.append("--force")
        if args.limit_pages:
            command.extend(["--limit-pages", str(args.limit_pages)])
        if args.corrections:
            command.extend(["--corrections", args.corrections])
        print(f"\n=== {pdf.name} -> {book_out}")
        started = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== {utc_now()} {' '.join(command)}\n")
            log.flush()
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env, cwd=str(SOURCE_ROOT),
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="")
            returncode = process.wait()
        elapsed = round(time.time() - started, 1)
        manifest_path = book_out / "manifest.json"
        if not manifest_path.is_file():
            reason = f"pipeline_exit_{returncode}" if returncode else "missing_manifest"
            batch["failures"].append({"book": pdf.name, "slug": slug, "reason": reason, "seconds": elapsed})
            print(f"FAILED {pdf.name}: {reason}", file=sys.stderr)
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = command_summary(manifest)
        summary["filename"] = pdf.name
        summary["output"] = str(book_out)
        summary["markdown"] = str(book_out / "book.md")
        summary["seconds"] = elapsed
        summary["returncode"] = returncode
        batch["books"].append(summary)
        if returncode != 0 or summary["status"] != "complete":
            if summary["missing_pages"]:
                reason = f"missing_pages:{','.join(map(str, summary['missing_pages'][:20]))}"
            elif summary["vision_failures"]:
                reason = f"vision_failures:{summary['vision_failures']}"
            else:
                reason = f"status_{summary['status']}"
            batch["failures"].append({
                "book": pdf.name, "slug": slug, "reason": reason,
                "missing_pages": summary["missing_pages"], "seconds": elapsed,
            })
            print(f"INCOMPLETE {pdf.name}: {reason}", file=sys.stderr)

    totals = {
        key: sum(book.get(key, 0) or 0 for book in batch["books"])
        for key in ("pages", "visual_blocks", "images", "tables", "embedded_bitmaps",
                    "vector_paths", "uncovered_clusters", "full_page_scans",
                    "vision_calls", "vision_cache_hits", "vision_failures", "chunks")
    }
    batch["totals"] = totals
    batch["finished_at"] = utc_now()
    batch_path = output_dir / "batch-manifest.json"
    batch_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== batch summary")
    header = ("book", "status", "pages", "miss", "fig", "img", "tbl", "bmp", "vec", "scan", "vcall", "vcache", "vfail", "chunks")
    print((" | ".join(f"{item:>7}" if item != "book" else f"{item:<28}" for item in header)))
    for book in batch["books"]:
        print(
            f"{book['filename'][:28]:<28} | {book['status']:>7} | {book['pages']:>7} | "
            f"{len(book['missing_pages']):>7} | {book['visual_blocks']:>7} | {book['images']:>7} | "
            f"{book['tables']:>7} | {book['embedded_bitmaps']:>7} | {book['vector_paths']:>7} | "
            f"{book['full_page_scans']:>7} | {book['vision_calls']:>7} | {book['vision_cache_hits']:>7} | "
            f"{book['vision_failures']:>7} | {book['chunks']:>7}"
        )
    print(f"\nBatch manifest: {batch_path}")
    return 0 if not batch["failures"] else 2


if __name__ == "__main__":
    sys.exit(main())