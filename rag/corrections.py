"""External, reviewable corrections for already-parsed manual pages.

The generic parser never contains a brand or filename branch.  A reviewed
overlay is keyed by the source PDF SHA-256 and physical page number; it carries
an explicit review note and literal replacements.  Applying an overlay keeps
the raw page text alongside the corrected text, so the original model response
remains auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


class CorrectionError(Exception):
    """A reviewed replacement no longer matches the parsed page."""


@dataclass(frozen=True)
class PageCorrection:
    source_sha256: str
    page: int
    note: str
    replacements: tuple[tuple[str, str], ...]
    reviewed_at: str

    def apply(self, ingest: str, export: str):
        raw_ingest, raw_export = ingest, export
        work_ingest, work_export = ingest, export
        for find, replace in self.replacements:
            found = work_ingest.count(find) + work_export.count(find)
            if not found:
                raise CorrectionError(
                    f"reviewed text not found for page {self.page}: {find[:60]}"
                )
            work_ingest = work_ingest.replace(find, replace)
            work_export = work_export.replace(find, replace)
        ingest_out = f"【对照原图校订】{self.note}\n\n{work_ingest}"
        marker = (
            "> **对照原图校订**\n>\n"
            f"> {self.note}\n>\n"
            "> _原始视觉响应保留在页 JSON 的 raw 字段与视觉缓存中；本次未重新调用模型。_\n"
        )
        if work_export.startswith("## "):
            first_newline = work_export.find("\n")
            heading = work_export[:first_newline] if first_newline >= 0 else work_export
            body = work_export[first_newline + 1:].lstrip("\n") if first_newline >= 0 else ""
            export_out = f"{heading}\n\n{marker}\n{body}"
        else:
            export_out = f"{marker}\n{work_export}"
        return ingest_out, export_out, raw_ingest, raw_export


def load_corrections(path: str | Path | None) -> dict[str, dict[int, PageCorrection]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result: dict[str, dict[int, PageCorrection]] = {}
    for source_sha, book in (payload.get("books") or {}).items():
        if len(source_sha) != 64:
            raise CorrectionError(f"invalid source sha256 in corrections: {source_sha!r}")
        pages = {}
        for page_text, entry in (book.get("pages") or {}).items():
            replacements = tuple(
                (str(item["find"]), str(item["replace"]))
                for item in entry.get("replacements", [])
            )
            pages[int(page_text)] = PageCorrection(
                source_sha256=source_sha,
                page=int(page_text),
                note=str(entry.get("note") or "对照原图校订"),
                replacements=replacements,
                reviewed_at=str(payload.get("reviewed_at") or ""),
            )
        result[source_sha.lower()] = pages
    return result


def correction_for(corrections, source_sha256: str, page: int):
    return (corrections.get(source_sha256.lower()) or {}).get(page)
