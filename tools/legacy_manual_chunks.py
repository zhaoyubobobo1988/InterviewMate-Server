"""Frozen 700-character cutter used for the 926-chunk manual baseline."""

import json
import re
from uuid import UUID, uuid5


def make_chunks(blocks, target=700, limit=None):
    from rag.chunking import ChunkLimitExceeded

    if target < 1:
        raise ValueError("chunk target must be positive")
    result, spans, parts = [], [], []
    size = 0
    group = None

    def flush():
        nonlocal size
        if not spans:
            return
        text = "\n".join(parts)
        first = spans[0]
        identity = [(s["block_id"], s["start"], s["end"]) for s in spans]
        cid = uuid5(UUID(first["revision_id"]), json.dumps(identity))
        pages = [
            s["locator"]["pdf_page_number"]
            for s in spans
            if s["locator"].get("pdf_page_number") is not None
        ]
        pages.extend(
            ref["locator"]["pdf_page_number"]
            for s in spans
            for ref in s.get("related_sources", ())
            if ref["locator"].get("pdf_page_number") is not None
        )
        result.append(
            dict(
                chunk_id=str(cid),
                document_id=first["document_id"],
                revision_id=first["revision_id"],
                chunk_index=len(result),
                content=text,
                section_path=list(group[0]),
                section_title=group[0][-1] if group[0] else "正文",
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                content_types=list(dict.fromkeys(s["content_type"] for s in spans)),
                source_block_ids=list(dict.fromkeys(s["block_id"] for s in spans)),
                source_spans=spans.copy(),
            )
        )
        if limit is not None and len(result) > limit:
            raise ChunkLimitExceeded(limit, len(result))
        spans.clear()
        parts.clear()
        size = 0

    for block in blocks:
        current = (tuple(block["section_path"]), block.get("table_id"))
        if current != group:
            flush()
            group = current
        text = block["content"]
        indivisible = block["content_type"] in {"table_row", "code", "heading"}
        pos = 0
        while pos < len(text):
            remaining = len(text) - pos
            if size and size + 1 + remaining > target:
                flush()
            end = len(text)
            if not indivisible and remaining > target:
                cut = text[pos : pos + target]
                stops = list(re.finditer(r"[\n。！？；;.!?]\s*|\s+", cut))
                end = pos + (
                    stops[-1].end()
                    if stops and stops[-1].end() >= target // 2
                    else target
                )
            offset = size + bool(parts)
            spans.append(
                dict(
                    block_id=block["block_id"],
                    document_id=block["document_id"],
                    revision_id=block["revision_id"],
                    content_type=block["content_type"],
                    start=pos,
                    end=end,
                    chunk_start=offset,
                    chunk_end=offset + end - pos,
                    locator=block["locator"],
                    source_asset_id=block.get("source_asset_id"),
                )
            )
            if block.get("related_sources"):
                spans[-1]["related_sources"] = block["related_sources"]
            if block.get("cell_spans"):
                spans[-1]["cell_spans"] = block["cell_spans"]
            parts.append(text[pos:end])
            size = offset + end - pos
            pos = end
    flush()
    return result
