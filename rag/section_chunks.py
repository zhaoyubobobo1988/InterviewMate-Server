"""Pack source ranges into section-local retrieval passages."""

import json
import os
import re
from dataclasses import dataclass
from itertools import groupby
from uuid import UUID, uuid5

from .chunking import ChunkLimitExceeded, MAX_ATOMIC_CHARS, MAX_CHUNK_CHARS
from .chunk_input_budget import fits
from .errors import InvalidDocument


def configured_overlap():
    return int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))


# A decimal point, a list number and a semicolon are not reliable sentence ends.
SENTENCE = re.compile(r"""[。！？!?]+[”’」』）)]*|(?<=[a-zA-Z])\.(?=\s|$)|\n+""")
MEASURE = re.compile(
    r"(?<![0-9A-Za-z_.])[+−-]?\d+(?:[.,]\d+)*(?:\s*[-–～±]\s*\d+(?:\.\d+)?)?"
    r"\s*(?:[a-zA-ZµμΩ°%℃℉]+(?:/[a-zA-Z]+)?|分钟|小时|毫秒|秒|伏特|千瓦|赫兹)(?![a-zA-Z])"
)
DEPENDENT = re.compile(
    r"^(?:否则|那么|则(?:会|应|需|可)|才能|方可|相应地|then\b|otherwise\b)", re.I
)
OPEN_CONDITION = re.compile(
    r"^(?:如果|若|当|假如|除非|仅当|if\b|when\b|unless\b)", re.I
)
TABLE_CONDITION = re.compile(
    r"(?:仅限|仅适用|仅当|测量条件|试验条件|适用范围|单位为|\bonly (?:when|for)\b|\btest conditions\b)",
    re.I,
)


@dataclass(frozen=True)
class Piece:
    block: dict
    start: int
    end: int

    @property
    def text(self):
        return self.block["content"][self.start : self.end]


def length(pieces):
    return sum(p.end - p.start for p in pieces) + max(0, len(pieces) - 1)


def text_pieces(block, target, overlap=0):
    text = block["content"]
    pos = 0
    if (
        block["content_type"] == "image"
        and block.get("image_literal_end")
        and len(text) > target
    ):
        boundary = block["image_literal_end"]
        start = 0
        for line in text[:boundary].splitlines(keepends=True):
            if pos > start and pos - start + len(line) > target:
                yield Piece(block, start, pos)
                start = pos
            pos += len(line)
        if pos > start:
            yield Piece(block, start, pos)
        yield Piece(block, boundary, len(text))
        return
    if block["content_type"] not in {"text", "step"}:
        yield Piece(block, 0, len(text))
        return
    # Protect the whole measurement on a hard fallback, including its internal space.
    measures = [m.span() for m in MEASURE.finditer(text)] if len(text) > target else []
    budget = target
    while len(text) - pos > budget:
        limit = pos + budget
        ends = [m.end() for m in SENTENCE.finditer(text, pos) if m.end() <= limit]
        if ends:
            cut = ends[-1]
        else:
            gaps = list(re.finditer(r"[,，；;、]\s*|\s+", text[pos:limit]))
            cut = (
                pos + gaps[-1].end()
                if gaps and gaps[-1].end() >= budget // 2
                else limit
            )
        for a, z in measures:
            if a < cut < z:
                cut = a if a > pos else z
                break
        piece = Piece(block, pos, cut)
        yield piece
        pos = cut
        tail = suffix([piece], overlap, tuple(block["section_path"])) if overlap else []
        budget = max(1, target - length(tail) - bool(tail))
    if pos < len(text):
        yield Piece(block, pos, len(text))


def units(blocks, target, overlap):
    """Keep a small table together. Larger tables already carry row labels/notes."""
    pending = []
    for table, segment in groupby(blocks, lambda b: b.get("table_id")):
        if table is not None:
            if pending:
                yield pending
                pending = []
            rows = [Piece(b, 0, len(b["content"])) for b in segment]
            if length(rows) <= target:
                yield rows
            else:
                for row in rows:
                    yield [row]
            continue
        for b in segment:
            for p in text_pieces(b, target, overlap):
                if pending and not b.get("joins_previous"):
                    yield pending
                    pending = []
                pending.append(p)
    if pending:
        yield pending


def suffix(pieces, budget, section):
    """Only take a contiguous semantic suffix from the previous *new* material."""
    chosen = []
    for p in reversed(pieces):
        b = p.block
        if (
            b["section_path"] != list(section)
            or b["content_type"] not in {"text", "step", "image"}
            or b.get("joins_previous")
        ):
            break
        if b["content_type"] == "image" and (p.start or p.end != len(b["content"])):
            break
        room = budget - length(chosen) - bool(chosen)
        if room <= 0:
            break
        raw = b["content"]
        if p.end < len(raw) and not any(
            m.end() == p.end for m in SENTENCE.finditer(raw)
        ):
            break
        # An image/step is indivisible. For prose, start only at a true sentence boundary.
        starts = (
            [0]
            if b["content_type"] != "text"
            else [0, *(m.end() for m in SENTENCE.finditer(raw))]
        )
        starts = [a for a in starts if p.start <= a < p.end and p.end - a <= room]
        if not starts:
            break
        start = min(starts)
        tail = raw[start : p.end].strip()
        if (
            not tail
            or DEPENDENT.match(tail)
            or tail.endswith(("：", ":", "，", ",", "；", ";"))
        ):
            break
        if OPEN_CONDITION.match(tail) and not re.search(r"[，,].+|则.+|时.+", tail):
            break
        chosen.insert(0, Piece(b, start, p.end))
        if start != p.start:
            break
    return chosen


def make_chunk(new, repeated, table_context, section, index, reason):
    pieces = repeated + table_context + new
    first = new[0].block
    spans, offset, pages = [], 0, []
    for i, p in enumerate(pieces):
        b = p.block
        span = {
            k: b[k]
            for k in (
                "block_id",
                "document_id",
                "revision_id",
                "content_type",
                "locator",
                "source_asset_id",
            )
        }
        span.update(
            start=p.start,
            end=p.end,
            chunk_start=offset,
            chunk_end=offset + p.end - p.start,
            role=(
                "overlap"
                if i < len(repeated)
                else "table_context"
                if i < len(repeated) + len(table_context)
                else "new"
            ),
        )
        for k in ("related_sources", "cell_spans"):
            if b.get(k):
                span[k] = b[k]
        for source in (span, *span.get("related_sources", ())):
            page = source["locator"].get("pdf_page_number")
            if page is not None:
                pages.append(page)
        spans.append(span)
        offset = span["chunk_end"] + 1
    identity = [(s["block_id"], s["start"], s["end"]) for s in spans]
    cid = uuid5(UUID(first["revision_id"]), json.dumps(identity))
    content = "\n".join(p.text for p in pieces)
    if len(content) > MAX_ATOMIC_CHARS:
        raise InvalidDocument("indivisible_block_exceeds_embedding_input")
    return dict(
        chunk_id=str(cid),
        document_id=first["document_id"],
        revision_id=first["revision_id"],
        chunk_index=index,
        content=content,
        section_path=list(section),
        section_instance=new[-1].block.get("section_instance"),
        section_title=section[-1] if section else "正文",
        page_start=min(pages, default=None),
        page_end=max(pages, default=None),
        content_types=list(dict.fromkeys(s["content_type"] for s in spans)),
        source_block_ids=list(dict.fromkeys(s["block_id"] for s in spans)),
        source_spans=spans,
        overlap_length=length(repeated),
        overlap_reason=reason,
        table_context_chars=length(table_context),
        overlap_source_spans=[
            {k: s[k] for k in ("block_id", "start", "end", "chunk_start", "chunk_end")}
            for s in spans[: len(repeated)]
        ],
    )


def make_chunks(
    blocks, target=MAX_CHUNK_CHARS, limit=None, *, overlap=None, audit=None
):
    if overlap is None:
        overlap = min(configured_overlap(), target - 1)
    if not 0 < target <= MAX_ATOMIC_CHARS or not 0 <= overlap < target:
        raise ValueError("require 0 <= overlap < target <= input character limit")
    chunks, ancestors = [], []

    def record_titles(titles):
        if audit is not None:
            for piece in titles:
                audit.append(
                    dict(
                        reason="heading_metadata_only",
                        block_id=piece.block["block_id"],
                        locator=piece.block["locator"],
                        text=piece.text,
                    )
                )

    def append(new, repeated, table_context, path, reason):
        if all(p.block["content_type"] == "heading" for p in new):
            record_titles(new)
            return
        chunks.append(
            make_chunk(new, repeated, table_context, path, len(chunks), reason)
        )
        if limit is not None and len(chunks) > limit:
            raise ChunkLimitExceeded(limit, len(chunks))

    for (doc, rev, path, instance), group in groupby(
        blocks,
        lambda b: (
            b["document_id"],
            b["revision_id"],
            tuple(b["section_path"]),
            b.get("section_instance"),
        ),
    ):
        title = path[-1] if path else "正文"
        inherited = []
        for p in ancestors:
            parent = p.block
            if (
                parent["document_id"] == doc
                and parent["revision_id"] == rev
                and len(parent["section_path"]) < len(path)
                and tuple(parent["section_path"]) == path[: len(parent["section_path"])]
            ):
                inherited.append(p)
            else:
                record_titles([p])
        ancestors = []
        blocks_here = list(group)
        if all(b["content_type"] == "heading" for b in blocks_here):
            ancestors = inherited + [
                Piece(b, 0, len(b["content"])) for b in blocks_here
            ]
            continue
        qualifiers = {}
        for before, after in zip(blocks_here, blocks_here[1:]):
            if (
                after.get("table_id")
                and before["content_type"] == "text"
                and TABLE_CONDITION.search(before["content"])
                and len(before["content"]) <= target
            ):
                qualifiers[after["table_id"]] = Piece(before, 0, len(before["content"]))
        new, repeated, table_context, reason = inherited, [], [], "section_start"
        section_overlap = overlap if path else 0
        for unit in units_for_model(
            blocks_here, target, title, section_overlap, qualifiers
        ):
            packed = repeated + table_context + new + unit
            if new and (
                length(packed) > target
                or not fits(title, "\n".join(p.text for p in packed))
            ):
                append(new, repeated, table_context, path, reason)
                qualifier = qualifiers.get(unit[0].block.get("table_id"))
                table_context = [qualifier] if qualifier else []
                room = min(section_overlap, target - length(unit) - 1)
                repeated = (
                    suffix(new, room, path) if room > 0 and not table_context else []
                )
                if table_context and not fits(
                    title, "\n".join(p.text for p in table_context + unit)
                ):
                    raise InvalidDocument("table_with_condition_exceeds_model_input")
                while repeated and not fits(
                    title, "\n".join(p.text for p in repeated + unit)
                ):
                    repeated.pop(0)
                reason = (
                    "table_condition"
                    if table_context
                    else "semantic_suffix"
                    if repeated
                    else "disabled"
                    if not overlap
                    else "unresolved_section"
                    if not path
                    else "new_unit_uses_budget"
                    if room <= 0
                    else "no_complete_suffix_fits"
                )
                new = []
            new.extend(unit)
        if new:
            append(new, repeated, table_context, path, reason)
    record_titles(ancestors)
    return chunks


def units_for_model(blocks, target, title, overlap, qualifiers):
    for unit in units(blocks, target, overlap):
        q = qualifiers.get(unit[0].block.get("table_id"))
        context = [q] if q else []
        if fits(title, "\n".join(p.text for p in context + unit)) and not (
            q and len(unit) > 1 and length(context + unit) > target
        ):
            yield unit
            continue
        # A table that fits the character budget can still exceed the token budget.
        if len(unit) > 1 and all(p.block["content_type"] == "table_row" for p in unit):
            for row in unit:
                if not fits(title, row.text):
                    raise InvalidDocument("indivisible_block_exceeds_model_input")
                yield [row]
            continue
        if len(unit) != 1 or unit[0].block["content_type"] not in {"text", "step"}:
            raise InvalidDocument("indivisible_block_exceeds_model_input")
        p = unit[0]
        # Reduce the ordinary prose budget only when its actual tokens require it.
        budget = len(p.text) // 2
        while budget:
            smaller = list(text_pieces({**p.block, "content": p.text}, budget))
            if all(fits(title, v.text) for v in smaller):
                for v in smaller:
                    yield [Piece(p.block, p.start + v.start, p.start + v.end)]
                break
            budget //= 2
        else:
            raise InvalidDocument("indivisible_block_exceeds_model_input")
