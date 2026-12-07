"""Reconstruct one benchmark document from immutable PDF, blocks and a D export."""

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from pathlib import Path

import pymupdf


def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line
    ]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def audit_spans(doc, blocks, chunks):
    """Require complete one-time primary coverage. References may point at it many times."""
    by_id = {b["block_id"]: b for b in blocks}
    if len(by_id) != len(blocks) or [b["block_index"] for b in blocks] != sorted(
        {b["block_index"] for b in blocks}
    ):
        raise ValueError("Duplicate or out-of-order source blocks")
    refs = defaultdict(list)
    stats = defaultdict(Counter)
    seen = set()
    for item in [*blocks, *chunks]:
        if any(item[k] != doc[k] for k in ("document_id", "revision_id")):
            raise ValueError("Mismatched document revision")
    for chunk in chunks:
        cid, text = chunk["chunk_id"], chunk["content"]
        if cid in seen:
            raise ValueError(f"Duplicate chunk {cid}")
        seen.add(cid)
        prev = 0
        for s in chunk["source_spans"]:
            bid, role = s["block_id"], s["role"]
            start, end, left, right = (
                s[k] for k in ("start", "end", "chunk_start", "chunk_end")
            )
            raw = by_id[bid]["content"]
            if (
                role not in {"new", "overlap", "table_context"}
                or any(s[k] != doc[k] for k in ("document_id", "revision_id"))
                or not 0 <= start < end <= len(raw)
                or not prev <= left < right <= len(text)
                or text[prev:left].strip()
                or text[left:right] != raw[start:end]
            ):
                raise ValueError(f"Unattributed or different text in {cid} / {bid}")
            refs[bid].append(
                dict(
                    chunk_id=cid,
                    chunk_index=chunk["chunk_index"],
                    role=role,
                    start=start,
                    end=end,
                    chunk_start=left,
                    chunk_end=right,
                )
            )
            stats[role].update(spans=1, characters=end - start)
            prev = right
        if text[prev:].strip():
            raise ValueError(f"Unattributed suffix in {cid}")
    for bid, b in by_id.items():
        cursor = 0
        for start, end in sorted(
            (s["start"], s["end"]) for s in refs[bid] if s["role"] == "new"
        ):
            if start != cursor:
                raise ValueError(f"Gap or duplicate primary coverage at {bid}:{cursor}")
            cursor = end
        if cursor != len(b["content"]):
            raise ValueError(f"Missing source text at {bid}:{cursor}")
    return refs, dict(stats)


def pdf_lines(pdf, pages):
    outlines = defaultdict(list)
    for level, title, page, *_ in pdf.get_toc():
        outlines[page, key(title)].append(level)
    lines = defaultdict(list)
    for page_num in sorted(pages):
        page = pdf[page_num - 1]
        for block in page.get_text(
            "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        )["blocks"]:
            for line in block.get("lines", []):
                ss = [s for s in line["spans"] if s["text"].strip()]
                if not ss:
                    continue
                raw = "".join(s["text"] for s in line["spans"]).strip()
                major = max(ss, key=lambda s: len(s["text"].strip()))
                bbox = [
                    round(v / (page.rect.width if i % 2 == 0 else page.rect.height), 6)
                    for i, v in enumerate(line["bbox"])
                ]
                lines[page_num].append(
                    dict(
                        text=raw,
                        norm=key(raw),
                        bbox=bbox,
                        size=round(major["size"], 1),
                        color=major["color"],
                        font=major["font"],
                        outline=outlines.get((page_num, key(raw)), []),
                    )
                )
    return lines


def colored(rgb):
    channels = [rgb >> 16, (rgb >> 8) & 255, rgb & 255]
    return max(channels) - min(channels) > 28


def near(block, line):
    box, other = block["bbox"], line["bbox"]
    mid = (other[1] + other[3]) / 2
    return max(box[1] - mid, mid - box[3], 0)


def source_match(b, line):
    """Only a heading at a real line boundary or a PDF-confirmed inline heading prefix."""
    if b["content_type"] == "table_row" or near(b, line) > 0.025 or not line["norm"]:
        return None
    for match in re.finditer(r"[^\n]+", b["content"]):
        raw = match.group()
        normalized = key(raw)
        if not normalized.startswith(line["norm"]):
            continue
        if normalized == line["norm"]:
            return match.start(), match.end()
        # Recover headings joined to a paragraph by the parser; punctuation still belongs to the source.
        if near(b, line) > 0.009:
            continue
        size = 0
        for idx, char in enumerate(raw):
            size += len(key(char))
            if size == len(line["norm"]):
                end = idx + 1
                while (
                    end < len(raw)
                    and raw[end] in "。？?：:）)"
                    and raw[end] in line["text"][-2:]
                ):
                    end += 1
                return match.start(), match.start() + end
    return None


def printed_contents(lines, audit):
    toc_pages = {a["locator"]["pdf_page_number"] for a in audit if a["reason"] == "toc"}
    entries = []
    body_lines = {
        line["norm"] for p, ls in lines.items() if p not in toc_pages for line in ls
    }
    for page in sorted(toc_pages):
        for i, line in enumerate(lines[page]):
            m = re.match(r"^(.*?)\s*(?:[.．…]\s*){3,}(\d+)\s*$", line["text"])
            if m and key(m[1]):
                title = m[1].strip()
                if i:
                    prev = lines[page][i - 1]
                    joined = prev["text"] + title
                    if (
                        prev["size"] == line["size"]
                        and abs(prev["bbox"][0] - line["bbox"][0]) < 0.008
                        and key(joined) in body_lines
                    ):
                        title = joined
                entries.append((title, m[2], line["size"], page))
    sizes = sorted({s for _, _, s, _ in entries}, reverse=True)
    return [(t, p, sizes.index(s) + 1, toc) for t, p, s, toc in entries]


def section_events(blocks, lines, toc, folios):
    page_blocks = defaultdict(list)
    for b in blocks:
        page_blocks[b["pdf_page_number"]].append(b)
    # Infer the document's heading ink and size tiers from corroborated visual headings.
    ink, sizes = Counter(), defaultdict(Counter)
    for p, group in page_blocks.items():
        heading_keys = {
            key(b["content"]) for b in group if b["content_type"] == "heading"
        }
        for line in lines[p]:
            if (
                colored(line["color"])
                and (line["outline"] or line["norm"] in heading_keys)
                and line["size"] >= 12
            ):
                ink[line["color"]] += 1
                sizes[line["color"]][line["size"]] += 1
    accent = ink.most_common(1)[0][0] if ink else None
    tiers = sorted(
        (size for size, n in sizes[accent].most_common(3) if n >= 2), reverse=True
    )
    if not tiers:
        raise ValueError(
            "No corroborated heading tiers in this PDF; manual layout profile required"
        )
    events = defaultdict(list)
    review = []
    toc_levels = {(key(t), p): level for t, p, level, _ in toc}
    for p, group in page_blocks.items():
        for line in lines[p]:
            is_accent = line["color"] == accent and line["size"] >= min(tiers) - 0.15
            if not line["norm"] or not (
                is_accent or line["outline"] or line["size"] >= min(tiers)
            ):
                continue
            hits = []
            for b in group:
                loc = source_match(b, line)
                if loc:
                    hits.append(
                        (
                            near(b, line),
                            abs(b["bbox"][1] - line["bbox"][1]),
                            b["block_index"],
                            *loc,
                        )
                    )
            if not hits:
                if is_accent:
                    review.append(
                        dict(
                            reason="pdf_heading_without_block_match",
                            page=p,
                            text=line["text"],
                            bbox=line["bbox"],
                        )
                    )
                continue
            _, _, idx, start, end = min(hits)
            b = next(x for x in group if x["block_index"] == idx)
            kind = None
            if is_accent:
                level = 1 + min(
                    range(len(tiers)), key=lambda i: abs(tiers[i] - line["size"])
                )
                kind = "pdf_heading"
                printed_level = toc_levels.get((line["norm"], folios.get(p)))
                if printed_level:
                    level = printed_level
                elif (
                    folios
                    and p > max(folios)
                    and len(tiers) > 1
                    and line["size"] >= tiers[1]
                ):
                    level = 1
            elif (
                b["content_type"] == "heading"
                and line["size"] >= min(tiers)
                and not colored(line["color"])
            ):
                kind, level = "front_or_neutral_heading", 1
            elif line["outline"] and re.match(r"^\s*路径\s*[:：]", line["text"]):
                kind, level = "navigation", None
            elif (
                line["outline"]
                and (
                    b["content_type"] == "heading"
                    or (
                        b["content_type"] == "text"
                        and start == 0
                        and end == len(b["content"])
                        and len(line["norm"]) <= 48
                        and not re.match(r"^[•–\-*\d]", line["text"])
                        and (
                            "bold" in line["font"].lower()
                            or "hei" in line["font"].lower()
                        )
                    )
                )
                and (
                    line["color"] != 0
                    or "bold" in line["font"].lower()
                    or "hei" in line["font"].lower()
                )
                and "courier" not in line["font"].lower()
            ):
                level = toc_levels.get((line["norm"], folios.get(p)))
                kind = "toc_heading" if level else "subheading"
            if kind:
                e = dict(
                    start=start,
                    end=end,
                    kind=kind,
                    level=level,
                    pdf_text=line["text"],
                    pdf_bbox=line["bbox"],
                    pdf_font_size=line["size"],
                    bookmark_levels=line["outline"],
                    printed_toc_level=toc_levels.get((line["norm"], folios.get(p))),
                )
                if not any(v["start"] < end and start < v["end"] for v in events[idx]):
                    events[idx].append(e)
    for b in blocks:
        idx = b["block_index"]
        if b["content_type"] == "heading" and not events.get(idx):
            review.append(
                dict(
                    reason="inherited_heading_rendered_as_text",
                    page=b["pdf_page_number"],
                    block_id=b["block_id"],
                    text=b["content"],
                )
            )
        events[idx].sort(key=lambda v: v["start"])
    located = {
        (key(e["pdf_text"]), folios.get(b["pdf_page_number"]), e["level"])
        for b in blocks
        for e in events[b["block_index"]]
        if e["kind"] != "navigation"
    }
    missing = [
        dict(text=t, printed_page_number=p, expected_level=lev, toc_page=pg)
        for t, p, lev, pg in toc
        if (key(t), p, lev) not in located
    ]
    return (
        events,
        review,
        {
            "heading_ink_rgb": accent,
            "heading_tiers_pt": tiers,
            "printed_toc_entries": len(toc),
            "unmatched_toc_entries": missing,
        },
    )


class Writer:
    def __init__(self):
        self.parts = []
        self.offset = 0
        self.line = 1
        self.records = []

    def add(self, text):
        self.parts.append(text)
        self.offset += len(text)
        self.line += text.count("\n")

    def source(self, b, left, right, emitted, transform, record):
        if left == right:
            return
        begin, line = self.offset, self.line
        self.add(emitted)
        record["pieces"].append(
            dict(
                start=left,
                end=right,
                md_start=begin,
                md_end=self.offset,
                line_start=line,
                line_end=self.line - int(emitted.endswith("\n")),
                transform=transform,
                section_path=record["section_path"],
            )
        )

    def literal(self, b, start, end, record, table=False):
        # Escape only syntax that would hide literal evidence in rendered Markdown/HTML.
        pattern = r"[&<>]|\n" if table else r"<(?=[A-Za-z/!])|(?m:^[#>]\s)|(?m:^\x60+$)"
        pos = start
        for match in re.finditer(pattern, b["content"][start:end]):
            left, right = start + match.start(), start + match.end()
            self.source(b, pos, left, b["content"][pos:left], "literal", record)
            raw = match.group()
            if table:
                rendered = "<br>" if raw == "\n" else html.escape(raw, quote=False)
            else:
                rendered = (
                    html.escape(raw, quote=False) if raw.startswith("<") else "\\" + raw
                )
            self.source(b, left, right, rendered, "escaped_literal", record)
            pos = right
        self.source(b, pos, end, b["content"][pos:end], "literal", record)


def table_row(writer, b, record, mode, is_header, reviews):
    """Use source row labels verbatim. Translate only structural delimiters into cell boundaries."""
    raw, cells = b["content"], b["cells"]
    pieces = list(re.finditer(" ｜ ", raw))
    # Some source rows omit empty cells. cell_spans map displayed values to their original column.
    spans = b["cell_spans"]
    bounds = [0, *(m.end() for m in pieces)]
    ends = [*(m.start() for m in pieces), len(raw)]
    cols = {c["col"]: c for c in cells}
    tag = "th" if is_header else "td"

    def opening(i):
        cell = cells[i] if len(bounds) == len(cells) else None
        if not cell:
            span = next(
                (
                    s
                    for s in spans
                    if bounds[i] <= s["start"] < max(ends[i], bounds[i] + 1)
                ),
                None,
            )
            cell = cols.get(span["col"]) if span else None
        # Blocks expand vertical merges into each logical row. Do not span those rows a second time.
        attrs = f' colspan="{cell["colspan"]}"' if cell and cell["colspan"] > 1 else ""
        return f"<{tag}{attrs}>"

    writer.add("| " if mode == "markdown" else "<tr>" + opening(0))
    for i, (start, end) in enumerate(zip(bounds, ends)):
        cursor = start
        for note in reviews:
            if start <= note["start"] < end:
                writer.literal(b, cursor, note["start"], record, table=True)
                writer.source(
                    b,
                    note["start"],
                    note["end"],
                    "〔原表待核验〕",
                    "review_only",
                    record,
                )
                record["pieces"][-1]["review"] = note
                cursor = note["end"]
        writer.literal(b, cursor, end, record, table=True)
        if i < len(pieces):
            m = pieces[i]
            token = " | " if mode == "markdown" else f"</{tag}>" + opening(i + 1)
            writer.source(b, m.start(), m.end(), token, "cell_boundary", record)
    writer.add(" |\n" if mode == "markdown" else f"</{tag}></tr>\n")
    if mode == "markdown" and is_header:
        writer.add("| " + " | ".join("---" for _ in bounds) + " |\n")


def table_layouts(blocks, lines):
    layouts = {}
    for _, group in groupby(blocks, key=lambda b: b.get("table_id")):
        rows = list(group)
        head = rows[0]
        if not head.get("table_id"):
            continue
        tv = head["bbox"]
        top = [
            line
            for line in lines[head["pdf_page_number"]]
            if tv[0] - 0.01 <= line["bbox"][0] < tv[2]
            and tv[1] - 0.006 <= line["bbox"][1] < tv[1] + 0.028
            and ("bold" in line["font"].lower() or "hei" in line["font"].lower())
        ]
        source_labels = {key(c["text"]) for c in head["cells"] if key(c["text"])}
        visual_header = len(source_labels) >= 2 and source_labels <= {
            line["norm"] for line in top
        }
        header = bool(head["header_row"] or visual_header)
        regular = all(
            len(r["cells"]) == len(head["cells"])
            and "|" not in r["content"]
            and all(c["rowspan"] == c["colspan"] == 1 for c in r["cells"])
            and (r is head or not r["header_row"])
            for r in rows
        )
        for i, r in enumerate(rows):
            layouts[r["block_id"]] = (
                "markdown" if header and regular else "html",
                bool((i == 0 and header) or r["header_row"]),
                "pdf_header_typography"
                if visual_header and not head["header_row"]
                else "source_grid",
            )
    return layouts


def review_spans(review, doc, blocks):
    """An optional, revision-bound human review can quarantine a precise existing assertion."""
    by_id = {b["block_id"]: b for b in blocks}
    ranges = defaultdict(list)
    if review is None:
        return ranges
    if (
        review["document_hash"] != doc["document_hash"]
        or review["revision_id"] != doc["revision_id"]
    ):
        raise ValueError("Editorial review addresses a different source revision")
    for item in review["claims"]:
        b = by_id[item["block_id"]]
        quote = item["quote"]
        prefix = item.get("after", "")
        context = prefix + quote
        if b["content_type"] not in ("image", "table_row"):
            raise ValueError("Unsupported source review type")
        pos = b["content"].find(context, b.get("image_literal_end", 0))
        start = pos + len(prefix)
        if not quote or pos < 0 or b["content"].find(context, pos + 1) >= 0:
            raise ValueError(
                f"Review excerpt is not unique in its source block: {quote}"
            )
        if b["content_type"] == "table_row" and not any(
            s["start"] <= start and start + len(quote) <= s["end"]
            for s in b["cell_spans"]
        ):
            raise ValueError("Table review must address an original cell")
        for corroboration in item["evidence_block_ids"]:
            if by_id[corroboration]["pdf_page_number"] != b["pdf_page_number"]:
                raise ValueError("Image review references an unexpected PDF page")
        ranges[b["block_id"]].append(dict(**item, start=start, end=start + len(quote)))
    for items in ranges.values():
        items.sort(key=lambda item: item["start"])
        if any(left["end"] > right["start"] for left, right in zip(items, items[1:])):
            raise ValueError("Overlapping editorial review intervals")
    return ranges


def link_table_contexts(chunks, records):
    """Bind a D prefix to the opening run of new rows, corroborated by the source preface."""

    def table_scope(record):
        table = record.get("table")
        if table is not None:
            return (
                table["table_id"],
                table["navigation_block_id"],
                record["section_path"],
                table["preceding_block_ids"],
            )

    by_id = {r["block_id"]: r for r in records}
    # The producer selects the text block immediately before a table in its source section.
    source_tables = {}
    for preface, row in pairwise(records):
        table = row.get("table")
        bid = preface["block_id"]
        if (
            table
            and preface["source_type"] == "text"
            and preface["section_path"] == row["section_path"]
            and table["navigation_block_id"] != bid
            and table["preceding_block_ids"][-1:] == [bid]
        ):
            source_tables[bid] = row

    for chunk in chunks:
        spans = chunk["source_spans"]
        context = [s for s in spans if s["role"] == "table_context"]
        if not context:
            continue
        added = [s for s in spans if s["role"] == "new"]
        first = by_id[added[0]["block_id"]] if added else {}
        target = table_scope(first)
        for span in context:
            bid = span["block_id"]
            original = source_tables.get(bid, {})
            if len(context) != 1:
                detail = "multiple_inherited_conditions"
            elif not target or span["chunk_end"] > added[0]["chunk_start"]:
                detail = "prefix_not_followed_by_a_new_table_row"
            elif table_scope(original) != target:
                detail = "original_table_or_preface_scope_disagrees"
            else:
                # Later units can add more tables to this same chunk. They did not inherit the prefix.
                for new in added:
                    row = by_id[new["block_id"]]
                    if table_scope(row) != target:
                        break
                    row["table"]["d_qualifier_block_ids"] = [bid]
                continue
            by_id[bid].setdefault("table_context_review", []).append(
                dict(
                    reason="table_context_unresolved",
                    detail=detail,
                    block_id=bid,
                    page=by_id[bid]["pdf_page_number"],
                    chunk_id=chunk["chunk_id"],
                    source_table_id=original.get("table", {}).get("table_id"),
                    first_new_block_id=first.get("block_id"),
                    first_new_table_id=first.get("table", {}).get("table_id"),
                )
            )


def render(doc, blocks, chunks, refs, events, assets, layouts, folios, reviews):
    writer = Writer()
    stack, base_level, route, last_table, table_lead = [], 0, None, None, []
    last_mode = None
    recent = []
    for b in blocks:
        idx, raw, bid = b["block_index"], b["content"], b["block_id"]
        table = b.get("table_id")
        if last_table and last_table != table:
            writer.add("</table>\n\n" if last_mode == "html" else "\n")
            recent = []

        def path():
            return [name for _, name in stack]

        r = dict(
            document_id=doc["document_id"],
            revision_id=doc["revision_id"],
            document_hash=doc["document_hash"],
            block_index=idx,
            block_id=bid,
            source_type=b["content_type"],
            extraction_method=b["extraction_method"],
            locator={
                **b["locator"],
                "printed_page_number": folios.get(b["pdf_page_number"]),
            },
            pdf_page_number=b["pdf_page_number"],
            printed_page_number=folios.get(b["pdf_page_number"]),
            upstream_printed_page_number=b["printed_page_number"],
            bbox=b["bbox"],
            source_asset_id=b["source_asset_id"],
            original_section_path=b["section_path"],
            chunk_refs=refs[bid],
            section_path=path(),
            decisions=[],
            pieces=[],
        )
        if r["source_asset_id"]:
            r["source_asset_path"] = assets[r["source_asset_id"]]["path"]
        if table:
            mode, header, header_basis = layouts[bid]
            if last_table != table:
                if mode == "html":
                    writer.add("<table>\n")
                table_lead = list(recent)
            r["table"] = {
                k: b[k]
                for k in (
                    "table_id",
                    "headers",
                    "header_row",
                    "cells",
                    "cell_spans",
                    "caption",
                    "footnotes",
                    "related_sources",
                    "table_image_id",
                )
                if k in b
            }
            r["table"].update(
                preceding_block_ids=table_lead,
                navigation_block_id=route,
                d_qualifier_block_ids=[],
                rendering=mode,
                rendered_header=header,
                header_basis=header_basis,
            )
            r["decisions"].append("structured_table_row_in_source_order")
            table_row(writer, b, r, mode, header, reviews.get(bid, []))
            last_mode = mode
        else:
            pos = 0

            def body(left, right):
                if right <= left:
                    return
                if b["content_type"] == "image" and "image_literal_end" in b:
                    boundary = min(right, max(left, b["image_literal_end"]))
                    if left < boundary:
                        writer.literal(b, left, boundary, r)
                    if boundary < right:
                        writer.add("\n\n**图像解读**\n\n")
                        cursor = boundary
                        for note in reviews.get(bid, []):
                            if boundary <= note["start"] < right:
                                writer.literal(b, cursor, note["start"], r)
                                writer.source(
                                    b, note["start"], note["end"], "", "review_only", r
                                )
                                r["pieces"][-1]["review"] = note
                                cursor = note["end"]
                        writer.literal(b, cursor, right, r)
                else:
                    writer.literal(b, left, right, r)

            for e in events[idx]:
                body(pos, e["start"])
                title = raw[e["start"] : e["end"]]
                if e["start"]:
                    writer.add("\n\n")
                if e["kind"] == "navigation":
                    route, recent = bid, []
                    writer.add("**")
                    writer.literal(b, e["start"], e["end"], r)
                    writer.add("**")
                else:
                    level = (
                        e["level"] if e["level"] is not None else min(6, base_level + 1)
                    )
                    if e["kind"] != "subheading":
                        base_level = level
                    stack = [(n, name) for n, name in stack if n < level]
                    stack.append((level, title))
                    route, recent = None, []
                    r["section_path"] = path()
                    writer.add("#" * level + " ")
                    writer.literal(b, e["start"], e["end"], r)
                r["decisions"].append(
                    dict(
                        **e,
                        section_path=path(),
                        emitted_level=None if e["kind"] == "navigation" else level,
                    )
                )
                if e["end"] < len(raw):
                    writer.add("\n\n")
                pos = e["end"]
            body(pos, len(raw))
            writer.add("\n\n")
            recent.append(bid)
            if b["content_type"] == "image":
                r["image_literal_end"] = b.get("image_literal_end")
                r["image_context"] = {
                    "preceding_block_ids": list(recent[:-1]),
                    "asset_path": assets[b["source_asset_id"]]["path"],
                }
                r["decisions"].append(
                    "image_text_and_existing_interpretation_linked_to_asset"
                )
            if b["content_type"] == "heading" and not events[idx]:
                r["decisions"].append(
                    "retained_as_body_without_visual_heading_evidence"
                )
        r["section_path"] = path()
        if r["section_path"] != r["original_section_path"]:
            r["decisions"].append("section_from_pdf_reading_order")
        if not r["decisions"]:
            r["decisions"].append("source_order")
        writer.records.append(r)
        last_table = table
    if last_table and last_mode == "html":
        writer.add("</table>\n")
    link_table_contexts(chunks, writer.records)
    return "".join(writer.parts), writer.records


def verify(markdown, records, blocks):
    last = 0
    for b, r in zip(blocks, records, strict=True):
        end = 0
        for p in r["pieces"]:
            left, right = p["start"], p["end"]
            if left != end or p["md_start"] < last:
                raise ValueError(f"Gap, overlap or order violation in {b['block_id']}")
            raw = b["content"][left:right]
            out = markdown[p["md_start"] : p["md_end"]]
            if p["transform"] == "cell_boundary":
                ok = raw == " ｜ " and (
                    out == " | "
                    or re.fullmatch(r'</t[hd]><t[hd](?: colspan="\d+")*>', out)
                )
            elif p["transform"] == "escaped_literal":
                ok = (
                    html.unescape(out) == raw
                    or out == "\\" + raw
                    or (out == "<br>" and raw == "\n")
                )
            elif p["transform"] == "review_only":
                ok = (
                    out
                    == ("〔原表待核验〕" if b["content_type"] == "table_row" else "")
                    and raw == p["review"]["quote"]
                )
            else:
                ok = raw == out
            if not ok:
                raise ValueError(f"Source mapping mismatch in {b['block_id']}:{left}")
            end, last = right, p["md_end"]
        if end != len(b["content"]):
            raise ValueError(f"Incomplete output coverage in {b['block_id']}")


def add_pdf_text_anchors(pdf, blocks, records):
    """Optional corroboration. Unique whitespace-normalized matches only; never assign a best guess."""
    page_hashes = {}
    for page_num, group in groupby(
        zip(blocks, records), key=lambda pair: pair[0]["pdf_page_number"]
    ):
        text = pdf[page_num - 1].get_text("text", sort=False)
        page_hashes[page_num] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        origin = []
        flat = []
        for i, ch in enumerate(text):
            for char in unicodedata.normalize("NFKC", ch):
                if not char.isspace():
                    flat.append(char)
                    origin.append(i)
        flat = "".join(flat)
        for b, r in group:
            pdf_spans = []
            spans = [(0, len(b["content"]))]
            if b["content_type"] == "table_row":
                spans = [(s["start"], s["end"]) for s in b["cell_spans"]]
            elif b["content_type"] == "image":
                spans = [
                    (s.start(), s.end())
                    for s in re.finditer(
                        r"[^\n]+", b["content"][: b["image_literal_end"]]
                    )
                ]
            for a, z in spans:
                needle = "".join(
                    c
                    for ch in b["content"][a:z]
                    for c in unicodedata.normalize("NFKC", ch)
                    if not c.isspace()
                )
                pos = flat.find(needle)
                if needle and pos >= 0 and flat.find(needle, pos + 1) < 0:
                    pdf_spans.append(
                        dict(
                            start=a,
                            end=z,
                            pdf_text_start=origin[pos],
                            pdf_text_end=origin[pos + len(needle) - 1] + 1,
                        )
                    )
            r["unique_pdf_text_matches"] = pdf_spans
    return page_hashes


def link_inputs(input_dir, retrieval, blocks, records, assets):
    cursor = 0
    used = set()
    for b, r in zip(blocks, records, strict=True):
        left = retrieval.find(b["content"], cursor)
        if left < 0:
            r["retrieval_position"] = None
        else:
            cursor = left + len(b["content"])
            r["retrieval_position"] = dict(start=left, end=cursor)
        if b["source_asset_id"]:
            used.add(b["source_asset_id"])
        if "table" in r:
            t = r["table"]
            if t.get("table_image_id"):
                used.add(t["table_image_id"])
            used.update(
                s["source_asset_id"]
                for s in [*t["cell_spans"], *t["related_sources"]]
                if s.get("source_asset_id")
            )
    root = input_dir.resolve()
    manifest = {}
    for ident in sorted(used):
        item = assets[ident]
        source = (root / item["path"]).resolve()
        if not source.is_relative_to(root) or digest(source) != ident:
            raise ValueError(f"Source asset path or hash mismatch: {ident}")
        manifest[ident] = item["path"]
    return manifest


def build(input_dir, pdf_path, book_md, review_path=None):
    files = {
        n: input_dir / n
        for n in (
            "document.json",
            "blocks.jsonl",
            "chunks.jsonl",
            "retrieval.md",
            "audit.jsonl",
        )
    }
    files.update({"original.pdf": pdf_path, "book.md": book_md})
    if review_path:
        files["source-review.json"] = review_path
    hashes = {name: digest(path) for name, path in files.items()}
    doc = json.loads(files["document.json"].read_text(encoding="utf-8-sig"))
    if (
        hashes["original.pdf"] != doc["document_hash"]
        or hashes["book.md"] != doc["book_md_asset_id"]
    ):
        raise ValueError("PDF or book.md differs from the D revision")
    blocks, chunks = jsonl(files["blocks.jsonl"]), jsonl(files["chunks.jsonl"])
    refs, span_stats = audit_spans(doc, blocks, chunks)
    reviews = review_spans(
        json.loads(review_path.read_text(encoding="utf-8-sig"))
        if review_path
        else None,
        doc,
        blocks,
    )
    with pymupdf.open(pdf_path) as pdf:
        audit = jsonl(files["audit.jsonl"])
        pages = {b["pdf_page_number"] for b in blocks} | {
            a["locator"]["pdf_page_number"] for a in audit if a["reason"] == "toc"
        }
        lines = pdf_lines(pdf, pages)
        folios = {
            a["locator"]["pdf_page_number"]: str(a["text"]).strip()
            for a in audit
            if a["reason"] == "page_number"
            and any(
                line["text"] == str(a["text"]).strip()
                and (line["bbox"][1] > 0.86 or line["bbox"][3] < 0.12)
                for line in lines.get(a["locator"]["pdf_page_number"], [])
            )
        }
        events, review, profile = section_events(
            blocks, lines, printed_contents(lines, audit), folios
        )
        layouts = table_layouts(blocks, lines)
        pdf_pages = len(pdf)
    assets = {a["asset_id"]: a for a in doc["assets"]}
    markdown, records = render(
        doc, blocks, chunks, refs, events, assets, layouts, folios, reviews
    )
    review.extend(note for r in records for note in r.get("table_context_review", ()))
    with pymupdf.open(pdf_path) as pdf:
        page_text_hashes = add_pdf_text_anchors(pdf, blocks, records)
    verify(markdown, records, blocks)
    source_assets = link_inputs(
        input_dir,
        files["retrieval.md"].read_text(encoding="utf-8-sig"),
        blocks,
        records,
        assets,
    )
    stats = dict(
        input_sha256=hashes,
        document_id=doc["document_id"],
        revision_id=doc["revision_id"],
        pymupdf_version=pymupdf.VersionBind,
        pdf_pages=pdf_pages,
        source_blocks=len(blocks),
        chunks=len(chunks),
        source_characters=sum(len(b["content"]) for b in blocks),
        span_roles=span_stats,
        mapped_blocks=len(records),
        mapped_characters=sum(
            p["end"] - p["start"] for r in records for p in r["pieces"]
        ),
        mapped_by_transform=dict(
            Counter(
                {
                    mode: sum(
                        p["end"] - p["start"]
                        for r in records
                        for p in r["pieces"]
                        if p["transform"] == mode
                    )
                    for mode in (
                        "literal",
                        "cell_boundary",
                        "escaped_literal",
                        "review_only",
                    )
                }
            )
        ),
        pdf_page_text_sha256=page_text_hashes,
        source_assets_sha256_to_path=source_assets,
        matched_retrieval_blocks=sum(
            r["retrieval_position"] is not None for r in records
        ),
        layout_profile=profile,
        headings=sum(e["kind"] != "navigation" for g in events.values() for e in g),
        navigation_lines=sum(
            e["kind"] == "navigation" for g in events.values() for e in g
        ),
        section_changes=sum(
            r["section_path"] != r["original_section_path"] for r in records
        ),
        image_blocks=sum(r["source_type"] == "image" for r in records),
        table_rows=sum("table" in r for r in records),
        table_ids=len({r["table"]["table_id"] for r in records if "table" in r}),
        upstream_audit=dict(Counter(a["reason"] for a in jsonl(files["audit.jsonl"]))),
        review=review,
    )
    return markdown, records, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "pdf", "book-md", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source-review", type=Path)
    args = parser.parse_args()
    md, records, stats = build(
        args.input_dir, args.pdf, args.book_md, args.source_review
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "benchmark.md").write_bytes(md.encode("utf-8"))
    (args.output / "benchmark-source-map.jsonl").write_bytes(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in records
        ).encode("utf-8")
    )
    (args.output / "reconstruction-stats.json").write_bytes(
        (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    main()
