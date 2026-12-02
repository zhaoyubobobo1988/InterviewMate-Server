"""Read MinerU structured blocks together with their original PDF coordinates."""

import base64
import bisect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import re
import unicodedata

import pymupdf

from .back_index import BackIndexPage, bookmark_sections
from .evidence_tables import Tables, html_grid
from .section_recovery import recover_sections

RUNNING = {"header", "footer", "page_number"}
LEADER = re.compile(r"(?:[.．·…＿_]\s*){2,}\s*(?:\d+|[ivxlcdm]+)\s*$", re.I)
NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:\s|[、．]|$)")
TOC = {"目录", "目次", "contents", "tableofcontents"}
DATA = re.compile(r"data:image/([\w.+-]+);base64,([A-Za-z0-9+/=\r\n]+)", re.I)
INLINE = re.compile(
    r'!\[([^\]]*)\]\(\s*(data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\r\n]+)\s*\)|<img\b[^>]*?\bsrc=["\'](data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\r\n]+)["\'][^>]*>|(data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\r\n]+)',
    re.I,
)


def key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text)).casefold()


def plain(obj):
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return plain(obj.get("content", ""))
    if isinstance(obj, list):
        return "".join(plain(x) for x in obj)
    return ""


def media_data(node):
    value = node.get("image_base64")
    if not value:
        return None
    m = DATA.fullmatch(value.strip())
    data = base64.b64decode(m.group(2) if m else value, validate=False)
    mime = (
        "image/" + m.group(1)
        if m
        else ("image/png" if data.startswith(b"\x89PNG") else "image/jpeg")
    )
    return data, mime


def rect_for(page, box):
    # MinerU uses the displayed page. Text coordinates in PyMuPDF are unrotated.
    w, h = page.rect.width, page.rect.height
    return (
        pymupdf.Rect(box[0] * w, box[1] * h, box[2] * w, box[3] * h)
        * page.derotation_matrix
    )


def region_text(lines, rect):
    return "\n".join(
        s for b, s, _ in lines if rect.contains((b.tl + b.br) * 0.5) and s.strip()
    )


def page_lines(page):
    parsed = page.get_text(
        "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    )
    return [
        (
            pymupdf.Rect(line["bbox"]),
            "".join(x["text"] for x in line["spans"]),
            (line["spans"][0]["font"], round(line["spans"][0]["size"], 1)),
        )
        for block in parsed["blocks"]
        for line in block.get("lines", ())
        if line["spans"]
    ]


def parts(block):
    body = block.get("content")
    if block["type"] in {"list", "index"} and isinstance(body, list):
        return body
    return [block]


def note(e, reason, loc, text="", **more):
    e.audit.append(dict(reason=reason, locator=loc, text=text, **more))


def read_figure(client, image, mime, context):
    if client is None:
        return dict(status="vision_off")
    for attempt in ("context_figure", "context_figure_strict"):
        result = client.describe(image, mime, kind=attempt, context=context)
        if result.error:
            return dict(status="vision_failed", error=result.error)
        try:
            record = json.loads(result.text)
            if (
                not isinstance(record, dict)
                or type(record["index"]) is not bool
                or not all(
                    isinstance(record[k], str) for k in ("kind", "knowledge", "literal")
                )
                or not isinstance(record["uncertain"], list)
            ):
                raise ValueError("invalid figure fields")
            break
        except (KeyError, TypeError, ValueError):
            if attempt.endswith("_strict"):
                return dict(status="vision_invalid", raw=result.text)
    return dict(
        status="vision",
        model=client.config.model,
        prompt_version=client.config.prompt_version,
        **{
            k: record[k] for k in ("kind", "index", "literal", "knowledge", "uncertain")
        },
    )


def prepare_pdf(e, data, middle, *, pages=None, client=None, jobs=6, corrections=None):
    raw = json.dumps(middle, ensure_ascii=False, separators=(",", ":")).encode()
    e.document["mineru_asset_id"] = e.asset(
        gzip.compress(raw, mtime=0), "application/gzip", "mineru_middle", ".json.gz"
    )
    pdf = pymupdf.open(stream=data, filetype="pdf")
    try:
        _pages(e, pdf, middle, pages, client, jobs, corrections or {})
        recover_sections(e.blocks, pdf, e.audit, pages=pages)
    finally:
        pdf.close()


def _pages(e, pdf, middle, selected, client, jobs, corrections):
    sequence = {p["page_idx"] + 1: p["blocks"] for p in middle["pages"]}
    if not set(selected or range(1, len(pdf) + 1)).issubset(sequence):
        raise ValueError("MinerU did not return all requested pages")
    outline = [
        (level, title, pno)
        for level, title, pno in pdf.get_toc()
        if 1 <= pno <= len(pdf)
    ]
    outline_keys = {key(t) for _, t, _ in outline}
    back_index_scope, protected_scope = bookmark_sections(outline, len(pdf))
    last_index_page = None
    destinations = {}
    paths = []
    for level, title, pno in outline:
        paths = paths[: level - 1] + [title.strip()]
        destinations.setdefault(pno, []).append(paths.copy())
    dest_pages = sorted(destinations)
    # Residual running text needs a repeated string at a similar edge and matching font.
    repeated = Counter()
    source_lines = {}
    for n in sorted(sequence):
        if selected and n not in selected:
            continue
        page = pdf[n - 1]
        lines = source_lines[n] = page_lines(page)
        per_page = set()
        for rect, s, font in lines:
            displayed = rect * page.rotation_matrix
            side = (
                "top"
                if displayed.y1 / page.rect.height < 0.095
                else "bottom"
                if displayed.y0 / page.rect.height > 0.91
                else ""
            )
            if side and s.strip():
                per_page.add((side, key(s), font))
        repeated.update(per_page)
    tables = Tables()
    figures = []
    chapter = []
    last_toc_page = 0
    if client:
        client._http()  # construct one reusable HTTP client before sharing it with readers
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for n in sorted(source_lines):
            page = pdf[n - 1]
            lines = source_lines[n]
            blocks = list(sequence[n])
            # Rasterize genuinely uncovered vector diagrams, using the existing exporter's
            # geometry criteria. Insert at source position instead of appending a page summary.
            from .pdf_pipeline import cluster_paths, covered

            w, h = page.rect.width, page.rect.height
            shapes = [v["rect"] * page.rotation_matrix for v in page.get_drawings()]
            covers = [
                b["bbox"]
                for b in blocks
                if b["type"] in {"image", "table", "chart", "equation"}
                and b.get("bbox")
            ]
            for ix, cluster in enumerate(
                cluster_paths(
                    [(r.x0 / w, r.y0 / h, r.x1 / w, r.y1 / h) for r in shapes]
                )
            ):
                bounds = list(cluster["bbox"])
                if covered(bounds, covers):
                    continue
                # Table and paragraph frames occupy the same area as a full block of selectable text.
                if any(
                    b.get("bbox")
                    and b["type"] == "text"
                    and covered(bounds, [b["bbox"]])
                    and covered(b["bbox"], [bounds])
                    for b in blocks
                ):
                    continue
                ins = next(
                    (
                        i
                        for i, b in enumerate(blocks)
                        if b.get("bbox") and b["bbox"][1] > bounds[1]
                    ),
                    len(blocks),
                )
                blocks.insert(
                    ins,
                    dict(type="image", index=f"vector-{ix}", bbox=bounds, content=[]),
                )
            headings = destinations.get(n, [])
            previous = bisect.bisect_left(dest_pages, n) - 1
            if previous >= 0:
                chapter = destinations[dest_pages[previous]][-1].copy()
            gotos = [
                link for link in page.get_links()
                if link.get("kind") == pymupdf.LINK_GOTO and link.get("from")
            ]
            links = [v["from"] for v in gotos]
            text_types = {"text", "paragraph_title", "title", "doc_title", "index", "list"}
            back_index = BackIndexPage(
                n, len(pdf), lines,
                [{**v, "from": v["from"] * page.derotation_matrix} for v in gotos]
                if page.rotation else gotos,
                ((b["type"], plain(item)) for b in blocks
                 if b["type"] in text_types for item in parts(b)),
                bookmarked=n in back_index_scope,
                previous=last_index_page == n - 1,
                protected_bookmark=n in protected_scope,
            )
            last_index_page = n if back_index.carries else None
            values = [
                plain(x) for b in blocks for x in parts(b) if b["type"] not in RUNNING
            ]
            dotted = sum(bool(LEADER.search(t)) for t in values)
            has_toc = any(key(t) in TOC for t in values)
            source_toc = sum(bool(LEADER.search(s.strip())) for _, s, _ in lines)
            printed_toc = any(
                key(s) in TOC | {"目录续", "contentscontinued"} for _, s, _ in lines
            )
            likely = (
                dotted >= 2
                or source_toc >= 3
                or (source_toc and (printed_toc or last_toc_page == n - 1 or links))
                or (
                    len(links) >= 3
                    and (has_toc or any(b["type"] == "index" for b in blocks))
                )
            )
            if likely:
                last_toc_page = n
            split_entries = {}
            wrapped = set()
            if likely:
                original = [s.strip() for _, s, _ in lines if s.strip()]
                for a, z in zip(original, original[1:]):
                    if re.fullmatch(r"\d+(?:\.\d+)*", a) and LEADER.search(z):
                        if (
                            key(LEADER.sub("", a + " " + z)) in outline_keys
                            or len(links) >= 3
                        ):
                            split_entries[a] = a + " " + z
                    if LEADER.search(z) and (
                        z.startswith(("（", "("))
                        or key(LEADER.sub("", a + z)) in outline_keys
                    ):
                        wrapped.add(key(a))
            printed = next(
                (
                    plain(b).strip()
                    for b in blocks
                    if b["type"] == "page_number" and plain(b).strip()
                ),
                None,
            )
            label = page.get_label()
            printed = printed or label or None
            context_text = [
                (
                    " ".join(plain(v) for v in parts(b))
                    if b["type"]
                    not in RUNNING | {"image", "chart", "table", "equation"}
                    else ""
                )
                for b in blocks
            ]
            for i, b in enumerate(blocks):
                typ = b["type"]
                box = b.get("bbox")
                loc = dict(
                    origin=f"mineru:{b.get('index', i)}",
                    pdf_page_number=n,
                    printed_page_number=printed,
                    bbox=box,
                )
                text = plain(b).strip()
                found_rect = rect_for(page, box) if box else None
                if typ in RUNNING:
                    if (
                        typ == "header"
                        and not outline
                        and text
                        and key(text) not in TOC
                    ):
                        # Heading hints only; never turn header text into a retrievable block.
                        if key(text) not in [key(s) for s in chapter]:
                            chapter = (
                                [text]
                                if not NUMBER.match(text)
                                else (chapter[:1] + [text] if chapter else [text])
                            )
                    note(e, typ, loc, text)
                    continue
                if (
                    typ in {"text", "paragraph_title"}
                    and box
                    and text
                    and key(text) not in TOC
                ):
                    side = (
                        "top" if box[3] < 0.095 else "bottom" if box[1] > 0.91 else ""
                    )
                    at_dest = any(
                        key(p[-1]) == key(text) or key(p[-1]).endswith(key(text))
                        for p in headings
                    )
                    matches = [
                        font
                        for r, s, font in lines
                        if found_rect.contains((r.tl + r.br) * 0.5)
                        and key(text) == key(s)
                    ]
                    body_duplicate = any(
                        a is not b
                        and a["type"] in {"paragraph_title", "title"}
                        and a.get("bbox")
                        and a["bbox"][1] > 0.095
                        and key(plain(a)) == key(text)
                        for a in blocks
                    )
                    if (
                        side == "top"
                        and body_duplicate
                        and (at_dest or any(a["type"] == "header" for a in blocks))
                    ):
                        note(e, "chapter_header", loc, text)
                        continue
                    if (
                        side
                        and matches
                        and not at_dest
                        and len(text) < 110
                        and repeated[side, key(text), matches[0]] >= 3
                    ):
                        if side == "top" and key(text) in outline_keys and not chapter:
                            chapter = [text]
                        note(e, "repeated_" + side, loc, text)
                        continue
                before = next(
                    (x[-420:] for x in reversed(context_text[:i]) if x.strip()), ""
                )
                after = next((x[:420] for x in context_text[i + 1 :] if x.strip()), "")
                if typ == "table":
                    children = b.get("content", [])
                    body = next((c for c in children if c["type"] == "table_body"), {})
                    markup = plain(body)
                    cap = " ".join(plain(c) for c in children if "caption" in c["type"])
                    notes = [plain(c) for c in children if "footnote" in c["type"]]
                    is_html = "<table" in markup.lower()
                    asset = e.asset(
                        markup.encode(),
                        "text/html" if is_html else "text/plain",
                        "table",
                        ".html" if is_html else ".txt",
                    )
                    media = media_data(body)
                    image = e.asset(*media, "table_image") if media else None
                    try:
                        grid, hdr, inline_title = html_grid(markup)
                    except ValueError as exc:
                        from .pdf_tables import original_tables

                        if found_rect and original_tables(
                            e, page, found_rect, lines, loc, asset, chapter, tables
                        ):
                            continue
                        note(
                            e,
                            "damaged_table_review",
                            loc,
                            str(exc),
                            asset=asset,
                            table_image=image,
                        )
                        source = region_text(lines, found_rect) if found_rect else ""
                        if source:
                            e.add(
                                "table_text",
                                source,
                                chapter,
                                loc,
                                "pdf_text_layer_layout_unverified",
                                asset,
                                table_image_id=image,
                            )
                        continue
                    if not cap:
                        preceding = [
                            plain(a).strip()
                            for a in blocks[max(0, i - 3) : i]
                            if a["type"] in {"paragraph_title", "text"}
                        ]
                        cap = next(
                            (
                                s
                                for s in reversed(preceding)
                                if 1 < len(s) < 38
                                and not s.endswith(("：", ":", "。", "；"))
                                and ("表" in s or s.lower().startswith("table "))
                            ),
                            "",
                        )
                    if any(c and not c["text"] for row in grid for c in row) and image:
                        from .table_verify import verify_empty_cells

                        verify_empty_cells(
                            e,
                            page,
                            found_rect,
                            grid,
                            lines,
                            loc,
                            asset,
                            image,
                            client,
                            chapter,
                            cap,
                        )
                    tables.emit(
                        e,
                        grid,
                        hdr,
                        cap or inline_title,
                        notes,
                        chapter,
                        loc,
                        asset,
                        table_image=image,
                        explicit_continuation=b.get("continues_prev") is True,
                    )
                    continue
                ctx = dict(
                    document=e.document["filename"],
                    section=chapter.copy(),
                    before=before,
                    after=after,
                )

                def figure(obj, where, caption="", kind=typ):
                    media = media_data(obj)
                    rect = rect_for(page, where["bbox"]) if where.get("bbox") else None
                    if media is None and rect and not rect.is_empty:
                        media = (
                            page.get_pixmap(
                                matrix=pymupdf.Matrix(2, 2), clip=rect
                            ).tobytes("png"),
                            "image/png",
                        )
                    if not media:
                        note(e, "image_missing_review", where, caption)
                        return
                    blob, mime = media
                    asset = e.asset(blob, mime, "image")
                    layer = region_text(lines, rect) if rect else ""
                    if (
                        kind
                        in {
                            "equation",
                            "inline_equation",
                            "interline_equation",
                            "formula",
                        }
                        and layer.strip()
                        and "\ufffd" not in layer
                    ):
                        e.add(
                            "code" if re.search(r"[<>{}=;]", layer) else "formula",
                            layer,
                            chapter,
                            where,
                            "pdf_text_layer",
                            asset,
                        )
                        return
                    ctxt = dict(
                        ctx,
                        caption=caption,
                        visible_text=layer[:1800],
                        source_type=kind,
                    )
                    # Reserve the source position. Insert the accepted model result once all reads finish.
                    slot = e.add(
                        "image", "pending", chapter, where, "visual_model", asset
                    )
                    figures.append(
                        (
                            slot,
                            executor.submit(read_figure, client, blob, mime, ctxt),
                            ctxt,
                            layer,
                        )
                    )

                if typ in {
                    "image",
                    "chart",
                    "equation",
                    "interline_equation",
                    "formula",
                }:
                    children = b.get("content")
                    children = children if isinstance(children, list) else []
                    cap = " ".join(
                        plain(c) for c in children if "caption" in c.get("type", "")
                    )
                    body = next(
                        (c for c in children if c.get("type", "").endswith("_body")), b
                    )
                    where = dict(loc, bbox=body.get("bbox") or box)
                    figure(body, where, cap)
                    for j, c in enumerate(children):
                        if c.get("type", "").endswith(("_caption", "_footnote")):
                            e.add(
                                "caption",
                                plain(c),
                                chapter,
                                dict(loc, origin=f"{loc['origin']}/caption:{j}"),
                                "mineru",
                            )
                    continue
                for j, item in enumerate(parts(b)):
                    here = dict(
                        loc,
                        origin=loc["origin"]
                        + (f"/{j}" if typ in {"index", "list"} else ""),
                    )
                    val = plain(item).strip()
                    index_removed = False
                    keep_index_unit = False
                    if back_index.suspected and typ in text_types and not INLINE.search(val):
                        spans = item.get("content")
                        has_media = isinstance(spans, list) and any(
                            isinstance(s, dict) and s.get("image_base64") for s in spans
                        )
                        item_rect = rect_for(page, item["bbox"]) if item.get("bbox") else found_rect
                        decision = None if has_media else back_index.decision(val, item_rect, typ)
                        if decision:
                            reason, signals, rows = decision
                            index_removed = reason == "index_removed"
                            keep_index_unit = reason == "index_review" and back_index.confirmed
                            source_loc = dict(here, part=0)
                            kind = "heading" if typ in {"paragraph_title", "doc_title", "title"} else "text"
                            note(
                                e, reason, source_loc, plain(item), block_id=e.block_id(kind, source_loc),
                                document_id=e.document["document_id"], revision_id=str(e.revision),
                                signals=signals, page_evidence=back_index.counts, physical_rows=rows,
                            )
                    numbered = bool(NUMBER.match(val))
                    linked = bool(
                        found_rect
                        and any((found_rect & area).get_area() > 0 for area in links)
                    )
                    entry = re.sub(r"(?:[.．·…_＿]\s*)+\s*\d+\s*$", "", val)
                    short_index = typ == "index" and (
                        numbered
                        or linked
                        or key(entry) in outline_keys
                        or re.search(r"\s\d+$", val)
                    )
                    joined = re.search(r"(?:[.．·…]\s*){3,}\d+\s*(.+)$", val)
                    if likely and not keep_index_unit and (
                        LEADER.search(val)
                        or key(val) in TOC
                        or short_index
                        or val in split_entries
                        or (joined and key(joined[1]) in wrapped)
                        or (
                            printed_toc
                            and source_toc >= 3
                            and (
                                val.strip() in {"页次", "页码", "标题", "Page", "Pages"}
                                or (
                                    len(val) == 2
                                    and val[0] == val[1]
                                    and i + 1 < len(blocks)
                                    and plain(blocks[i + 1]).strip() in {"页次", "页码"}
                                )
                            )
                        )
                        or (
                            linked
                            and len(links) >= 3
                            and re.search(r"(?:[.．·…]\s*){3,}\d+", val)
                        )
                        or (
                            linked
                            and (
                                key(entry) in outline_keys
                                or re.fullmatch(r"\d+(?:\.\d+)*", val)
                            )
                        )
                    ):
                        if index_removed:
                            continue
                        note(e, "toc", here, split_entries.get(val, val))
                        if (
                            found_rect
                            and typ not in {"index", "list"}
                            and len(val) > 30
                        ):
                            physical = [
                                (r, s.strip())
                                for r, s, _ in lines
                                if found_rect.contains((r.tl + r.br) * 0.5)
                            ]
                            for li, (r, s) in enumerate(physical):
                                if (
                                    not s
                                    or LEADER.search(s)
                                    or re.fullmatch(r"\d+(?:\.\d+)*", s)
                                    or key(s) in TOC
                                ):
                                    continue
                                is_wrapped = (
                                    li + 1 < len(physical)
                                    and LEADER.search(physical[li + 1][1])
                                    and not re.search(r"[。！？：]$", s)
                                )
                                if is_wrapped or any(
                                    (r & a).get_area() > 0.5 * r.get_area()
                                    for a in links
                                ):
                                    continue
                                if len(s) > 12 and re.search(r"[。！？]$", s):
                                    e.add(
                                        "text",
                                        s,
                                        chapter,
                                        dict(here, physical_line=li),
                                        "pdf_text_layer",
                                    )
                        continue
                    heading = typ in {"paragraph_title", "doc_title", "title"}
                    if heading and val:
                        actual = next(
                            (
                                p
                                for p in headings
                                if key(val) == key(p[-1])
                                or (
                                    len(key(val)) >= 3 and key(p[-1]).endswith(key(val))
                                )
                            ),
                            None,
                        )
                        if actual:
                            chapter = actual.copy()
                        elif NUMBER.match(val):
                            level = NUMBER.match(val).group(1).count(".") + 1
                            chapter = chapter[: level - 1] + [val]
                        elif not chapter or not outline:
                            chapter = (
                                [val]
                                if typ == "doc_title"
                                else chapter[:1] + [val]
                                if chapter
                                else [val]
                            )
                    if index_removed:
                        continue
                    seg = []

                    def write_segment():
                        if seg:
                            txt = "".join(seg)
                            for k, m in enumerate(INLINE.finditer(txt)):
                                if k == 0:
                                    start = 0
                                if m.start() > start:
                                    e.add(
                                        "heading" if heading else "text",
                                        txt[start : m.start()],
                                        chapter,
                                        dict(here, part=start),
                                        "mineru",
                                    )
                                uri = next(s for s in m.groups()[1:] if s)
                                figure(
                                    {"image_base64": uri},
                                    dict(here, part=m.start(), bbox=None),
                                    m.group(1) or "",
                                    "inline",
                                )
                                start = m.end()
                            if INLINE.search(txt):
                                txt = txt[start:]
                                where = dict(here, part=start)
                            else:
                                where = dict(here, part=paragraph_part[0])
                            e.add(
                                "heading" if heading else "text",
                                txt,
                                chapter,
                                where,
                                "mineru",
                            )
                            seg.clear()

                    paragraph_part = [0]
                    spans = item.get("content")
                    if not isinstance(spans, list):
                        spans = [item]
                    for position, span in enumerate(spans):
                        if isinstance(span, dict) and span.get("image_base64"):
                            write_segment()
                            figure(
                                span,
                                dict(here, span=position, bbox=span.get("bbox")),
                                kind=span.get("type", "inline"),
                            )
                            paragraph_part[0] = position + 1
                        else:
                            seg.append(plain(span))
                    write_segment()
        for block, future, ctxt, layer in figures:
            rec = future.result()
            status = rec["status"]
            btext = ""
            if status == "vision" and rec["index"]:
                literal, meaning = rec["literal"].strip(), rec["knowledge"].strip()
                btext = (
                    literal
                    if rec["kind"] == "code"
                    else "\n".join(dict.fromkeys(x for x in (literal, meaning) if x))
                )
                if rec["kind"] == "code":
                    block["content_type"] = "code"
                elif literal and meaning and literal != meaning:
                    # Preserve the existing text verbatim; the separator belongs to
                    # the transcription. Never cut through the model's explanation.
                    block["image_literal_end"] = len(literal) + 1
            elif status != "vision" and layer.strip():
                btext = layer
                block["extraction_method"] = "pdf_text_layer_partial"
            block["content"] = btext
            note(
                e,
                "image_" + status,
                block["locator"],
                asset=block["source_asset_id"],
                context=ctxt,
                result=rec,
            )
        e.blocks[:] = [b for b in e.blocks if b["content"].strip()]
        for ix, b in enumerate(e.blocks):
            b["block_index"] = ix
