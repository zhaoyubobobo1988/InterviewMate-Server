"""Recover sections on retained PDF blocks. Keep raw block identity and text intact."""

from collections import Counter, defaultdict
from statistics import median
import re
import unicodedata

import pymupdf


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


NUMBERED = re.compile(r"^(\d+(?:\.\d+)+)\s*[、.)．]?\s*\D")
PREFIX = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*[.、．]?\s+|第[\d一二三四五六七八九十]+[章节]\s*)"
)
VALUE = re.compile(
    r"^[+−-]?\d+(?:[.,]\d+)?\s*(?:[fpnumkMGµμ]?(?:s|V|A|W|F|Hz|Ω)|ms|mV|MHz|GHz|dB|rpm|%|℃|°C|分钟|毫秒|秒|伏特)[。.]?$",
    re.I,
)
STEP = re.compile(
    r"^\s*(?:\(?\d{1,3}[.)）、．]\s*|\d{1,3}\s+)(?:请|将|把|在|打开|关闭|选择|单击|点击|按|设置|输入|停止|启动|确认|检查|复制|运行|执行|select\b|click\b|open\b|stop\b|start\b)",
    re.I,
)
CAPTION = re.compile(
    r"^(?:图|表|figure\s+|table\s+)\s*\d+(?:[.．–-]\d+)*[\s.．:：]", re.I
)


def prose_role(text):
    """Some PDF producers also put complete instructions and navigation paths in the outline."""
    if VALUE.fullmatch(text):
        return "text", "standalone_measurement"
    if STEP.match(text) or (
        re.match(r"^\s*\d{1,3}[.)）、．]\s*\D", text)
        and (text.endswith(("。", "；", ";", ".")) or len(text) > 38)
    ):
        return "step", "numbered_instruction"
    if CAPTION.match(text):
        return "caption", "numbered_caption"
    if (
        re.match(r"^[•●▪–]|^(?:路径|path)\s*[:：].*[>›→]", text, re.I)
        or re.search(r"[。；;，,：:]$", text)
        or len(text) > 130
        or (text.startswith(("/", "\\")) and ("/" in text[1:] or "\\" in text[1:]))
    ):
        return "text", "sentence_or_continuation"
    return None


def inside(box, outer):
    if not box or not outer or box == outer:
        return False
    r, container = pymupdf.Rect(box), pymupdf.Rect(outer)
    return r.get_area() > 0 and (r & container).get_area() >= 0.9 * r.get_area()


def column_order(blocks, audit):
    """Repair interleaved left/right prose only where two independent text lanes are visible."""
    ordered, run = [], []

    def finish():
        sides = [[b for key, b in run if key == s] for s in (0, 1)]
        if (
            all(
                sum(b["content_type"] in {"heading", "text"} for b in side) >= 3
                for side in sides
            )
            and all(any(b["content_type"] == "heading" for b in side) for side in sides)
            and min(max(b["bbox"][3] for b in side) for side in sides)
            - max(min(b["bbox"][1] for b in side) for side in sides)
            > 0.06
        ):
            result = [b for side in sides for b in side]
            if result != [b for _, b in run]:
                audit.append(
                    dict(
                        reason="two_column_reading_order",
                        pdf_page_number=result[0]["pdf_page_number"],
                        source_indices=[b["block_index"] for b in result],
                    )
                )
        else:
            result = [b for _, b in run]
        ordered.extend(result)
        run.clear()

    for b in blocks:
        box = b.get("bbox")
        side = (
            (0 if box[2] <= 0.505 else 1 if box[0] >= 0.495 else None) if box else None
        )
        if side is None or b["content_type"] not in {"text", "heading", "step"}:
            finish()
            ordered.append(b)
        else:
            run.append((side, b))
    finish()
    return ordered


def recover_sections(blocks, pdf, audit, *, pages=None):
    by_page, outline = defaultdict(list), defaultdict(list)
    for b in blocks:
        by_page[b["pdf_page_number"]].append(b)
    blocks[:] = []
    for n, bs in by_page.items():
        by_page[n] = column_order(bs, audit)
        blocks.extend(by_page[n])
    order = {b["block_id"]: i for i, b in enumerate(blocks)}
    for b in blocks:
        b["reading_index"] = order[b["block_id"]]
    stack = []
    for level, title, n, dest in pdf.get_toc(False):
        title = title.strip()
        stack = stack[: level - 1] + [title if not prose_role(title) else None]
        path = [label for label in stack if label]
        if 1 <= n <= len(pdf) and stack[-1]:
            pt = dest.get("to") if dest.get("kind") == pymupdf.LINK_GOTO else None
            y = pt.y / pdf[n - 1].rect.height if pt is not None else None
            outline[n].append((path.copy(), y if y is not None and 0 < y < 1 else None))

    matches, standalone, regions, styles = {}, {}, {}, {}
    inline_emphasis = set()
    for n, bs in by_page.items():
        page = pdf[n - 1]
        lines = []
        for item in page.get_text(
            "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        )["blocks"]:
            for line in item.get("lines", []):
                rect = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
                lines.append(
                    (
                        [
                            rect.x0 / page.rect.width,
                            rect.y0 / page.rect.height,
                            rect.x1 / page.rect.width,
                            rect.y1 / page.rect.height,
                        ],
                        "".join(s["text"] for s in line["spans"]),
                        (
                            line["spans"][0]["font"],
                            round(line["spans"][0]["size"], 1),
                            round(rect.x0 / page.rect.width, 1),
                        ),
                    )
                )
        containers = [
            (b["bbox"], b["content_type"])
            for b in bs
            if b.get("bbox")
            and b["content_type"] in {"image", "table_row", "table_text"}
        ]
        candidates = defaultdict(list)
        for b in bs:
            if b["content_type"] not in {"heading", "text"} or not b.get("bbox"):
                continue
            bid, box = b["block_id"], b["bbox"]
            text = normalized(b["content"])
            if not text:
                continue
            regions[bid] = next(
                (kind for outer, kind in containers if inside(box, outer)), None
            )
            if len(text) > 170 or regions[bid]:
                continue
            # Only whole physical lines. A word inside an explanatory sentence cannot match.
            physical = [
                (s, style)
                for r, s, style in lines
                if box[0] - 0.009 <= (r[0] + r[2]) / 2 <= box[2] + 0.009
                and box[1] - 0.003 <= (r[1] + r[3]) / 2 <= box[3] + 0.003
            ]
            standalone[bid] = bool(
                1 <= len(physical) <= 3
                and normalized("".join(s for s, _ in physical)) == text
            )
            if standalone[bid]:
                styles[bid] = physical[0][1]
            elif any(
                box[1] <= (r[1] + r[3]) / 2 <= box[3]
                and r[0] < box[2]
                and box[0] < r[2]
                and text in normalized(s)
                and text != normalized(s)
                for r, s, _ in lines
            ):
                inline_emphasis.add(bid)
            if not standalone[bid] and not (
                not lines and b["content_type"] == "heading"
            ):
                continue
            for label in {text, normalized(PREFIX.sub("", b["content"]))} - {""}:
                candidates[label].append(b)

        entries = []
        for path, y in outline[n]:
            label = normalized(path[-1])
            aliases = (label, normalized(PREFIX.sub("", path[-1])))
            options = list(
                {
                    b["block_id"]: b
                    for alias in aliases
                    for b in candidates.get(alias, ())
                }.values()
            )
            # A chapter name in the running margin can match the outline exactly,
            # while the real body heading is printed as separate number/title blocks.
            interior = [
                b for b in options if b["bbox"][1] >= 0.095 and b["bbox"][3] <= 0.92
            ]
            if interior and any(
                b["bbox"][3] < 0.095 or b["bbox"][1] > 0.92 for b in options
            ):
                options = interior
            entries.append((path, y, options))
        # Producers use both top-origin targets and PDF-coordinate destinations.
        # Select the orientation supported by unambiguous text anchors on this page.
        anchors = [
            (y, opts[0]["bbox"][1])
            for _, y, opts in entries
            if y is not None and len(opts) == 1
        ]
        flip = bool(
            anchors
            and median(abs(1 - y - top) for y, top in anchors)
            < median(abs(y - top) for y, top in anchors)
        )
        previous = -1
        for idx, (path, y, opts) in enumerate(entries):
            upper = next(
                (
                    order[a[2][0]["block_id"]]
                    for a in entries[idx + 1 :]
                    if len(a[2]) == 1 and order[a[2][0]["block_id"]] > previous
                ),
                None,
            )
            opts = [
                b
                for b in opts
                if order[b["block_id"]] > previous
                and b["block_id"] not in matches
                and (upper is None or order[b["block_id"]] < upper)
            ]
            target = None if y is None else (1 - y if flip else y)
            if target is not None:
                opts.sort(key=lambda b: abs(b["bbox"][1] - target))
            if not opts:
                audit.append(
                    dict(
                        reason="outline_match_review",
                        pdf_page_number=n,
                        section_path=path,
                        detail="no_unique_ordered_body_line",
                        candidates=[],
                    )
                )
                continue
            if len(opts) > 1 and (
                target is None
                or abs(opts[0]["bbox"][1] - target) > 0.10
                or abs(opts[1]["bbox"][1] - target) - abs(opts[0]["bbox"][1] - target)
                < 0.015
            ):
                audit.append(
                    dict(
                        reason="outline_match_review",
                        pdf_page_number=n,
                        section_path=path,
                        candidates=[b["block_id"] for b in opts],
                    )
                )
                continue
            b = opts[0]
            matches[b["block_id"]] = (
                path,
                "outline_text_position"
                if target is not None and abs(b["bbox"][1] - target) <= 0.10
                else "outline_text_order",
            )
            previous = order[b["block_id"]]

    chapter, instance, previous, previous_page = [], None, None, None
    banner_scope = None
    has_outline = any(outline.values())
    depths = defaultdict(Counter)
    for bid, (path, _) in matches.items():
        if bid in styles:
            depths[styles[bid]][len(path)] += 1
    for index, b in enumerate(blocks):
        n, bid, text = b["pdf_page_number"], b["block_id"], b["content"].strip()
        if pages and (
            previous_page is None or n != previous_page and n != previous_page + 1
        ):
            # For a selected page range, use preceding outline context only as the starting hint.
            earlier = [p for p in outline if p < n and outline[p]]
            chapter = list(outline[max(earlier)][-1][0]) if earlier else []
            instance, previous = None, None
        previous_page = n
        kind, original = b["content_type"], b["content_type"]
        reason = None
        prose = prose_role(text) if kind in {"heading", "text"} else None
        if bid in matches and not prose:
            chapter, reason = matches[bid]
            if banner_scope and chapter[0] == banner_scope[0]:
                chapter = [banner_scope[1], *chapter]
            else:
                banner_scope = None
            kind, instance = "heading", bid
        elif kind == "heading":
            if regions.get(bid):
                kind = "figure_label" if regions[bid] == "image" else "table_label"
                reason = "inside_figure_or_table"
            elif prose:
                kind, reason = prose
                if (
                    reason == "standalone_measurement"
                    and previous
                    and previous["content_type"] == "text"
                    and not re.search(r"[。！？.!?]$", previous["content"])
                ):
                    b["joins_previous"] = True
            elif bid in inline_emphasis:
                kind, reason = "text", "part_of_physical_sentence"
            elif (
                standalone.get(bid)
                and (previous is None or previous["pdf_page_number"] != n)
                and b["bbox"][1] < 0.25
                and index + 1 < len(blocks)
                and blocks[index + 1]["pdf_page_number"] == n
                and (next_id := blocks[index + 1]["block_id"]) in matches
                and next_id in styles
                and len(matches[next_id][0]) == 1
                and styles[bid][1] >= 1.12 * styles[next_id][1]
            ):
                # A larger part heading on its own physical line immediately precedes a
                # bookmarked root. Limit its inferred scope to that root's subtree.
                chapter, instance, reason = (
                    [text],
                    bid,
                    "part_heading_before_outline_root",
                )
                banner_scope = (matches[next_id][0][0], text)
            elif NUMBERED.match(text) and standalone.get(bid):
                level = NUMBERED.match(text)[1].count(".") + 1
                chapter = chapter[: level - 1] + [text]
                instance, reason = bid, "numbered_physical_heading"
            elif (
                standalone.get(bid)
                and has_outline
                and len(text) <= 75
                and len(depths[styles[bid]]) == 1
                and sum(depths[styles[bid]].values()) >= 2
                and index + 1 < len(blocks)
                and blocks[index + 1]["content_type"] not in {"heading", "caption"}
                and (
                    previous is None
                    or previous["pdf_page_number"] != n
                    or (
                        previous.get("bbox")
                        and b["bbox"][1] - previous["bbox"][3] > 0.006
                    )
                )
            ):
                level = next(iter(depths[styles[bid]]))
                chapter = chapter[: level - 1] + [text]
                instance, reason = (
                    bid,
                    "parser_heading_matches_outline_style_and_context",
                )
            elif not has_outline and standalone.get(bid):
                # With no outline preserve the parser's local hierarchy where it identifies the line.
                old = b["section_path"]
                depth = (
                    len(old) if old and normalized(old[-1]) == normalized(text) else 1
                )
                chapter = chapter[: max(0, depth - 1)] + [text]
                instance, reason = bid, "parser_physical_heading"
            else:
                audit.append(
                    dict(
                        reason="heading_review",
                        block_id=bid,
                        locator=b["locator"],
                        text=text,
                        section_path=list(chapter),
                    )
                )
        if reason:
            b["heading_decision"] = reason
            if original != kind:
                audit.append(
                    dict(
                        reason="heading_recovered"
                        if kind == "heading"
                        else "heading_demoted",
                        rule=reason,
                        block_id=bid,
                        locator=b["locator"],
                        text=text,
                        before=original,
                        after=kind,
                        old_path=b["section_path"],
                        section_path=list(chapter),
                    )
                )
        b["content_type"] = kind
        b["section_path"] = list(chapter)
        b["section_instance"] = instance
        previous = b
