"""Preserve table cells and their origins while deriving self-contained rows."""

import re
from lxml import html


def cell_text(node):
    pieces = []

    def walk(n):
        if n.text:
            pieces.append(n.text)
        for c in n:
            if c.tag in {"br", "p", "li"}:
                pieces.append(" ")
            if c.tag == "img":
                pieces.append(c.get("alt", ""))
            else:
                walk(c)
            if c.tail:
                pieces.append(c.tail)

    walk(node)
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def html_grid(markup):
    node = html.fromstring(markup, parser=html.HTMLParser(no_network=True))
    table = node if node.tag == "table" else next(iter(node.iter("table")), None)
    if table is None:
        raise ValueError("table markup missing")
    rows = table.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")
    cells, grid = {}, []
    for row, tr in enumerate(rows):
        col = 0
        for td in tr.xpath("./td|./th"):
            while (row, col) in cells:
                col += 1
            rowspan = int(td.get("rowspan", "1"))
            colspan = int(td.get("colspan", "1"))
            if rowspan == 0:
                rowspan = len(rows) - row
            if not (
                1 <= rowspan <= len(rows) - row
                and 1 <= colspan <= 512
                and col + colspan <= 512
            ):
                raise ValueError("invalid table span")
            cell = {
                "row": row,
                "col": col,
                "rowspan": rowspan,
                "colspan": colspan,
                "text": cell_text(td),
                "is_header": td.tag == "th",
            }
            for y in range(row, row + rowspan):
                for x in range(col, col + colspan):
                    if (y, x) in cells:
                        raise ValueError("overlapping table cells")
                    cells[y, x] = cell
            col += colspan
        grid.append([])
    if not rows or not cells:
        raise ValueError("empty table grid")
    width = 1 + max(c for _, c in cells)
    for y in range(len(rows)):
        grid[y] = [cells.get((y, c)) for c in range(width)]
    hdr = sum(1 for tr in rows if tr.getparent().tag == "thead")
    if not hdr:
        for tr in rows:
            if not tr.xpath("./th") or tr.xpath("./td"):
                break
            hdr += 1
    if not hdr:
        # MinerU frequently emits an all-td Chinese header. Preserve an ambiguous
        # first row as data instead of labelling the remaining values with it.
        first = [c["text"] for c in grid[0] if c and c["text"]]
        identifier = any(
            re.search(
                r"名称|说明|参数|描述|项目|状态|选项|字段|单位|类型|数值|功能|型号|序号|版本|地址|步骤|类别|列名|\b(?:name|option|unit|description|parameter|value)\b",
                v,
                re.I,
            )
            for v in first
        )
        if len(first) >= 2 and max(map(len, first)) <= 38 and identifier:
            hdr = 1
    return (
        grid,
        hdr,
        cell_text(table.find("caption")) if table.find("caption") is not None else "",
    )


def row_values(row):
    return [v["text"] if v else "" for v in row]


class Tables:
    def __init__(self):
        self.previous = None

    def emit(
        self,
        evidence,
        grid,
        header_count,
        title,
        notes,
        section,
        locator,
        asset,
        *,
        table_image=None,
        explicit_continuation=False,
    ):
        page = locator.get("pdf_page_number")
        bbox = locator.get("bbox")
        headers = [row_values(r) for r in grid[:header_count]]
        prev = self.previous
        same_columns = bool(prev and len(grid[0]) == prev["width"])
        adjacent = bool(prev and page and prev["page"] == page - 1 and same_columns)
        at_edge = bool(
            adjacent
            and bbox
            and prev["bbox"]
            and bbox[1] < 0.32
            and prev["bbox"][3] > 0.70
        )
        continued = bool(
            adjacent
            and (
                (explicit_continuation and same_columns)
                or (
                    at_edge
                    and headers
                    and headers == prev["headers"]
                    and section == prev["section"]
                    and (not title or not prev["title"] or title == prev["title"])
                )
            )
        )
        if continued:
            if headers != prev["headers"]:
                header_count = 0
            headers = prev["headers"]
            title = prev["title"] or title
            notes = list(dict.fromkeys(prev["notes"] + notes))
        table_id = (
            prev["id"]
            if continued
            else f"{evidence.revision}/{page or 0}/{locator['origin']}"
        )
        header_source = (
            prev["header_source"]
            if continued and header_count == 0
            else dict(
                locator=locator, source_asset_id=asset, rows=list(range(header_count))
            )
        )
        related = [header_source]
        if continued and prev["notes"]:
            related.extend(prev["notes_sources"])
        notes_sources = [dict(locator=locator, source_asset_id=asset)] if notes else []
        self.previous = dict(
            headers=headers,
            width=len(grid[0]),
            section=section.copy(),
            page=page,
            bbox=bbox,
            id=table_id,
            title=title,
            notes=notes,
            header_source=header_source,
            notes_sources=notes_sources,
        )
        if not headers:
            evidence.audit.append(
                dict(reason="table_header_unconfirmed", locator=locator, asset=asset)
            )
        if adjacent and not continued and at_edge:
            evidence.audit.append(
                dict(reason="possible_table_continuation_needs_review", locator=locator)
            )
        if continued:
            evidence.audit.append(
                dict(reason="table_continuation", table_id=table_id, locator=locator)
            )
        # A first row with no declared header is retained verbatim as evidence too.
        for i, row in enumerate(grid):
            origins = [
                c for j, c in enumerate(row) if c and (j == 0 or c is not row[j - 1])
            ]
            fragments = []
            for c in origins:
                labels = list(
                    dict.fromkeys(
                        h[x]
                        for h in headers
                        for x in range(c["col"], min(len(h), c["col"] + c["colspan"]))
                        if h[x]
                    )
                )
                value = c["text"]
                fragments.append(
                    value
                    if i < header_count or not labels
                    else " / ".join(labels) + "：" + value
                )
            content = "\n".join(x for x in [title, " ｜ ".join(fragments), *notes] if x)
            if not content.strip(" ｜\n"):
                evidence.audit.append(
                    dict(
                        reason="empty_table_row_needs_review",
                        locator=dict(locator, row=i),
                        asset=asset,
                    )
                )
                continue
            cell_spans = []
            offset = len(title) + 1 if title else 0
            for c, fragment in zip(origins, fragments):
                end = offset + len(fragment)
                if c["text"]:
                    cell_spans.append(
                        dict(
                            row=c["row"],
                            col=c["col"],
                            start=end - len(c["text"]),
                            end=end,
                            source_asset_id=c.get("cell_image_id") or asset,
                        )
                    )
                offset = end + len(" ｜ ")
            evidence.add(
                "table_row",
                content,
                section,
                dict(locator, row=i),
                "table_cells",
                asset,
                table_id=table_id,
                table_image_id=table_image,
                caption=title,
                footnotes=notes,
                headers=headers,
                header_row=i < header_count,
                cells=origins,
                cell_spans=cell_spans,
                related_sources=related,
            )
