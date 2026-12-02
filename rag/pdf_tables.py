"""Recover grids from the original vector rulings when MinerU supplied plain aligned text."""

import json
import pymupdf


def original_tables(e, page, rect, lines, loc, asset, section, tables):
    from .evidence_pdf import note, region_text

    candidates = page.find_tables(clip=rect + (-3, -3, 3, 3)).tables
    kept = []
    for t in sorted(
        candidates, key=lambda x: pymupdf.Rect(x.bbox).get_area(), reverse=True
    ):
        area = pymupdf.Rect(t.bbox)
        if (
            len(t.rows) < 2
            or t.col_count < 2
            or any((p & area).get_area() >= area.get_area() * 0.95 for p, _ in kept)
        ):
            continue
        kept.append((area, t))
    if not kept:
        return False
    events = []
    for i, (area, t) in enumerate(kept):
        xedges = sorted(
            set(
                round(v, 2)
                for row in t.rows
                for bounds in row.cells
                if bounds
                for v in (bounds[0], bounds[2])
            )
        )
        yedges = sorted(
            set(
                round(v, 2)
                for row in t.rows
                for bounds in row.cells
                if bounds
                for v in (bounds[1], bounds[3])
            )
        )
        if len(xedges) != t.col_count + 1 or len(yedges) != len(t.rows) + 1:
            return False
        grid = [[None] * t.col_count for _ in t.rows]
        words = t.extract()
        for y, row in enumerate(t.rows):
            for x, b in enumerate(row.cells):
                if not b:
                    continue
                x0, x1 = (xedges.index(round(v, 2)) for v in (b[0], b[2]))
                y0, y1 = (yedges.index(round(v, 2)) for v in (b[1], b[3]))
                value = words[y][x] or region_text(lines, pymupdf.Rect(b))
                obj = dict(
                    row=y0,
                    col=x0,
                    rowspan=y1 - y0,
                    colspan=x1 - x0,
                    text=value.strip(),
                    pdf_cell_bbox_points=list(b),
                    is_header=y0 == 0,
                )
                for cy in range(y0, y1):
                    for cx in range(x0, x1):
                        grid[cy][cx] = obj
        events.append((area.y0, "table", i, grid, area))
    for i, (r, s, _) in enumerate(lines):
        if (
            s.strip()
            and rect.contains((r.tl + r.br) * 0.5)
            and not any(a.contains((r.tl + r.br) * 0.5) for a, _ in kept)
        ):
            events.append((r.y0, "text", i, s, r))
    for _, kind, i, item, bounds in sorted(events, key=lambda x: (x[0], x[2])):
        bbox = bounds * page.rotation_matrix
        w, h = page.rect.width, page.rect.height
        where = dict(
            loc,
            origin=loc["origin"] + f"/pdf_{kind}:{i}",
            bbox=[bbox.x0 / w, bbox.y0 / h, bbox.x1 / w, bbox.y1 / h],
        )
        if kind == "text":
            e.add("text", item, section, where, "pdf_text_layer")
            continue
        source = e.asset(
            json.dumps(item, ensure_ascii=False).encode(),
            "application/json",
            "pdf_table_grid",
            ".json",
        )
        image = e.asset(
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=bounds).tobytes(
                "png"
            ),
            "image/png",
            "table_image",
        )
        tables.emit(e, item, 1, "", [], section, where, source, table_image=image)
        note(
            e, "table_recovered_from_pdf", where, mineru_asset=asset, table_asset=source
        )
    return True
