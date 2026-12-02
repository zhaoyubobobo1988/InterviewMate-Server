"""Use original cell positions only when the independent PDF grid agrees."""

import pymupdf


def verify_empty_cells(
    e, page, rect, grid, lines, loc, table_id, image, client, section, title
):
    from .evidence_pdf import region_text, note, read_figure

    physical = next(
        (
            t
            for t in page.find_tables(clip=rect + (-3, -3, 3, 3)).tables
            if len(t.rows) == len(grid)
            and t.col_count == len(grid[0])
            and (pymupdf.Rect(t.bbox) & rect).get_area() >= rect.get_area() * 0.8
        ),
        None,
    )
    if not physical:
        note(
            e, "table_grid_needs_visual_review", loc, asset=table_id, table_image=image
        )
        return
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            bounds = physical.rows[i].cells[j]
            if c is None or c["row"] != i or c["col"] != j or not bounds:
                continue
            cell = pymupdf.Rect(bounds)
            c["pdf_cell_bbox_points"] = list(cell)
            if c["text"]:
                continue
            raw = region_text(lines, cell).strip()
            if raw and "\ufffd" not in raw:
                c["text"] = raw
                c["method"] = "pdf_cell_text"
                continue
            interior = cell + (2, 2, -2, -2)
            if interior.is_empty:
                continue
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=interior)
            if len(set(pix.samples)) <= 2:
                continue
            asset = e.asset(pix.tobytes("png"), "image/png", "table_cell")
            c["cell_image_id"] = asset
            context = dict(
                document=e.document["filename"],
                section=section,
                caption=title,
                row=[v["text"] for v in row if v and v["text"]],
                source_type="table_cell",
            )
            result = read_figure(client, pix.tobytes("png"), "image/png", context)
            if result["status"] == "vision" and result["index"]:
                c["text"] = " ".join(
                    dict.fromkeys(
                        v for v in (result["literal"], result["knowledge"]) if v
                    )
                )
                c["method"] = "visual_model"
            note(
                e,
                "cell_" + result["status"],
                dict(loc, row=i, col=j),
                asset=asset,
                table_image=image,
                result=result,
                context=context,
            )
