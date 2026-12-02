"""Source positions for Markdown and DOCX. These formats have no physical PDF page."""

import base64
from html import escape
from io import BytesIO
import mimetypes
import posixpath
import re
from zipfile import ZipFile
from lxml import etree

from .evidence_tables import Tables, html_grid

IMAGE = re.compile(
    r'!\[([^\]]*)\]\(\s*(?:<([^>]+)>|([^)\s]+))(?:\s+"[^"]*")?\s*\)|<img\b[^>]*?\bsrc=["\']([^"\']+)["\'][^>]*>|(data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+)',
    re.I,
)
XML = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def attr(node, name):
    return node.get("{" + XML["w"] + "}" + name) if node is not None else None


def office_figure(e, blob, mime, section, loc, alt, context, client):
    from .evidence_pdf import read_figure

    if blob:
        asset = e.asset(blob, mime, "image")
        ctx = dict(
            document=e.document["filename"],
            section=list(section),
            caption=alt,
            **context,
        )
        result = read_figure(client, blob, mime, ctx)
        content = alt
        if result["status"] == "vision" and result["index"]:
            content = "\n".join(
                dict.fromkeys(
                    x for x in (alt, result["literal"], result["knowledge"]) if x
                )
            )
        e.audit.append(
            dict(
                reason="image_" + result["status"],
                locator=loc,
                asset=asset,
                context=ctx,
                result=result,
            )
        )
        e.add(
            "image",
            content,
            section,
            loc,
            "visual_model" if result["status"] == "vision" else "author_alt",
            asset,
        )
    else:
        e.audit.append(dict(reason="external_image_reference", locator=loc))
        e.add("caption", alt, section, loc, "author_alt")


def prepare_office(e, data, kind, client):
    if kind == "md":
        markdown(e, data.decode("utf-8-sig"), client)
    else:
        docx(e, data, client)


def markdown(e, text, client):
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    i = 0
    section = []
    tables = Tables()
    fence = None
    while i < len(lines):
        start = i
        line = lines[i].rstrip("\r\n")
        i += 1
        if not line.strip():
            continue
        loc = {
            "origin": "markdown",
            "paragraph": start,
            "char_start": offsets[start],
            "char_end": offsets[start] + len(line),
        }
        marker = re.match(r"^\s{0,3}(\x60{3,}|~{3,})", line)
        if marker and not fence:
            fence = marker[1][0]
        elif marker and marker[1][0] == fence:
            fence = None
        heading = (
            re.match(r"^(#{1,6})[ \t]+(.+?)\s*#*\s*$", line) if not fence else None
        )
        if heading:
            section = section[: len(heading[1]) - 1] + [heading[2]]
        markup = None
        if not fence and re.match(r"^\s*<table[\s>]", line, re.I):
            while not re.search(
                r"</table\s*>", "".join(lines[start:i]), re.I
            ) and i < len(lines):
                i += 1
            markup = "".join(lines[start:i]).rstrip("\r\n")
        elif (
            not fence
            and "|" in line
            and i < len(lines)
            and re.fullmatch(
                r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", lines[i].strip()
            )
        ):
            i += 1
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                i += 1

            def cells(row):
                return re.split(r"(?<!\\)\|", row.strip().strip("|"))

            rows = [cells(lines[start])] + [cells(row) for row in lines[start + 2 : i]]
            markup = (
                "<table>"
                + "".join(
                    "<tr>"
                    + "".join(
                        ("<th>" if j == 0 else "<td>")
                        + escape(v.strip())
                        + ("</th>" if j == 0 else "</td>")
                        for v in row
                    )
                    + "</tr>"
                    for j, row in enumerate(rows)
                )
                + "</table>"
            )
        if markup:
            loc["char_end"] = offsets[i]
            raw = "".join(lines[start:i]).encode()
            asset = e.asset(raw, "text/markdown", "table", ".md")
            grid, h, title = html_grid(markup)
            tables.emit(e, grid, h, title, [], section, loc, asset)
            continue
        pos = 0
        for m in IMAGE.finditer(line):
            if pos < m.start():
                e.add(
                    "text",
                    line[pos : m.start()],
                    section,
                    dict(
                        loc,
                        char_start=offsets[start] + pos,
                        char_end=offsets[start] + m.start(),
                    ),
                    "markdown",
                )
            ref = next(v for v in m.groups()[1:] if v)
            image = None
            mime = ""
            data = re.fullmatch(
                r"data:(image/[\w.+-]+);base64,([a-zA-Z0-9+/=\r\n]+)", ref, re.I
            )
            if data:
                mime = data[1]
                image = base64.b64decode(data[2], validate=True)
            office_figure(
                e,
                image,
                mime,
                section,
                dict(
                    loc,
                    char_start=offsets[start] + m.start(),
                    char_end=offsets[start] + m.end(),
                ),
                m[1] or "",
                dict(before=line[: m.start()][-420:], after=line[m.end() :][:420]),
                client,
            )
            pos = m.end()
        if pos < len(line):
            e.add(
                "heading" if heading else ("code" if fence else "text"),
                line[pos:],
                section,
                dict(loc, char_start=offsets[start] + pos),
                "markdown",
            )


def docx(e, data, client):
    tree = etree.XMLParser(resolve_entities=False, no_network=True)
    path = "word/document.xml"
    with ZipFile(BytesIO(data)) as archive:
        root = etree.fromstring(archive.read(path), tree)
        rel_name = "word/_rels/document.xml.rels"
        rels = {}
        if rel_name in archive.namelist():
            rels = {
                r.get("Id"): posixpath.normpath(posixpath.join("word", r.get("Target")))
                for r in etree.fromstring(archive.read(rel_name), tree)
                if r.get("TargetMode") != "External"
            }
        section = []
        tables = Tables()
        body = root.find("w:body", XML)
        outline_styles = {}
        if "word/styles.xml" in archive.namelist():
            styles = etree.fromstring(archive.read("word/styles.xml"), tree)
            for sty in styles.findall("w:style", XML):
                level = attr(sty.find("w:pPr/w:outlineLvl", XML), "val")
                if level and level.isdigit() and int(level) < 9:
                    outline_styles[attr(sty, "styleId")] = int(level) + 1
        for i, item in enumerate(body):
            loc = {"origin": path, "body_index": i}
            tag = etree.QName(item).localname
            if tag == "tbl":
                asset = e.asset(
                    etree.tostring(item), "application/xml", "table", ".xml"
                )
                rows = []
                active = {}
                for ri, tr in enumerate(item.findall("w:tr", XML)):
                    row = []
                    col = int(attr(tr.find("w:trPr/w:gridBefore", XML), "val") or 0)
                    for tc in tr.findall("w:tc", XML):
                        span = int(attr(tc.find("w:tcPr/w:gridSpan", XML), "val") or 1)
                        vm = tc.find("w:tcPr/w:vMerge", XML)
                        if (
                            vm is not None
                            and attr(vm, "val") != "restart"
                            and col in active
                        ):
                            cell = active[col]
                            cell["rowspan"] += 1
                        else:
                            txt = "\n".join(
                                "".join(p.itertext(tag="{" + XML["w"] + "}t"))
                                for p in tc.findall("w:p", XML)
                            ).strip()
                            cell = dict(
                                row=ri,
                                col=col,
                                rowspan=1,
                                colspan=span,
                                text=txt,
                                is_header=False,
                            )
                        if vm is not None:
                            active[col] = cell
                        else:
                            active.pop(col, None)
                        while len(row) < col:
                            row.append(None)
                        row.extend([cell] * span)
                        col += span
                    rows.append(row)
                width = max((len(r) for r in rows), default=0)
                if width:
                    hdr = 0
                    for tr in item.findall("w:tr", XML):
                        if tr.find("w:trPr/w:tblHeader", XML) is None:
                            break
                        hdr += 1
                    tables.emit(
                        e,
                        [r + [None] * (width - len(r)) for r in rows],
                        hdr or 1,
                        "",
                        [],
                        section,
                        loc,
                        asset,
                    )
                continue
            if tag != "p":
                continue
            nodes = item.xpath(".//w:t|.//w:tab|.//w:br|.//a:blip", namespaces=XML)
            text = "".join(n.text or "" for n in nodes)
            sty = attr(item.find("w:pPr/w:pStyle", XML), "val") or ""
            lev = attr(item.find("w:pPr/w:outlineLvl", XML), "val")
            h = re.search(r"(?:heading|标题)\s*([1-9])", sty, re.I)
            level = (
                int(lev) + 1
                if lev and lev.isdigit() and int(lev) < 9
                else outline_styles.get(sty) or (int(h[1]) if h else 0)
            )
            if level:
                section = section[: level - 1] + [text.strip()]
            pos = 0
            piece = []
            start = 0

            def emit():
                if piece:
                    e.add(
                        "heading" if level else "text",
                        "".join(piece),
                        section,
                        dict(loc, paragraph=i, char_start=start, char_end=pos),
                        "docx_xml",
                    )
                    piece.clear()

            for index, n in enumerate(nodes):
                node = etree.QName(n).localname
                if node == "blip":
                    emit()
                    rid = n.get("{" + XML["r"] + "}embed")
                    dest = rels.get(rid)
                    if dest and dest in archive.namelist():
                        raw = archive.read(dest)
                        office_figure(
                            e,
                            raw,
                            mimetypes.guess_type(dest)[0] or "application/octet-stream",
                            section,
                            dict(loc, paragraph=i, run=index, part_name=dest),
                            "",
                            dict(before=text[:pos][-420:], after=text[pos:][:420]),
                            client,
                        )
                    start = pos
                else:
                    val = n.text or (
                        "\t" if node == "tab" else "\n" if node == "br" else ""
                    )
                    piece.append(val)
                    pos += len(val)
            emit()
