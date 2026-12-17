"""MinerU 4.2.3 based PDF -> page Markdown pipeline with figure vision.

The module runs in the isolated MinerU Python environment.  It is the single
parser used by both the RAG document worker (``rag.documents``) and the manual
export command (``rag.manual_export``).  It keeps MinerU in charge of the real
layout/OCR/tables, renders figures as page crops, asks the operator's vision
endpoint to read figure text, and writes a resumable per-page JSON tree.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader

from . import chunking, corrections
from .vision import PROMPT_VERSION, VisionClient, VisionConfig

logger = logging.getLogger("interviewmate.pdf_pipeline")

SCHEMA = "interviewmate.manual-vision.v1"
FIGURE_CAPTION = re.compile(r"(?:图|Figure|Fig\.?)\s*[0-9一二三四五六七八九十]+", re.I)
CAPTION_TYPES = {"image_caption", "table_caption", "chart_caption"}
FOOTNOTE_TYPES = {"image_footnote", "table_footnote", "chart_footnote"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_text(path: Path, text: str):
    _atomic_write(path, text.encode("utf-8"))


def atomic_bytes(path: Path, payload: bytes):
    _atomic_write(path, payload)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_slug(name: str) -> str:
    stem = Path(name).stem
    slug = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", stem, flags=re.UNICODE).strip("-._")
    return slug[:120] or "manual"


def clamp_bbox(bbox) -> tuple[float, float, float, float] | None:
    if not bbox or len(bbox) != 4:
        return None
    values = []
    for value in bbox:
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            return None
    x0, y0, x1, y1 = values
    x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
    y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
    if x1 - x0 < 0.002 or y1 - y0 < 0.002:
        return None
    return x0, y0, x1, y1


def box_area(box) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def intersection_area(left, right) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def union_box(boxes):
    return (
        min(box[0] for box in boxes), min(box[1] for box in boxes),
        max(box[2] for box in boxes), max(box[3] for box in boxes),
    )


def expand_box(box, pad: float):
    return (
        max(0.0, box[0] - pad), max(0.0, box[1] - pad),
        min(1.0, box[2] + pad), min(1.0, box[3] + pad),
    )


def cluster_paths(paths, pad: float = 0.012):
    """Cluster path boxes and keep how many primitives each cluster contains."""
    pending = [box for box in paths if box and box_area(box) >= 0.0003 and box_area(box) < 0.90]
    groups = []
    while pending:
        current = pending.pop()
        members = [current]
        merged = True
        while merged:
            merged = False
            expanded = expand_box(union_box(members), pad)
            for index, candidate in enumerate(pending):
                if intersection_area(expanded, candidate) > 0:
                    members.append(candidate)
                    pending.pop(index)
                    merged = True
                    break
        box = union_box(members)
        if box_area(box) >= 0.006 and (len(members) >= 3 or box_area(box) >= 0.03):
            groups.append({"bbox": box, "paths": len(members)})
    return groups


def covered(box, covers) -> bool:
    area = box_area(box)
    if area <= 0:
        return True
    for cover in covers:
        if intersection_area(box, cover) / area >= 0.55:
            return True
    return False


def object_bbox(obj, width: float, height: float):
    try:
        left, bottom, right, top = obj.get_bounds()
    except Exception:
        return None
    if width <= 0 or height <= 0:
        return None
    box = (
        max(0.0, min(1.0, left / width)),
        max(0.0, min(1.0, 1.0 - top / height)),
        max(0.0, min(1.0, right / width)),
        max(0.0, min(1.0, 1.0 - bottom / height)),
    )
    return clamp_bbox(box)


def geometry_for_page(pdf_page, width: float, height: float, visual_boxes, table_boxes, page_text):
    embedded = 0
    paths = []
    try:
        objects = list(pdf_page.get_objects())
    except Exception:
        objects = []
    for obj in objects:
        kind = getattr(obj, "type", None)
        if kind == 3:
            embedded += 1
        elif kind == 2:
            box = object_bbox(obj, width, height)
            if box is not None:
                paths.append(box)
    groups = cluster_paths(paths)
    uncovered = [
        group for group in groups
        if not covered(group["bbox"], visual_boxes) and not covered(group["bbox"], table_boxes)
    ]
    caption = bool(FIGURE_CAPTION.search(page_text or ""))
    needs_scan = bool(uncovered)
    if caption and not visual_boxes:
        needs_scan = True
    if embedded > len(visual_boxes):
        # MinerU merged adjacent bitmaps or skipped one; a page scan is cheap and
        # makes the "embedded image count is not figure count" check explicit.
        needs_scan = True
    return {
        "embedded_bitmaps": embedded,
        "visual_blocks": len(visual_boxes),
        "vector_paths": len(paths),
        "vector_clusters": len(groups),
        "uncovered_clusters": [
            {"bbox": [round(value, 4) for value in group["bbox"]], "paths": group["paths"]}
            for group in uncovered
        ],
        "figure_caption_text": caption,
        "needs_page_scan": needs_scan,
    }


def span_text(spans) -> str:
    parts = []
    for span in spans or []:
        kind = str(getattr(span, "type", ""))
        if kind == "hyperlink":
            parts.append(span_text(getattr(span, "content", [])))
        else:
            content = getattr(span, "content", "")
            if isinstance(content, str):
                parts.append(content)
    return "".join(parts)


def block_plain_text(block) -> str:
    content = getattr(block, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        if content and hasattr(content[0], "type"):
            return span_text(content).strip()
        return "\n".join(block_plain_text(child) for child in content).strip()
    return ""


def annotation_text(block) -> str:
    parts = []
    for child in getattr(block, "content", []) or []:
        kind = str(getattr(child, "type", ""))
        if kind in CAPTION_TYPES or kind in FOOTNOTE_TYPES:
            text = span_text(getattr(child, "content", [])).strip()
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def first_body(block):
    for child in getattr(block, "content", []) or []:
        if str(getattr(child, "type", "")) in {"image_body", "table_body", "chart_body"}:
            return child
    return None


def render_mini(middle_json, page, block) -> str:
    from mineru import ParseResult

    mini_page = page.model_copy(update={"blocks": [block]})
    mini = ParseResult(middle_json=middle_json.model_copy(update={"pages": [mini_page]}))
    try:
        return mini.markdown().strip()
    except Exception:
        return block_plain_text(block)


def decode_image(value: str | None) -> bytes | None:
    if not value:
        return None
    payload = value
    if payload.startswith("data:"):
        _, payload = payload.split(",", 1)
    try:
        return base64.b64decode(payload, validate=False)
    except (ValueError, TypeError):
        return None


def image_extension(payload: bytes) -> str:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if payload.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if payload.startswith(b"GIF8"):
        return ".gif"
    if payload[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tiff"
    return ".png"


def normalize_rgb(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA", "P"}:
        background = Image.new("RGB", image.size, "white")
        converted = image.convert("RGBA")
        background.paste(converted, mask=converted.split()[-1])
        return background
    return image.convert("RGB")


def save_pil(image: Image.Image, path: Path, image_format: str = "PNG", quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    normalize_rgb(image).save(buffer, format=image_format, quality=quality)
    payload = buffer.getvalue()
    atomic_bytes(path, payload)
    return payload


def crop_bounds(box, width: int, height: int, pad: float = 0.004):
    x0, y0, x1, y1 = box
    left = max(0, int((x0 - pad) * width))
    top = max(0, int((y0 - pad) * height))
    right = min(width, int((x1 + pad) * width))
    bottom = min(height, int((y1 + pad) * height))
    if right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def render_pdf_page(page, target_scale: float = 2.6) -> tuple[Image.Image, float]:
    width, height = page.get_size()
    scale = min(target_scale, 4200 / max(width, height, 1.0))
    scale = max(scale, 1.0)
    bitmap = page.render(scale=scale)
    return normalize_rgb(bitmap.to_pil()), scale


def downscale(image: Image.Image, limit: int = 2200) -> Image.Image:
    longest = max(image.size)
    if longest <= limit:
        return image
    ratio = limit / longest
    return image.resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))), Image.LANCZOS)


def link_for(name: str, mode: str) -> str:
    if mode == "ingest":
        return ""
    return f"images/{name}"


def figure_marker(label: str, caption: str, mode: str, filename: str) -> str:
    caption_text = caption.replace("\n", " ").strip()
    if mode == "ingest":
        return f"【图 {label}】{caption_text or '手册插图'}"
    alt = f"图 {label}：{caption_text or '手册插图'}".replace("]", "\\]")
    return f"![{alt}](images/{filename})"


def vision_note(result, label: str, kind: str) -> str:
    title = "整页图示识读" if kind == "page" else "图示识读"
    if result.error:
        return (
            f"> **{title}失败（{label}）**\n>\n"
            f"> 视觉端点未返回可用结果（`{result.error}`）。本页正文与 MinerU OCR 仍保留；"
            "请人工核对图中文字。"
        )
    body = "\n".join(f"> {line}" if line.strip() else ">" for line in result.text.splitlines())
    cached = "（缓存命中，未重复请求）" if result.cached else ""
    return (
        f"> **{title}（{label}）**{cached}\n>\n"
        "> _模型识读，可能存在个别误差；原文不明确处已按 [不确定: …] 标注。_\n>\n"
        f"{body}"
    )


def ocr_details(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return (
        "<details>\n<summary>MinerU OCR 图中文字（供与识图结果核对）</summary>\n\n"
        f"{text}\n\n</details>"
    )


def ocr_ingest(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    return f"【MinerU OCR 图中文字】\n{text}"


def demote_headings(markdown: str, levels: int = 1) -> str:
    output = []
    fenced = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            output.append(line)
            continue
        if not fenced:
            match = re.match(r"^(#{1,5})(\s+)", line)
            if match and len(match.group(1)) <= 5:
                line = "#" * min(6, len(match.group(1)) + levels) + line[len(match.group(1)):]
        output.append(line)
    return "\n".join(output)


def page_title_from_document(reader: PdfReader, first_page, fallback: str) -> str:
    try:
        metadata_title = (reader.metadata.title or "").strip()
    except Exception:
        metadata_title = ""
    if metadata_title and len(metadata_title) <= 200 and metadata_title.lower() not in {
        "untitled", "untitled document", "无标题", "none",
    }:
        return metadata_title
    for block in getattr(first_page, "blocks", []) or []:
        if str(getattr(block, "type", "")) in {"doc_title", "paragraph_title"}:
            text = block_plain_text(block)
            if text:
                return text[:200]
    return fallback


@dataclass
class PageResult:
    number: int
    ingest: str
    export: str
    info: dict
    raw_ingest: str = ""
    raw_export: str = ""
    correction: dict | None = None


def apply_review(result: PageResult, review_corrections, source_sha: str) -> PageResult:
    entry = corrections.correction_for(review_corrections, source_sha, result.number)
    if entry is None:
        return result
    raw_ingest = result.raw_ingest or result.ingest
    raw_export = result.raw_export or result.export
    ingest, export, raw_ingest, raw_export = entry.apply(raw_ingest, raw_export)
    info = dict(result.info)
    info["reviewed"] = {
        "reviewed_at": entry.reviewed_at,
        "note": entry.note,
        "replacements": len(entry.replacements),
    }
    return PageResult(
        result.number, ingest, export, info, raw_ingest, raw_export,
        {"reviewed_at": entry.reviewed_at, "note": entry.note,
         "replacements": len(entry.replacements)},
    )


def process_page(number, page, middle_json, pdf_page, render, client, cfg, policy):
    width, height = render.size
    blocks = sorted(
        page.blocks,
        key=lambda block: (
            block.index if getattr(block, "index", None) is not None else 10 ** 9,
            (block.bbox or (0, 0, 0, 0))[1],
            (block.bbox or (0, 0, 0, 0))[0],
        ),
    )
    visual_boxes, table_boxes = [], []
    for block in blocks:
        box = clamp_bbox(getattr(block, "bbox", None))
        if box is None:
            continue
        if str(getattr(block, "type", "")) in {"image", "chart"}:
            visual_boxes.append(box)
        elif str(getattr(block, "type", "")) == "table":
            table_boxes.append(box)

    page_text = "\n".join(block_plain_text(block) for block in blocks)
    geometry = geometry_for_page(pdf_page, *pdf_page.get_size(), visual_boxes, table_boxes, page_text)
    full_page = policy["mode"] == "full"
    if policy["mode"] == "auto":
        full_page = bool(geometry["needs_page_scan"])
    if policy["mode"] == "figures" or not policy["vision_enabled"]:
        full_page = False

    scans = []
    if full_page:
        anchor = min(
            [item["bbox"][1] for item in geometry["uncovered_clusters"]]
            or [box[1] for box in visual_boxes]
            or [0.15]
        )
        scans.append({"anchor": anchor, "kind": "page", "reason": "vector_or_figure_check"})
    scans.sort(key=lambda item: item["anchor"])

    ingest_parts, export_parts, assets, failures = [], [], [], []
    calls = hits = uncertain = 0
    full_page_scans = 0
    figure_seq = table_seq = 0

    def record_assets(name, payload, kind, source, bbox, vision=None):
        assets.append({
            "path": f"images/{name}",
            "kind": kind,
            "source": source,
            "bbox": [round(value, 4) for value in bbox] if bbox else None,
            "sha256": sha256_bytes(payload),
            "bytes": len(payload),
            "vision": vision,
        })

    def take_scan(scan):
        nonlocal calls, hits, uncertain, full_page_scans
        full_page_scans += 1
        full_image = downscale(render, 2400)
        budget = io.BytesIO()
        full_image.save(budget, format="JPEG", quality=88)
        payload = budget.getvalue()
        name = f"p{number:03d}-page.jpg"
        atomic_bytes(cfg["images"] / name, payload)
        record_assets(name, payload, "page_scan", "page_render", None)
        result = client.describe(
            payload, "image/jpeg", kind="page", page=number,
            caption="整页（矢量图/图注核查）",
        ) if policy["vision_enabled"] else None
        if result is not None:
            if result.cached:
                hits += 1
            elif result.error:
                failures.append({"page": number, "kind": "page_scan", "asset": name, "error": result.error})
            else:
                calls += 1
            if result.uncertain:
                uncertain += 1
            note = vision_note(result, f"p{number:03d}-page", "page")
        else:
            note = "> **[未识图]** 检测到未被独立图块覆盖的矢量图/图注；视觉端点未启用，请人工核对。"
        ingest_parts.append(f"【整页图示 p{number:03d}】整页矢量图核查")
        ingest_parts.append(note)
        export_parts.append(f"![整页图示 p{number:03d}](images/{name})")
        export_parts.append(note)

    pending_scans = list(scans)
    for block in blocks:
        block_type = str(getattr(block, "type", ""))
        box = clamp_bbox(getattr(block, "bbox", None)) or (0.0, 0.0, 0.0, 0.0)
        while pending_scans and pending_scans[0]["anchor"] <= box[1] + 1e-6:
            take_scan(pending_scans.pop(0))

        if block_type == "image":
            figure_seq += 1
            label = f"p{number:03d}-fig{figure_seq:02d}"
            body = first_body(block)
            caption = annotation_text(block)
            original = decode_image(getattr(body, "image_base64", None)) if body else None
            if original is not None:
                extension = image_extension(original)
                filename = label + "-original" + extension
                atomic_bytes(cfg["images"] / filename, original)
                record_assets(filename, original, "image", "mineru_image_base64", box)
            else:
                bounds = crop_bounds(box, width, height)
                crop = render.crop(bounds) if bounds else render
                extension = ".jpg"
                filename = label + ".jpg"
                payload = save_pil(crop, cfg["images"] / filename, "JPEG")
                record_assets(filename, payload, "image", "page_crop", box)

            vision_payload = None
            vision_mime = "image/jpeg"
            bounds = crop_bounds(box, width, height, pad=0.006)
            if bounds:
                crop = render.crop(bounds)
                vision_buffer = io.BytesIO()
                normalize_rgb(crop).save(vision_buffer, format="JPEG", quality=92)
                vision_payload = vision_buffer.getvalue()
                vision_name = label + "-vision.jpg"
                atomic_bytes(cfg["images"] / vision_name, vision_payload)
                record_assets(vision_name, vision_payload, "vision_crop", "page_crop", box)
            if vision_payload is None and original is not None:
                vision_payload = original
                vision_mime = "image/png" if image_extension(original) == ".png" else "image/jpeg"

            ingest_parts.append(figure_marker(label, caption, "ingest", filename))
            export_parts.append(figure_marker(label, caption, "export", filename))
            ocr = (getattr(body, "content", "") or "").strip() if body else ""
            if ocr:
                ingest_parts.append(ocr_ingest(ocr))
                export_parts.append(ocr_details(ocr))
            if caption:
                export_parts.append(f"*{caption}*")
            if vision_payload and policy["vision_enabled"]:
                result = client.describe(vision_payload, vision_mime, kind="figure",
                                         page=number, caption=caption)
                if result.cached:
                    hits += 1
                elif result.error:
                    failures.append({"page": number, "kind": "figure", "asset": label, "error": result.error})
                else:
                    calls += 1
                note = vision_note(result, label, "figure")
                ingest_parts.append(note)
                export_parts.append(note)

        elif block_type in {"table", "chart"}:
            rendered = render_mini(middle_json, page, block)
            body = first_body(block)
            caption = annotation_text(block)
            if block_type == "table":
                table_seq += 1
                label = f"p{number:03d}-table{table_seq:02d}"
                original = decode_image(getattr(body, "image_base64", None)) if body else None
                if original is None:
                    bounds = crop_bounds(box, width, height)
                    if bounds:
                        original = save_pil(render.crop(bounds), cfg["images"] / f"{label}.jpg", "JPEG")
                        filename = f"{label}.jpg"
                    else:
                        original, filename = None, ""
                else:
                    extension = image_extension(original)
                    filename = label + extension
                    atomic_bytes(cfg["images"] / filename, original)
                if original is not None:
                    record_assets(filename, original, "table", "mineru_table_image", box)
            else:
                label = f"p{number:03d}-chart{figure_seq + 1:02d}"
                figure_seq += 1
                filename = ""

            if rendered:
                ingest_parts.append(rendered)
                export_parts.append(demote_headings(rendered))
            elif caption:
                ingest_parts.append(caption)
                export_parts.append(caption)
            if caption and caption not in rendered:
                ingest_parts.append(caption)
                export_parts.append(caption)
            if filename:
                export_parts.append(f"> 表格原图：[{filename}](images/{filename})")

            if block_type == "chart" and policy["vision_enabled"]:
                bounds = crop_bounds(box, width, height, pad=0.006)
                if bounds:
                    crop = render.crop(bounds)
                    vision_buffer = io.BytesIO()
                    normalize_rgb(crop).save(vision_buffer, format="JPEG", quality=92)
                    vision_payload = vision_buffer.getvalue()
                    result = client.describe(vision_payload, "image/jpeg", kind="figure",
                                             page=number, caption=caption)
                    if result.cached:
                        hits += 1
                    elif result.error:
                        failures.append({"page": number, "kind": "chart", "asset": label, "error": result.error})
                    else:
                        calls += 1
                    note = vision_note(result, label, "figure")
                    ingest_parts.append(note)
                    export_parts.append(note)

        else:
            rendered = render_mini(middle_json, page, block)
            if rendered:
                ingest_parts.append(rendered)
                export_parts.append(demote_headings(rendered))

    while pending_scans:
        take_scan(pending_scans.pop(0))

    ingest_body = "\n\n".join(part for part in ingest_parts if part).strip()
    export_body = "\n\n".join(part for part in export_parts if part).strip()
    if not ingest_body:
        ingest_body = "*（本页无可提取文字）*"
        export_body = export_body or ingest_body

    info = {
        "page": number,
        "blocks": len(blocks),
        "visual_blocks": len(visual_boxes),
        "tables": len(table_boxes),
        "images": figure_seq,
        "vision_calls": calls,
        "vision_cache_hits": hits,
        "vision_failures": failures,
        "uncertain": uncertain,
        "full_page_scans": full_page_scans,
        "geometry": geometry,
        "assets": assets,
        "text_chars": len(ingest_body),
        "assets_count": len(assets),
    }
    return PageResult(number, ingest_body, f"## 第 {number} 页\n\n{export_body}", info)


def build_book_markdown(title, filename, source_sha, manifest, pages):
    summary = manifest["summary"]
    vision = manifest["vision"]
    lines = [
        f"# {title}",
        "",
        f"> 来源：`{filename}`（SHA-256 `{source_sha[:12]}…`）  ",
        f"> 页数：{summary['pages']}/{summary['expected_pages']}（PDF 共 {summary['pdf_pages']} 页）"
        f" · 图块：{summary['visual_blocks']} · 表格：{summary['tables']} "
        f"· 内嵌位图：{summary['embedded_bitmaps']} · 矢量路径：{summary['vector_paths']}  ",
    ]
    if summary.get("missing_pages"):
        lines.append(
            f"> **缺页警告**：MinerU 未返回以下页：{', '.join(map(str, summary['missing_pages']))}；"
            "这些页未写入本文件，请勿把它们当作空页。  "
        )
    if vision["enabled"]:
        lines.append(
            f"> 识图：{vision['model']}（调用 {vision['calls']}，缓存命中 {vision['cache_hits']}，"
            f"失败 {vision['failures']}）  "
        )
    else:
        lines.append("> 识图：未启用（未配置视觉端点）  ")
    lines.extend([
        f"> 解析：MinerU {manifest['parser']['mineru']} flash；识图文字为模型识读，可能存在个别误差；"
        "原文不明确处已标注 `[不确定: …]`。  ",
        f"> 生成：{manifest['finished_at']}",
        "",
        "---",
        "",
    ])
    for page in pages:
        lines.append(page.export)
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_progress(path: Path, payload):
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MinerU PDF -> Markdown with figure vision")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=("ingest", "export", "both"), default="both")
    parser.add_argument("--vision", choices=("auto", "off", "figures", "full"), default="auto")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit-pages", type=int, default=0)
    parser.add_argument("--book-id", default="")
    parser.add_argument("--corrections", default=os.environ.get("RAG_PDF_CORRECTIONS", ""))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source = Path(args.input).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not source.is_file():
        logger.error("input PDF does not exist: %s", source)
        return 2
    if source.suffix.lower() != ".pdf":
        logger.error("only PDF input is supported by this pipeline: %s", source.name)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    images = out / "images"
    pages_dir = out / "pages"
    images.mkdir(exist_ok=True)
    pages_dir.mkdir(exist_ok=True)
    source_sha = sha256_file(source)
    book_id = args.book_id or safe_slug(source.name)
    cache_dir = Path(os.environ.get("RAG_VISION_CACHE_DIR")
                     or Path(__file__).resolve().parent.parent / "vision-cache")
    vision_config = VisionConfig.from_env(cache_dir)
    vision_enabled = args.vision != "off" and vision_config.enabled
    policy = {
        "mode": "off" if args.vision == "off" else args.vision,
        "vision_enabled": vision_enabled,
        "vision_model": vision_config.model if vision_enabled else "",
    }
    review_corrections = corrections.load_corrections(args.corrections)
    review_sha = sha256_file(Path(args.corrections)) if args.corrections else ""
    started = time.time()
    manifest_path = out / "manifest.json"
    previous = {}

    if args.resume and not args.force and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            previous = {}
        previous_policy = previous.get("policy") or {}
        pdf_pages = previous.get("source", {}).get("pages", 0)
        requested_pages = min(pdf_pages, max(1, args.limit_pages)) if args.limit_pages else pdf_pages
        from .preprocess import PDF_INDEX_CLEANING_VERSION, SECTION_CHUNK_VERSION
        from .section_chunks import configured_overlap

        outputs = ["pages.json"] if args.mode == "ingest" else ["pages.json", "book.md", "chunks.jsonl", "blocks.jsonl", "document.json", "retrieval.md", "audit.jsonl"]
        if (previous.get("source", {}).get("sha256") == source_sha
                and previous.get("status") == "complete"
                and not previous.get("missing_pages")
                and requested_pages > 0 and len(previous.get("pages", [])) == requested_pages
                and all((out / filename).is_file() for filename in outputs)
                and (args.mode == "ingest" or previous.get("back_index_cleaning_version") == PDF_INDEX_CLEANING_VERSION)
                and (args.mode == "ingest" or (previous.get("section_chunk_version") == SECTION_CHUNK_VERSION
                                               and previous.get("chunk_overlap") == configured_overlap()))
                and previous.get("review", {}).get("sha256", "") == review_sha
                and previous_policy.get("vision_mode") == policy["mode"]
                and previous_policy.get("vision_model") == policy["vision_model"]):
            logger.info("resume: %s already complete", book_id)
            print(json.dumps(previous, ensure_ascii=False))
            return 0

    reader = PdfReader(str(source))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            pass
    pdf_pages = len(reader.pages)
    expected_pages = min(pdf_pages, max(1, args.limit_pages)) if args.limit_pages else pdf_pages

    logger.info("parsing %s (%d PDF pages) with MinerU flash", source.name, pdf_pages)
    from mineru import parse

    parse_started = time.perf_counter()
    result = parse(str(source), tier="flash", ocr_mode="txt", page_range="all")
    parse_seconds = round(time.perf_counter() - parse_started, 2)
    pages_by_number = {
        page.page_idx + 1: page for page in result.pages
        if 0 <= page.page_idx < pdf_pages
    }
    missing_pages = [number for number in range(1, expected_pages + 1) if number not in pages_by_number]
    extra_pages = sorted(number for number in pages_by_number if number > expected_pages)
    if missing_pages:
        logger.error(
            "MinerU returned %d of %d expected pages; missing middle/end pages: %s",
            len(pages_by_number), expected_pages,
            ",".join(map(str, missing_pages[:40])),
        )
    if extra_pages:
        logger.warning("MinerU returned pages beyond the requested range: %s", ",".join(map(str, extra_pages[:20])))

    first_number = min(pages_by_number) if pages_by_number else 1
    title = page_title_from_document(
        reader, pages_by_number.get(first_number), source.stem,
    )

    client = VisionClient(vision_config)
    if not vision_enabled:
        logger.warning("vision is disabled or not configured; text/tables/images will still be exported")

    pdf = pdfium.PdfDocument(str(source))
    page_results = []
    reuse = args.resume and not args.force
    try:
        for page_number in range(1, expected_pages + 1):
            if page_number in missing_pages:
                continue
            page_json_path = pages_dir / f"page-{page_number:03d}.json"
            if reuse and page_json_path.is_file():
                try:
                    existing = json.loads(page_json_path.read_text(encoding="utf-8"))
                    if (existing.get("source_sha256") == source_sha
                            and existing.get("status") == "ok"
                            and existing.get("policy") == {
                                "mode": policy["mode"],
                                "vision_enabled": policy["vision_enabled"],
                                "vision_model": policy["vision_model"],
                            }):
                        reused = PageResult(
                            page_number, existing["ingest_markdown"], existing["export_markdown"], existing["info"],
                            existing.get("raw_ingest_markdown", ""),
                            existing.get("raw_export_markdown", ""),
                            existing.get("correction"),
                        )
                        page_results.append(apply_review(reused, review_corrections, source_sha))
                        logger.info("page %d/%d reused from disk", page_number, expected_pages)
                        continue
                    if existing.get("status") == "vision_error":
                        logger.info("page %d/%d has vision errors; retrying", page_number, expected_pages)
                except (ValueError, KeyError):
                    pass

            pdf_page = pdf[page_number - 1]
            render, _ = render_pdf_page(pdf_page)
            page = pages_by_number[page_number]
            page_result = process_page(
                page_number, page, result.middle_json, pdf_page, render, client, {
                    "images": images,
                }, policy,
            )
            page_result = apply_review(page_result, review_corrections, source_sha)
            page_results.append(page_result)
            page_status = "vision_error" if page_result.info["vision_failures"] else "ok"
            record = {
                "schema": SCHEMA,
                "page": page_number,
                "source_sha256": source_sha,
                "status": page_status,
                "policy": {
                    "mode": policy["mode"],
                    "vision_enabled": policy["vision_enabled"],
                    "vision_model": policy["vision_model"],
                },
                "ingest_markdown": page_result.ingest,
                "export_markdown": page_result.export,
                "raw_ingest_markdown": page_result.raw_ingest or page_result.ingest,
                "raw_export_markdown": page_result.raw_export or page_result.export,
                "correction": page_result.correction,
                "info": page_result.info,
            }
            atomic_text(page_json_path, json.dumps(record, ensure_ascii=False, indent=2))
            page_file = pages_dir / f"page-{page_number:03d}.md"
            atomic_text(page_file, page_result.export.replace("](images/", "](../images/"))
            write_progress(out / "progress.json", {
                "book_id": book_id, "page": page_number, "pages": expected_pages,
                "missing_pages": missing_pages, "status": "processing", "updated_at": utc_now(),
            })
            logger.info(
                "page %d/%d blocks=%d visual=%d vision=%d/%d",
                page_number, expected_pages, page_result.info["blocks"],
                page_result.info["visual_blocks"], page_result.info["vision_calls"],
                page_result.info["vision_calls"] + page_result.info["vision_cache_hits"],
            )
    finally:
        client.close()
        pdf.close()

    serial_assets = []
    failures = []
    summary = {
        "pages": len(page_results),
        "pdf_pages": pdf_pages,
        "expected_pages": expected_pages,
        "missing_pages": missing_pages,
        "visual_blocks": 0,
        "tables": 0,
        "images": 0,
        "embedded_bitmaps": 0,
        "vector_paths": 0,
        "vector_clusters": 0,
        "uncovered_clusters": 0,
        "full_page_scans": 0,
        "vision_calls": 0,
        "vision_cache_hits": 0,
        "vision_failures": 0,
        "uncertain_pages": 0,
        "corrected_pages": 0,
        "assets": 0,
        "text_chars": 0,
    }
    for page_result in page_results:
        info = page_result.info
        summary["visual_blocks"] += info["visual_blocks"]
        summary["tables"] += info["tables"]
        summary["images"] += info["images"]
        geometry = info["geometry"]
        summary["embedded_bitmaps"] += geometry["embedded_bitmaps"]
        summary["vector_paths"] += geometry["vector_paths"]
        summary["vector_clusters"] += geometry["vector_clusters"]
        summary["uncovered_clusters"] += len(geometry["uncovered_clusters"])
        summary["full_page_scans"] += info["full_page_scans"]
        summary["vision_calls"] += info["vision_calls"]
        summary["vision_cache_hits"] += info["vision_cache_hits"]
        summary["text_chars"] += info["text_chars"]
        summary["assets"] += info["assets_count"]
        summary["uncertain_pages"] += 1 if info.get("uncertain") else 0
        summary["corrected_pages"] += 1 if page_result.correction else 0
        if info["vision_failures"]:
            failures.extend(info["vision_failures"])
        serial_assets.extend(info["assets"])

    summary["vision_failures"] = len(failures)
    complete = not missing_pages and len(page_results) == expected_pages and not failures
    partial = bool(args.limit_pages and expected_pages < pdf_pages)
    status = "complete" if complete else ("partial" if partial and not missing_pages else "incomplete")
    manifest = {
        "schema": SCHEMA,
        "status": status,
        "book_id": book_id,
        "source": {
            "filename": source.name,
            "sha256": source_sha,
            "bytes": source.stat().st_size,
            "pages": pdf_pages,
        },
        "missing_pages": missing_pages,
        "parser": {
            "mineru": package_version("mineru"),
            "tier": "flash",
            "ocr_mode": "txt",
            "parse_seconds": parse_seconds,
            "pipeline": "interviewmate-pdf-pipeline-v1",
        },
        "review": {
            "corrected_pages": summary["corrected_pages"],
            "source": args.corrections or "",
            "sha256": review_sha,
        },
        "vision": {
            "enabled": vision_enabled,
            "model": vision_config.model if vision_enabled else "",
            "prompt_version": PROMPT_VERSION,
            "mode": policy["mode"],
            "calls": summary["vision_calls"],
            "cache_hits": summary["vision_cache_hits"],
            "failures": summary["vision_failures"],
        },
        "policy": {
            "vision_mode": policy["mode"],
            "vision_model": policy["vision_model"],
            "full_page_rule": (
                "full" if policy["mode"] == "full" else
                "vector_uncovered_or_caption_or_merged_bitmaps" if policy["mode"] == "auto" else
                "never" if policy["mode"] == "figures" else "off"
            ),
        },
        "summary": summary,
        "pages": [
            {
                key: page_result.info[key]
                for key in ("page", "blocks", "visual_blocks", "tables", "images",
                            "vision_calls", "vision_cache_hits", "full_page_scans",
                            "text_chars", "assets_count", "uncertain")
            } | {"failures": page_result.info["vision_failures"]}
            for page_result in page_results
        ],
        "assets": serial_assets,
        "failures": failures,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "finished_at": utc_now(),
        "outputs": {
            "markdown": "book.md" if args.mode in {"export", "both"} else "",
            "pages_dir": "pages",
            "images_dir": "images",
            "chunks": "chunks.jsonl" if args.mode in {"export", "both"} else "",
        },
    }

    pages_for_chunks = [(page_result.number, page_result.ingest) for page_result in page_results]
    atomic_text(out / "pages.json", json.dumps(pages_for_chunks, ensure_ascii=False))
    if args.mode in {"export", "both"}:
        from .preprocess import build
        book=out/"book.md"
        # A previously exported human edition can contain reviewed annotations.
        # Preserve that original when upgrading a completed export of this PDF.
        preserve=bool(args.resume and not args.force and manifest_path.exists() and book.is_file()
                      and previous.get("source",{}).get("sha256")==source_sha
                      and previous.get("status")=="complete" and len(previous.get("pages",()))==expected_pages)
        if not preserve:
            atomic_text(book,build_book_markdown(title,source.name,source_sha,manifest,page_results))
        with VisionClient(vision_config) as v:
            evidence,chunks=build(source,out,middle=result.middle_json.model_dump(mode="json",by_alias=True),
                                  raw_markdown=book.read_bytes(),pages=[p.number for p in page_results],
                                  client=v if vision_enabled else None,corrections=review_corrections)
        manifest["summary"]["chunks"]=len(chunks)
        manifest["back_index_cleaning_version"] = evidence.document["back_index_cleaning_version"]
        manifest["section_chunk_version"] = evidence.document["section_chunk_version"]
        manifest["chunk_overlap"] = evidence.document["chunk_overlap"]
        manifest["summary"]["vision_chunks"]=sum("image" in c["content_types"] for c in chunks)
        manifest["outputs"].update(retrieval="retrieval.md",blocks="blocks.jsonl",document="document.json",audit="audit.jsonl")
        if any(a["reason"] in {"image_vision_failed","image_vision_invalid","cell_vision_failed","cell_vision_invalid",
                               "historical_review_requires_reconciliation"} for a in evidence.audit):
            manifest["status"]="incomplete"

    manifest["finished_at"] = utc_now()
    atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    write_progress(out / "progress.json", {
        "book_id": book_id, "page": len(page_results), "pages": expected_pages,
        "missing_pages": missing_pages, "status": status, "updated_at": utc_now(),
    })
    print(json.dumps({
        "book_id": book_id,
        "status": manifest["status"],
        "pages": manifest["summary"]["pages"],
        "pdf_pages": manifest["summary"]["pdf_pages"],
        "expected_pages": manifest["summary"]["expected_pages"],
        "missing_pages": manifest["summary"]["missing_pages"],
        "visual_blocks": manifest["summary"]["visual_blocks"],
        "images": manifest["summary"]["images"],
        "tables": manifest["summary"]["tables"],
        "embedded_bitmaps": manifest["summary"]["embedded_bitmaps"],
        "vector_paths": manifest["summary"]["vector_paths"],
        "uncovered_clusters": manifest["summary"]["uncovered_clusters"],
        "vision_calls": manifest["summary"]["vision_calls"],
        "vision_cache_hits": manifest["summary"]["vision_cache_hits"],
        "vision_failures": manifest["summary"]["vision_failures"],
        "chunks": manifest["summary"].get("chunks"),
        "output": str(out),
    }, ensure_ascii=False))
    return 2 if missing_pages or manifest["status"]=="incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
