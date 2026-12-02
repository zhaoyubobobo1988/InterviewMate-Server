"""Independent PDF text-layer comparison; mismatches are review candidates."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import pymupdf

from rag.evidence import jsonl, read_lines
from rag.evidence_pdf import key, page_lines, rect_for, LEADER


def audit(root, source):
    root = Path(root)
    totals = {}
    differences = []
    for folder in sorted(root.iterdir()):
        if not (folder / "document.json").is_file():
            continue
        doc = json.loads((folder / "document.json").read_text(encoding="utf8"))
        blocks = read_lines(folder / "blocks.jsonl")
        log = read_lines(folder / "audit.jsonl")
        bodies = defaultdict(list)
        skip = defaultdict(list)
        refs = defaultdict(list)
        for b in blocks:
            p = b["pdf_page_number"]
            bodies[p].append(b["content"])
            if b["content_type"] in {
                "table_row",
                "image",
                "formula",
                "code",
                "table_text",
            }:
                skip[p].append(("table_or_figure", b["bbox"]))
        for a in log:
            p = a.get("locator", {}).get("pdf_page_number")
            rect = a.get("locator", {}).get("bbox")
            if a["reason"] in {
                "header",
                "footer",
                "page_number",
                "chapter_header",
                "repeated_top",
                "repeated_bottom",
            }:
                skip[p].append(("running", rect))
            if a["reason"].startswith("image_"):
                skip[p].append(("table_or_figure", rect))
            if a["reason"] == "toc":
                refs[p].append(key(a["text"]))
        ct = Counter()
        with pymupdf.open(Path(source) / doc["filename"]) as pdf:
            for p, page in enumerate(pdf, 1):
                content = key("".join(bodies[p]))
                known = refs[p]
                regions = [(t, rect_for(page, r)) for t, r in skip[p] if r]
                for rect, s, _ in page_lines(page):
                    normal = key(s)
                    if len(normal) < 10:
                        continue
                    ct["eligible_pdf_lines"] += 1
                    excluded = next(
                        (
                            t
                            for t, r in regions
                            if r.contains((rect.tl + rect.br) * 0.5)
                        ),
                        None,
                    )
                    if excluded:
                        ct[excluded] += 1
                        continue
                    if LEADER.search(s.strip()) or any(normal in x for x in known):
                        ct["toc"] += 1
                        continue
                    if normal in content:
                        ct["matched"] += 1
                        continue
                    ct["review"] += 1
                    differences.append(
                        dict(
                            book=folder.name,
                            pdf_page_number=p,
                            bbox_points=list(rect),
                            original_text=s,
                        )
                    )
        totals[folder.name] = dict(ct)
    jsonl(root / "pdf-line-review.jsonl", differences)
    (root / "pdf-line-audit.json").write_text(
        json.dumps(totals, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("source")
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.source), ensure_ascii=False))
