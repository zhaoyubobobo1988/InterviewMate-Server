"""Map independently selected quotations to physical PDF pages (no retrieval inputs)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def original_sections(path):
    import pymupdf
    sections = []
    heading = "首页元数据"
    with pymupdf.open(path) as pdf:
        for page_no, page in enumerate(pdf, 1):
            lines = []
            def save():
                if lines:
                    sections.append((page_no, heading, "".join(lines)))
                    lines.clear()
            for line in page.get_text("text", sort=True).splitlines():
                line = line.strip()
                if not line or line.startswith(("示例银行 ·", "内部操作资料 ·", "—— 本页以下无正文")) or re.search(r"第\s*\d+\s*页\s*$", line):
                    continue
                if re.fullmatch(r"[一二三四五六七八九十]+、[^。；]{1,35}", line):
                    save()
                    heading = line
                else:
                    lines.append(line)
            save()
            # The plain-text reading order interleaves columns. Physical cells preserve legal clauses.
            for table_no, table in enumerate(page.find_tables().tables, 1):
                for row_no, row in enumerate(table.extract(), 1):
                    for cell in row:
                        if cell:
                            sections.append((page_no, f"表 {table_no} · 第 {row_no} 行 · {row[0]}", cell))
    return sections


def locate(sections, doc, anchor):
    """Locate every matching physical page/heading, ignoring whitespace and Unicode width."""
    key = normalized(anchor)
    hits = []
    for page, section, wording in sections[doc]:
        if key in normalized(wording):
            # Retain the original punctuation and characters. Map back from NFKC positions.
            symbols, offsets = [], []
            for idx, character in enumerate(wording):
                for ch in unicodedata.normalize("NFKC", character):
                    if not ch.isspace():
                        symbols.append(ch)
                        offsets.append(idx)
            offset = "".join(symbols).index(key)
            quote = wording[offsets[offset]:offsets[offset+len(key)-1]+1]
            hits.append({"doc": doc, "page": page, "section": section, "quote": quote})
    if not hits:
        raise ValueError(f"{doc}: original quotation not found: {anchor}")
    return hits


def validity_equivalents(options, sections):
    """A printed effective/expiry pair in the same PDF also proves its stated closed interval."""
    alternatives = []
    for option in options:
        if len(option) != 1:
            continue
        for source in option[0]["equivalent_occurrences"]:
            interval = re.search(r"(\d{4}-\d{2}-\d{2})至(\d{4}-\d{2}-\d{2})期间有效", normalized(source["quote"]))
            if not interval:
                continue
            doc = source["doc"]
            anchors = ["生效日期"+interval[1], "失效日期"+interval[2]]
            if not all(any(a in normalized(w) for _, _, w in sections[doc]) for a in anchors):
                continue
            result = [{"equivalent_occurrences":locate(sections, doc, a)} for a in anchors]
            if result not in alternatives:
                alternatives.append(result)
    return alternatives


def freeze(dataset, cases, anchors, output, expand_validity_metadata=False):
    cases_by_id = {r["case_id"]: r for r in (json.loads(l) for l in cases.read_text(encoding="utf-8").splitlines())}
    specs = json.loads(anchors.read_text(encoding="utf-8"))
    if set(cases_by_id) != set(specs):
        raise ValueError("Cases and case annotation specs differ")
    docs = {}
    records = []
    for cid, case in cases_by_id.items():
        facts = []
        if not specs[cid]:
            raise ValueError(f"{cid}: missing required facts")
        for idx, item in enumerate(specs[cid], 1):
            if not item["alternatives"] or any(not path for path in item["alternatives"]):
                raise ValueError(f"{cid}: empty evidence alternative")
            alternatives = []
            for option in item["alternatives"]:
                spans = []
                for doc, quote in option:
                    if doc not in docs:
                        docs[doc] = original_sections(next((dataset/"documents").glob(doc+"_*.pdf")))
                    matches = locate(docs, doc, quote)
                    spans.append({"equivalent_occurrences": matches})
                alternatives.append(spans)
            if expand_validity_metadata:
                alternatives += validity_equivalents(alternatives, docs)
            facts.append({"fact_id": f"{cid}-F{idx:02d}", "fact": item["fact"], "alternatives": alternatives})
        records.append(dict(case, facts=facts))
    output.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records), encoding="utf-8")
    print(f"{len(records)} cases, {sum(len(r['facts']) for r in records)} facts, {sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","cases","anchors","output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--expand-validity-metadata", action="store_true")
    a = p.parse_args()
    freeze(a.dataset, a.cases, a.anchors, a.output, a.expand_validity_metadata)
