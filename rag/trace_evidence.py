"""Project frozen PDF evidence onto the stored chunk IDs, without using retrieval rankings."""
from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
import unicodedata


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line]


def write_lines(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def canonical(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", text)
    # Handle emphasis and inline code, without discarding C#, multiplication or table column boundaries.
    text = re.sub(r"(\*\*|__|\x60)(.+?)\1", r"\2", text)
    return re.sub(r"\s+", "", text)


def page_matches(rows, quote):
    """Return all same-page spans of consecutive persisted chunks covering the literal quote."""
    parts, ends = [], []
    offset = 0
    groups = set()
    for row in rows:
        part = canonical(row["content"])
        parts.append(part)
        offset += len(part)
        ends.append(offset)
        if quote in canonical(row["section_title"]):
            groups.add((row["chunk_id"],))
    page = "".join(parts)
    index = page.find(quote)
    while index >= 0:
        first, last = bisect_right(ends, index), bisect_right(ends, index + len(quote) - 1)
        groups.add(tuple(row["chunk_id"] for row in rows[first:last + 1]))
        index = page.find(quote, index + 1)
    return sorted(groups, key=lambda g: (len(g), g))


class Corpus:
    def __init__(self, chunks, pages, alignments=()):
        self.chunks = {row["chunk_id"]: row for row in chunks}
        self.by_page = defaultdict(list)
        self.pages = {}
        self.cached = {}
        self.alignments = {(a["doc"], a["page"], canonical(a["original_quote"])): a for a in alignments}
        for row in chunks:
            doc = row["filename"].split("_", 1)[0]
            page = re.match(r"第\s*(\d+)\s*页", row["section_title"])
            if not page:
                raise ValueError(f"PDF page missing: {row['chunk_id']}")
            self.by_page[(doc, int(page[1]))].append(row)
            if doc not in self.pages:
                self.pages[doc] = {n: text for n, text in json.loads((pages/f"{doc}.json").read_text(encoding="utf-8"))}
        for rows in self.by_page.values():
            rows.sort(key=lambda r: r["chunk_index"])

    def align(self, occurrence):
        doc, page = occurrence["doc"], occurrence["page"]
        key = doc, page, canonical(occurrence["quote"])
        if key not in self.cached:
            parsed = self.pages.get(doc, {}).get(page)
            page_rows = self.by_page.get((doc, page), [])
            exact = parsed is not None and key[2] in canonical(parsed)
            groups = set(page_matches(page_rows, key[2]))
            alignment = self.alignments.get(key)
            if alignment and parsed is not None:
                rendering = canonical(alignment["parsed_quote"])
                if rendering not in canonical(parsed):
                    raise ValueError(f"Reviewed rendering missing from {doc} page {page}")
                groups.update(page_matches(page_rows, rendering))
            self.cached[key] = (exact, bool(exact or (alignment and parsed is not None)), sorted(groups), alignment)
        return self.cached[key]

    def label(self, gold):
        case = deepcopy(gold)
        known = set()
        for fact in case["facts"]:
            for path in fact["alternatives"]:
                for span in path:
                    groups = set()
                    for occurrence in span["equivalent_occurrences"]:
                        exact, parsed, matching, alignment = self.align(occurrence)
                        occurrence["parsed_verbatim_after_normalization"] = exact
                        if alignment:
                            occurrence["reviewed_layout_alignment"] = alignment
                        occurrence["parsed_quote_found"] = parsed
                        occurrence["index_chunk_groups"] = matching
                        groups.update(matching)
                    span["index_chunk_groups"] = sorted(groups)
                    span["parsed"] = any(o["parsed_quote_found"] for o in span["equivalent_occurrences"])
            ids = fact_ids(fact)
            known.update(ids)
            fact["complete_in_index"] = covered(fact, ids)
            fact["complete_in_parsed_pages"] = any(all(s["parsed"] for s in p) for p in fact["alternatives"])
            fact["requires_multiple_chunks"] = (not any(covered(fact, {i}) for i in ids)
                                               if fact["complete_in_index"] else None)
        case["evidence_chunks"] = {i: {k: self.chunks[i][k] for k in
                                  ("chunk_id", "document_id", "revision_id", "filename", "section_title",
                                   "chunk_index", "content", "kind")} for i in sorted(known)}
        complete = all(f["complete_in_index"] for f in case["facts"])
        case["requires_multiple_chunks"] = (not any(all(covered(f, {i}) for f in case["facts"]) for i in known)
                                           if complete else None)
        return case


def fact_ids(fact):
    return {i for path in fact["alternatives"] for span in path for group in span["index_chunk_groups"] for i in group}


def covered(fact, available):
    """OR alternative / AND span / OR occurrence / AND chunk IDs across a boundary."""
    return any(all(any(available.issuperset(group) for group in span["index_chunk_groups"])
                   for span in option) for option in fact["alternatives"])
