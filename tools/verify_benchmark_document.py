"""Independent acceptance checks for one exported benchmark, with real Markdown rendering."""

import argparse
import hashlib
import json
import re
from collections import Counter
from html.parser import HTMLParser
from itertools import groupby
from pathlib import Path

from markdown_it import MarkdownIt

from rebuild_benchmark_document import jsonl, verify


class Tables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.groups = []
        self.rows = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attributes):
        if tag == "table":
            self.rows = []
            self.groups.append(self.rows)
        elif tag == "tr" and self.rows is not None:
            self.row = []
            self.rows.append(self.row)
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
            self.row.append(self.cell)
        elif tag == "br" and self.cell is not None:
            self.cell.append("\n")

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.cell = None
        elif tag == "tr":
            self.row = None
        elif tag == "table":
            self.rows = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def check_table_contexts(blocks, rows, chunks):
    """Verify exported links against the original successor block and the actual D prefix."""
    records = {r["block_id"]: r for r in rows}
    successor = {q["block_id"]: b for q, b in zip(blocks, blocks[1:])}
    reviewed = {
        (n["chunk_id"], r["block_id"])
        for r in rows
        for n in r.get("table_context_review", [])
    }
    seen, expected = set(), set()
    for chunk in chunks:
        spans = chunk["source_spans"]
        inherited = [s for s in spans if s["role"] == "table_context"]
        for condition in inherited:
            qid = condition["block_id"]
            ref = (chunk["chunk_id"], qid)
            seen.add(ref)
            if ref in reviewed:
                continue
            new = [s for s in spans if s["role"] == "new"]
            assert (
                len(inherited) == 1
                and new
                and condition["chunk_end"] <= new[0]["chunk_start"]
            ), ref
            owner = successor[qid]
            origin = records[owner["block_id"]]
            assert owner.get("table_id") and origin["table"]["preceding_block_ids"][
                -1:
            ] == [qid], ref
            for i, s in enumerate(new):
                row = records[s["block_id"]]
                table = row.get("table", {})
                if (
                    table.get("table_id") != owner["table_id"]
                    or row["section_path"] != origin["section_path"]
                    or table["navigation_block_id"]
                    != origin["table"]["navigation_block_id"]
                    or table["preceding_block_ids"]
                    != origin["table"]["preceding_block_ids"]
                ):
                    assert i > 0, ref
                    break
                expected.add((s["block_id"], qid))
    actual = {
        (r["block_id"], qid)
        for r in rows
        if "table" in r
        for qid in r["table"]["d_qualifier_block_ids"]
    }
    assert reviewed <= seen, "Review entry without a D table_context span"
    assert actual == expected, (
        f"D qualifier mismatch: extra={sorted(actual - expected)} missing={sorted(expected - actual)}"
    )
    return {
        "verified_row_links": len(actual),
        "inherited_contexts": len(seen),
        "unresolved": len(reviewed),
    }


def check(folder, input_dir):
    md = (folder / "benchmark.md").read_bytes().decode("utf-8")
    rows = jsonl(folder / "benchmark-source-map.jsonl")
    blocks = jsonl(input_dir / "blocks.jsonl")
    chunks = jsonl(input_dir / "chunks.jsonl")
    verify(md, rows, blocks)
    offsets = 0
    for r, b in zip(rows, blocks, strict=True):
        assert r["block_id"] == b["block_id"] and r["revision_id"] == b["revision_id"]
        for s in r["pieces"]:
            gap = md[offsets : s["md_start"]]
            assert only_markup(gap), f"Unattributed text at {offsets}"
            offsets = s["md_end"]
    assert only_markup(md[offsets:])
    parsed = MarkdownIt("commonmark", {"html": True}).enable("table")
    tokens = parsed.parse(md)
    expected_headings = [
        (e["emitted_level"], b["content"][e["start"] : e["end"]])
        for b, r in zip(blocks, rows)
        for e in r["decisions"]
        if isinstance(e, dict) and e["kind"] != "navigation"
    ]
    assert [
        (int(t.tag[1:]), tokens[i + 1].content)
        for i, t in enumerate(tokens)
        if t.type == "heading_open"
    ] == expected_headings
    reader = Tables()
    reader.feed(parsed.render(md))
    groups = [
        list(g)
        for key, g in groupby(
            zip(rows, blocks), key=lambda pair: pair[1].get("table_id")
        )
        if key
    ]
    cells_checked = 0
    for expected, actual in zip(groups, reader.groups, strict=True):
        for (r, b), cells in zip(expected, actual, strict=True):
            source = b["content"]
            for s in reversed(r["pieces"]):
                if s["transform"] == "review_only":
                    source = (
                        source[: s["start"]]
                        + md[s["md_start"] : s["md_end"]]
                        + source[s["end"] :]
                    )
            values = [c.strip() for c in source.split(" ｜ ")]
            assert values == ["".join(c).strip() for c in cells], (
                b["block_id"],
                values,
                cells,
            )
            cells_checked += len(cells)
    role_counts = Counter(s["role"] for c in chunks for s in c["source_spans"])
    ref_counts = Counter(q["role"] for r in rows for q in r["chunk_refs"])
    assert role_counts == ref_counts
    for name, group in groupby(rows, key=lambda r: r["pdf_page_number"]):
        for r in group:
            assert name >= 1 and len(r["bbox"]) == 4 and "origin" in r["locator"]
    return dict(
        table_qualifiers=check_table_contexts(blocks, rows, chunks),
        source_order_and_intervals="pass",
        unattributed_knowledge_characters=0,
        html_rendered_table_sections=len(reader.groups),
        html_rendered_table_rows=sum(len(g) for g in reader.groups),
        html_rendered_cells=cells_checked,
        rendered_heading_count=len(expected_headings),
        source_chunk_refs_by_role=dict(ref_counts),
        result_sha256={
            f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in (
                "benchmark.md",
                "benchmark-source-map.jsonl",
                "reconstruction-stats.json",
            )
        },
    )


def only_markup(text):
    text = text.replace("**图像解读**", "")
    text = re.sub(r'</?(?:table|tr|td|th)(?: colspan="\d+")?>', "", text)
    return not re.sub(r"[\s#*|\-]", "", text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.output, args.input_dir), ensure_ascii=False, indent=2))
