"""Offline A/B/C/D comparison on frozen manual revisions. Never contacts a model."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import shutil

from rag.chunk_input_budget import MODEL_LIMIT, token_counts
from rag.evidence import (
    digest,
    evidence_anchor,
    jsonl,
    make_chunks,
    map_evidence,
    read_lines,
)
from rag.preprocess import build
from rag.vision import CONTEXT_PROMPT_VERSION, VisionConfig
from tools.legacy_manual_chunks import make_chunks as old_chunks
from tools.manual_evidence_experiment import RecordedFigures


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        min=values[0],
        p50=values[math.ceil(len(values) * 0.50) - 1],
        p95=values[math.ceil(len(values) * 0.95) - 1],
        max=values[-1],
    )


def load_doc(folder, assets_root):
    doc = json.loads((folder / "document.json").read_text("utf8"))
    paths = {}
    for a in doc["assets"]:
        file = folder / a["path"]
        if not file.exists() and assets_root:
            file = assets_root / folder.name / a["path"]
        if digest(file.read_bytes()) != a["asset_id"]:
            raise ValueError(f"asset mismatch {file}")
        paths[a["asset_id"]] = file
    return doc, paths


# Physical-page checks transcribed from the source PDF, used only by the evaluator.
LABELS = {
    "N10": [
        (18, t, True)
        for t in (
            "Watchdog 功能",
            "概述",
            "网卡 watchdog 机制",
            "重置网络定时器",
            "自动注销",
        )
    ],
    "S03": [(84, "50 ms。", False)],
    "S09": [(19, "5 V", False), (19, "0 V", False)],
    "S02": [(89, "1 停止两个版本的 COMSOL Server。", False)],
}


def small_table_pairs(blocks):
    """Fixed comparison cohort: new same-section text immediately precedes a <=700-char table."""
    by_id = defaultdict(list)
    positions = {b["block_id"]: i for i, b in enumerate(blocks)}
    for b in blocks:
        if b.get("table_id"):
            by_id[b["table_id"]].append(b)
    pairs = []
    for group in by_id.values():
        i = positions[group[0]["block_id"]]
        if not i or sum(len(b["content"]) + 1 for b in group) - 1 > 700:
            continue
        prev = blocks[i - 1]
        if (
            prev["content_type"] in {"text", "step", "heading", "caption"}
            and prev["section_path"] == group[0]["section_path"]
        ):
            pairs.append((prev["block_id"], [b["block_id"] for b in group]))
    return pairs


def complete_blocks(source_ranges, blocks_by_id):
    """Original blocks whose full text is present in the same output chunk."""
    for block_id, ranges in source_ranges.items():
        end = 0
        for start, stop in sorted(ranges):
            if start > end:
                break
            end = max(end, stop)
        if end == len(blocks_by_id[block_id]["content"]):
            yield block_id


def metrics(name, blocks, chunks, pairs, gold, audit, *, tokens=False):
    by_id = {b["block_id"]: b for b in blocks}
    new_ranges = defaultdict(list)
    membership = defaultdict(set)
    chars = repeated_source_chars = repeated_seps = overlaps = cross = table_repeat = 0
    lens, positive, overlap_all, counts, token_e, token_r = (
        [],
        [],
        [],
        Counter(),
        [],
        [],
    )
    for i, c in enumerate(chunks):
        text = c["content"]
        lens.append(len(text))
        chars += len(text)
        amount = c.get("overlap_length", 0)
        if c.get("overlap_reason") != "section_start" and "overlap_length" in c:
            overlap_all.append(amount)
        if amount:
            positive.append(amount)
        counts[c.get("overlap_reason", "legacy")] += 1
        overlapped = []
        local = defaultdict(list)
        for s in c["source_spans"]:
            bid = s["block_id"]
            b = by_id[bid]
            assert (
                b["content"][s["start"] : s["end"]]
                == text[s["chunk_start"] : s["chunk_end"]]
            )
            assert (
                s["locator"] == b["locator"]
                and s["source_asset_id"] == b["source_asset_id"]
            )
            assert (s["document_id"], s["revision_id"]) == (
                c["document_id"],
                c["revision_id"],
            )
            local[bid].append((s["start"], s["end"]))
            if s.get("role") == "overlap":
                prev = chunks[i - 1]
                cross += int(
                    b["section_path"] != c["section_path"]
                    or c["section_path"] != prev["section_path"]
                )
                assert i and any(
                    t["block_id"] == bid
                    and t["start"] <= s["start"] < s["end"] <= t["end"]
                    and t.get("role") == "new"
                    for t in prev["source_spans"]
                )
                assert (
                    c["section_instance"] == prev["section_instance"]
                    and c["revision_id"] == prev["revision_id"]
                )
                assert all(
                    by_id[t["block_id"]].get("section_instance")
                    == b.get("section_instance")
                    for t in c["source_spans"]
                    if t.get("role") == "new"
                )
                overlapped.append(s)
                repeated_source_chars += s["end"] - s["start"]
            elif s.get("role") == "table_context":
                table_repeat += s["end"] - s["start"]
                assert (
                    s["start"] == 0
                    and s["end"] == len(b["content"])
                    and b["section_path"] == c["section_path"]
                )
            else:
                new_ranges[bid].append((s["start"], s["end"]))
        for bid in complete_blocks(local, by_id):
            membership[bid].add(c["chunk_id"])
        assert len(overlapped) < len(c["source_spans"])
        assert amount == sum(s["end"] - s["start"] for s in overlapped) + max(
            0, len(overlapped) - 1
        )
        if overlapped:
            overlaps += 1
            repeated_seps += len(overlapped) - 1
        if tokens:
            e, r = token_counts(c["section_title"], text)
            token_e.append(e)
            token_r.append(r)
            assert max(e, r) <= MODEL_LIMIT
    source_chars = covered_chars = body_chars = covered_body = 0
    structural_only = {
        a["block_id"] for a in audit if a["reason"] == "heading_metadata_only"
    }
    for b in blocks:
        size = len(b["content"])
        pos = 0
        for start, end in sorted(new_ranges[b["block_id"]]):
            assert pos == start, (name, b["block_id"], pos, start)
            pos = end
        assert pos == size or (
            not pos
            and b["block_id"] in structural_only
            and b["content_type"] == "heading"
        )
        source_chars += size
        covered_chars += pos
        if b["content_type"] != "heading":
            body_chars += size
            covered_body += pos
    checks = []
    for page, label, expected in LABELS.get(name, []):
        found = [
            b for b in blocks if b["pdf_page_number"] == page and b["content"] == label
        ]
        assert len(found) == 1, (name, label)
        b = found[0]
        checks.append(
            dict(
                page=page,
                text=label,
                expected_heading=expected,
                actual_heading=b["content_type"] == "heading",
                kind=b["content_type"],
                path=b["section_path"],
                block_id=b["block_id"],
                chunk_ids=sorted(membership[b["block_id"]]),
            )
        )
    mappings = [
        dict(fact_id=g["fact_id"], **map_evidence(g, chunks))
        for g in gold
        if g["document_id"] == blocks[0]["document_id"]
    ]
    together = sum(
        bool(set.intersection(*(membership[b] for b in [intro, *rows])))
        for intro, rows in pairs
    )
    return dict(
        n=len(chunks),
        length=distribution(lens),
        lengths=lens,
        short=sum(x < 100 for x in lens),
        heading_only=sum(set(c["content_types"]) == {"heading"} for c in chunks),
        table_pairs=len(pairs),
        table_separated=len(pairs) - together,
        overlap_count=overlaps,
        overlap_positive=positive,
        overlap_all=overlap_all,
        overlap_reasons=dict(counts),
        repeated_chars=repeated_source_chars,
        table_context_repeated_chars=table_repeat,
        overlap_internal_newlines=repeated_seps,
        total_chars=chars,
        wrong_section_overlap=cross,
        source_chars=source_chars,
        covered_chars=covered_chars,
        body_chars=body_chars,
        covered_body_chars=covered_body,
        metadata_only_headings=len(structural_only),
        headings=checks,
        evidence=mappings,
        embedding_tokens=distribution(token_e),
        rerank_tokens_with_max_query_reserve=distribution(token_r),
    )


def run(args):
    out, baseline = args.out, args.baseline
    if out.resolve() == baseline.resolve() or out.resolve().is_relative_to(
        baseline.resolve()
    ):
        raise ValueError("output must be outside frozen inputs")
    out.mkdir(parents=True, exist_ok=True)
    summary = {g: {} for g in "ABCD"}
    facts = read_lines(args.gold)
    examples = []
    traces = []
    changes = []
    manifests = {}
    for folder in sorted(p.parent for p in baseline.glob("*/document.json")):
        name = folder.name
        doc, assets = load_doc(folder, args.assets)
        raw = assets[doc["original_asset_id"]]
        before = read_lines(folder / "blocks.jsonl")
        old = read_lines(folder / "chunks.jsonl")
        assert old_chunks(before) == old, f"{name}: baseline not reproducible"
        old_audit = read_lines(folder / "audit.jsonl")
        model = next(
            a["result"]["model"] for a in old_audit if a["reason"] == "image_vision"
        )
        client = RecordedFigures(
            old_audit,
            VisionConfig("", model, "", out, prompt_version=CONTEXT_PROMPT_VERSION),
        )
        dest = out / "D" / name
        e, dchunks = build(
            raw,
            dest,
            filename=doc["filename"],
            document_id=doc["document_id"],
            revision_id=doc["revision_id"],
            middle=json.loads(
                gzip.decompress(assets[doc["mineru_asset_id"]].read_bytes())
            ),
            raw_markdown=assets[doc["book_md_asset_id"]].read_bytes(),
            client=client,
            overlap=100,
        )
        after = e.blocks
        # Compare every retained source, including image interpretations, row spans and navigation removals.
        assert len(before) == len(after)
        by_origin = {b["block_id"]: b for b in after}
        for x in before:
            y = by_origin[x["block_id"]]
            for field in (
                "block_id",
                "block_index",
                "content",
                "locator",
                "source_asset_id",
                "cells",
                "related_sources",
                "cell_spans",
            ):
                assert x.get(field) == y.get(field), (name, field, x["block_id"])
        old_reasons = {a["reason"] for a in old_audit}
        assert [a for a in e.audit if a["reason"] in old_reasons] == old_audit, (
            f"{name}: upstream audit drift"
        )
        pairs = small_table_pairs(after)
        c_audit = []
        groups = dict(
            A=(before, old, old_audit),
            B=(after, old_chunks(after), []),
            C=(after, make_chunks(after, overlap=0, audit=c_audit), c_audit),
            D=(after, dchunks, e.audit),
        )
        for group, (bs, cs, audit) in groups.items():
            tgt = out / group / name
            tgt.mkdir(parents=True, exist_ok=True)
            if group == "A":
                for file in (
                    "blocks.jsonl",
                    "chunks.jsonl",
                    "audit.jsonl",
                    "document.json",
                    "retrieval.md",
                ):
                    if (folder / file).is_file() and (folder / file).resolve() != (
                        tgt / file
                    ).resolve():
                        shutil.copyfile(folder / file, tgt / file)
            elif group in "BC":
                jsonl(tgt / "chunks.jsonl", cs)
            summary[group][name] = metrics(
                name, bs, cs, pairs, facts, audit, tokens=group == "D"
            )
            if name == "N10":
                examples.append(
                    dict(
                        group=group,
                        book=name,
                        page=18,
                        chunks=[
                            c
                            for c in cs
                            if any(
                                s["locator"].get("pdf_page_number") == 18
                                for s in c["source_spans"]
                            )
                        ],
                    )
                )
        checked = summary["D"][name]["headings"]
        assert all(v["expected_heading"] == v["actual_heading"] for v in checked), (
            name,
            checked,
        )
        if name == "N10":
            relevant = [
                b
                for b in after
                if b["pdf_page_number"] == 18
                and b["section_path"] == ["Watchdog 功能", "自动注销"]
            ]
            assert (
                len(relevant) >= 8
                and sum(b["content_type"] == "table_row" for b in relevant) == 4
            )
            assert any(
                set(b["block_id"] for b in relevant) == set(c["source_block_ids"])
                and c["page_start"] == c["page_end"] == 18
                for c in dchunks
            )
        if name == "S03":
            assert any(
                "加上" in c["content"]
                and "50 ms。" in c["content"]
                and any(
                    s["locator"]["pdf_page_number"] == 84 for s in c["source_spans"]
                )
                for c in dchunks
            )
        if name == "S09":
            assert (
                next(v for v in checked if v["text"] == "5 V")["kind"] == "figure_label"
            )
        if name == "S02":
            assert (
                next(v for v in checked if v["text"].startswith("1 "))["kind"] == "step"
            )
        for a in e.audit:
            if a["reason"] in {
                "heading_review",
                "heading_recovered",
                "heading_demoted",
                "outline_match_review",
                "heading_metadata_only",
                "two_column_reading_order",
            }:
                changes.append(dict(book=name, **a))
        candidates = [c for c in dchunks if c["overlap_length"]]

        def example_key(c):
            prev = dchunks[c["chunk_index"] - 1]
            # Prefer a technical, multi-paragraph example, with a cross-page
            # transition if available. Ties use the original source order.
            substantive = (
                len(c["content"]) > 250
                and len(prev["source_block_ids"]) > 1
                and len(c["source_block_ids"]) > 1
            )
            return (
                substantive
                and not any(
                    x in str(c["section_path"]) for x in ("版权", "声明", "商标")
                ),
                prev["page_start"] != c["page_end"],
                min(c["overlap_length"], 80),
                -c["chunk_index"],
            )

        for c in sorted(candidates, key=example_key, reverse=True)[:1]:
            s = c["overlap_source_spans"][0]
            b = next(b for b in after if b["block_id"] == s["block_id"])
            anchor = evidence_anchor(
                b, s["start"], s["end"], fact_id=name + "/overlap-example"
            )
            match = map_evidence(anchor, dchunks)
            assert match["complete"] and len(match["chunk_ids"]) >= 2
            traces.append(
                dict(
                    book=name,
                    section=c["section_path"],
                    actual=c["overlap_length"],
                    previous=dchunks[c["chunk_index"] - 1],
                    current=c,
                    anchor=anchor,
                    mapping=match,
                )
            )
        manifests[name] = dict(
            filename=doc["filename"],
            pdf_sha256=doc["document_hash"],
            revision=doc["revision_id"],
            baseline_chunks_sha256=digest((folder / "chunks.jsonl").read_bytes()),
            new_chunks_sha256=digest((dest / "chunks.jsonl").read_bytes()),
        )
        print(name, {g: summary[g][name]["n"] for g in groups}, flush=True)
    write(out / "statistics.json", summary)
    write(out / "input-manifests.json", manifests)
    jsonl(out / "section-audit.jsonl", changes)
    jsonl(out / "case-comparison.jsonl", examples)
    jsonl(out / "overlap-examples.jsonl", traces)
    if args.gold.resolve() != (out / "gold-sample.jsonl").resolve():
        shutil.copyfile(args.gold, out / "gold-sample.jsonl")
    flat = []
    for g, books in summary.items():
        for name, m in books.items():
            flat.append(
                dict(
                    group=g,
                    book=name,
                    **{k: v for k, v in m.items() if isinstance(v, int)},
                    p50=m["length"]["p50"],
                    p95=m["length"]["p95"],
                    maximum=m["length"]["max"],
                )
            )
    with (out / "by-book.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument(
        "--assets",
        type=Path,
        help="D folder if baseline and source assets were packaged separately",
    )
    run(p.parse_args())
