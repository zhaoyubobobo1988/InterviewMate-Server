"""Compare frozen before/after evidence exports and independently screen the source PDFs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pymupdf

from rag.evidence import jsonl, map_evidence, read_lines
from tools.legacy_manual_chunks import make_chunks


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_screen(pdf_path):
    """Separate from the removal classifier: count page labels, alphabet dividers and links."""
    physical = []
    with pymupdf.open(pdf_path) as doc:
        outline = [
            entry
            for entry in doc.get_toc()
            if re.fullmatch(
                r"(?:主题|术语|关键词|字母|总)?索引|(?:Subject |Alphabetical )?Index",
                entry[1].strip(),
                re.I,
            )
        ]
        for i in range(len(doc) // 2, len(doc)):
            page = doc[i]
            strings = [
                unicodedata.normalize("NFKC", s.strip())
                for s in page.get_text("text").splitlines()
                if s.strip()
            ]
            terms = [
                s
                for s in strings
                if re.fullmatch(
                    r".{1,80}(?:[,，]|[.·…]{2,})\s*\d{1,4}(?:\s*[-–—,，、]\s*\d{1,4})*",
                    s,
                )
            ]
            letters = sum(
                bool(re.fullmatch(r"[A-Z]|[CSZ]H|符号|数字|Symbols", s))
                for s in strings
            )
            title = any(
                re.fullmatch(
                    r"(?:主题|术语|关键词|字母|总)?索引|(?:Subject |Alphabetical )?Index",
                    s,
                    re.I,
                )
                for s in strings
            )
            links = sum(
                link.get("kind") == pymupdf.LINK_GOTO for link in page.get_links()
            )
            if title or len(terms) >= 4 and (letters >= 2 or links >= 3):
                physical.append(
                    dict(
                        page=i + 1,
                        term_rows=len(terms),
                        divider_rows=letters,
                        goto_links=links,
                        has_title=title,
                        examples=terms[:3],
                    )
                )
        return dict(pages=len(doc), index_bookmarks=outline, tail_signals=physical)


def compare_book(before, after, gold, mappings):
    def read_doc(d):
        return json.loads((d / "document.json").read_text(encoding="utf8"))

    d0, d1 = read_doc(before), read_doc(after)
    old = read_lines(before / "blocks.jsonl")
    new = read_lines(after / "blocks.jsonl")
    oldc = read_lines(before / "chunks.jsonl")
    newc = read_lines(after / "chunks.jsonl")
    audit = read_lines(after / "audit.jsonl")
    dropped = [r for r in audit if r["reason"] == "index_removed"]
    reviews = [r for r in audit if r["reason"] == "index_review"]
    assets = d0["assets"]
    verify(
        {k: v for k, v in d1.items() if k != "back_index_cleaning_version"} == d0,
        f"{before.name}: source revision, assets or configuration changed",
    )
    # A portable comparison may store the identical, content-addressed assets once.
    asset_folders = (before, after) if (before / "assets").is_dir() else (after,)
    for asset in assets:
        for d in asset_folders:
            verify(
                sha(d / asset["path"]) == asset["asset_id"],
                f"{d.name}: mismatched {asset['path']}",
            )
    verify(
        [r for r in audit if r["reason"] not in ("index_removed", "index_review")]
        == read_lines(before / "audit.jsonl"),
        f"{before.name}: existing audits changed",
    )
    byid = {b["block_id"]: b for b in old}
    keep = {b["block_id"]: b for b in new}
    removed = {r["block_id"]: r for r in dropped}
    verify(
        len(old) == len(byid)
        and len(new) == len(keep)
        and len(removed) == len(dropped),
        "duplicate IDs",
    )
    verify(
        [i for i in byid if i not in removed] == list(keep)
        and set(removed) == set(byid) - set(keep),
        f"{before.name}: unexplained changes to ordered source block IDs",
    )
    for i, b in keep.items():
        verify(
            b == {**byid[i], "block_index": b["block_index"]},
            f"{before.name}: retained block changed: {i}",
        )
    for i, r in removed.items():
        b = byid[i]
        verify(
            r["text"] == b["content"]
            and all(r[k] == b[k] for k in ("document_id", "revision_id", "locator"))
            and r["signals"]
            and (r["physical_rows"] or "mineru_index_list" in r["signals"]),
            f"{before.name}: removed block with missing or contradictory provenance: {i}",
        )
    for r in reviews:
        verify(r["block_id"] in keep, f"uncertain block was lost: {r['block_id']}")
    target = d0["chunk_target"]
    verify(
        newc == make_chunks([b for b in old if b["block_id"] in keep], target),
        f"{before.name}: chunks are not exactly explained by removed blocks",
    )
    spans = 0
    for c in newc:
        for s in c["source_spans"]:
            b = byid[s["block_id"]]
            verify(
                s["locator"] == b["locator"]
                and c["content"][s["chunk_start"] : s["chunk_end"]]
                == b["content"][s["start"] : s["end"]],
                f"{before.name}: span mismatch in {c['chunk_id']}",
            )
            spans += 1
    old_by_chunk = {c["chunk_id"]: c for c in oldc}
    identical = sum(old_by_chunk.get(c["chunk_id"]) == c for c in newc)
    retained_ids = {c["chunk_id"] for c in newc}
    gap = [c for c in oldc if c["chunk_id"] not in retained_ids]
    source = source_screen(
        after
        / next(a["path"] for a in assets if a["asset_id"] == d1["original_asset_id"])
    )
    source["tail_old_new"] = [
        dict(
            page=r["page"],
            before_blocks=sum(b["pdf_page_number"] == r["page"] for b in old),
            after_blocks=sum(b["pdf_page_number"] == r["page"] for b in new),
            after_chunk_spans=sum(
                s["locator"].get("pdf_page_number") == r["page"]
                for c in newc
                for s in c["source_spans"]
            ),
        )
        for r in source["tail_signals"]
    ]
    for t in (target, 350):
        c0, c1 = (
            (oldc, newc) if t == target else (make_chunks(old, t), make_chunks(new, t))
        )
        for g in gold:
            if g["document_id"] != d0["document_id"]:
                continue
            a, b = map_evidence(g, c0), map_evidence(g, c1)
            verify(
                a["complete"] and b == a,
                f"{before.name}: gold mapping changed: {g['fact_id']} at {t}",
            )
            mappings.append(
                dict(
                    fact_id=g["fact_id"],
                    target=t,
                    page=g["locator"].get("pdf_page_number"),
                    before=a,
                    after=b,
                )
            )
    removed_examples = []
    for r in dropped:
        for line in r["physical_rows"]:
            if any(
                w.casefold() in line["text"].casefold()
                for w in ("CPU 固件版本", "MRES,", "RUN 模式,", "SIM 表编辑器,")
            ):
                removed_examples.append(
                    dict(page=r["locator"]["pdf_page_number"], id=r["block_id"], **line)
                )
    body_example = next((b for b in new if "请单击 MRES 按钮" in b["content"]), None)
    if not body_example:
        body_example = next(
            (
                b
                for b in reversed(new)
                if b["content_type"] == "text" and 15 <= len(b["content"]) <= 140
            ),
            None,
        )
    md0 = (before / "retrieval.md").read_bytes()
    md1 = (after / "retrieval.md").read_bytes()
    return dict(
        filename=d0["filename"],
        source_hash=d0["document_hash"],
        original_book_md_sha256=d0["book_md_asset_id"],
        mineru_sha256=d0["mineru_asset_id"],
        vision_records_sha256=d0.get("image_records_asset_id"),
        assets_verified=len(assets),
        before_blocks=len(old),
        after_blocks=len(new),
        index_removed=len(dropped),
        index_review=len(reviews),
        removed_by_page=dict(
            sorted(Counter(r["locator"]["pdf_page_number"] for r in dropped).items())
        ),
        physical_row_rules=dict(
            Counter(x["rule"] for r in dropped for x in r["physical_rows"])
        ),
        before_chunks=len(oldc),
        after_chunks=len(newc),
        identical_retained_chunks=identical,
        discarded_chunk_indices=[c["chunk_index"] for c in gap],
        remaining_unchanged_spans=spans,
        chunk_target=target,
        markdown_identical=md0 == md1,
        markdown_matches_original_prefix=md0.startswith(md1),
        vision_records_reused=sum(
            r["reason"] in ("image_vision", "cell_vision") for r in audit
        ),
        source_screen=source,
        removed_examples=removed_examples,
        retained_example=(
            {
                k: body_example[k]
                for k in ("block_id", "pdf_page_number", "content", "section_path")
            }
            if body_example
            else None
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    gold = read_lines(args.baseline / "gold-sample.jsonl")
    books = {}
    mappings = []
    for d in sorted(
        p for p in args.baseline.iterdir() if (p / "document.json").is_file()
    ):
        books[d.name] = compare_book(d, args.after / d.name, gold, mappings)
    reference = {
        (r["fact_id"], r["chunk_target"]): {
            "complete": r["complete"],
            "chunk_ids": r["chunk_ids"],
        }
        for r in read_lines(args.baseline / "evidence-mapping.jsonl")
    }
    reproduced = {(r["fact_id"], r["target"]): r["before"] for r in mappings}
    verify(
        reference == reproduced and len(reproduced) == 2 * len(gold),
        "frozen baseline gold evidence not reproduced",
    )
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    jsonl(out / "evidence-mapping.jsonl", mappings)
    summary = dict(
        books=books, gold_anchors=len(gold), unchanged_gold_mappings=len(mappings)
    )
    (out / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    for k, v in books.items():
        print(
            k,
            v["before_blocks"],
            v["after_blocks"],
            v["before_chunks"],
            v["after_chunks"],
            "identical retained chunks",
            v["identical_retained_chunks"],
            "verified spans",
            v["remaining_unchanged_spans"],
        )
    print("Unchanged gold mappings:", len(mappings))


if __name__ == "__main__":
    main()
