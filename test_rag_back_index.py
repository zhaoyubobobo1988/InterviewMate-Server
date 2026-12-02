"""Exercise the real PDF → evidence blocks → retrieval chunks path with small PDFs."""

import pytest

from rag.back_index import BackIndexPage, bookmark_sections
from rag.evidence import Evidence, make_chunks

fitz = pytest.importorskip("pymupdf")


def process(tmp_path, specs, outline=(), links=False):
    """Each MinerU block contains one or more original PDF lines in reading order."""
    from rag.evidence_pdf import prepare_pdf

    raw_pages = []
    targets = []
    with fitz.open() as pdf:
        for n, specs_on_page in enumerate(specs):
            page = pdf.new_page(width=420, height=600)
            y = 85
            blocks = []
            for idx, (kind, texts) in enumerate(specs_on_page):
                lines = [texts] if isinstance(texts, str) else texts
                bbox = fitz.Rect()
                words = []
                for item in lines:
                    x, text = item if isinstance(item, tuple) else (45, item)
                    page.insert_text((x, y), text, fontsize=10)
                    rect = fitz.Rect(
                        x,
                        y - 12,
                        x + fitz.get_text_length(text, fontsize=10) + 1,
                        y + 4,
                    )
                    bbox |= rect
                    if links and text.endswith(", 1"):
                        targets.append(
                            (n, fitz.Rect(rect.x1 - 8, y - 9, rect.x1 - 1, y + 1))
                        )
                    words.append(text)
                    y += 16
                blocks.append(
                    dict(
                        type=kind,
                        index=idx,
                        bbox=[
                            bbox.x0 / 420,
                            bbox.y0 / 600,
                            bbox.x1 / 420,
                            bbox.y1 / 600,
                        ],
                        content=[{"type": "text", "content": " ".join(words)}],
                    )
                )
            raw_pages.append({"page_idx": n, "blocks": blocks})
        if outline:
            pdf.set_toc(outline)
        for n, rect in targets:
            pdf[n].insert_link({"kind": fitz.LINK_GOTO, "from": rect, "page": 0})
        data = pdf.tobytes()
    e = Evidence(tmp_path, "manual.pdf", data, "pdf")
    prepare_pdf(e, data, {"pages": raw_pages})
    e.save()
    return e, make_chunks(e.blocks)


H = "paragraph_title"
T = "text"
BODY = [(H, "Operation"), (T, "Hold Reset to clear the working memory.")]


def test_named_bookmarked_index_audit_and_body_evidence(tmp_path):
    e, chunks = process(
        tmp_path,
        [
            BODY,
            [
                (H, "Subject Index"),
                (H, "A"),
                (T, "Adapter"),
                (T, [(60, "Alarm, 1")]),
                (T, "Battery, 1"),
            ],
        ],
        [[1, "Operation", 1], [1, "Subject Index", 2]],
        links=True,
    )
    records = [a for a in e.audit if a["reason"] == "index_removed"]
    assert {a["text"] for a in records} == {
        "Subject Index",
        "A",
        "Adapter",
        "Alarm, 1",
        "Battery, 1",
    }
    ref = next(r for r in records if r["text"] == "Alarm, 1")
    assert ref["block_id"] == e.block_id(T, ref["locator"])
    assert ref["physical_rows"][0]["target_pdf_pages"] == [1]
    assert ref["locator"]["pdf_page_number"] == 2
    assert all(c["page_end"] == 1 for c in chunks)
    assert (tmp_path / "retrieval.md").read_text(encoding="utf8").count(
        "working memory"
    ) == 1


def test_multi_page_continuation_without_repeated_heading_or_bookmark(tmp_path):
    e, chunks = process(
        tmp_path,
        [
            BODY,
            [(H, "Index"), (H, "A"), (T, "Adapters, 1"), (T, "Alarms, 2")],
            [(H, "B"), (T, "Backups, 1"), (T, "Buffers, 1-2")],
            [
                (H, "Appendix B"),
                (T, "See page 1 for the sample program."),
                (T, "Output voltage = 24 V."),
            ],
        ],
    )
    assert [
        a["locator"]["pdf_page_number"]
        for a in e.audit
        if a["reason"] == "index_removed"
    ] == [2] * 4 + [3] * 3
    assert {c["page_start"] for c in chunks} == {1, 4}
    assert not any(a["reason"] == "index_review" for a in e.audit)


def test_mixed_page_mixed_block_and_protected_section(tmp_path):
    e, chunks = process(
        tmp_path,
        [
            BODY,
            [
                (T, "Reset the alarm before proceeding."),
                (H, "Index"),
                (H, "A"),
                (T, "Alarm, 1"),
                (T, "Arm, 1"),
                (
                    T,
                    [
                        "Array, 1",
                        "This instruction describes how to allocate an array.",
                    ],
                ),
                (H, "Glossary"),
                (T, "CPU: Central processing unit, 1"),
                (T, "Hold the Reset switch, then release it."),
            ],
        ],
        links=True,
    )
    text = "\n".join(c["content"] for c in chunks)
    assert (
        "Reset the alarm" in text
        and "CPU: Central" in text
        and "Hold the Reset" in text
    )
    assert "Array, 1 This instruction" in text and "Alarm, 1" not in text
    review = [r for r in e.audit if r["reason"] == "index_review"]
    assert len(review) == 1 and review[0]["text"].startswith("Array, 1")
    assert review[0]["block_id"] in {b["block_id"] for b in e.blocks}


@pytest.mark.parametrize(
    ("title", "items"),
    [
        (
            "Glossary",
            ["CPU: Central processing unit, 1", "RAM: Random access memory, 2"],
        ),
        (
            "Abbreviations",
            [
                "ADC means analog to digital converter.",
                "CPU stands for central processing unit.",
            ],
        ),
        (
            "Database Index",
            [
                "A B-tree index stores both keys and row references.",
                "See page 6 for the index build.",
            ],
        ),
        (
            "Appendix A",
            [
                "Fault E01: Check the fuse, then replace it.",
                "Timeout default value, 30",
                "Table 3, 5",
            ],
        ),
        ("Fault codes", ["E01, 1", "E02, 2", "E03, 3", "E04, 4"]),
        ("Parameters", ["Speed, 20", "Range, 30", "Span, 40", "Timeout, 50"]),
    ],
)
def test_non_navigation_sections_preserved(tmp_path, title, items):
    e, _ = process(tmp_path, [BODY, [(H, title)] + [(T, s) for s in items]])
    assert [b["content"] for b in e.blocks if b["pdf_page_number"] == 2] == [
        title,
        *items,
    ]
    assert not [a for a in e.audit if a["reason"] == "index_removed"]


def test_unmarked_ambiguous_list_stays_with_audit(tmp_path):
    e, _ = process(
        tmp_path,
        [BODY, [(T, "Ports, 1"), (T, "Channels, 2"), (T, "Pins, 3"), (T, "Flags, 4")]],
    )
    assert not any(a["reason"] == "index_removed" for a in e.audit)
    assert len([a for a in e.audit if a["reason"] == "index_review"]) == 4


def test_unmarked_alphabetic_navigation_needs_independent_support(tmp_path):
    e, _ = process(
        tmp_path,
        [
            BODY,
            [
                (H, "A"),
                (T, "Adapters, 1"),
                (T, "Alarms, 1"),
                (T, "Axes, 1"),
                (H, "B"),
                (T, "Backups, 2"),
                (T, "Banks, 2"),
                (T, "Buffers, 3"),
            ],
        ],
    )
    assert len([a for a in e.audit if a["reason"] == "index_removed"]) == 8


def test_mineru_scan_only_index_and_glossary_protection():
    units = [(H, "Index"), ("index", "Alarm, 2"), ("index", "Backup, 3")]
    page = BackIndexPage(9, 10, [], [], units, bookmarked=True, previous=False)
    for kind, s in units:
        assert page.decision(s, None, kind)[0] == "index_removed"
    assert page.decision("Unresolved label", None, T)[0] == "index_review"
    assert page.decision("Read the explanation in the appendix.", None, T) is None
    glossary = BackIndexPage(
        9, 10, [], [], units + [(H, "Glossary")], bookmarked=True, previous=False
    )
    assert glossary.decision("Alarm, 2", None, "index")[0] == "index_review"


def test_end_of_bookmark_subtree_and_section_boundaries():
    assert bookmark_sections(
        [(1, "System", 1), (1, "Index", 7), (2, "Glossary", 10), (1, "Notes", 11)], 12
    ) == ({7, 8, 9}, {10})


def test_next_bookmarked_appendix_has_no_printed_heading(tmp_path):
    parameters = [
        (H, "A"),
        (T, "Adapters, 1"),
        (T, "Axes, 2"),
        (T, "Arm, 3"),
        (H, "B"),
        (T, "Buffers, 3"),
        (T, "Bands, 3"),
        (T, "Banks, 4"),
    ]
    e, _ = process(
        tmp_path,
        [BODY, [(H, "Index"), (T, "A"), (T, "Adapter, 1"), (T, "Arm, 2")], parameters],
        [[1, "Operation", 1], [1, "Index", 2], [1, "Appendix A: Parameters", 3]],
    )
    assert [b["content"] for b in e.blocks if b["pdf_page_number"] == 3] == [
        s for _, s in parameters
    ]


def test_instruction_above_indented_reference_is_not_a_parent_term(tmp_path):
    e, _ = process(
        tmp_path,
        [
            BODY,
            [
                (H, "Index"),
                (H, "A"),
                (T, "Adapters, 1"),
                (T, "Restart the device."),
                (T, [(61, "Axes, 1")]),
            ],
        ],
        links=True,
    )
    assert any(b["content"] == "Restart the device." for b in e.blocks)
    assert "Axes, 1" in [r["text"] for r in e.audit if r["reason"] == "index_removed"]
