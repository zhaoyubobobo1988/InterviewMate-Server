"""Regression tests on source locations and budgets, without external APIs."""

import json

import pymupdf
import pytest

from rag.chunk_input_budget import fits, prompt_parts, tokenizer
from rag.evidence import Evidence, evidence_anchor, make_chunks, map_evidence
from rag.errors import InvalidDocument
from rag.preprocess import build
from rag.section_recovery import recover_sections


def add(e, text, section, *, kind="text", page=1, **extra):
    return e.add(
        kind,
        text,
        section,
        dict(origin=str(len(e.blocks)), pdf_page_number=page),
        "fixture",
        **extra,
    )


def test_overlap_exact_ranges_pages_and_one_fact(tmp_path):
    e = Evidence(tmp_path, "test.pdf", b"fixture", "pdf")
    add(e, "A" * 30 + "。", ["one"])
    b = add(e, "手动复位。", ["one"])
    add(e, "B" * 28 + "。", ["one"], page=2)
    chunks = make_chunks(e.blocks, 40, overlap=8)
    assert len(chunks) == 2 and chunks[1]["overlap_length"] == 5
    assert chunks[1]["page_start"] == 1 and chunks[1]["page_end"] == 2
    span = chunks[1]["overlap_source_spans"][0]
    assert (
        span["block_id"] == b["block_id"]
        and chunks[1]["content"][span["chunk_start"] : span["chunk_end"]]
        == "手动复位。"
    )
    fact = evidence_anchor(b, fact_id="one-fact")
    match = map_evidence(fact, chunks)
    assert match == dict(complete=True, chunk_ids=[c["chunk_id"] for c in chunks])
    assert {
        f["fact_id"] for f in [fact, fact] if map_evidence(f, chunks)["complete"]
    } == {"one-fact"}
    assert all(not c["overlap_length"] for c in make_chunks(e.blocks, 40, overlap=0))


def test_long_one_block_does_not_create_overlap_only_or_split_measurement(tmp_path):
    e = Evidence(tmp_path, "a.pdf", b"f", "pdf")
    b = add(e, ("记录状态。测量值为 50 ms。" * 90), ["x"])
    chunks = make_chunks(e.blocks, 70, overlap=16)
    assert len(chunks) > 3 and all(c["overlap_length"] > 0 for c in chunks[1:])
    assert all(
        len(c["content"]) <= 70 and c["overlap_length"] < len(c["content"])
        for c in chunks
    )
    ms = evidence_anchor(b, b["content"].index("50"), b["content"].index("50") + 5)
    assert map_evidence(ms, chunks)["complete"]
    assert all(not c["content"].endswith((" 50", " 50 ", " 50 m")) for c in chunks)


def test_no_overlap_across_revision_section_or_repeated_title_instance(tmp_path):
    a = Evidence(tmp_path / "a", "a.pdf", b"a", "pdf")
    b = Evidence(tmp_path / "b", "a.pdf", b"b", "pdf")
    c = Evidence(tmp_path / "c", "c.pdf", b"a", "pdf")
    for e in (a, b, c):
        add(e, "上一条。", ["重复标题"], section_instance="first")
        add(e, "本节正文。", ["重复标题"], section_instance="next")
        add(e, "另一条。", ["另一章"])
    chunks = make_chunks(a.blocks + b.blocks + c.blocks, 30, overlap=8)
    assert len(chunks) == 9 and all(not c["overlap_length"] for c in chunks)


def test_unresolved_sections_do_not_share_a_speculative_overlap(tmp_path):
    e = Evidence(tmp_path, "f.pdf", b"f", "pdf")
    for text in ["A" * 25 + "。", "说明。", "B" * 24 + "。"]:
        add(e, text, [])
    chunks = make_chunks(e.blocks, 35, overlap=6)
    assert len(chunks) == 2 and chunks[1]["overlap_reason"] == "unresolved_section"


def test_interleaved_parallel_columns_preserve_both_source_orders(tmp_path):
    from rag.section_recovery import column_order

    e = Evidence(tmp_path, "cols.pdf", b"raw", "pdf")
    for i in range(3):
        for side, name in [(0, "Left"), (0.52, "Right")]:
            b = add(e, name + str(i), [], kind="heading" if i == 0 else "text")
            b["bbox"] = [side + 0.02, 0.2 + i * 0.13, side + 0.43, 0.25 + i * 0.13]
    audit = []
    ordered = column_order(e.blocks, audit)
    assert [b["content"] for b in ordered] == [
        "Left0",
        "Left1",
        "Left2",
        "Right0",
        "Right1",
        "Right2",
    ]
    assert audit[0]["source_indices"] == [0, 2, 4, 1, 3, 5]


def test_small_table_and_intro_stay_together_atomic_rows_never_overlapped(tmp_path):
    e = Evidence(tmp_path, "a.pdf", b"table", "pdf")
    add(e, "限空载。", ["x"])
    add(e, "部件 ｜ V", ["x"], kind="table_row", table_id="1")
    add(e, "电压：5 V", ["x"], kind="table_row", table_id="1")
    add(e, "其他说明。", ["x"])
    chunks = make_chunks(e.blocks, 60, overlap=8)
    assert len(chunks) == 1 and chunks[0]["content_types"] == ["text", "table_row"]
    long = add(e, "测得电压：" + ("12345 " * 20), ["x"], kind="table_row", table_id="2")
    chunks = make_chunks(e.blocks, 50, overlap=15)
    spans = [
        s
        for c in chunks
        for s in c["source_spans"]
        if s["block_id"] == long["block_id"]
    ]
    assert len(spans) == 1 and (spans[0]["start"], spans[0]["end"]) == (
        0,
        len(long["content"]),
    )
    assert all(
        s["role"] == "new"
        for c in chunks
        for s in c["source_spans"]
        if s["content_type"] == "table_row"
    )


def test_empty_heading_is_audited_and_parent_is_carried_only_to_descendant(tmp_path):
    e = Evidence(tmp_path, "a.md", b"f", "md")
    add(e, "前言", ["前言"], kind="heading")
    add(e, "工作原理", ["原理"], kind="heading")
    add(e, "测量", ["原理", "测量"], kind="heading")
    add(e, "接入仪表。", ["原理", "测量"])
    logs = []
    chunks = make_chunks(e.blocks, 60, overlap=5, audit=logs)
    assert [c["content"] for c in chunks] == ["工作原理\n测量\n接入仪表。"]
    assert [a["text"] for a in logs] == ["前言"]


def test_large_table_repeats_applicability_with_independent_provenance(tmp_path):
    e = Evidence(tmp_path, "tab.pdf", b"table", "pdf")
    b = add(e, "仅限空载。", ["x"])
    for i in range(6):
        add(e, f"行{i} ｜ 输出电压：{i} V", ["x"], kind="table_row", table_id="one")
    cs = make_chunks(e.blocks, 38, overlap=0)
    assert len(cs) > 1
    assert all("仅限空载。" in c["content"] and c["overlap_length"] == 0 for c in cs)
    assert all(c["source_spans"][0]["role"] == "table_context" for c in cs[1:])
    assert len(map_evidence(evidence_anchor(b), cs)["chunk_ids"]) == len(cs)


def test_pdf_outline_can_include_operating_instructions(tmp_path):
    pdf = pymupdf.open()
    pg = pdf.new_page(width=400, height=500)
    e = Evidence(tmp_path, "machine.pdf", b"fixture", "pdf")
    for y, t, k in [
        (60, "Setup", "text"),
        (120, "1. Click Start.", "heading"),
        (160, "Press again.", "text"),
    ]:
        pg.insert_text((40, y), t)
        e.add(
            k,
            t,
            [],
            dict(
                origin=str(y),
                pdf_page_number=1,
                bbox=[0.095, (y - 13) / 500, 0.75, (y + 4) / 500],
            ),
            "fixture",
        )
    pdf.set_toc([[1, "Setup", 1, 45], [2, "1. Click Start.", 1, 104]])
    recover_sections(e.blocks, pdf, e.audit)
    pdf.close()
    assert [(b["content_type"], b["section_path"]) for b in e.blocks] == [
        ("heading", ["Setup"]),
        ("step", ["Setup"]),
        ("text", ["Setup"]),
    ]


def test_figure_explanation_remains_whole_and_source_is_preserved(tmp_path):
    e = Evidence(tmp_path, "pic.pdf", b"img", "pdf")
    literal = "ABCD\n" * 8
    meaning = "这里是一条连续的仪表观察记录。"
    b = add(e, literal + meaning, ["x"], kind="image", image_literal_end=len(literal))
    chunks = make_chunks(e.blocks, 17, overlap=6)
    assert any(meaning in c["content"] for c in chunks)
    assert all(not c["overlap_length"] for c in chunks)
    assert map_evidence(evidence_anchor(b), chunks)["complete"]


def test_bookmark_position_beats_earlier_same_text_and_survives_page_break(tmp_path):
    pdf = pymupdf.open()
    pdf.new_page(width=400, height=500)
    pdf.new_page(width=400, height=500)
    positions = [
        ("Overview", 50),
        ("Reset", 90),
        ("More context.", 130),
        ("Reset", 300),
        ("Release switch.", 330),
    ]
    for txt, y in positions:
        pdf[0].insert_text((40, y), txt)
    pdf[1].insert_text((40, 80), "Continues here.")
    pdf.set_toc([[1, "Overview", 1, 36], [2, "Reset", 1, 286]])
    path = tmp_path / "machine.pdf"
    pdf.save(path)
    pdf.close()
    e = Evidence(tmp_path / "records", "machine.pdf", path.read_bytes(), "pdf")
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            for bi, r in enumerate(page.get_text("blocks")):
                # Each physical label occupies its own retained block.
                e.add(
                    "text",
                    r[4].strip(),
                    [],
                    dict(
                        origin=str(bi),
                        pdf_page_number=i + 1,
                        bbox=[r[0] / 400, r[1] / 500, r[2] / 400, r[3] / 500],
                    ),
                    "fixture",
                )
        recover_sections(e.blocks, doc, e.audit)
    resets = [b for b in e.blocks if b["content"] == "Reset"]
    assert [b["content_type"] for b in resets] == ["text", "heading"]
    assert e.blocks[-1]["section_path"] == ["Overview", "Reset"]


def test_outline_absent_and_unit_instruction_or_prose_remain_as_knowledge(tmp_path):
    pdf = pymupdf.open()
    page = pdf.new_page(width=400, height=500)
    e = Evidence(tmp_path, "f.pdf", b"raw", "pdf")
    for y, text, kind in [
        (40, "Settings", "heading"),
        (90, "Increase by", "text"),
        (116, "50 ms.", "heading"),
        (154, "1. Click Start.", "heading"),
        (185, "Or cancel.", "text"),
    ]:
        page.insert_text((40, y), text)
        e.add(
            kind,
            text,
            ["Settings"],
            dict(
                origin=str(y),
                pdf_page_number=1,
                bbox=[0.098, (y - 12) / 500, 0.8, (y + 4) / 500],
            ),
            "fixture",
        )
    recover_sections(e.blocks, pdf, e.audit)
    pdf.close()
    assert [b["content_type"] for b in e.blocks] == [
        "heading",
        "text",
        "text",
        "step",
        "text",
    ]
    assert (
        all(b["section_path"] == ["Settings"] for b in e.blocks)
        and e.blocks[2]["joins_previous"]
    )


def test_budget_uses_real_tokenizers_and_reserved_query(tmp_path):
    assert fits("测试", "正常操作步骤。")
    assert not fits("测试", "\U0010ffff" * 800)
    left, mid, right = prompt_parts()
    actual = left + ("\U0010ffff" * 512) + mid + "测试\n" + "正常操作步骤。" + right
    assert len(tokenizer("Reranker").encode(actual).ids) < 3072
    e = Evidence(tmp_path, "t.pdf", b"f", "pdf")
    add(e, "\U0010ffff" * 800, ["x"], kind="table_row", table_id="tab")
    with pytest.raises(InvalidDocument):
        make_chunks(e.blocks)


def test_environment_and_zero_override_reach_actual_build(tmp_path, monkeypatch):
    p = tmp_path / "source.md"
    p.write_text("# 设置\n\n" + "测试。" * 500, encoding="utf8")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "0")
    a, c0 = build(p, tmp_path / "a")
    b, c1 = build(p, tmp_path / "b", overlap=100)
    assert a.document["chunk_overlap"] == 0 and b.document["chunk_overlap"] == 100
    assert not any(c["overlap_length"] for c in c0) and any(
        c["overlap_length"] for c in c1
    )
    assert (
        json.loads((tmp_path / "b" / "chunks.jsonl").read_text("utf8").splitlines()[1])
        == c1[1]
    )
