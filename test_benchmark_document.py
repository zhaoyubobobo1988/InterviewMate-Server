from collections import Counter
from copy import deepcopy

import pytest

from tools.rebuild_benchmark_document import (
    Writer,
    audit_spans,
    link_table_contexts,
    review_spans,
    source_match,
    table_row,
    verify,
)


def block(bid, index, content):
    return dict(
        block_id=bid,
        block_index=index,
        content=content,
        document_id="doc",
        revision_id="rev",
        pdf_page_number=2,
        bbox=[0.1, 0.1, 0.8, 0.15],
        content_type="text",
    )


def chunk(cid, sources):
    text = ""
    spans = []
    for b, role, left, right in sources:
        if text:
            text += "\n"
        start = len(text)
        text += b["content"][left:right]
        spans.append(
            dict(
                block_id=b["block_id"],
                document_id="doc",
                revision_id="rev",
                start=left,
                end=right,
                chunk_start=start,
                chunk_end=len(text),
                role=role,
            )
        )
    return dict(
        chunk_id=str(cid),
        chunk_index=cid,
        document_id="doc",
        revision_id="rev",
        content=text,
        source_spans=spans,
    )


def test_repeated_source_and_repeated_wording_are_independent():
    a = block("a", 0, "条件甲")
    b = block("b", 1, "条件甲")
    cs = [
        chunk(0, [(a, "new", 0, 2)]),
        chunk(1, [(a, "overlap", 0, 2), (a, "new", 2, 3)]),
        chunk(2, [(a, "table_context", 0, 3), (b, "new", 0, 3)]),
    ]
    refs, stats = audit_spans(a, [a, b], cs)
    assert stats["new"] == Counter(characters=6, spans=3)
    assert [s["role"] for s in refs["a"]] == ["new", "overlap", "new", "table_context"]
    for bad in (cs[:1], [*cs, chunk(3, [(b, "new", 0, 3)])]):
        with pytest.raises(ValueError):
            audit_spans(a, [a, b], bad)
    mutated = deepcopy(cs)
    mutated[0]["content"] = "不同"
    with pytest.raises(ValueError):
        audit_spans(a, [a, b], mutated)


def test_heading_alignment_respects_position_and_returns_only_original_prefix():
    b = block("b", 0, "概述通过界面管理。")
    line = dict(norm="概述", text="概述", bbox=[0.1, 0.1, 0.2, 0.13])
    assert source_match(b, line) == (0, 2)
    assert source_match(b, dict(line, bbox=[0.1, 0.8, 0.2, 0.83])) is None
    assert source_match(dict(b, content="详情请参阅概述。"), line) is None


def test_expanded_rowspan_and_cell_delimiters_round_trip():
    b = dict(
        block("b", 0, "参数 ｜ A<B"),
        content_type="table_row",
        header_row=False,
        cells=[dict(col=0, rowspan=2, colspan=1), dict(col=1, rowspan=1, colspan=1)],
        cell_spans=[dict(start=0, end=2, col=0), dict(start=5, end=8, col=1)],
    )
    w = Writer()
    r = dict(pieces=[], section_path=[])
    table_row(w, b, r, "html", False, [])
    out = "".join(w.parts)
    assert "rowspan=" not in out
    assert "<td>参数</td><td>A&lt;B</td>" in out
    verify(out, [r], [b])
    with pytest.raises(ValueError):
        verify(out.replace("参数", "参错"), [r], [b])


def test_explicit_review_addresses_only_unique_source_intervals():
    b = dict(
        block("b", 0, "原文示意图。A（编号错）。B（编号错）。"),
        content_type="image",
        image_literal_end=6,
    )
    doc = dict(document_hash="pdf", revision_id="rev")
    item = dict(
        block_id="b", quote="编号错", reason="与原表冲突", evidence_block_ids=[]
    )
    review = dict(**doc, claims=[item])
    with pytest.raises(ValueError):
        review_spans(review, doc, [b])
    actual = review_spans(dict(review, claims=[dict(item, after="B（")]), doc, [b])[
        "b"
    ][0]
    assert b["content"][actual["start"] : actual["end"]] == "编号错"
    with pytest.raises(ValueError):
        review_spans(dict(review, revision_id="old"), doc, [b])


def evidence(bid, content, *, table=None, lead=(), route=None, page=1, section="手册"):
    record = dict(
        block_id=bid,
        content=content,
        section_path=[section],
        pdf_page_number=page,
        source_type="table_row" if table else "text",
    )
    if table:
        record["table"] = dict(
            table_id=table,
            navigation_block_id=route,
            preceding_block_ids=list(lead),
            d_qualifier_block_ids=[],
        )
    return record


def evidence_chunk(cid, added, *, context=(), overlap=()):
    sources = [
        (r, role, 0, len(r["content"]))
        for role, group in (
            ("overlap", overlap),
            ("table_context", context),
            ("new", added),
        )
        for r in group
    ]
    return chunk(cid, sources)


def test_one_table_binds_the_explicit_d_prefix_to_each_new_row():
    q = evidence("condition", "以下选项仅适用于设备甲。")
    rows = [evidence(k, k, table="T", lead=["condition"]) for k in ("header", "value")]
    link_table_contexts([evidence_chunk(0, rows, context=[q])], [q, *rows])
    assert [r["table"]["d_qualifier_block_ids"] for r in rows] == [
        ["condition"],
        ["condition"],
    ]


@pytest.mark.parametrize(
    "same_wording",
    [False, True],
    ids=["different-conditions", "equal-text-different-blocks"],
)
def test_a_later_table_in_the_chunk_keeps_its_own_original_condition(same_wording):
    a = evidence("qa", "仅用于设备甲")
    b = evidence("qb", a["content"] if same_wording else "仅用于设备乙")
    row_a = evidence("a1", "参数甲", table="A", lead=["qa"])
    row_b = evidence("b1", "参数乙", table="B", lead=["qb"])
    next_b = evidence("b2", "参数丙", table="B", lead=["qb"], page=2)
    chunks = [
        evidence_chunk(1, [row_a, b, row_b], context=[a]),
        evidence_chunk(2, [next_b], context=[b]),
    ]
    link_table_contexts(chunks, [a, row_a, b, row_b, next_b])
    assert row_a["table"]["d_qualifier_block_ids"] == ["qa"]
    assert row_b["table"]["preceding_block_ids"] == ["qb"]
    assert row_b["table"]["d_qualifier_block_ids"] == []
    assert next_b["table"]["d_qualifier_block_ids"] == ["qb"]


def test_cross_page_table_links_only_rows_in_the_chunk_that_inherited_the_prefix():
    q = evidence("q", "试验条件")
    rows = [
        evidence(str(p), "表行", table="T", lead=["q"], page=p) for p in (1, 2, 3, 4)
    ]
    link_table_contexts(
        [
            evidence_chunk(0, [q, rows[0]]),
            evidence_chunk(1, rows[1:3], context=[q]),
            evidence_chunk(2, [rows[3]]),
        ],
        [q, *rows],
    )
    assert [r["table"]["d_qualifier_block_ids"] for r in rows] == [[], ["q"], ["q"], []]
    assert all(r["table"]["preceding_block_ids"] == ["q"] for r in rows)


def test_table_without_condition_does_not_inherit_prose_or_overlap():
    intro = evidence("intro", "下表列出参数。")
    row = evidence("r", "数据", table="T", lead=["intro"])
    link_table_contexts([evidence_chunk(1, [row], overlap=[intro])], [intro, row])
    assert row["table"]["d_qualifier_block_ids"] == []
    assert "table_context_review" not in intro


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("later_navigation", "original_table_or_preface_scope_disagrees"),
        ("intervening_text", "prefix_not_followed_by_a_new_table_row"),
        ("two_prefixes", "multiple_inherited_conditions"),
        ("late_prefix", "prefix_not_followed_by_a_new_table_row"),
        ("no_new_rows", "prefix_not_followed_by_a_new_table_row"),
    ],
)
def test_ambiguous_condition_is_audited_without_assigning_a_table(scenario, reason):
    qa = evidence("qa", "相同文字")
    a = evidence("a", "甲", table="same-table-id", lead=["nav-a", "qa"], route="nav-a")
    nav = evidence("nav-b", "路径到下一模块")
    qb = evidence("qb", "相同文字")
    b = evidence("b", "乙", table="same-table-id", lead=["nav-b", "qb"], route="nav-b")
    if scenario == "late_prefix":
        c = chunk(9, [(a, "new", 0, 1), (qa, "table_context", 0, len(qa["content"]))])
    else:
        added = {
            "later_navigation": [b],
            "intervening_text": [nav, b],
            "two_prefixes": [a],
            "no_new_rows": [],
        }[scenario]
        c = evidence_chunk(
            9, added, context=[qa, qb] if scenario == "two_prefixes" else [qa]
        )
    link_table_contexts([c], [qa, a, nav, qb, b])
    assert (
        a["table"]["d_qualifier_block_ids"] == b["table"]["d_qualifier_block_ids"] == []
    )
    assert qa["table_context_review"][0]["detail"] == reason
    assert qa["table_context_review"][0]["chunk_id"] == "9"
