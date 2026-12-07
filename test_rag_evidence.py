"""Specific evidence regressions. No live model key is required for these tests."""

import asyncio
import json
import os
from uuid import uuid4

import httpx
import pytest
from docx import Document

from rag.documents import extract_revision
from rag.evidence import (
    Evidence,
    evidence_anchor,
    make_chunks,
    map_evidence,
    read_lines,
)
from rag.evidence_tables import Tables, html_grid
from rag.vision import VisionClient, VisionConfig


def test_ranges_survive_rechunk_and_keep_each_page(tmp_path):
    e = Evidence(tmp_path, "a.pdf", b"sample", "pdf")
    a = e.add(
        "text", "abcdef", ["section"], dict(origin="a", pdf_page_number=2), "fixture"
    )
    e.add("text", "uvwxyz", ["section"], dict(origin="b", pdf_page_number=3), "fixture")
    anchor = evidence_anchor(a, 1, 6, fact_id="question/requirement")
    wide = make_chunks(e.blocks, 20)
    assert wide[0]["page_start"] == 2 and wide[0]["page_end"] == 3
    narrow = make_chunks(e.blocks, 3)
    assert (
        len(map_evidence(anchor, narrow)["chunk_ids"]) == 2
        and map_evidence(anchor, narrow)["complete"]
    )
    assert map_evidence(anchor, wide)["complete"]
    assert not map_evidence(dict(anchor, revision_id=str(uuid4())), wide)["complete"]
    assert not map_evidence(dict(anchor, quote="wrong"), wide)["complete"]


def test_tables_keep_coordinates_headers_footnotes_and_continuation(tmp_path):
    e = Evidence(tmp_path, "t.pdf", b"original", "pdf")
    tables = Tables()
    markup = '<table><thead><tr><th rowspan="2">设备</th><th colspan="2">电压</th></tr><tr><th>输入 V</th><th>输出 V</th></tr></thead><tbody><tr><td>A</td><td>12</td><td>5</td></tr></tbody></table>'
    grid, count, _ = html_grid(markup)
    assert count == 2 and grid[0][0] is grid[1][0] and grid[0][1] is grid[0][2]
    for page, box in [(3, [0.1, 0.7, 0.8, 0.95]), (4, [0.1, 0.1, 0.8, 0.3])]:
        tables.emit(
            e,
            grid,
            count,
            "设备参数",
            ["限空载"],
            ["规格"],
            dict(origin="t", pdf_page_number=page, bbox=box),
            "source",
        )
    rows = [b for b in e.blocks if not b["header_row"]]
    assert rows[0]["table_id"] == rows[1]["table_id"] and len(rows) == 2
    assert all(
        "输入 V：12" in b["content"]
        and "输出 V：5" in b["content"]
        and "限空载" in b["content"]
        for b in rows
    )
    assert all(
        set(s["block_id"] for s in c["source_spans"]) for c in make_chunks(e.blocks, 8)
    )


def test_vision_cache_includes_context_model_and_prompt(tmp_path):
    calls = []
    config = VisionConfig("https://example.invalid/v1", "model", "fixture", tmp_path)
    with VisionClient(config) as client:

        def response(request):
            calls.append(json.loads(request.content))
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client._client = httpx.Client(transport=httpx.MockTransport(response))

        def describe(section):
            return client.describe(
                b"test-image",
                "image/png",
                kind="context_figure",
                context={"section": section},
            )

        assert not describe("start").cached and describe("start").cached
        assert not describe("stop").cached
        config.prompt_version = "two"
        assert not describe("stop").cached
        config.model = "other"
        assert not describe("stop").cached
        assert len(calls) == 4
        parts = calls[0]["messages"][1]["content"]
        assert parts[0]["type"] == "text" and "base64" not in parts[0]["text"]
        assert parts[1]["type"] == "image_url"


def test_standalone_office_image_sees_its_adjacent_paragraphs(tmp_path, monkeypatch):
    import base64
    from io import BytesIO
    from rag import evidence_pdf
    from rag.evidence_office import prepare_office

    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+s0XkAAAAASUVORK5CYII="
    markdown = f"# 诊断\n\n服务代码见下图。\n\n![](data:image/png;base64,{png})\n\n记录屏幕值。\n"
    word, buf = Document(), BytesIO()
    word.add_heading("诊断", level=1)
    word.add_paragraph("服务代码见下图。")
    word.add_picture(BytesIO(base64.b64decode(png)))
    word.add_paragraph("记录屏幕值。")
    word.save(buf)
    contexts = []

    def observe(_client, _image, _mime, context):
        contexts.append(context)
        return dict(status="vision", index=True, literal="CODE 47", knowledge="服务代码为 47。")

    monkeypatch.setattr(evidence_pdf, "read_figure", observe)
    for kind, blob in (("md", markdown.encode()), ("docx", buf.getvalue())):
        e = Evidence(tmp_path / kind, "source." + kind, blob, kind)
        prepare_office(e, blob, kind, object())
        figure, = [block for block in e.blocks if block["content_type"] == "image"]
        assert figure["source_asset_id"] and "47" in figure["content"]
        assert contexts[-1]["before"] == "服务代码见下图。" and contexts[-1]["after"] == "记录屏幕值。"
        assert contexts[-1]["section"] == ["诊断"]


def test_non_paginated_sources_markdown_docx_and_inline_images(tmp_path):
    from io import BytesIO

    md = "# 现场\n开始![操作图](data:image/png;base64,YWJj)结束\n\n|部件|电压|\n|---|---|\n|A|3 V|"
    buff = BytesIO()
    wd = Document()
    wd.add_heading("设备", level=1)
    wd.add_paragraph("操作流程")
    tab = wd.add_table(rows=2, cols=2)
    tab.cell(0, 0).text = "设备"
    tab.cell(0, 1).text = "电压"
    tab.cell(1, 0).text = "B"
    tab.cell(1, 1).text = "3 V"
    wd.save(buff)
    for ext, blob in [("md", md.encode()), ("docx", buff.getvalue())]:
        folder = tmp_path / ext
        folder.mkdir()
        root, chunks = extract_revision(
            blob,
            dict(
                file_type=ext,
                filename="manual." + ext,
                document_id=uuid4(),
                revision_id=uuid4(),
            ),
            folder,
        )
        blocks = read_lines(root / "blocks.jsonl")
        assert all(b["pdf_page_number"] is None for b in blocks)
        assert any("电压：3 V" in b["content"] for b in blocks)
        assert all(
            c["page_start"] is None
            and c["page_end"] is None
            and "base64" not in c["content"]
            for c in chunks
        )
        if ext == "md":
            figure = next(b for b in blocks if b["content_type"] == "image")
            assert figure["content"] == "操作图" and figure["source_asset_id"]
            loc = figure["locator"]
            assert md[loc["char_start"] : loc["char_end"]].startswith("![")


@pytest.mark.skipif(
    not os.getenv("RAG_TEST_DATABASE_URL"), reason="isolated pgvector database required"
)
def test_worker_publication_persists_real_spans_and_source_and_same_revision(
    tmp_path, monkeypatch
):
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool
    from rag.worker import index
    from rag.storage import KnowledgeStore
    from rag.migrate import migrate

    url = os.environ["RAG_TEST_DATABASE_URL"]
    migrate(url)

    async def check():
        async with AsyncConnectionPool(
            url,
            open=False,
            min_size=1,
            max_size=1,
            kwargs={"row_factory": dict_row, "prepare_threshold": None},
        ) as pool:
            st = KnowledgeStore(pool, "fixture-2560", 100)
            owner = f"evidence-{uuid4()}"
            doc, rev = uuid4(), uuid4()
            await st.register(
                owner,
                "manual.md",
                "reference",
                "md",
                str(rev),
                doc,
                rev,
                False,
                local_upload=True,
            )
            job = await st.claim((owner, doc, rev))
            raw = "# 测试\n实测电压为 5 V。".encode()
            (tmp_path / str(rev)).write_bytes(raw)
            monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path))
            sent = []

            def embed(req):
                texts = json.loads(req.content)["texts"]
                sent.extend(texts)
                return httpx.Response(
                    200,
                    json={
                        "embeddings": [[1.0] + [0.0] * 2559 for _ in texts],
                        "model_version": st.model_version,
                    },
                )

            async with httpx.AsyncClient(
                base_url="http://test", transport=httpx.MockTransport(embed)
            ) as http:
                await index(job, st, None, http)
            async with pool.connection() as conn:
                row = await (
                    await conn.execute(
                        "SELECT content,provenance FROM interviewmate_rag.knowledge_chunks WHERE user_id=%s",
                        (owner,),
                    )
                ).fetchone()
                assert row["content"] in sent and str(rev) not in row["content"]
                source = row["provenance"]["source_spans"][0]
                block = await (
                    await conn.execute(
                        "SELECT metadata FROM interviewmate_rag.knowledge_blocks WHERE user_id=%s AND block_id=%s",
                        (owner, source["block_id"]),
                    )
                ).fetchone()
                assert block["metadata"]["locator"] == source["locator"]
                blob = await (
                    await conn.execute(
                        "SELECT object_key,size_bytes,asset_id FROM interviewmate_rag.knowledge_source_assets WHERE user_id=%s AND mime='text/markdown'",
                        (owner,),
                    )
                ).fetchone()
                from hashlib import sha256
                assert blob == {"object_key": str(rev), "size_bytes": len(raw), "asset_id": sha256(raw).hexdigest()}
            await st.delete_document(owner, doc)
            async with pool.connection() as conn:
                for table in ("knowledge_blocks", "knowledge_source_assets"):
                    assert not await (
                        await conn.execute(
                            f"SELECT 1 FROM interviewmate_rag.{table} WHERE user_id=%s",
                            (owner,),
                        )
                    ).fetchone()

    asyncio.run(check())


def test_mixed_toc_and_body_same_pdf_page(tmp_path):
    # The parser environment can open the generated PDF and consume actual source bboxes.
    import subprocess, sys

    script = r"""from pathlib import Path
import sys,pymupdf
from rag.evidence import Evidence
from rag.evidence_pdf import prepare_pdf
p=Path(sys.argv[1]);pdf=pymupdf.open();pg=pdf.new_page(width=400,height=500)
rows=[('text','Contents',45),('text','1. Setup ........ 12',70),('text','2. Reset ........ 18',92),('paragraph_title','Operating instructions',170),('text','Hold the reset button for two seconds.',194)]
blocks=[]
for n,(typ,txt,y) in enumerate(rows):
 pg.insert_text((40,y),txt);blocks.append(dict(type=typ,index=n,bbox=[.08,(y-12)/500,.93,(y+3)/500],content=[dict(type='text',content=txt)]))
blob=pdf.tobytes();pdf.close();e=Evidence(p,'mixed.pdf',blob,'pdf');prepare_pdf(e,blob,dict(pages=[dict(page_idx=0,blocks=blocks)])); assert [b['content'] for b in e.blocks]==[r[1] for r in rows[-2:]];assert sum(a['reason']=='toc' for a in e.audit)==3
"""
    subprocess.run(
        [
            os.environ.get("RAG_MINERU_PYTHON", sys.executable),
            "-c",
            script,
            str(tmp_path),
        ],
        check=True,
    )
