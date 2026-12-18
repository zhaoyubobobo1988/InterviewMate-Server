import asyncio
import hashlib
import json
import os
import subprocess
import sys
from io import BytesIO
from uuid import uuid4

import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import answer_worker
from answers import AnswerContext
from rag.documents import InvalidDocument, extract
from rag.migrate import migrate
from rag.models import DIMENSIONS, ModelUnavailable, PoolingModels, RagQuery
from rag.scheduler import QueueFull, RagScheduler
from rag.service import RagRuntime
from rag.storage import KnowledgeStore
from rag_gateway import RagGateway, RagOverloaded


def run(coroutine):
    return asyncio.run(coroutine)


def test_admission_overload_and_cancel_release():
    async def scenario():
        queue = RagScheduler(capacity=2, pipelines=1, embedding=1, reranking=1)

        async def retrieve():
            async with queue.retrieve():
                raise AssertionError("cancelled request must not start")

        async with queue.retrieve():
            waiting = asyncio.create_task(retrieve())
            await asyncio.sleep(0)
            assert queue.stats()["waiting"] == 1
            with pytest.raises(QueueFull):
                async with queue.retrieve():
                    pass
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert queue.stats()["waiting"] == 0
        assert queue.stats()["active"] == 0

    run(scenario())


def test_realtime_embedding_takes_slot_before_next_background_batch():
    async def scenario():
        queue = RagScheduler(capacity=4, pipelines=2, embedding=1, reranking=1)
        order = []

        async def embed(name, realtime):
            async with queue.embed(realtime=realtime):
                order.append(name)

        async with queue.embed(realtime=False):
            second_batch = asyncio.create_task(embed("background", False))
            query = asyncio.create_task(embed("realtime", True))
            await asyncio.sleep(0)
            assert order == []
        await asyncio.gather(second_batch, query)
        assert order == ["realtime", "background"]

    run(scenario())


def test_background_batch_waits_while_realtime_is_reranking():
    async def scenario():
        queue = RagScheduler(capacity=2, pipelines=1, embedding=2, reranking=1)
        started = asyncio.Event()

        async def background_batch():
            async with queue.embed(realtime=False):
                started.set()

        async with queue.retrieve(), queue.rerank():
            job = asyncio.create_task(background_batch())
            await asyncio.sleep(0)
            assert not started.is_set()
        await asyncio.wait_for(job, timeout=1)
        assert started.is_set()

    run(scenario())


def pdf_fixture(*texts):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in texts:
        page = writer.add_blank_page(width=300, height=400)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 10 Tf 36 360 Td (" + text.encode("ascii") + b") Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
    result = BytesIO()
    writer.write(result)
    return result.getvalue()


def test_pdf_and_docx_preserve_content_and_headings():
    pages = extract(pdf_fixture("InterviewMate PDF fixture", "Separate evidence"), "pdf")
    assert pages == [("第 1 页", "InterviewMate PDF fixture"), ("第 2 页", "Separate evidence")]
    word = Document()
    word.add_heading("检索方案", 1)
    word.add_paragraph("向量按租户隔离。" * 140)
    table = word.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "并发容量"
    table.cell(0, 1).text = "80 人"
    output = BytesIO()
    word.save(output)
    chunks = extract(output.getvalue(), "docx")
    assert len(chunks) >= 2 and all(title == "检索方案" and len(text) <= 700 for title, text in chunks)
    assert sum(text.count("向量按租户隔离。") for _, text in chunks) == 140
    assert any("并发容量" in text and "80 人" in text for _, text in chunks)
    with pytest.raises(InvalidDocument, match="invalid_document"):
        extract(b"broken zip", "docx")


def test_markdown_keeps_headings_and_accesses_no_converter(monkeypatch):
    monkeypatch.setenv("RAG_MINERU_PYTHON", "unavailable-test-converter")
    chunks = extract("# 项目介绍\n支持 80 人。\n## 测试方法\n两位用户分别验证。".encode("utf-8-sig"), "md")
    assert chunks == [("项目介绍", "# 项目介绍\n支持 80 人。"), ("测试方法", "## 测试方法\n两位用户分别验证。")]
    with pytest.raises(InvalidDocument, match="invalid_document"):
        extract(b"\xff", "md")


def test_vision_pdf_is_selected_by_content_and_captions_reach_chunks(monkeypatch):
    from rag import documents

    pdf = pdf_fixture("Panel")
    monkeypatch.setenv("RAG_VISION_MODE", "auto")
    monkeypatch.delenv("RAG_VISION_ALLOWED_SHA256", raising=False)
    assert documents._vision_mode_for(pdf) == "off"
    monkeypatch.setenv("RAG_VISION_ALLOWED_SHA256", hashlib.sha256(pdf).hexdigest())
    assert documents._vision_mode_for(pdf_fixture("Other manual")) == "off"

    def parse_with_figures(data, mode, directory):
        assert data == pdf and mode == "auto"
        return [(1, "# 控制面板\n图中按钮 MRES")]

    monkeypatch.setattr(documents, "_pdf_markdown_pages", parse_with_figures)
    assert extract(pdf, "pdf") == [("第 1 页 · 控制面板", "# 控制面板\n图中按钮 MRES")]
    monkeypatch.setenv("RAG_VISION_MODE", "off")
    assert documents._vision_mode_for(pdf) == "off"


def test_sample_pdf_can_resume_as_a_full_markdown_export(tmp_path):
    source = tmp_path / "manual.pdf"
    source.write_bytes(pdf_fixture("First section", "New section"))
    out = tmp_path / "converted"
    command = [
        os.environ.get("RAG_MINERU_PYTHON", sys.executable), "-m", "rag.pdf_pipeline",
        "--input", str(source), "--out", str(out), "--vision", "off",
    ]
    subprocess.run(command + ["--mode", "ingest", "--limit-pages", "1"], check=True, capture_output=True)
    assert len(json.loads((out / "pages.json").read_text(encoding="utf-8"))) == 1
    subprocess.run(command + ["--mode", "both"], check=True, capture_output=True)
    pages = json.loads((out / "pages.json").read_text(encoding="utf-8"))
    assert [page for page, _ in pages] == [1, 2]
    assert "New section" in (out / "book.md").read_text(encoding="utf-8")


def test_pooling_contract_and_experience_gate():
    async def scenario():
        rows = [{
            "document_id": uuid4(), "revision_id": uuid4(), "chunk_id": uuid4(),
            "filename": "notes.pdf", "section_title": "缓存", "chunk_index": index, "content": "A cache note",
            "kind": kind,
        } for index, kind in enumerate(("reference", "experience"))]

        def handle(req):
            body = json.loads(req.content)
            if req.url.path == "/v1/embeddings":
                assert body["input"][0].startswith("Instruct: ")
                return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0] + [0.0] * (DIMENSIONS - 1)}]})
            return httpx.Response(200, json={"results": [
                {"index": 0, "relevance_score": 0.96}, {"index": 1, "relevance_score": 0.75}
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            models = PoolingModels(client, "http://embed.test", "http://rerank.test")
            vector, = await models.embed(["查询"], query=True)
            assert len(vector) == DIMENSIONS and vector[0] == 1.0
            result = await models.rerank("讲讲你做过的项目", rows, 0.6)
            assert len(result) == 1 and result[0].kind == "experience"
            assert not await models.rerank("讲讲你做过的项目", rows, 0.99)

    run(scenario())


def test_english_question_reaches_all_retrievers_unchanged_with_chinese_evidence():
    from rag import lexical

    query = "How did your project prevent duplicate writes with PostgreSQL?"
    memo = "我负责重试去重，用 PostgreSQL 唯一约束防止重复写入。"
    rows = [{"document_id": uuid4(), "revision_id": uuid4(), "chunk_id": uuid4(),
             "filename": "notes.md", "section_title": "重试", "chunk_index": i, "content": content,
             "kind": kind} for i, (kind, content) in enumerate([
                 ("reference", "通用方案建议使用幂等键。"), ("experience", memo)])]
    calls = []

    class Store:
        async def has_ready(self, user, *, source_revisions=()):
            return user == "owner" and all(rev == rows[1]["revision_id"] for rev in source_revisions)

        async def nearest(self, user, vector):
            assert vector[0] == 1.0
            return rows

        async def lexical_candidates(self, user, question):
            calls.append(("BM25", question))
            counts, length = lexical.counts(memo)
            for text, hit in [(question, True), ("How did your project prevent duplicate writes?", False)]:
                score = lexical.score(lexical.tokenize(text), counts, length, length, dict.fromkeys(counts, 1), 2)
                assert (score > 0) is hit
            return [rows[1]]

    def model(request):
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            calls.append(("embed", body["input"][0].split("\nQuery: ")[1]))
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] + [0.0] * (DIMENSIONS - 1)}]})
        calls.append(("rerank", body["query"]))
        assert body["documents"][0].endswith(memo)
        # Even a higher-scored reference cannot stand in for a personal accomplishment.
        return httpx.Response(200, json={"results": [
            {"index": 0, "relevance_score": 0.8}, {"index": 1, "relevance_score": 0.99}]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
            models = PoolingModels(client, "http://embed.test", "http://rerank.test")
            queue = RagScheduler(capacity=2, pipelines=1, embedding=1, reranking=1)
            runtime = RagRuntime(Store(), models, queue, 0.6, hybrid=True)
            result = await runtime.retrieve("owner", RagQuery(question=query, request_id="en-1"))
            assert [item.content for item in result["sources"]] == [memo]
            assert calls == [("embed", query), ("BM25", query), ("rerank", query)]

    run(scenario())


def test_unavailable_reranker_does_not_return_unranked_candidates():
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client:
            models = PoolingModels(client, "http://embed.test", "http://rerank.test")
            with pytest.raises(ModelUnavailable):
                await models.rerank("question", [{"section_title": "title", "content": "text"}], 0.6)

    run(scenario())


def test_no_ready_index_bypasses_models_and_queue():
    class EmptyStore:
        async def has_ready(self, user, *, source_revisions=()):
            assert user == "sample"
            return False

    queue = RagScheduler(capacity=2, pipelines=1, embedding=1, reranking=1)
    runtime = RagRuntime(EmptyStore(), None, queue, 0.6)
    response = run(runtime.retrieve("sample", RagQuery(question="test", request_id="test-id")))
    assert response["reason"] == "index_unavailable" and response["sources"] == []
    assert queue.stats()["admitted"] == 0


def test_rag_wait_does_not_reserve_answer_and_cancel_cleans_up():
    class WaitingGateway:
        def __init__(self):
            self.ready = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def retrieve(self, user, question, request_id, knowledge_version):
            self.ready.set()
            try:
                await asyncio.Future()
            finally:
                self.cancelled.set()

    async def scenario():
        gateway = WaitingGateway()
        capacity = answer_worker.AnswerCapacity(1, 0, 2)
        context = AnswerContext("c", "sample", "prompt", "style", False, False, 5, ())
        stream = answer_worker.rag_answer_events(None, context, "question", gateway, "id", capacity)
        assert (await anext(stream))["stage"] == "rag"
        waiting = asyncio.create_task(anext(stream))
        await asyncio.wait_for(gateway.ready.wait(), 2)
        ticket = capacity.reserve()
        assert ticket.done() and capacity.active == 1
        capacity.release(ticket)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert gateway.cancelled.is_set() and capacity.active == 0

    run(scenario())


def test_gateway_distinguishes_overload_and_backend_failure():
    async def scenario():
        async def transport(req):
            assert req.headers["x-interviewmate-user"] == "sample"
            return httpx.Response(503, json={"detail": {
                "code": "rag_queue_full" if json.loads(req.content)["question"] == "busy" else "rag_model_unavailable"
            }})

        async with httpx.AsyncClient(base_url="http://rag.test", transport=httpx.MockTransport(transport)) as client:
            gateway = RagGateway(client, "internal-test-key")
            with pytest.raises(RagOverloaded):
                await gateway.retrieve("sample", "busy", "id")
            assert await gateway.retrieve("sample", "failure", "id") == ([], "rag_unavailable", {})

    run(scenario())


def test_authenticated_gateway_ignores_client_supplied_identity(tmp_path, monkeypatch):
    registry = tmp_path / "users.json"
    registry.write_text(json.dumps({"users": [
        {"user_id": "owner", "enabled": True, "key_sha256": hashlib.sha256(b"owner-key").hexdigest()},
    ]}), encoding="utf-8")
    monkeypatch.setenv("ASR_API_KEY", "legacy-test-key")
    monkeypatch.setenv("ASR_USERS_FILE", str(registry))
    monkeypatch.setenv("ANSWER_CONTEXT_DB", str(tmp_path / "contexts.sqlite3"))
    monkeypatch.delenv("RAG_INTERNAL_URL", raising=False)

    class FakeGateway:
        async def documents(self, user, method, **kwargs):
            return 200, {"documents": [user]}

    with TestClient(answer_worker.app) as client:
        answer_worker.app.state.rag = FakeGateway()
        route = "/v1/knowledge/documents"
        assert client.get(route).status_code == 401
        assert client.get(route, headers={"Authorization": "Bearer legacy-test-key"}).status_code == 403
        owner = client.get(route, headers={"Authorization": "Bearer owner-key", "X-InterviewMate-User": "other"})
        assert owner.json() == {"documents": ["owner"]}


@pytest.mark.skipif(not os.getenv("RAG_TEST_DATABASE_URL"), reason="Run against a dedicated pgvector test database")
def test_postgresql_revision_and_tenant_isolation():
    database = os.environ["RAG_TEST_DATABASE_URL"]
    migrate(database)

    async def scenario():
        async with AsyncConnectionPool(database, open=False, min_size=1, max_size=2,
                                       kwargs={"row_factory": dict_row}) as pool:
            await pool.wait()
            store = KnowledgeStore(pool, "test-2560-l2", 128)
            owner, foreign = f"owner-{uuid4().hex}", f"foreign-{uuid4().hex}"
            doc, revision = uuid4(), uuid4()
            vector = [1.0] + [0.0] * (DIMENSIONS - 1)
            first = await store.register(owner, "original.docx", "experience", "docx", str(revision), doc, revision, False)
            assert first["index_status"] == "queued" and not await store.has_ready(owner)
            job = await store.claim()
            assert job["revision_id"] == revision
            assert await store.publish(job, [("section", "owner-only passage")], [vector])
            view = await store.nearest(owner, vector)
            assert await store.nearest(foreign, vector) == []
            assert view[0]["content"] == "owner-only passage"
            replacement = uuid4()
            await store.register(owner, "replacement.md", "reference", "md", str(replacement), doc, replacement, True)
            assert (await store.nearest(owner, vector))[0]["revision_id"] == revision
            job = await store.claim()
            assert job["revision_id"] == replacement
            await store.fail(job, "invalid_document", retry=False)
            assert (await store.documents(owner))[0]["index_status"] == "failed"
            assert not await store.has_ready(owner)
            assert (await store.nearest(owner, vector))[0]["revision_id"] == revision

    run(scenario())
