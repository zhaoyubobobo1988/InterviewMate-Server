"""Exercise four real Answer processes over HTTP with clearly simulated model fixtures."""

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from answers import ContextStore
from api_common import while_connected
from rag.models import RagQuery, Source
from rag.scheduler import RagScheduler
from rag.service import RagRuntime


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def until(condition):
    async with asyncio.timeout(12):
        while not await condition():
            await asyncio.sleep(0.03)


def test_four_answer_processes_keep_plain_requests_moving_during_rag_wait(tmp_path):
    async def scenario():
        scheduler = RagScheduler(capacity=4, pipelines=1, embedding=1, reranking=1)
        source = Source(
            document_id=uuid4(), revision_id=uuid4(), chunk_id=uuid4(), filename="fixture.docx",
            section_title="Redis", chunk_index=0, content="隔离样例片段", kind="reference", score=0.98,
        )

        class Store:
            async def has_ready(self, user, *, source_revisions=()):
                return user == "owner" and all(rev == source.revision_id for rev in source_revisions)

            async def nearest(self, user, _embedding):
                assert user == "owner"
                return [source]

        class Models:
            async def embed(self, inputs, *, query):
                if inputs[0].startswith("wait"):
                    await asyncio.Future()
                return [[1.0]]

            async def rerank(self, _question, rows, _score):
                return [] if _question == "灯塔诊断屏的服务代码是什么？" else rows

        fixtures = FastAPI()
        runtime = RagRuntime(Store(), Models(), scheduler, 0.6)

        @fixtures.post("/internal/retrieve")
        async def retrieve(request: Request, query: RagQuery):
            assert request.headers["authorization"] == "Bearer internal-fixture"
            return await while_connected(runtime.retrieve(request.headers["x-interviewmate-user"], query),
                                         request.receive, "http.disconnect")

        @fixtures.post("/chat/completions")
        async def fake_model(request: Request):
            payload = await request.json()
            if payload["messages"][-1]["content"] == "灯塔诊断屏的服务代码是什么？":
                rules = payload["messages"][0]["content"]
                assert "本次检索返回 0 条证据" in rules and "不猜测具体值" in rules
            if payload["messages"][-1]["content"] == "plain":
                assert "本次检索返回 0 条证据" not in payload["messages"][0]["content"]
            value = "带参考" if "隔离样例片段" in payload["messages"][-1]["content"] else "普通回答"
            event = json.dumps({"choices": [{"delta": {"content": value}}]}, ensure_ascii=False)
            return StreamingResponse(iter((f"data: {event}\n\n", "data: [DONE]\n\n")), media_type="text/event-stream")

        registry = tmp_path / "users.json"
        registry.write_text(json.dumps({"users": [
            {"user_id": name, "enabled": True, "key_sha256": hashlib.sha256(f"{name}-key".encode()).hexdigest()}
            for name in ("owner", "other")
        ]}), encoding="utf-8")
        contexts = tmp_path / "contexts.sqlite3"
        ContextStore(contexts)
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        fixture_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(fixtures, log_level="warning", lifespan="off"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        worker_urls, workers = [], []
        env = {**os.environ, "RAG_INTERNAL_URL": fixture_url, "RAG_INTERNAL_TOKEN": "internal-fixture",
               "ASR_API_KEY": "legacy-fixture", "ASR_USERS_FILE": str(registry), "ANSWER_CONTEXT_DB": str(contexts),
               "ANSWER_MAX_ACTIVE": "1", "ANSWER_MAX_WAITING": "0", "AI_API_KEY": "fake",
               "AI_API_BASE_URL": fixture_url, "AI_MODEL": "mock-deepseek"}
        try:
            for _ in range(4):
                port = local_port()
                workers.append(subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "answer_worker:app", "--host", "127.0.0.1",
                     "--port", str(port), "--no-access-log"],
                    cwd=Path(__file__).resolve().parent, env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ))
                worker_urls.append(f"http://127.0.0.1:{port}/v1")

            async with httpx.AsyncClient(timeout=12, trust_env=False, headers={"Authorization": "Bearer owner-key"}) as client:
                async def ready():
                    try:
                        replies = await asyncio.gather(*(client.get(url + "/answers/health", timeout=0.5)
                                                        for url in worker_urls))
                        return all(reply.status_code == 200 for reply in replies)
                    except httpx.RequestError:
                        return False

                await until(ready)
                created = await client.post(worker_urls[0] + "/answer-context", json={
                    "systemPrompt": "fixture", "styleName": "test",
                    "knowledge": {"enabled": False, "strict": False, "topK": 5, "chunks": []},
                })
                context_id = created.json()["contextId"]

                def payload(question, *, rag=False):
                    choice = {"knowledge_mode": "server"} if rag else {}
                    return {"contextId": context_id, "question": question, "question_id": uuid4().hex,
                            "trace_timings": True, **choice}

                async def stats(active, waiting):
                    return scheduler.active == active and scheduler.waiting == waiting

                async def ask(url, data):
                    response = await client.post(url + "/answers/stream", json=data)
                    response.raise_for_status()
                    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

                async with client.stream("POST", worker_urls[0] + "/answers/stream", json=payload("wait-one", rag=True)):
                    await until(lambda: stats(1, 0))
                    async with client.stream("POST", worker_urls[1] + "/answers/stream", json=payload("wait-two", rag=True)):
                        await until(lambda: stats(1, 1))
                        inputs = [payload("plain") for _ in worker_urls]
                        replies = await asyncio.gather(*(ask(url, data) for url, data in zip(worker_urls, inputs, strict=True)))
                        for data, response in zip(inputs, replies, strict=True):
                            assert response[-1]["type"] == "done"
                            assert all(event["question_id"] == data["question_id"] for event in response)
                            assert any(event.get("delta") == "普通回答" and event["upstreamFirstMs"] >= 0 for event in response)
                    await until(lambda: stats(1, 0))
                await until(lambda: stats(0, 0))
                answer = await ask(worker_urls[2], payload("Redis", rag=True))
                assert any(event.get("delta") == "带参考" for event in answer)
                cited = next(event for event in answer if event["type"] == "knowledge")
                assert cited["sources"][0]["chunkId"] == str(source.chunk_id)
                no_hit = await ask(worker_urls[2], payload("灯塔诊断屏的服务代码是什么？", rag=True))
                assert no_hit[-1]["type"] == "done"
                assert next(event["sources"] for event in no_hit if event["type"] == "knowledge") == []
                foreign = await client.post(worker_urls[3] + "/answers/stream", json=payload("Redis", rag=True),
                                            headers={"Authorization": "Bearer other-key"})
                assert foreign.status_code == 409
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                worker.wait(timeout=5)
            server.should_exit = True
            await serving

    asyncio.run(scenario())
