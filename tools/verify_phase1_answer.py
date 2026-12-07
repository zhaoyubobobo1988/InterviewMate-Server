"""Run the campus Answer API with four real workers and loopback model fixtures.

Run as python -m tools.verify_phase1_answer with IM_ACCOUNTS_TEST_DATABASE_URL
pointing to a disposable loopback database named im_phase1_*. Only the test
wrapper adds a PID header and intercepts SQLite. The served routes are real.
"""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager
from time import monotonic
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from psycopg import AsyncConnection
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from verify_campus_archive import Metrics, heartbeat, open_http, provision, start_scene


def http_pool(client):
    pool = client._transport._pool  # Read the actual httpcore pool in this test only.
    return [pool._max_connections, pool._max_keepalive_connections]


def worker():
    import answer_worker
    import answers
    from answer_worker import app

    directory = Path(os.environ["IM_PHASE1_PROBE_DIR"])
    pid = os.getpid()

    def guard(event, args):
        if event == "sqlite3.connect":
            (directory / f"sqlite-{pid}").touch()
            raise RuntimeError("SQLite connection in campus Answer")

    sys.addaudithook(guard)
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original(application):
            state = application.state
            capacity = state.capacity
            record = dict(pid=pid, source_sha256={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                                                  for m in (answer_worker, answers)}, deepseek=http_pool(state.answers._client),
                          rag=http_pool(state.rag.client), rag_pool_seconds=state.rag.client.timeout.pool,
                          generation=[capacity.max_active, capacity.max_waiting, capacity.wait_seconds],
                          auth_pool=state.accounts.pool.max_size, archive_pool=state.archive_queue.sink.pool.max_size)
            (directory / f"worker-{pid}.json").write_text(json.dumps(record), encoding="utf-8")
            yield

    app.router.lifespan_context = lifespan

    async def wrapped(scope, receive, send):
        async def send_observed(message):
            if message["type"] == "http.response.start":
                message["headers"].append((b"x-test-worker", str(pid).encode()))
            await send(message)

        await app(scope, receive, send_observed)

    return wrapped


async def verify(directory, db_url):
    from accounts.manage import migrate
    from accounts.service import create_app

    migrate(db_url)
    metrics = Metrics()
    evidence = dict(document_id=str(uuid4()), revision_id=str(uuid4()), chunk_id=str(uuid4()),
                    filename="fixture.md", content="EVIDENCE-8416", section_title="测试", chunk_index=0,
                    kind="reference", score=1.0)
    fixtures = FastAPI()
    calls = {"retrieval": 0, "generation": 0}

    @fixtures.post("/internal/retrieve")
    async def retrieve(request: Request):
        calls["retrieval"] += 1
        assert request.headers["x-interviewmate-user"] == user.user_id
        return dict(sources=[evidence], reason="grounded", timings_ms={}, request_id=(await request.json())["request_id"])

    @fixtures.post("/chat/completions")
    async def complete(request: Request):
        calls["generation"] += 1
        messages = (await request.json())["messages"]
        value = "retrieved" if evidence["content"] in messages[-1]["content"] else "generic"
        event = json.dumps({"choices": [{"delta": {"content": value}}]})
        return StreamingResponse(iter([f"data: {event}\n\n", "data: [DONE]\n\n"]), media_type="text/event-stream")

    async with AsyncExitStack() as resources:
        db = await resources.enter_async_context(await AsyncConnection.connect(db_url, autocommit=True, row_factory=dict_row))
        business = await open_http(resources, create_app(db_url))
        user = await provision(business, db, metrics, "p" + uuid4().hex[:7], b"")
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        fixture_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        upstream = uvicorn.Server(uvicorn.Config(fixtures, log_level="error", lifespan="off"))
        upstream_task = asyncio.create_task(upstream.serve(sockets=[listener]))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = {**os.environ, "AI_API_KEY": "fixture", "AI_API_BASE_URL": fixture_url, "AI_MODEL": "local-fixture",
               "RAG_INTERNAL_URL": fixture_url, "RAG_INTERNAL_TOKEN": "fixture", "IM_PHASE1_PROBE_DIR": str(directory),
               "IM_ACCOUNTS_DATABASE_URL": db_url, "IM_ARCHIVE_DATABASE_URL": db_url}
        log = resources.enter_context((directory / "uvicorn.log").open("w", encoding="utf-8"))
        command = [sys.executable, "-m", "uvicorn", "tools.verify_phase1_answer:worker", "--factory", "--workers", "4",
                   "--host", "127.0.0.1", "--port", str(port), "--no-access-log"]
        server = subprocess.Popen(command, env=env, stdout=log, stderr=log,
                                  creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            async with asyncio.timeout(45):
                while len(list(directory.glob("worker-*.json"))) != 4:
                    if server.poll() is not None:
                        raise RuntimeError(f"Worker startup failed; inspect {log.name}")
                    await asyncio.sleep(0.1)
            workers = [json.loads(p.read_text("utf-8")) for p in directory.glob("worker-*.json")]
            for w in workers:
                assert (w["generation"], w["deepseek"], w["rag"], w["rag_pool_seconds"],
                        w["auth_pool"], w["archive_pool"]) == ([50, 75, 30], [50, 50], [16, 8], 5, 4, 2), w
            await start_scene(business, metrics, user)
            await heartbeat(business, metrics, user, 1)
            # Keep one actual socket on each worker. The server shares a single listener.
            clients = {}
            async def open_socket():
                client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers=user.headers,
                                           timeout=httpx.Timeout(30, connect=3), trust_env=False)
                try:
                    health = await client.get("/v1/answers/health")
                    health.raise_for_status()
                    return int(health.headers["x-test-worker"]), client
                except BaseException:
                    await client.aclose()
                    raise

            # Uvicorn publishes its lifespan state just before it begins accepting connections.
            # Small simultaneous batches avoid repeatedly waking a single hot Windows worker.
            async with asyncio.timeout(25):
                while len(clients) < 4:
                    for pid, client in await asyncio.gather(*(open_socket() for _ in workers)):
                        if pid in clients:
                            await client.aclose()
                        else:
                            clients[pid] = client
                            resources.push_async_callback(client.aclose)
                    if len(clients) < 4:
                        await asyncio.sleep(0.05)
            assert set(clients) == {w["pid"] for w in workers}, "Four HTTP-serving workers were not observed"
            samples = []
            for mode in ("local", "server"):
                payload = dict(question="查询验收码", knowledge_mode=mode,
                               settings={"systemPrompt": "仅回答当前问题", "styleName": "简洁"})
                questions = [dict(payload, question_id=uuid4().hex) for _ in clients]
                try:
                    replies = await asyncio.gather(*(c.post("/v1/answers/stream", json=q)
                                                     for c, q in zip(clients.values(), questions, strict=True)))
                except httpx.TransportError as error:
                    raise RuntimeError(f"{mode} SSE transport failed: {calls=}") from error
                for pid, resp, q in zip(clients, replies, questions, strict=True):
                    resp.raise_for_status()
                    assert int(resp.headers["x-test-worker"]) == pid and "text/event-stream" in resp.headers["content-type"]
                    events = [json.loads(line[5:]) for line in resp.text.splitlines() if line.startswith("data:")]
                    assert events[-1]["type"] == "done" and all(e["type"] != "error" and e["question_id"] == q["question_id"] for e in events)
                    text = "".join(e["delta"] for e in events if e["type"] == "delta")
                    knowledge = next(e for e in events if e["type"] == "knowledge")
                    assert text == ("retrieved" if mode == "server" else "generic")
                    assert [s["chunkId"] for s in knowledge["sources"]] == ([evidence["chunk_id"]] if mode == "server" else [])
                    samples.append(dict(pid=pid, mode=mode, sse=[e["type"] for e in events], sources=len(knowledge["sources"])))
            async with asyncio.timeout(10):
                while True:
                    rows = await (await db.execute("SELECT count(*) AS n FROM interviewmate.analysis_requests WHERE interview_session_id=%s AND status='success' AND kind='answer'", (user.scene,))).fetchone()
                    if rows["n"] == len(samples):
                        break
                    await asyncio.sleep(0.05)
            # Ensure billing passes a whole-second boundary before ending the synthetic session.
            await asyncio.sleep(max(0, 1.1 - (monotonic() - user.started)))
            ended = (await metrics.post(business, f"/v1/interviews/{user.scene}/end", "end", headers=user.headers)).json()
            assert 0 < ended["charged_seconds"] == ended["elapsed_seconds"]
            assert not list(directory.glob("sqlite-*")), "A worker attempted to open SQLite"
            return dict(workers=sorted(workers, key=lambda w: w["pid"]), sse=samples, archived_answers=rows["n"],
                        charged_seconds=ended["charged_seconds"], sqlite_attempts=0,
                        registered=True, logged_in=True, heartbeat=True, upstream="loopback fixtures",
                        fixture_calls=calls, pg="disposable PostgreSQL")
        finally:
            if server.poll() is None:
                if os.name == "nt":
                    # Uvicorn can relay console signals to the controlling test shell on Windows.
                    # All eight streams, archive inserts and billing have finished at this point.
                    subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], check=True,
                                   stdout=subprocess.DEVNULL)
                else:
                    server.send_signal(signal.SIGTERM)
                await asyncio.to_thread(server.wait, 20)
            upstream.should_exit = True
            await upstream_task


if __name__ == "__main__":
    url = os.environ["IM_ACCOUNTS_TEST_DATABASE_URL"]
    params = conninfo_to_dict(url)
    if params.get("host") != "127.0.0.1" or not params.get("dbname", "").startswith("im_phase1_"):
        sys.exit("Create a disposable loopback database named im_phase1_* for this test.")
    for key in tuple(os.environ):
        if key.startswith(("IM_ARCHIVE_S3_", "RAG_", "ASR_", "IM_ARCHIVE_DATABASE_")):
            del os.environ[key]
    os.environ.update(IM_ACCOUNTS_DATABASE_URL=url, IM_DJANGO_SECRET_KEY=secrets.token_urlsafe(48))
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with tempfile.TemporaryDirectory(prefix="im-phase1-workers-") as temp:
        print(json.dumps(asyncio.run(verify(Path(temp), url)), ensure_ascii=False, indent=2))
