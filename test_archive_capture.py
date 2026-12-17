import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

import answer_worker
import app as asr
from accounts.archive_capture import ArchiveQueue
from answers import ANSWER_SYSTEM_PROMPT, AnswerService


def resource(value):
    @asynccontextmanager
    async def open_resource(*args):
        yield value
    return open_resource


def wav_bytes():
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 1600)
    return data.getvalue()


def sse(event):
    return ("data: " + json.dumps(event) + "\n\n").encode()


async def disconnecting_request(app, request, disconnect, on_send):
    body = request.read()
    posted = False

    async def receive():
        nonlocal posted
        if not posted:
            posted = True
            return {"type": "http.request", "body": body}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        on_send(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": request.url.path, "query_string": b"",
             "headers": [(k.lower(), v) for k, v in request.headers.raw], "root_path": ""}
    await asyncio.wait_for(app(scope, receive, send), 3)


class ArchiveLauncherTests(unittest.TestCase):
    def test_worker_credentials_are_not_forwarded_to_inference(self):
        from serve import child_environments

        settings = dict(IM_ACCOUNTS_DATABASE_URL="business", IM_AI_AUTH_DATABASE_URL="reader",
                        IM_ARCHIVE_DATABASE_URL="writer", IM_ARCHIVE_S3_SECRET_KEY="read",
                        IM_ARCHIVE_S3_WRITE_SECRET_KEY="write", IM_ARCHIVE_SPOOL_ENABLED="1",
                        RAG_BROKER_URL="broker", RAG_INTERNAL_TOKEN="retrieval")
        with patch.dict(os.environ, settings, clear=True):
            asr, answer, business = child_environments()
            for env in (asr, answer):
                self.assertEqual(env["IM_ACCOUNTS_DATABASE_URL"], "reader")
                self.assertEqual(env["RAG_BROKER_URL"], "broker")
                self.assertNotIn("IM_ARCHIVE_DATABASE_URL", env)
                self.assertFalse(any(key.startswith("IM_ARCHIVE_S3_") for key in env))
            self.assertNotIn("RAG_INTERNAL_TOKEN", asr)
            self.assertEqual(answer["RAG_INTERNAL_TOKEN"], "retrieval")
            self.assertEqual(business["IM_ARCHIVE_S3_SECRET_KEY"], "read")
            self.assertNotIn("IM_ARCHIVE_S3_WRITE_SECRET_KEY", business)
            self.assertNotIn("IM_ARCHIVE_DATABASE_URL", business)
            os.environ["IM_ARCHIVE_SPOOL_ENABLED"] = "0"
            self.assertNotIn("RAG_BROKER_URL", child_environments()[0])


class ArchiveHTTPTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        terms = directory / "words.txt"
        terms.write_text("MySQL\nRedis\n", encoding="utf-8")
        self.stack.enter_context(patch.dict(os.environ, {
            "IM_ACCOUNTS_DATABASE_URL": "mock-accounts", "ASR_API_KEY": "", "ASR_USERS_FILE": "",
            "HOTWORDS_FILE": str(terms), "ASR_BACKEND": "transformers", "RAG_INTERNAL_URL": "",
            "ANSWER_CONTEXT_DB": str(directory / "contexts.sqlite3"),
        }))
        self.user_id, self.session_id = str(uuid4()), str(uuid4())
        self.headers = {"Authorization": "Bearer ims_test-only-secret", "X-Interview-Session-Id": self.session_id}
        self.question_id = str(uuid4())
        self.payload = {"question": "第一题", "question_id": self.question_id, "request_id": "asr-request",
                        "settings": {"systemPrompt": "private-prompt", "styleName": "简短"}}
        self.rows = []

        def store_event(event, wav):
            self.rows.append((event, wav))
            return True, "published"

        self.write = Mock(side_effect=store_event)
        spool = SimpleNamespace(publish=self.write, sweep_tmp=Mock())
        self.stack.enter_context(patch("accounts.archive_capture.from_env", return_value=spool))
        self.notify = self.stack.enter_context(patch("accounts.archive_capture.kick_publish"))

        class AuthError(Exception):
            def __init__(self, code="interview_not_found", status=404):
                self.code, self.status = code, status

        self.auth_error = AuthError

        async def grant(token, session):
            if token != "ims_test-only-secret" or str(session) != self.session_id:
                raise AuthError()
            return {"user_id": self.user_id, "remaining_seconds": 60, "measured_at": monotonic()}

        self.store = SimpleNamespace(authorize_interview=AsyncMock(side_effect=grant),
                                     authorize_login=AsyncMock(return_value=self.user_id))
        self.stack.enter_context(patch.dict(sys.modules, {
            "accounts.store": SimpleNamespace(open_store=resource(self.store), AccountError=AuthError),
        }))
        self.engine = SimpleNamespace(transcribe=lambda **kwargs: [SimpleNamespace(text="识别内容", language="Chinese")])
        self.stack.enter_context(patch.object(asr, "load_model", return_value=self.engine))
        self.upstream_requests = []
        self.reply = lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=(
            sse({"choices": [{"delta": {"content": " "}}]}) +
            sse({"choices": [{"delta": {"content": "回答"}}]}) +
            sse({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}) +
            b"data: [DONE]\n\n"))

        def upstream(request):
            self.upstream_requests.append(json.loads(request.content))
            return self.reply()

        self.http = httpx.AsyncClient(transport=httpx.MockTransport(upstream), base_url="https://ai.invalid")
        self.stack.callback(lambda: asyncio.run(self.http.aclose()))
        self.ai = AnswerService("provider-secret", "https://ai.invalid", "model", self.http)
        self.stack.enter_context(patch.object(AnswerService, "from_env", return_value=self.ai))

    def client(self, app):
        return self.stack.enter_context(TestClient(app))

    def test_verified_asr_upload_retries_and_errors(self):
        client = self.client(asr.app)
        raw = wav_bytes()
        form = {"question_id": self.question_id, "source": "system",
                "prompt": "The following words may appear in the audio: Kafka, PostgreSQL"}
        files = {"file": ("actual.wav", raw, "audio/wav")}
        response = client.post("/v1/audio/transcriptions", files=files, data=form,
                               headers={**self.headers, "X-Client-Version": "0.1.0", "X-Audio-Segment-No": "3"})
        self.assertEqual(response.status_code, 200, response.text)
        error = client.post("/v1/audio/transcriptions", files=files, headers=self.headers,
                            data={**form, "model": "invalid"})
        self.assertEqual(error.status_code, 400)
        denied = client.post("/v1/audio/transcriptions", files=files, data=form,
                             headers={**self.headers, "X-Interview-Session-Id": str(uuid4())})
        self.assertEqual(denied.status_code, 404)
        (success, original), (failed, attempted) = self.rows
        self.assertEqual(success["segment_no"], 3)
        self.assertNotIn("segment_no", failed)
        self.assertEqual(original, raw)
        self.assertEqual(attempted, raw)
        self.assertEqual((success["user_id"], success["interview_session_id"], success["question_id"]),
                         (self.user_id, self.session_id, self.question_id))
        self.assertEqual((success["kind"], success["status"], success["request_id"]),
                         ("asr", "success", response.json()["request_id"]))
        self.assertEqual((success["duration_ms"], success["audio_bytes"], success["transcript"]),
                         (100, len(raw), "识别内容"))
        self.assertEqual((success["model"], success["source"], success["client_version"]),
                         (asr.MODEL_ID, "system", "0.1.0"))
        self.assertEqual(success["metrics"]["hotwords"], {"server": ["MySQL", "Redis"], "client": ["Kafka", "PostgreSQL"]})
        self.assertIn("inference_ms", success["metrics"])
        self.assertIn("queue_ms", success["metrics"])
        self.assertEqual((failed["status"], failed["question_id"]), ("failed", self.question_id))
        self.assertEqual(failed["duration_ms"], 100)
        self.assertNotEqual(success["request_id"], failed["request_id"])
        self.assertNotIn("client_version", failed)
        self.assertNotIn("test-only-secret", json.dumps(self.rows[0][0]))

    def test_asr_disconnect_during_admission_retains_the_received_wav(self):
        client = self.client(asr.app)
        raw = wav_bytes()

        async def run():
            queued = asyncio.Event()
            messages = []

            async def wait_for_capacity(*args):
                queued.set()
                await asyncio.Event().wait()

            request = httpx.Request("POST", "http://test/v1/audio/transcriptions", headers=self.headers,
                                    data={"question_id": self.question_id}, files={"file": ("speech.wav", raw, "audio/wav")})
            with patch.object(asr.app.state.scheduler, "enqueue", wait_for_capacity):
                await disconnecting_request(asr.app, request, queued, messages.append)
            self.assertEqual(messages[0]["status"], 499)

        client.portal.call(run)
        (event, wav), = self.rows
        self.assertEqual((event["status"], event["error_code"], wav), ("interrupted", "client_disconnected", raw))
        self.assertIsNone(event["source"])
        self.assertIn("queue_ms", event["metrics"])

    def test_full_or_blocked_archive_allows_another_successful_asr(self):
        client = self.client(asr.app)
        queue = asr.app.state.archive_queue
        queue.max_items = 1
        entered, released = threading.Event(), threading.Event()

        def slow_write(event, wav):
            entered.set()
            if not released.wait(5):
                raise TimeoutError("test never released the local write")
            return True, "published"

        self.write.side_effect = slow_write
        files = {"file": ("speech.wav", wav_bytes(), "audio/wav")}
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(client.post, "/v1/audio/transcriptions", files=files, headers=self.headers)
            try:
                self.assertTrue(entered.wait(3))
                second = client.post("/v1/audio/transcriptions", files=files, headers=self.headers)
                self.assertEqual(second.status_code, 200)
                self.assertEqual(second.json()["text"], "识别内容")
            finally:
                released.set()
            self.assertEqual(first.result(timeout=3).status_code, 200)
        self.assertEqual(self.store.authorize_interview.await_count, 4)
        self.write.assert_called_once()

    def test_asr_waiting_at_old_deadline_continues_original_job_after_grant(self):
        client = self.client(asr.app)
        granted = asyncio.Event()
        scheduler = asr.app.state.scheduler
        enqueue = scheduler.enqueue

        async def wait_for_extension(*args):
            await asyncio.wait_for(granted.wait(), 1)
            return await enqueue(*args)

        def authorization(token, session):
            first = self.store.authorize_interview.await_count == 1
            if not first:
                granted.set()
            return {"user_id": self.user_id, "remaining_seconds": 0.03 if first else 60, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        with patch.object(scheduler, "enqueue", new=AsyncMock(side_effect=wait_for_extension)) as admission:
            response = client.post("/v1/audio/transcriptions", files={"file": ("speech.wav", wav_bytes())}, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        admission.assert_awaited_once()
        self.assertGreaterEqual(self.store.authorize_interview.await_count, 3)

    def test_asr_applies_shortened_grant_in_admission(self):
        client = self.client(asr.app)
        cancelled = asyncio.Event()

        async def blocked(*args):
            try:
                await asyncio.sleep(1)
            finally:
                cancelled.set()

        def authorization(token, session):
            call = self.store.authorize_interview.await_count
            if call > 2:
                raise self.auth_error("balance_exhausted", 409)
            return {"user_id": self.user_id, "remaining_seconds": 60 if call == 1 else 0.01, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        with patch("api_common.INTERVIEW_RECHECK_SECONDS", 0.04), patch.object(asr.app.state.scheduler, "enqueue", blocked):
            response = client.post("/v1/audio/transcriptions", files={"file": ("speech.wav", wav_bytes())}, headers=self.headers)
        self.assertEqual((response.status_code, response.json()["detail"]["code"]), (409, "balance_exhausted"))
        self.assertTrue(cancelled.is_set())
        (row, _), = self.rows
        self.assertEqual((row["status"], row["error_code"]), ("failed", "balance_exhausted"))

    def test_answer_waiting_in_queue_exits_after_revocation(self):
        client = self.client(answer_worker.app)
        capacity = answer_worker.app.state.capacity
        capacity.max_active = 1
        capacity.wait_seconds = 1
        reserved = []
        client.portal.call(lambda: reserved.append(capacity.reserve()))

        def authorization(token, session):
            if self.store.authorize_interview.await_count > 1:
                raise self.auth_error("invalid_session", 401)
            return {"user_id": self.user_id, "remaining_seconds": 60, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        try:
            with patch("api_common.INTERVIEW_RECHECK_SECONDS", 0.03):
                response = client.post("/v1/answers/stream", json=self.payload, headers=self.headers)
            self.assertIn("invalid_session", response.text)
            self.assertEqual(self.upstream_requests, [])
            self.assertFalse(capacity.waiting)
        finally:
            client.portal.call(capacity.release, reserved[0])

    def test_extension_while_waiting_for_first_upstream_delta(self):
        client = self.client(answer_worker.app)
        renewed = asyncio.Event()

        class Delayed(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.wait_for(renewed.wait(), 1)
                yield sse({"choices": [{"delta": {"content": "first"}}]})
                yield b"data: [DONE]\n\n"

        def authorization(token, session):
            first = self.store.authorize_interview.await_count == 1
            if not first:
                renewed.set()
            return {"user_id": self.user_id, "remaining_seconds": 0.03 if first else 60, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        self.reply = lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Delayed())
        response = client.post("/v1/answers/stream", json=self.payload, headers=self.headers)
        self.assertIn('"type":"done"', response.text)
        self.assertIn('"delta":"first"', response.text)
        self.assertEqual(len(self.upstream_requests), 1)

    def test_quota_revoked_during_first_upstream_read_closes_it_without_a_delta(self):
        client = self.client(answer_worker.app)
        reading, closed = asyncio.Event(), asyncio.Event()

        class Waiting(httpx.AsyncByteStream):
            async def __aiter__(self):
                reading.set()
                await asyncio.sleep(1)
                yield sse({"choices": [{"delta": {"content": "withheld"}}]})

            async def aclose(self):
                closed.set()

        def authorization(token, session):
            if reading.is_set():
                raise self.auth_error("balance_exhausted", 409)
            return {"user_id": self.user_id, "remaining_seconds": 60, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        self.reply = lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Waiting())
        with patch("api_common.INTERVIEW_RECHECK_SECONDS", 0.03):
            response = client.post("/v1/answers/stream", json=self.payload, headers=self.headers)
        self.assertTrue(closed.is_set())
        self.assertNotIn('"type":"delta"', response.text)
        self.assertIn("balance_exhausted", response.text)
        self.assertEqual(answer_worker.app.state.capacity.active, 0)

    def test_delivered_answer_can_finish_quota_but_revoked_login_stops_generation(self):
        client = self.client(answer_worker.app)
        started, exhausted = asyncio.Event(), asyncio.Event()

        class Paused(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse({"choices": [{"delta": {"content": "first"}}]})
                # The first visible body passed its authorization check by the
                # time coalescing requests the next provider delta.
                started.set()
                await asyncio.wait_for(exhausted.wait(), 1)
                yield sse({"choices": [{"delta": {"content": "tail"}}]})
                await asyncio.sleep(1)
                yield b"data: [DONE]\n\n"

        def authorization(token, session):
            if started.is_set():
                if exhausted.is_set():
                    raise self.auth_error("invalid_session", 401)
                exhausted.set()
                raise self.auth_error("balance_exhausted", 409)
            return {"user_id": self.user_id, "remaining_seconds": 60, "measured_at": monotonic()}

        self.store.authorize_interview.side_effect = authorization
        self.reply = lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Paused())
        with patch("api_common.INTERVIEW_RECHECK_SECONDS", 0.06):
            response = client.post("/v1/answers/stream", json=self.payload, headers=self.headers)
        self.assertIn('"delta":"first"', response.text)
        self.assertIn('"delta":"tail"', response.text)
        self.assertIn('"code":"invalid_session"', response.text)
        self.assertNotIn('"type":"done"', response.text)
        (row, _), = self.rows
        self.assertEqual((row["answer"], row["error_code"]), ("firsttail", "invalid_session"))

    def test_single_turn_sse_times_tokens_and_upstream_failure(self):
        client = self.client(answer_worker.app)
        url = "/v1/answers/stream"
        first = client.post(url, json=self.payload, headers=self.headers)
        self.assertEqual(first.status_code, 200)
        self.reply = lambda: httpx.Response(429, text="provider-secret")
        second = client.post(url, json={**self.payload, "question": "第二题"}, headers=self.headers)
        self.assertIn("ai_http_429", second.text)
        (success, wav), (failed, _) = self.rows
        self.assertIsNone(wav)
        system, user = self.upstream_requests[1]["messages"]
        self.assertEqual(system, {"role": "system", "content": ANSWER_SYSTEM_PROMPT})
        self.assertEqual(user["role"], "user")
        request_data = json.loads(user["content"])
        self.assertEqual(request_data["style"]["preference"], "private-prompt")
        self.assertEqual(request_data["question"], "第二题")
        self.assertEqual((success["status"], success["question"], success["answer"], success["style"]),
                         ("success", "第一题", " 回答", "简短"))
        self.assertEqual((success["request_id"], success["client_request_id"]),
                         (first.headers["x-request-id"], "asr-request"))
        self.assertEqual((success["tokens"], success["metrics"]["input_tokens"], success["metrics"]["output_tokens"]),
                         (12, 10, 2))
        self.assertFalse(success["metrics"]["rag_requested"])
        self.assertLessEqual(success["first_body_ms"], success["elapsed_ms"])
        self.assertLessEqual(success["generation_ms"], success["elapsed_ms"])
        self.assertEqual((failed["status"], failed["error_code"], failed["question_id"]),
                         ("failed", "ai_http_429", self.question_id))
        self.assertNotEqual(success["request_id"], failed["request_id"])
        self.assertNotIn("first_body_ms", failed)
        self.assertNotIn("tokens", failed)
        serialized = json.dumps(self.rows)
        for secret in ("private-prompt", "test-only-secret", "provider-secret"):
            self.assertNotIn(secret, serialized)

    def test_archive_write_failure_does_not_change_stream_or_authorization(self):
        client = self.client(answer_worker.app)
        self.write.side_effect = OSError("provider-secret")
        with self.assertLogs("accounts.archive_capture", "ERROR") as logs:
            response = client.post("/v1/answers/stream", json=self.payload, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn('"type":"done"', response.text)
        self.assertNotIn("provider-secret", str(logs.output))
        self.assertEqual(self.store.authorize_interview.await_count, 2)
        self.assertEqual(answer_worker.app.state.capacity.active, 0)

    def test_pre_stream_error_is_archived(self):
        client = self.client(answer_worker.app)
        self.ai.api_key = ""
        error = client.post("/v1/answers", json=self.payload, headers=self.headers)
        self.assertEqual(error.status_code, 503)
        (event, _), = self.rows
        self.assertEqual((event["status"], event["error_code"], event["style"]), ("failed", "ai_unavailable", "简短"))

    def test_campus_legacy_protocol_is_retired_before_queue_or_sqlite(self):
        self.stack.enter_context(patch.dict(os.environ, {
            "RAG_INTERNAL_URL": "http://rag.invalid", "RAG_INTERNAL_TOKEN": "test-only",
        }))
        os.environ.pop("ANSWER_CONTEXT_DB", None)
        connect = self.stack.enter_context(patch("sqlite3.connect", side_effect=AssertionError("campus SQLite")))
        client = self.client(answer_worker.app)
        self.assertFalse(hasattr(client.app.state, "contexts"))
        old = {"question": "第一题", "contextId": "old-id"}
        for path, params in [
            ("/v1/answer-context", {"json": self.payload["settings"]}),
            ("/v1/audio/answers", {"files": {"file": ("test.wav", wav_bytes(), "audio/wav")},
                                   "data": {"contextId": "old-id"}}),
            ("/v1/answers", {"json": old}),
            ("/v1/answers/stream", {"json": {**old, "knowledge_mode": "server"}}),
            ("/v1/answers/stream", {"json": {**old, "settings": self.payload["settings"]}}),
        ]:
            with self.subTest(path=path):
                self.assertEqual(client.post(path, **params).status_code, 401)
                retired = client.post(path, headers=self.headers, **params)
                self.assertEqual((retired.status_code, retired.json()["detail"]["code"]),
                                 (410, "answer_protocol_retired"))
        for payload in ({"question": "问题"}, {"question": "问题", "settings": {}},
                        {"question": "问题", "settings": {"styleName": 3, "systemPrompt": ""}}):
            response = client.post("/v1/answers/stream", headers=self.headers, json=payload)
            self.assertEqual((response.status_code, response.json()["detail"]["code"]),
                             (422, "invalid_answer_settings"))
        invalid_question = client.post("/v1/answers", headers=self.headers, json={**self.payload, "question": ""})
        self.assertEqual(invalid_question.status_code, 422)
        self.assertIsInstance(invalid_question.json()["detail"], list)
        for mode in ("off", "server"):
            client.app.state.rag = SimpleNamespace(retrieve=AsyncMock(return_value=([], "no_evidence", {})))
            response = client.post("/v1/answers", headers=self.headers, json={**self.payload, "knowledge_mode": mode, "knowledge_version": "generation-1" if mode == "server" else None})
            self.assertIn('"type":"done"', response.text)
        connect.assert_not_called()

    def test_disconnected_sse_records_partial_body_and_releases_capacity(self):
        client = self.client(answer_worker.app)
        class Stalled(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse({"choices": [{"delta": {"content": "partial"}}]})
                await asyncio.Event().wait()
        self.reply = lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stalled())

        async def disconnect_after_first_delta():
            emitted = asyncio.Event()
            request = httpx.Request("POST", "http://test/v1/answers/stream", headers=self.headers, json=self.payload)

            def send(message):
                if b'"type":"delta"' in message.get("body", b""):
                    emitted.set()

            await disconnecting_request(answer_worker.app, request, emitted, send)

        client.portal.call(disconnect_after_first_delta)
        (event, _), = self.rows
        self.assertEqual((event["status"], event["error_code"], event["answer"]),
                         ("interrupted", "client_disconnected", "partial"))
        self.assertIn("first_body_ms", event)
        self.assertEqual(answer_worker.app.state.capacity.active, 0)

    def test_existing_rag_result_captures_counts_and_timings_without_documents(self):
        self.stack.enter_context(patch.dict(os.environ, {"RAG_INTERNAL_URL": "http://rag.invalid", "RAG_INTERNAL_TOKEN": "secret"}))
        client = self.client(answer_worker.app)
        sources = [{"text": "private-document", "citation": "资料1", "title": "test.md"}]
        gateway = SimpleNamespace(retrieve=AsyncMock(side_effect=[
            (sources, "grounded", {"total": 8.5, "reranker_request": 2.5}),
            ([], "no_evidence", {"total": 2.0}),
        ]))
        answer_worker.app.state.rag = gateway
        payload = {**self.payload, "knowledge_mode": "server", "knowledge_version": "generation-1"}
        for _ in range(2):
            self.assertEqual(client.post("/v1/answers", json=payload, headers=self.headers).status_code, 200)
        (hit, _), (fallback, _) = self.rows
        metrics = hit["metrics"]
        self.assertTrue(metrics["rag_requested"] and metrics["rag_hit"])
        self.assertFalse(metrics["rag_fallback"])
        self.assertEqual((metrics["rag_retrieval_ms"], metrics["rag_rerank_ms"], metrics["rag_recall_count"]), (8.5, 2.5, 1))
        self.assertTrue(fallback["metrics"]["rag_fallback"])
        self.assertEqual(fallback["metrics"]["rag_reason"], "no_evidence")
        self.assertNotIn("private-document", json.dumps(hit))


class ArchiveBoundsTests(unittest.IsolatedAsyncioTestCase):
    async def test_active_write_holds_count_and_byte_budget_until_persisted(self):
        entered, released = threading.Event(), threading.Event()

        def stall(event, wav):
            entered.set()
            if not released.wait(4):
                raise TimeoutError("test never released the local write")
            return True, "published"

        queue = ArchiveQueue(SimpleNamespace(publish=stall), max_items=1, max_bytes=512)
        fields = {"archive_id": str(uuid4()), "request_id": "r", "kind": "answer", "metrics": {}, "status": "success"}
        self.assertIsNone(queue.begin(fields, 600))
        attempt = queue.begin(dict(fields))
        with patch("accounts.archive_capture.kick_publish") as notify:
            write = asyncio.create_task(attempt.finish())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                self.assertIsNone(queue.begin(fields))
            finally:
                released.set()
            self.assertTrue(await asyncio.wait_for(write, 2))
            notify.assert_called_once_with(fields["archive_id"])
        await queue.close()
        self.assertFalse(queue.pending)
        self.assertEqual(queue.pending_bytes, 0)
        self.assertIsNone(queue.begin(fields))

    async def test_oversize_stream_drops_capture_and_frees_budget_for_next_request(self):
        sink = SimpleNamespace(publish=Mock(return_value=(True, "published")))
        queue = ArchiveQueue(sink, max_items=3, max_bytes=512)
        fields = {"archive_id": str(uuid4()), "request_id": "r", "kind": "answer", "metrics": {}, "status": "success"}
        attempt = queue.begin(dict(fields))
        attempt.observe_answer({"type": "delta", "delta": "大" * 200})
        with patch("accounts.archive_capture.kick_publish") as notify:
            self.assertFalse(await attempt.finish())
            self.assertTrue(await queue.begin(dict(fields)).finish())
            notify.assert_called_once()
        await queue.close()
        sink.publish.assert_called_once()
        self.assertEqual(queue.pending_bytes, 0)
