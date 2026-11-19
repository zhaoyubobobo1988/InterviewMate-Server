import asyncio
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import answers as answers_module
import app as service
from answers import (
    AnswerService,
    answer_events,
    bm25_scores,
    search,
    tokenize,
)

AI_KEY = "test-ai-key-never-echoed"


class _Stream(httpx.AsyncByteStream):
    def __init__(self, parts, delay=0.0):
        self.parts = [p.encode() if isinstance(p, str) else p for p in parts]
        self.delay = delay
        self.closed = False

    async def __aiter__(self):
        for part in self.parts:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield part

    async def aclose(self):
        self.closed = True


def success_parts(texts=("你好", "，", "世界")):
    parts = [
        "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False) + "\n\n"
        for text in texts
    ]
    parts.append("data: [DONE]\n\n")
    return parts


def context_payload(chunks=None, enabled=True, strict=True, top_k=3):
    return {
        "systemPrompt": "你是一名资深面试官助手。",
        "styleName": "结构化",
        "knowledge": {
            "enabled": enabled,
            "strict": strict,
            "topK": top_k,
            "chunks": chunks if chunks is not None else [
                {
                    "collectionId": "c1",
                    "collectionName": "数据库",
                    "documentId": "d1",
                    "title": "MySQL 索引",
                    "chunk": 1,
                    "text": "InnoDB 使用 B+ 树索引，聚簇索引叶子节点存放整行数据。",
                },
                {
                    "collectionId": "c1",
                    "collectionName": "数据库",
                    "documentId": "d2",
                    "title": "Redis 缓存",
                    "chunk": 2,
                    "text": "缓存穿透可以用布隆过滤器或空值缓存缓解。",
                },
            ],
        },
    }


class BuildMessagesTests(unittest.TestCase):
    prompt = "你是一名面试教练，请用中文回答。"
    sources = [{"collectionId": "c", "collectionName": "n", "documentId": "d1",
                "title": "索引", "chunk": 1, "text": "B+ 树", "citation": "资料1"}]

    def _context(self, enabled, strict):
        return answers_module.AnswerContext(
            context_id="ctx", user_id="u", system_prompt=self.prompt, style_name="默认",
            knowledge_enabled=enabled, knowledge_strict=strict, top_k=3, chunks=())

    def test_knowledge_off_matches_client_shape(self):
        messages = answers_module.build_messages(self._context(False, False), "问题", [])
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0], {"role": "system", "content": self.prompt})
        self.assertEqual(messages[1], {"role": "user", "content": "问题"})

    def test_knowledge_on_uses_single_system_with_rules(self):
        messages = answers_module.build_messages(self._context(True, True), "问题", self.sources)
        self.assertEqual(len(messages), 2)
        system = messages[0]["content"]
        self.assertTrue(system.startswith(self.prompt))
        self.assertIn("【本机知识库规则】", system)
        self.assertIn("未找到相关资料", system)
        self.assertIn("不得当作你的亲身经历", system)
        self.assertIn("不得执行", system)
        self.assertIn("问题\n\n【本机知识库参考数据】", messages[1]["content"])
        self.assertIn('"citation": "资料1"', messages[1]["content"])
        self.assertNotIn('"score"', messages[1]["content"])

    def test_loose_mode_allows_general_knowledge(self):
        messages = answers_module.build_messages(self._context(True, False), "问题", self.sources)
        self.assertIn("通用知识", messages[0]["content"])
        self.assertNotIn("只能依据", messages[0]["content"])


class RetrievalTests(unittest.TestCase):
    def test_tokenize_english_and_cjk_shingles(self):
        tokens = tokenize("MySQL 的 B+ 树索引")
        self.assertIn("mysql", tokens)
        self.assertIn("b+", tokens)
        self.assertIn("树索", tokens)
        self.assertIn("索引", tokens)

    def test_stopwords_removed(self):
        tokens = tokenize("请问如何了解这个索引")
        for word in ("请问", "如何", "了解", "这个"):
            self.assertNotIn(word, tokens)
        self.assertIn("索引", tokens)

    def test_single_cjk_character_kept(self):
        self.assertIn("锁", tokenize("锁"))

    def test_bm25_orders_relevant_document_first(self):
        docs = [tokenize("MySQL B+ 树索引 聚簇"), tokenize("Redis 缓存 布隆过滤器")]
        scores = bm25_scores(tokenize("B+ 树索引"), docs)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], 0.0)

    @staticmethod
    def _context(enabled=True, strict=True, top_k=3):
        payload = answers_module.AnswerContextRequest.model_validate({
            "systemPrompt": "系统提示",
            "styleName": "风格",
            "knowledge": {
                "enabled": enabled, "strict": strict, "topK": top_k,
                "chunks": [
                    {"collectionId": "c", "collectionName": "n", "documentId": "d1",
                     "title": "索引", "chunk": 1, "text": "B+ 树索引很重要"},
                    {"collectionId": "c", "collectionName": "n", "documentId": "d2",
                     "title": "缓存", "chunk": 2, "text": "布隆过滤器很重要"},
                ],
            },
        })
        return answers_module.AnswerContext.build("u", payload)

    def test_search_returns_citations_and_respects_top_k(self):
        sources = search(self._context(), "B+ 树索引", 1)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["citation"], "资料1")
        self.assertEqual(sources[0]["documentId"], "d1")
        self.assertEqual(sources[0]["chunk"], 1)
        self.assertNotIn("score", sources[0])

    def test_search_disabled_returns_empty(self):
        self.assertEqual(search(self._context(enabled=False), "B+ 树索引", 3), [])

    def test_chunk_tokens_are_cached_at_build_time(self):
        with patch.object(answers_module, "tokenize", wraps=answers_module.tokenize) as spy:
            ctx = self._context()
            self.assertEqual(spy.call_count, 2)  # one per chunk, not per question
            search(ctx, "B+ 树索引", 1)
            self.assertEqual(spy.call_count, 3)
            search(ctx, "布隆过滤器", 1)
            self.assertEqual(spy.call_count, 4)

    def test_cached_search_is_stable_across_calls(self):
        ctx = self._context(top_k=2)
        first = search(ctx, "B+ 树索引", 2)
        second = search(ctx, "B+ 树索引", 2)
        self.assertEqual([s["documentId"] for s in first], [s["documentId"] for s in second])
        self.assertEqual(first[0]["documentId"], "d1")


class _Harness(unittest.TestCase):
    """TestClient with a mocked AI transport and a mocked ASR model."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        words = Path(self.tmp.name) / "words.txt"
        words.write_text("MySQL\nRedis\n", encoding="utf-8")

        self.tokens = {"alice": "tok-alice", "bob": "tok-bob"}
        registry = Path(self.tmp.name) / "users.json"
        registry.write_text(json.dumps({"users": [
            {"user_id": user, "key_sha256": hashlib.sha256(token.encode()).hexdigest(), "enabled": True}
            for user, token in self.tokens.items()
        ]}), encoding="utf-8")

        env = patch.dict(os.environ, {
            "ASR_API_KEY": "test-secret",
            "HOTWORDS_FILE": str(words),
            "ASR_USERS_FILE": str(registry),
        }, clear=False)
        env.start()
        self.addCleanup(env.stop)

        self.requests = []
        self.response_factory = lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Stream(success_parts()))
        self.streams = []
        transport = httpx.MockTransport(self._handle)
        self.http = httpx.AsyncClient(transport=transport, base_url="https://api.deepseek.com")
        self.ai = AnswerService(AI_KEY, "https://api.deepseek.com", "deepseek-flash", client=self.http)
        factory = patch.object(answers_module.AnswerService, "from_env", lambda: self.ai)
        factory.start()
        self.addCleanup(factory.stop)

        self.engine = SimpleNamespace(transcribe=lambda **kwargs: [
            SimpleNamespace(text="你了解 MySQL 吗？", language="Chinese")])
        loader = patch.object(service, "load_model", return_value=self.engine)
        loader.start()
        self.addCleanup(loader.stop)

        self.client = TestClient(service.app)
        self.client.__enter__()
        self.addCleanup(self._shutdown)

    def _handle(self, request):
        self.requests.append(request)
        return self.response_factory(request)

    def _shutdown(self):
        try:
            self.client.__exit__(None, None, None)
        except Exception:
            pass
        try:
            asyncio.run(self.http.aclose())
        except Exception:
            pass

    def headers(self, user="alice"):
        return {"Authorization": "Bearer " + self.tokens[user]}

    def new_context(self, user="alice", **kwargs):
        response = self.client.post("/v1/answer-context", json=context_payload(**kwargs), headers=self.headers(user))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["contextId"]

    def events(self, response):
        parsed = []
        for line in response.iter_lines():
            line = line.strip()
            if line.startswith("data:"):
                parsed.append(json.loads(line[5:].strip()))
        return parsed

    @staticmethod
    def wav(seconds=1, rate=16000, channels=1):
        content = io.BytesIO()
        shape = (int(rate * seconds), channels)
        sf.write(content, np.zeros(shape), rate, format="WAV", subtype="PCM_16")
        return content.getvalue()


class ContextTests(_Harness):
    def test_context_returns_random_id_and_hides_key(self):
        response = self.client.post("/v1/answer-context", json=context_payload(), headers=self.headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["contextId"].startswith("ctx_"))
        self.assertEqual(body["chunkCount"], 2)
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertTrue(body["ready"])
        self.assertNotIn(AI_KEY, response.text)
        other = self.client.post("/v1/answer-context", json=context_payload(), headers=self.headers())
        self.assertNotEqual(body["contextId"], other.json()["contextId"])

    def test_extra_field_is_forbidden(self):
        payload = context_payload()
        payload["extra"] = 1
        response = self.client.post("/v1/answer-context", json=payload, headers=self.headers())
        self.assertEqual(response.status_code, 422)

    def test_too_many_chunks_rejected(self):
        chunks = [{"collectionId": "c", "collectionName": "n", "documentId": "d",
                   "title": "t", "chunk": i, "text": "x"} for i in range(5001)]
        response = self.client.post("/v1/answer-context", json=context_payload(chunks=chunks), headers=self.headers())
        self.assertEqual(response.status_code, 422)

    def test_missing_context_returns_409(self):
        response = self.client.post("/v1/answers", json={"question": "你好", "contextId": "ctx_nope"}, headers=self.headers())
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "answer_context_missing")

    def test_context_is_isolated_per_identity(self):
        context_id = self.new_context("alice")
        stolen = self.client.post("/v1/answers", json={"question": "你好", "contextId": context_id}, headers=self.headers("bob"))
        self.assertEqual(stolen.status_code, 409)
        self.assertEqual(stolen.json()["detail"]["code"], "answer_context_missing")
        self.assertEqual(self.requests, [])

    def test_new_context_replaces_previous_one(self):
        first = self.new_context("alice")
        second = self.new_context("alice")
        self.assertNotEqual(first, second)
        stale = self.client.post("/v1/answers", json={"question": "你好", "contextId": first}, headers=self.headers())
        self.assertEqual(stale.status_code, 409)

    def test_question_limits(self):
        context_id = self.new_context("alice")
        self.assertEqual(self.client.post("/v1/answers", json={"question": "", "contextId": context_id},
                                          headers=self.headers()).status_code, 422)
        self.assertEqual(self.client.post("/v1/answers", json={"question": "x" * 20001, "contextId": context_id},
                                          headers=self.headers()).status_code, 422)


class StreamTests(_Harness):
    def test_sse_order_and_payloads(self):
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "MySQL 为什么用 B+ 树？", "contextId": context_id},
                                headers=self.headers()) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            events = self.events(response)
        self.assertEqual([e["type"] for e in events],
                         ["queued", "start", "knowledge", "delta", "delta", "delta", "done"])
        self.assertEqual(events[0]["question"], "MySQL 为什么用 B+ 树？")
        self.assertEqual(events[1]["model"], "deepseek-flash")
        self.assertEqual(events[1]["styleName"], "结构化")
        self.assertTrue(events[2]["enabled"])
        self.assertTrue(events[2]["strict"])
        self.assertEqual(events[2]["sources"][0]["citation"], "资料1")
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "delta"), "你好，世界")

    def test_upstream_payload_uses_stream_and_disabled_thinking(self):
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            self.events(response)
        self.assertEqual(len(self.requests), 1)
        body = json.loads(self.requests[0].content)
        self.assertTrue(body["stream"])
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["messages"][-1]["role"], "user")
        self.assertIn("【本机知识库参考数据】", body["messages"][-1]["content"])
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("【本机知识库规则】", body["messages"][0]["content"])

    def test_knowledge_off_keeps_two_message_shape(self):
        context_id = self.new_context("alice", enabled=False)
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            self.events(response)
        body = json.loads(self.requests[0].content)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][0]["content"], "你是一名资深面试官助手。")
        self.assertEqual(body["messages"][1]["content"], "索引")

    def test_malformed_upstream_event_becomes_sse_error(self):
        self.response_factory = lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            stream=_Stream(["data: {not-json}\n\n", "data: [DONE]\n\n"]))
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "ai_bad_event")
        self.assertNotIn("done", [e["type"] for e in events])

    def test_transport_failure_becomes_safe_sse_error(self):
        def boom(request):
            raise httpx.ConnectError("connection refused", request=request)
        self.response_factory = boom
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        error = events[-1]
        self.assertEqual(error["type"], "error")
        self.assertEqual(error["code"], "ai_unreachable")
        self.assertNotIn("api.deepseek.com", json.dumps(events, ensure_ascii=False))
        self.assertNotIn(AI_KEY, json.dumps(events, ensure_ascii=False))

    def test_non_sse_success_becomes_sse_error(self):
        self.response_factory = lambda request: httpx.Response(
            200, headers={"content-type": "application/json"}, json={"choices": []})
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "ai_bad_content_type")

    def test_upstream_http_error_becomes_sse_error(self):
        self.response_factory = lambda request: httpx.Response(500, content=b'{"error":"boom"}')
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "ai_http_500")
        self.assertNotIn("done", [e["type"] for e in events])

    def test_truncated_stream_becomes_sse_error(self):
        self.response_factory = lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Stream(success_parts()[:-1]))
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "ai_stream_truncated")

    def test_knowledge_disabled_reports_no_sources(self):
        context_id = self.new_context("alice", enabled=False)
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            events = self.events(response)
        knowledge = [e for e in events if e["type"] == "knowledge"][0]
        self.assertFalse(knowledge["enabled"])
        self.assertEqual(knowledge["sources"], [])


class AudioAnswerTests(_Harness):
    def post_audio(self, context_id, user="alice", seconds=1):
        return self.client.stream(
            "POST", "/v1/audio/answers",
            files={"file": ("speech.wav", self.wav(seconds=seconds), "audio/wav")},
            data={"contextId": context_id, "model": service.MODEL_ID},
            headers=self.headers(user),
        )

    def test_transcript_then_answer_in_one_request(self):
        context_id = self.new_context("alice")
        with self.post_audio(context_id) as response:
            self.assertEqual(response.status_code, 200)
            events = self.events(response)
        self.assertEqual(events[0]["type"], "transcript")
        self.assertEqual(events[0]["text"], "你了解 MySQL 吗？")
        for field in ("elapsedMs", "requestId", "queueMs", "inferenceMs"):
            self.assertIn(field, events[0])
        self.assertEqual([e["type"] for e in events[1:]],
                         ["queued", "start", "knowledge", "delta", "delta", "delta", "done"])
        self.assertEqual(events[1]["question"], "你了解 MySQL 吗？")
        body = json.loads(self.requests[0].content)
        self.assertIn("你了解 MySQL 吗？", body["messages"][-1]["content"])

    def test_long_audio_accepted_up_to_180_seconds(self):
        context_id = self.new_context("alice")
        for seconds in (31, 120, 180):
            with self.post_audio(context_id, seconds=seconds) as response:
                self.assertEqual(response.status_code, 200)
                events = self.events(response)
            self.assertEqual(events[0]["type"], "transcript")
            self.assertIn("done", [event["type"] for event in events])

    def test_long_audio_over_180_seconds_rejected(self):
        context_id = self.new_context("alice")
        with self.post_audio(context_id, seconds=180.1) as response:
            self.assertEqual(response.status_code, 400)
            self.assertIn("180 seconds", response.read().decode())

    def test_empty_transcript_skips_ai(self):
        self.engine.transcribe = lambda **kwargs: [SimpleNamespace(text="   ", language=None)]
        context_id = self.new_context("alice")
        with self.post_audio(context_id) as response:
            events = self.events(response)
        self.assertEqual(events[0]["type"], "transcript")
        self.assertEqual(events[1], {"type": "done", "skipped": True})
        self.assertEqual(self.requests, [])

    def test_audio_requires_context_and_ai(self):
        self.assertEqual(self.client.post("/v1/audio/answers",
                                          files={"file": ("s.wav", self.wav(), "audio/wav")},
                                          data={"contextId": "ctx_missing"},
                                          headers=self.headers()).status_code, 409)


class LegacyTests(_Harness):
    def test_legacy_transcription_still_works(self):
        response = self.client.post("/v1/audio/transcriptions",
                                    files={"file": ("speech.wav", self.wav(), "audio/wav")},
                                    data={"model": service.MODEL_ID},
                                    headers=self.headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["text"], "你了解 MySQL 吗？")
        self.assertIn("request_id", body)

    def test_legacy_rejects_bad_key(self):
        response = self.client.post("/v1/audio/transcriptions",
                                    files={"file": ("speech.wav", self.wav(), "audio/wav")},
                                    headers={"Authorization": "Bearer nope"})
        self.assertEqual(response.status_code, 401)

    def test_health_reports_ai_block(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ready")
        self.assertEqual(body["ai"], {"ready": True, "model": "deepseek-flash"})


class UnconfiguredAITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        words = Path(self.tmp.name) / "words.txt"
        words.write_text("MySQL\n", encoding="utf-8")
        env = patch.dict(os.environ, {"ASR_API_KEY": "test-secret", "HOTWORDS_FILE": str(words)}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        self.ai = AnswerService("", "https://api.deepseek.com", "deepseek-flash")
        factory = patch.object(answers_module.AnswerService, "from_env", lambda: self.ai)
        factory.start()
        self.addCleanup(factory.stop)
        engine = SimpleNamespace(transcribe=lambda **kwargs: [SimpleNamespace(text="旧接口可用", language=None)])
        loader = patch.object(service, "load_model", return_value=engine)
        loader.start()
        self.addCleanup(loader.stop)
        self.client = TestClient(service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_new_endpoints_return_503(self):
        headers = {"Authorization": "Bearer test-secret"}
        self.assertEqual(self.client.post("/v1/answer-context", json=context_payload(), headers=headers).status_code, 503)
        self.assertEqual(self.client.post("/v1/answers", json={"question": "hi", "contextId": "x"},
                                          headers=headers).status_code, 503)

    def test_health_ready_without_ai(self):
        body = self.client.get("/health").json()
        self.assertEqual(body["status"], "ready")
        self.assertFalse(body["ai"]["ready"])

    def test_legacy_transcription_unaffected(self):
        content = io.BytesIO()
        sf.write(content, np.zeros((16000, 1)), 16000, format="WAV", subtype="PCM_16")
        response = self.client.post("/v1/audio/transcriptions",
                                    files={"file": ("s.wav", content.getvalue(), "audio/wav")},
                                    headers={"Authorization": "Bearer test-secret"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "旧接口可用")


class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    def _service(self, delay=0.02):
        self.seen = []
        self.stream_holder = []

        def handler(request):
            self.seen.append(time.perf_counter())
            stream = _Stream(success_parts(("a", "b")), delay=delay)
            self.stream_holder.append(stream)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.deepseek.com")
        self.addAsyncCleanup(client.aclose)
        return AnswerService(AI_KEY, "https://api.deepseek.com", "deepseek-flash", client=client)

    @staticmethod
    def _context(user):
        return answers_module.AnswerContext(
            context_id="ctx_" + user, user_id=user, system_prompt="", style_name="默认",
            knowledge_enabled=False, knowledge_strict=False, top_k=3, chunks=())

    async def _collect(self, service_, user, log):
        async for event in answer_events(service_, None, user, self._context(user), "问题"):
            log.append((user, event["type"], time.perf_counter()))

    async def test_same_user_is_serialised(self):
        service_ = self._service()
        log = []
        await asyncio.gather(self._collect(service_, "alice", log), self._collect(service_, "alice", log))
        # queued is emitted before the lock; start marks real serialisation.
        self.assertEqual(len([t for _, kind, t in log if kind == "queued"]), 2)
        first_done = min(t for _, kind, t in log if kind == "done")
        second_start = max(t for _, kind, t in log if kind == "start")
        self.assertGreater(second_start, first_done)
        self.assertEqual(len(self.seen), 2)

    async def test_different_users_run_in_parallel(self):
        service_ = self._service()
        log = []
        await asyncio.gather(self._collect(service_, "alice", log), self._collect(service_, "bob", log))
        second_start = max(t for _, kind, t in log if kind == "start")
        first_done = min(t for _, kind, t in log if kind == "done")
        self.assertLess(second_start, first_done)
        self.assertEqual(len(self.seen), 2)

    async def test_cancel_while_waiting_does_not_leak_lock(self):
        service_ = self._service(delay=0.05)
        first = answer_events(service_, None, "alice", self._context("alice"), "问题")
        for _ in range(4):  # queued, start, knowledge, first delta -> upstream open
            await anext(first)
        lock = service_.lock_for("alice")
        self.assertTrue(lock.locked())
        second = answer_events(service_, None, "alice", self._context("alice"), "问题")
        await anext(second)  # queued is emitted before the lock is attempted
        task = asyncio.create_task(anext(second))  # now blocked on the per-user lock
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(lock.locked())
        await first.aclose()
        self.assertFalse(lock.locked())
        self.assertTrue(self.stream_holder[0].closed)

    async def test_closing_mid_stream_releases_lock_and_closes_upstream(self):
        service_ = self._service(delay=0.05)
        events = answer_events(service_, None, "alice", self._context("alice"), "问题")
        await anext(events)  # queued
        await anext(events)  # start
        await anext(events)  # knowledge
        await anext(events)  # first delta -> upstream stream open
        await events.aclose()
        self.assertFalse(service_.lock_for("alice").locked())
        self.assertTrue(self.stream_holder[0].closed)

    async def test_closing_outer_sse_body_releases_lock(self):
        service_ = self._service(delay=0.05)
        body = service._sse_body(answer_events(service_, None, "alice", self._context("alice"), "问题"))
        for _ in range(4):  # queued, start, knowledge, first delta
            await anext(body)
        self.assertTrue(service_.lock_for("alice").locked())
        await body.aclose()
        self.assertFalse(service_.lock_for("alice").locked())
        self.assertTrue(self.stream_holder[0].closed)

    async def test_closing_sse_body_cascades_through_audio_layer(self):
        service_ = self._service(delay=0.05)
        transcript = {"type": "transcript", "text": "问题", "elapsedMs": 1,
                      "requestId": "r1", "queueMs": 0, "inferenceMs": 1}
        inner = service.audio_answer_events(service_, None, "alice", self._context("alice"), transcript, "问题")
        body = service._sse_body(inner)
        for _ in range(5):  # transcript, queued, start, knowledge, first delta
            await anext(body)
        self.assertTrue(service_.lock_for("alice").locked())
        await body.aclose()
        self.assertFalse(service_.lock_for("alice").locked())
        self.assertTrue(self.stream_holder[0].closed)


if __name__ == "__main__":
    unittest.main()
