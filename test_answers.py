import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import Request
from fastapi.testclient import TestClient

import answers as answers_module
import answer_worker as service
from users import UserRegistry
from answers import (
    AnswerService,
    ContextStore,
    AnswerRequest,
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

    def test_off_keeps_custom_preference_only_in_user_data(self):
        messages = answers_module.build_messages(self._context(False, False), "问题",
                                                 {"enabled": False, "strict": False, "sources": []})
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)
        self.assertEqual(json.loads(messages[1]["content"]), {
            "style": {"name": "默认", "preference": self.prompt}, "knowledge": {"status": "off"}, "question": "问题",
        })

    def test_untyped_evidence_is_a_reference(self):
        messages = answers_module.build_messages(self._context(True, True), "问题",
                                                 {"enabled": True, "strict": True, "sources": self.sources})
        evidence = json.loads(messages[1]["content"])["knowledge"]
        self.assertEqual(evidence["status"], "candidates")
        self.assertEqual(evidence["sources"], [{
            "citation": "资料1", "title": "索引", "sectionTitle": "", "sourceKind": "reference", "text": "B+ 树",
        }])
        self.assertEqual(messages[0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)

    def test_unavailable_and_empty_have_no_candidate_payload(self):
        for reason, status in (("no_evidence", "empty"), ("rag_timeout", "unavailable"),
                               ("index_unavailable", "unavailable"), ("rag_unavailable", "unavailable"),
                               ("rag_queue_full", "unavailable")):
            with self.subTest(reason=reason):
                messages = answers_module.build_messages(self._context(False, False), "问题", {
                    "enabled": True, "strict": False, "reason": reason, "sources": [],
                })
                self.assertEqual(json.loads(messages[1]["content"])["knowledge"], {"status": status})
                self.assertEqual(messages[0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)

    def test_style_name_cannot_change_message_authority_or_replace_the_preference(self):
        for name in ("简短直答", "自定义", "任意名称"):
            with self.subTest(name=name):
                ctx = answers_module.AnswerContext(None, "user", "分三段说明。", name)
                messages = answers_module.build_messages(ctx, "问题", {"enabled": False, "sources": []})
                self.assertEqual(json.loads(messages[1]["content"])["style"], {"name": name, "preference": ctx.system_prompt})
                self.assertEqual(messages[0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)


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
    """Answer API with a mocked upstream transport."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        self.tokens = {"alice": "tok-alice", "bob": "tok-bob"}
        registry = Path(self.tmp.name) / "users.json"
        registry.write_text(json.dumps({"users": [
            {"user_id": user, "key_sha256": hashlib.sha256(token.encode()).hexdigest(), "enabled": True}
            for user, token in self.tokens.items()
        ]}), encoding="utf-8")

        env = patch.dict(os.environ, {
            "ASR_API_KEY": "test-secret",
            "ANSWER_CONTEXT_DB": str(Path(self.tmp.name) / "contexts.sqlite3"),
            "ASR_USERS_FILE": str(registry),
        }, clear=False)
        env.start()
        self.addCleanup(env.stop)

        self.requests = []
        self.response_factory = lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Stream(success_parts()))
        transport = httpx.MockTransport(self._handle)
        self.http = httpx.AsyncClient(transport=transport, base_url="https://api.deepseek.com")
        self.ai = AnswerService(AI_KEY, "https://api.deepseek.com", "deepseek-flash", client=self.http)
        factory = patch.object(answers_module.AnswerService, "from_env", lambda: self.ai)
        factory.start()
        self.addCleanup(factory.stop)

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

    def test_multiple_versions_survive_lifespan_restart(self):
        first = self.new_context("alice", enabled=True)
        second = self.new_context("alice", enabled=False)
        self.assertNotEqual(first, second)
        with TestClient(service.app) as restarted:
            for context_id, enabled in ((first, True), (second, False)):
                response = restarted.post("/v1/answers/stream", json={
                    "question": "MySQL", "contextId": context_id,
                }, headers=self.headers())
                self.assertEqual(response.status_code, 200, response.text)
                knowledge = next(event for event in self.events(response) if event["type"] == "knowledge")
                self.assertEqual(knowledge["enabled"], enabled)
                self.assertEqual(bool(knowledge["sources"]), enabled)

    def test_answer_routes_authenticate_independently(self):
        self.assertEqual(self.client.post("/v1/answer-context", json=context_payload()).status_code, 401)
        self.assertEqual(self.client.post("/v1/answers/stream", json={"question": "题目", "contextId": "x"}).status_code, 401)
        self.assertEqual(self.client.get("/v1/answers/health").status_code, 401)

    def test_question_limits(self):
        context_id = self.new_context("alice")
        self.assertEqual(self.client.post("/v1/answers", json={"question": "", "contextId": context_id},
                                          headers=self.headers()).status_code, 422)
        self.assertEqual(self.client.post("/v1/answers", json={"question": "x" * 20001, "contextId": context_id},
                                          headers=self.headers()).status_code, 422)


class StreamTests(_Harness):
    def test_interview_language_and_source_are_bound_to_one_stream_per_question(self):
        lookups = []
        evidence = "我负责重试逻辑，团队负责数据库迁移。"

        class Gateway:
            async def retrieve(self, user, question, request_id, version):
                lookups.append((user, question, version))
                return [{"citation": "资料1", "sourceKind": "experience", "title": "项目笔记",
                         "text": evidence}], "grounded", {}

        service.app.state.rag = Gateway()
        preference = "用中文分两点回答。"
        for i, (question, target, compare) in enumerate([
            ("什么是幂等？", "", False),
            ("What is idempotency?", "英语（English）", False),
            ("What did you implement in your project?", "英语（English）", True),
            ("如何避免重复写入？", "英语（English）", True),
            ("重试时 how do you prevent duplicate writes?", "英语（English）", True),
            ("再試行の重複をどう防ぎますか？", "日语（Japanese）", True),
            ("如何防止重复提交？", "韩语（Korean）", True),
            ("How do retries work?", "德语（German）", True),
            ("Wie funktioniert das?", "法语（French）", False),
        ]):
            with self.subTest(question=question, target=target):
                style = "自定义"
                if target:
                    style += f" · 用{target}作答 · 逐句中文对照" if compare else f" · 仅用{target}作答"
                payload = {"question": question, "question_id": f"q-{i}",
                           "settings": {"styleName": style, "systemPrompt": preference}}
                if i == 2:
                    payload.update(knowledge_mode="server", knowledge_version="version-1")
                # The transport simulates generation. Check the actual model inputs and stream boundaries.
                text = "[A]Part 1\n[Z]第一部分" if compare else "Part 1"
                self.response_factory = lambda req: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=_Stream(success_parts(list(text))))
                with self.client.stream("POST", "/v1/answers/stream", json=payload, headers=self.headers()) as response:
                    self.assertEqual(response.status_code, 200)
                    events = self.events(response)
                self.assertEqual(events[-1]["type"], "done")
                self.assertTrue(all(e["question_id"] == f"q-{i}" for e in events))
                self.assertEqual("".join(e["delta"] for e in events if e["type"] == "delta"), text)
                self.assertEqual(len(self.requests), i + 1)
                system, user = json.loads(self.requests[-1].content)["messages"]
                self.assertNotIn(preference, system["content"])
                self.assertIn("不得编造", system["content"])
                self.assertIn("仅按 style.name", system["content"])
                if compare:
                    self.assertIn("没有问号的对话", system["content"])
                    self.assertIn("对方原话", system["content"])
                for marker in ("[Q]", "[A]", "[Z]", "[C]"):
                    self.assertEqual(marker in system["content"], compare)
                data = json.loads(user["content"])
                self.assertEqual(data["question"], question)
                self.assertEqual(data["style"], {"preference": preference, "name": style})
                if i == 2:
                    self.assertEqual(lookups, [("alice", question, "version-1")])
                    self.assertEqual(data["knowledge"]["sources"][0]["text"], evidence)
                    self.assertEqual(data["knowledge"]["sources"][0]["sourceKind"], "experience")
                else:
                    self.assertEqual(data["knowledge"], {"status": "off"})

    def test_legacy_audio_post_delivers_transcript_then_answer(self):
        context_id = self.new_context()
        result = {"text": "MySQL 为什么用 B+ 树？", "elapsed_ms": 25, "request_id": "asr-1",
                  "queue_ms": 2, "inference_ms": 21}
        with patch.object(service.app.state.asr_client, "post",
                          return_value=httpx.Response(200, json=result)) as asr:
            response = self.client.post(
                "/v1/audio/answers", headers=self.headers(),
                data={"contextId": context_id, "prompt": "MySQL"},
                files={"file": ("speech.wav", b"wav-fixture", "audio/wav")},
            )
            forbidden = self.client.post(
                "/v1/audio/answers", headers=self.headers("bob"),
                data={"contextId": context_id},
                files={"file": ("speech.wav", b"wav-fixture", "audio/wav")},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(forbidden.status_code, 409)
        asr.assert_awaited_once()
        args, kwargs = asr.await_args
        self.assertEqual(args, ("/v1/audio/transcriptions",))
        self.assertEqual(kwargs["headers"], self.headers())
        self.assertEqual(kwargs["data"]["prompt"], "MySQL")
        self.assertEqual(kwargs["files"]["file"][1], b"wav-fixture")
        events = self.events(response)
        self.assertEqual([event["type"] for event in events[:4]],
                         ["transcript", "queued", "start", "knowledge"])
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[0]["text"], result["text"])
        self.assertEqual(events[0]["requestId"], result["request_id"])
        self.assertTrue(all(event["question_id"] == kwargs["data"]["question_id"] for event in events))
        self.assertEqual(service.app.state.capacity.active, 0)

    def test_sse_order_and_payloads(self):
        context_id = self.new_context("alice")
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "MySQL 为什么用 B+ 树？", "contextId": context_id},
                                headers=self.headers()) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            events = self.events(response)
        self.assertEqual([e["type"] for e in events[:3]], ["queued", "start", "knowledge"])
        self.assertTrue(all(e["type"] == "delta" for e in events[3:-1]))
        self.assertEqual(events[-1]["type"], "done")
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
        self.assertEqual(self.requests[0].headers["accept-encoding"], "gzip")
        body = json.loads(self.requests[0].content)
        self.assertTrue(body["stream"])
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["messages"][-1]["role"], "user")
        self.assertEqual(json.loads(body["messages"][-1]["content"])["knowledge"]["status"], "candidates")
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)

    def test_knowledge_off_keeps_two_message_shape(self):
        context_id = self.new_context("alice", enabled=False)
        with self.client.stream("POST", "/v1/answers",
                                json={"question": "索引", "contextId": context_id},
                                headers=self.headers()) as response:
            self.events(response)
        body = json.loads(self.requests[0].content)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][0]["content"], answers_module.ANSWER_SYSTEM_PROMPT)
        request_data = json.loads(body["messages"][1]["content"])
        self.assertEqual(request_data["style"]["preference"], "你是一名资深面试官助手。")
        self.assertEqual(request_data["question"], "索引")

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


class AnswerConcurrencyInterfaceTests(unittest.IsolatedAsyncioTestCase):
    def state(self, upstream_client, max_active=200, max_waiting=300, timeout=30):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        registry = UserRegistry(None)
        registry.keys[hashlib.sha256(b"tok-alice").hexdigest()] = "alice"
        return SimpleNamespace(
            registry=registry, token="other-token",
            contexts=ContextStore(Path(directory.name) / "context.sqlite3"),
            answers=AnswerService(AI_KEY, "", "deepseek-flash", client=upstream_client),
            capacity=service.AnswerCapacity(max_active, max_waiting, timeout),
        )

    async def test_ten_same_identity_requests_overlap_and_keep_responses_separate(self):
        questions = [f"question-{index:02d}" for index in range(10)]
        streams = {}
        all_open = asyncio.Event()

        async def upstream(request):
            question = json.loads(json.loads(request.content)["messages"][-1]["content"])["question"]
            self.assertIn(question, questions)
            self.assertNotIn(question, streams)
            stream = _Stream(success_parts((f"{question}:first", f"{question}:last")))
            streams[question] = stream
            if len(streams) == len(questions):
                all_open.set()
            await all_open.wait()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(upstream), base_url="https://api.deepseek.com") as upstream_client,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=service.app), base_url="http://test",
                              headers={"Authorization": "Bearer tok-alice"}) as client,
        ):
            state = self.state(upstream_client)
            with patch.object(service.app, "state", state):
                registered = await client.post("/v1/answer-context", json=context_payload(enabled=False))
                self.assertEqual(registered.status_code, 200, registered.text)
                context_id = registered.json()["contextId"]
                responses = await asyncio.wait_for(asyncio.gather(*(
                    client.post("/v1/answers/stream", json={
                        "question": question, "contextId": context_id,
                        "question_id": question, "request_id": f"asr-{question}",
                    }) for question in questions
                )), timeout=8)

        self.assertEqual(state.capacity.active, 0)
        self.assertEqual(len({response.headers["x-request-id"] for response in responses}), 10)
        for question, response in zip(questions, responses):
            self.assertEqual(response.status_code, 200, response.text)
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
            self.assertEqual([e["type"] for e in events[:3]], ["queued", "start", "knowledge"])
            self.assertTrue(all(e["question_id"] == question and e["request_id"] == f"asr-{question}"
                                and e["answer_request_id"] == response.headers["x-request-id"] for e in events))
            self.assertEqual("".join(event["delta"] for event in events if event["type"] == "delta"),
                             f"{question}:first{question}:last")
            self.assertEqual(events[-1]["type"], "done")
            self.assertTrue(streams[question].closed)

    async def test_overload_http_503_and_existing_waiter_times_out(self):
        async with httpx.AsyncClient() as unused_upstream:
            state = self.state(unused_upstream, max_active=1, max_waiting=1, timeout=0.01)
            context = answers_module.AnswerContext.build(
                "alice", answers_module.AnswerContextRequest.model_validate(context_payload(enabled=False)))
            state.contexts.put(context)
            active = state.capacity.reserve()
            with patch.object(service.app, "state", state):
                payload = AnswerRequest(question="queued", contextId=context.context_id)
                waiting = await service.answers(Request({"type": "http", "app": service.app}), payload, "alice")
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=service.app), base_url="http://test",
                    headers={"Authorization": "Bearer tok-alice"},
                ) as client:
                    rejected = await client.post("/v1/answers/stream", json=payload.model_dump())
                self.assertEqual(rejected.status_code, 503)
                self.assertEqual(rejected.headers["retry-after"], "1")
                self.assertEqual(rejected.json()["detail"]["code"], "answer_overloaded")
                sent = []

                async def receive():
                    await asyncio.Future()

                async def send(message):
                    sent.append(message)

                await waiting({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
            events = b"".join(m.get("body", b"") for m in sent)
            self.assertIn(b"answer_queue_timeout", events)
            self.assertEqual(state.capacity.active, 1)
            self.assertEqual(len(state.capacity.waiting), 0)
            state.capacity.release(active)
            self.assertEqual(state.capacity.active, 0)

    async def test_disconnect_closes_only_one_same_identity_stream(self):
        streams = {}

        def upstream(request):
            question = json.loads(json.loads(request.content)["messages"][-1]["content"])["question"]
            streams[question] = _Stream(success_parts((question, "last")))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=streams[question])

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream), base_url="https://api.deepseek.com") as http:
            state = self.state(http, max_active=2)
            context = answers_module.AnswerContext.build(
                "alice", answers_module.AnswerContextRequest.model_validate(context_payload(enabled=False)))
            state.contexts.put(context)
            first_delta = {"abort": asyncio.Event(), "keep": asyncio.Event()}
            unblock_keep = asyncio.Event()
            received = {"abort": [], "keep": []}

            async def run(question):
                response = await service.answers(
                    Request({"type": "http", "app": service.app}), AnswerRequest(question=question, contextId=context.context_id), "alice",
                )

                async def receive():
                    if question == "abort":
                        await first_delta["abort"].wait()
                        await first_delta["keep"].wait()
                        return {"type": "http.disconnect"}
                    await asyncio.Future()

                async def send(message):
                    body = message.get("body", b"")
                    received[question].append(body)
                    if b'"type":"delta"' in body and not first_delta[question].is_set():
                        first_delta[question].set()
                        if question == "abort":
                            await asyncio.Future()
                        await unblock_keep.wait()

                await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)

            with patch.object(service.app, "state", state):
                keep = asyncio.create_task(run("keep"))
                try:
                    await asyncio.wait_for(run("abort"), timeout=5)
                    self.assertTrue(streams["abort"].closed)
                    self.assertFalse(streams["keep"].closed)
                    self.assertEqual(state.capacity.active, 1)
                finally:
                    unblock_keep.set()
                    await asyncio.wait_for(keep, timeout=5)
            self.assertIn(b'"type":"done"', b"".join(received["keep"]))
            self.assertNotIn(b'"type":"done"', b"".join(received["abort"]))
            self.assertTrue(streams["keep"].closed)
            self.assertEqual(state.capacity.active, 0)


if __name__ == "__main__":
    unittest.main()
