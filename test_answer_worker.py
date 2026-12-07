import asyncio
import os
import tempfile
import unittest
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from answer_worker import BATCH_CHARS, MAX_BUFFERED_CHARS, coalesce, interview_answer_events
from answers import UpstreamError
import serve


class LauncherContextTests(unittest.TestCase):
    def test_prepares_snapshots_only_for_the_effective_direct_mode(self):
        class FirstChildStarted(Exception):
            pass

        for variable in ("IM_ACCOUNTS_DATABASE_URL", "IM_AI_AUTH_DATABASE_URL", None):
            with self.subTest(variable=variable), tempfile.TemporaryDirectory() as directory:
                database = Path(directory) / "answer-context.sqlite3"
                env = {"RAG_INTERNAL_URL": "http://rag.invalid"}
                if variable:
                    env[variable] = "synthetic-campus-reader"
                else:
                    env["ANSWER_CONTEXT_DB"] = str(database)
                with (patch.dict(os.environ, env, clear=True), patch("serve.signal.signal"),
                      patch("serve.subprocess.Popen", side_effect=FirstChildStarted),
                      self.assertRaises(FirstChildStarted)):
                    if variable:
                        with patch("sqlite3.connect", side_effect=AssertionError("campus SQLite")) as connect:
                            serve.main()
                    else:
                        serve.main()
                if variable:
                    connect.assert_not_called()
                self.assertEqual(database.exists(), variable is None)


class AnswerWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_interview_stream_that_already_sent_text_can_finish_after_expiry(self):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 0.15
        request = SimpleNamespace(state=SimpleNamespace(interview_deadline=deadline))

        async def events():
            yield {"type": "delta", "delta": "第一段"}
            await asyncio.sleep(max(0.0, deadline - loop.time()) + 0.01)
            yield {"type": "delta", "delta": "结尾"}
            yield {"type": "done"}

        with patch("answer_worker.authenticate_interview", new_callable=AsyncMock) as authorize:
            result = [event async for event in interview_answer_events(events(), request)]
        self.assertGreater(loop.time(), deadline)
        self.assertEqual([event["type"] for event in result], ["delta", "delta", "done"])
        authorize.assert_awaited_once_with(request)

    async def test_first_visible_text_and_timed_batch(self):
        release = asyncio.Event()

        async def upstream():
            yield " "
            yield "第一段"
            yield "甲"
            yield " 乙"
            await release.wait()
            yield "结尾"

        async with aclosing(upstream()) as source, aclosing(coalesce(source)) as batches:
            self.assertEqual(await anext(batches), " ")
            self.assertEqual(await anext(batches), "第一段")
            self.assertEqual(await asyncio.wait_for(anext(batches), timeout=1), "甲 乙")
            release.set()
            self.assertEqual([text async for text in batches], ["结尾"])

    async def test_size_flush_closes_reader_on_disconnect(self):
        closed = asyncio.Event()

        async def upstream():
            try:
                yield "第一段"
                yield "一" * BATCH_CHARS
                await asyncio.Event().wait()
            finally:
                closed.set()

        async with aclosing(upstream()) as source, aclosing(coalesce(source)) as stream:
            self.assertEqual(await anext(stream), "第一段")
            self.assertEqual(await asyncio.wait_for(anext(stream), timeout=1), "一" * BATCH_CHARS)
        self.assertTrue(closed.is_set())

    async def test_slow_client_pauses_at_buffer_limit_instead_of_batch_size(self):
        part = "一" * 64
        parts = MAX_BUFFERED_CHARS // len(part)
        full = asyncio.Event()
        received_from_upstream = 0

        async def upstream():
            nonlocal received_from_upstream
            yield "首段"
            for _ in range(3 * parts):
                received_from_upstream += 1
                if received_from_upstream == 2 * parts + 1:
                    full.set()
                yield part

        async with aclosing(upstream()) as source, aclosing(coalesce(source)) as stream:
            self.assertEqual(await anext(stream), "首段")
            first_batch = await anext(stream)
            self.assertEqual(len(first_batch), MAX_BUFFERED_CHARS)
            await asyncio.wait_for(full.wait(), timeout=1)
            # One part can be pulled from upstream while waiting for space.
            self.assertEqual(received_from_upstream, 2 * parts + 1)
            tail = [batch async for batch in stream]
        self.assertEqual(first_batch + "".join(tail), part * (3 * parts))
        self.assertTrue(all(len(batch) <= MAX_BUFFERED_CHARS for batch in tail))

    async def test_buffered_text_precedes_provider_error(self):
        async def upstream():
            yield "首"
            yield "段"
            raise UpstreamError("ai_http_429", "上游服务返回 HTTP 429")

        async with aclosing(upstream()) as source, aclosing(coalesce(source)) as stream:
            self.assertEqual(await anext(stream), "首")
            self.assertEqual(await anext(stream), "段")
            with self.assertRaises(UpstreamError):
                await anext(stream)
