import asyncio
from types import SimpleNamespace

import pytest

from rag.scheduler import QueueFull, RagScheduler
from rag.service import RagRuntime


def test_background_embedding_yields_during_realtime_readiness_query():
    async def scenario():
        checking, release, background_started = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Store:
            async def has_ready(self, user, *, source_revisions=()):
                checking.set()
                await release.wait()
                return False

        queue = RagScheduler(capacity=1, pipelines=1, embedding=2, reranking=1)
        runtime = RagRuntime(Store(), None, queue, 0.6)
        query = SimpleNamespace(request_id="test-readiness", knowledge_version=None)

        async def background():
            async with queue.embed(realtime=False):
                background_started.set()

        realtime = asyncio.create_task(runtime.retrieve("first", query))
        await asyncio.wait_for(checking.wait(), 1)
        pending = asyncio.create_task(background())
        try:
            with pytest.raises(QueueFull):
                await runtime.retrieve("other", query)
            await asyncio.sleep(0)
            assert not background_started.is_set()
            release.set()
            assert (await realtime)["reason"] == "index_unavailable"
            await asyncio.wait_for(pending, 1)
            assert background_started.is_set() and queue.admitted == 0 and queue.checking == 0
        finally:
            release.set()
            await asyncio.gather(realtime, pending, return_exceptions=True)

    asyncio.run(scenario())
