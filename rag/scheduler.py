"""Bounded realtime admission and a shared priority gate for Embedding."""

import asyncio
from contextlib import asynccontextmanager
from time import perf_counter


class QueueFull(Exception):
    pass


class RagScheduler:
    def __init__(self, *, capacity: int, pipelines: int, embedding: int, reranking: int):
        if min(capacity, pipelines, embedding, reranking) < 1 or capacity < pipelines:
            raise ValueError("Invalid RAG queue or worker limits")
        self.capacity = capacity
        self.pipelines = asyncio.Semaphore(pipelines)
        self.reranking = asyncio.Semaphore(reranking)
        self.embed_limit = embedding
        self.changed = asyncio.Condition()
        self.checking = self.waiting = self.active = self.peak_waiting = 0
        self.admitted = self.started = self.finished = self.rejected = 0
        self.embed_active = self.realtime_embed_waiting = self.background_active = 0

    @asynccontextmanager
    async def checking_readiness(self):
        self._check_capacity()
        self.checking += 1
        try:
            yield
        finally:
            async with self.changed:
                self.checking -= 1
                self.changed.notify_all()

    def _check_capacity(self):
        if self.checking + self.waiting + self.active >= self.capacity:
            self.rejected += 1
            raise QueueFull

    @asynccontextmanager
    async def retrieve(self):
        self._check_capacity()
        queued_at = perf_counter()
        self.admitted += 1
        self.waiting += 1
        self.peak_waiting = max(self.peak_waiting, self.waiting)
        started = False
        try:
            async with self.pipelines:
                self.waiting -= 1
                self.active += 1
                self.started += 1
                started = True
                async with self.changed:
                    self.changed.notify_all()
                yield (perf_counter() - queued_at) * 1000
        finally:
            if started:
                self.active -= 1
                self.finished += 1
            else:
                self.waiting -= 1
            async with self.changed:
                self.changed.notify_all()

    @asynccontextmanager
    async def embed(self, *, realtime: bool):
        queued_at = perf_counter()
        async with self.changed:
            self.realtime_embed_waiting += int(realtime)
            try:
                await self.changed.wait_for(
                    lambda: self.embed_active < self.embed_limit
                    and (realtime or not (self.checking or self.waiting or self.active
                                          or self.realtime_embed_waiting or self.background_active))
                )
                self.embed_active += 1
                self.background_active += int(not realtime)
            finally:
                self.realtime_embed_waiting -= int(realtime)
                self.changed.notify_all()
        try:
            yield (perf_counter() - queued_at) * 1000
        finally:
            async with self.changed:
                self.embed_active -= 1
                self.background_active -= int(not realtime)
                self.changed.notify_all()

    @asynccontextmanager
    async def rerank(self):
        queued_at = perf_counter()
        async with self.reranking:
            yield (perf_counter() - queued_at) * 1000

    def stats(self):
        return {
            "capacity": self.capacity, "checking_readiness": self.checking, "waiting": self.waiting, "active": self.active,
            "peak_waiting": self.peak_waiting, "admitted": self.admitted, "started": self.started,
            "completed_or_released": self.finished, "rejected": self.rejected,
            "embedding_active": self.embed_active, "background_embedding_active": self.background_active,
        }
