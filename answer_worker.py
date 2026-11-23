"""Authenticated Answer API. Running streams never use the ASR event loop."""

import asyncio
import json
import logging
import os
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, AsyncIterator
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from answers import AnswerContext, AnswerContextRequest, AnswerRequest, AnswerService, ContextStore, UpstreamError, build_messages, search
from api_common import authenticate, configure_auth

logger = logging.getLogger("uvicorn.error")
BATCH_SECONDS = 0.03
BATCH_CHARS = 256
MAX_BUFFERED_CHARS = 4096

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


async def coalesce(deltas: AsyncIterator[str]) -> AsyncIterator[str]:
    """Send the first visible text immediately, then batch with a separate buffer limit."""
    async for delta in deltas:
        yield delta
        if delta.strip():
            break
    else:
        return

    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    drained = asyncio.Event()
    pieces: list[str] = []
    chars = 0
    timer: asyncio.TimerHandle | None = None

    async def read_upstream() -> None:
        nonlocal chars, timer
        try:
            async for delta in deltas:
                size = len(delta)
                # Keep one upstream delta intact, including a delta larger than the buffer.
                if chars and chars + size > MAX_BUFFERED_CHARS:
                    drained.clear()
                    ready.set()
                    await drained.wait()
                if not pieces:
                    timer = loop.call_later(BATCH_SECONDS, ready.set)
                pieces.append(delta)
                chars += size
                if chars >= BATCH_CHARS and timer is not None:
                    timer.cancel()
                    timer = None
                    ready.set()
        finally:
            ready.set()

    reading = asyncio.create_task(read_upstream())
    try:
        while True:
            await ready.wait()
            ready.clear()
            if timer is not None:
                timer.cancel()
                timer = None
            if pieces:
                batch = "".join(pieces)
                pieces.clear()
                chars = 0
                drained.set()
                yield batch
            if reading.done() and not pieces:
                await reading
                return
    finally:
        reading.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(reading, return_exceptions=True)
        if timer is not None:
            timer.cancel()


class AnswerCapacity:
    """One FIFO waiting queue and execution limit for the single Answer process."""

    def __init__(self, max_active: int, max_waiting: int, wait_seconds: float):
        if max_active < 1 or max_waiting < 0 or not wait_seconds > 0:
            raise ValueError("Invalid Answer capacity settings")
        self.max_active = max_active
        self.max_waiting = max_waiting
        self.wait_seconds = wait_seconds
        self.active = 0
        self.waiting: deque[asyncio.Future[None]] = deque()

    def reserve(self) -> asyncio.Future[None]:
        ticket = asyncio.get_running_loop().create_future()
        if self.active < self.max_active:
            self.active += 1
            ticket.set_result(None)
        elif len(self.waiting) < self.max_waiting:
            self.waiting.append(ticket)
        else:
            raise HTTPException(
                503, {"code": "answer_overloaded", "message": "回答队列已满，请稍后提交"},
                headers={"Retry-After": "1"},
            )
        return ticket

    def release(self, ticket: asyncio.Future[None]) -> None:
        if not ticket.done():
            self.waiting.remove(ticket)
        elif self.waiting:
            self.waiting.popleft().set_result(None)
        else:
            self.active -= 1


async def answer_events(service, context, question, ticket, deadline):
    yield {"type": "queued", "question": question}
    try:
        await asyncio.wait_for(asyncio.shield(ticket), timeout=deadline - asyncio.get_running_loop().time())
    except TimeoutError:
        yield {"type": "error", "code": "answer_queue_timeout", "message": "等待回答超时，请稍后提交"}
        return
    yield {"type": "start", "question": question, "model": service.model, "styleName": context.style_name}
    sources = await run_in_threadpool(search, context, question, context.top_k)
    yield {"type": "knowledge", "enabled": context.knowledge_enabled,
           "strict": context.knowledge_strict, "sources": sources}
    upstream = service.iter_deltas(build_messages(context, question, sources))
    batches = coalesce(upstream)
    try:
        async for delta in batches:
            yield {"type": "delta", "delta": delta}
    except UpstreamError as error:
        yield {"type": "error", "code": error.code, "message": error.message}
        return
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await batches.aclose()
            finally:
                await upstream.aclose()
    yield {"type": "done"}


class AnswerResponse(StreamingResponse):
    def __init__(self, events, ids, capacity, ticket):
        self.capacity = capacity
        self.ticket = ticket
        self.events = events

        async def body():
            async for event in events:
                yield "data: " + json.dumps({**event, **ids}, ensure_ascii=False, separators=(",", ":")) + "\n\n"

        super().__init__(body(), media_type="text/event-stream",
                         headers={**SSE_HEADERS, "X-Request-ID": ids["answer_request_id"]})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.body_iterator.aclose()
                    await self.events.aclose()
            finally:
                self.capacity.release(self.ticket)


@asynccontextmanager
async def lifespan(application):
    configure_auth(application)
    application.state.capacity = AnswerCapacity(
        max_active=int(os.environ.get("ANSWER_MAX_ACTIVE", "200")),
        max_waiting=int(os.environ.get("ANSWER_MAX_WAITING", "300")),
        wait_seconds=float(os.environ.get("ANSWER_QUEUE_TIMEOUT_SECONDS", "30")),
    )
    application.state.contexts = ContextStore(Path(
        os.environ.get("ANSWER_CONTEXT_DB", "data/answer-context.sqlite3")
    ))
    application.state.answers = AnswerService.from_env()
    await application.state.answers.start()
    try:
        yield
    finally:
        await application.state.answers.close()


app = FastAPI(title="InterviewMate Answer API", lifespan=lifespan)


def require_answer_service() -> AnswerService:
    service = app.state.answers
    if not service.ready:
        raise HTTPException(503, {"code": "ai_unavailable", "message": "AI 服务未配置"})
    return service


@app.get("/v1/answers/health")
async def health(user_id: Annotated[str, Depends(authenticate)]):
    service = app.state.answers
    capacity = app.state.capacity
    return {"ready": service.ready, "model": service.model, "active": capacity.active,
            "queued": len(capacity.waiting), "max_active": capacity.max_active,
            "max_waiting": capacity.max_waiting}


@app.post("/v1/answer-context")
async def answer_context(payload: AnswerContextRequest, user_id: Annotated[str, Depends(authenticate)]):
    service = require_answer_service()

    def save():
        context = AnswerContext.build(user_id, payload)
        app.state.contexts.put(context)
        return {"contextId": context.context_id, "model": service.model,
                "ready": service.ready, "chunkCount": len(context.chunks)}

    return await run_in_threadpool(save)


@app.post("/v1/answers")
@app.post("/v1/answers/stream")
async def answers(payload: AnswerRequest, user_id: Annotated[str, Depends(authenticate)]):
    service = require_answer_service()
    capacity = app.state.capacity
    ticket = capacity.reserve()
    deadline = asyncio.get_running_loop().time() + capacity.wait_seconds
    try:
        context = await run_in_threadpool(app.state.contexts.get, user_id, payload.contextId)
        if context is None:
            raise HTTPException(
                409, {"code": "answer_context_missing", "message": "找不到此用户的回答上下文，请重新上传"},
            )
        ids = {"question_id": payload.question_id or uuid4().hex, "answer_request_id": uuid4().hex}
        if payload.request_id is not None:
            ids["request_id"] = payload.request_id
        return AnswerResponse(answer_events(service, context, payload.question, ticket, deadline),
                              ids, capacity, ticket)
    except BaseException:
        capacity.release(ticket)
        raise
