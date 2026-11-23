"""Authenticated Answer API. Running streams never use the ASR event loop."""

import asyncio
import json
import logging
import os
from collections import deque
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, AsyncIterator
from uuid import uuid4

import anyio
import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from answers import AnswerContext, AnswerContextRequest, AnswerRequest, AnswerService, ContextStore, UpstreamError, build_messages, search
from api_common import ClientGone, MAX_UPLOAD_BYTES, MODEL_ID, authenticate, configure_auth, while_connected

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
    """Execution and FIFO waiting limits owned by one Answer worker."""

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
    def __init__(self, events, ids, capacity=None, ticket=None):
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
                if self.ticket is not None:
                    self.capacity.release(self.ticket)


@asynccontextmanager
async def lifespan(application):
    configure_auth(application)
    application.state.capacity = AnswerCapacity(
        max_active=int(os.environ.get("ANSWER_MAX_ACTIVE", "50")),
        max_waiting=int(os.environ.get("ANSWER_MAX_WAITING", "75")),
        wait_seconds=float(os.environ.get("ANSWER_QUEUE_TIMEOUT_SECONDS", "30")),
    )
    application.state.contexts = ContextStore(Path(
        os.environ.get("ANSWER_CONTEXT_DB", "data/answer-context.sqlite3")
    ))
    application.state.answers = AnswerService.from_env()
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8001",
                                timeout=httpx.Timeout(300.0, connect=3.0),
                                trust_env=False) as asr_client:
        application.state.asr_client = asr_client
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


async def require_context(user_id, context_id):
    context = await run_in_threadpool(app.state.contexts.get, user_id, context_id)
    if context is None:
        raise HTTPException(
            409, {"code": "answer_context_missing", "message": "找不到此用户的回答上下文，请重新上传"},
        )
    return context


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
        context = await require_context(user_id, payload.contextId)
        ids = {"question_id": payload.question_id or uuid4().hex, "answer_request_id": uuid4().hex}
        if payload.request_id is not None:
            ids["request_id"] = payload.request_id
        return AnswerResponse(answer_events(service, context, payload.question, ticket, deadline),
                              ids, capacity, ticket)
    except BaseException:
        capacity.release(ticket)
        raise


async def legacy_audio_events(service, context, transcript, capacity):
    yield transcript
    question = transcript["text"].strip()
    if not question:
        yield {"type": "done", "skipped": True}
        return
    try:
        ticket = capacity.reserve()
    except HTTPException as error:
        yield {"type": "error", **error.detail}
        return
    deadline = asyncio.get_running_loop().time() + capacity.wait_seconds
    try:
        async with aclosing(answer_events(service, context, question, ticket, deadline)) as stream:
            async for event in stream:
                yield event
    finally:
        capacity.release(ticket)


@app.post("/v1/audio/answers")
async def audio_answers(
    request: Request,
    user_id: Annotated[str, Depends(authenticate)],
    file: Annotated[UploadFile, File()],
    context_id: Annotated[str, Form(alias="contextId", max_length=128)],
    model: Annotated[str, Form(max_length=256)] = MODEL_ID,
    response_format: Annotated[str, Form(max_length=20)] = "json",
    prompt: Annotated[str, Form(max_length=4000)] = "",
):
    """Preserve installed clients' single POST with transcript and answer SSE."""
    service = require_answer_service()
    context = await require_context(user_id, context_id)
    if not file.size or file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "WAV must be nonempty and at most 15 MiB")
    audio = await file.read()
    await file.close()
    question_id = uuid4().hex
    try:
        response = await while_connected(
            app.state.asr_client.post(
                "/v1/audio/transcriptions",
                headers={"Authorization": request.headers["authorization"]},
                files={"file": ("speech.wav", audio, "audio/wav")},
                data={"model": model, "response_format": response_format, "prompt": prompt,
                      "question_id": question_id},
            ),
            request.receive, "http.disconnect",
        )
    except ClientGone as error:
        raise HTTPException(499, "客户端已断开") from error
    except httpx.RequestError as error:
        raise HTTPException(502, "语音转写服务连接失败") from error
    if not response.is_success:
        detail = "语音转写服务处理失败"
        if response.headers.get("content-type", "").startswith("application/json"):
            detail = response.json().get("detail", detail)
        raise HTTPException(response.status_code, detail)

    result = response.json()
    transcript = {"type": "transcript", "text": result["text"],
                  "elapsedMs": result["elapsed_ms"], "requestId": result["request_id"],
                  "queueMs": result["queue_ms"], "inferenceMs": result["inference_ms"]}
    ids = {"question_id": question_id, "answer_request_id": uuid4().hex, "request_id": result["request_id"]}
    return AnswerResponse(legacy_audio_events(service, context, transcript, app.state.capacity), ids)
