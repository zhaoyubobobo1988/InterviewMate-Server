"""Authenticated Answer API. Running streams never use the ASR event loop."""

import asyncio
import json
import logging
import os
from collections import deque
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from time import perf_counter
from typing import Annotated, AsyncIterator
from uuid import uuid4

import anyio
import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect

from accounts.archive_capture import begin_capture
from answers import (
    AnswerContext, AnswerService, CampusAnswerRequest, UpstreamError, build_messages,
)
from api_common import (
    InterviewAuthorization, authenticate, authenticate_interview,
    configure_account_auth, configure_auth,
)
from phase4_metrics import event as phase4_event, gauge, inc, live_gauge, observe
from phase4_runtime_observers import observe_event_loop, watch_pg_pool
from rag_gateway import RagGateway, RagOverloaded

logger = logging.getLogger("uvicorn.error")
BATCH_SECONDS = 0.03
BATCH_CHARS = 256
MAX_BUFFERED_CHARS = 4096

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
ARCHIVE_FINISH_SECONDS = 2.0


async def finish_archive(archive, error):
    """Let one local atomic publish finish before SSE cancellation escapes.

    The shield only covers the bounded local spool write; the original
    cancellation then propagates from the surrounding ASGI call.
    """
    with anyio.CancelScope(shield=True):
        with anyio.fail_after(ARCHIVE_FINISH_SECONDS):
            return await archive.finish(error)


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
        self._emit()

    def _emit(self):
        labels = {"service": "answer"}
        live_gauge("answer_active", self.active, labels, mode="sum")
        live_gauge("answer_waiting", len(self.waiting), labels, mode="sum")
        live_gauge("answer_max_active", self.max_active, labels, mode="sum")
        live_gauge("answer_max_waiting", self.max_waiting, labels, mode="sum")

    def reserve(self) -> asyncio.Future[None]:
        ticket = asyncio.get_running_loop().create_future()
        if self.active < self.max_active:
            self.active += 1
            ticket.set_result(None)
        elif len(self.waiting) < self.max_waiting:
            self.waiting.append(ticket)
        else:
            inc("answer_capacity_rejected_total", {"service": "answer", "reason": "queue_full"})
            raise HTTPException(
                503, {"code": "answer_overloaded", "message": "回答队列已满，请稍后提交"},
                headers={"Retry-After": "1"},
            )
        self._emit()
        return ticket

    def release(self, ticket: asyncio.Future[None]) -> None:
        if not ticket.done():
            self.waiting.remove(ticket)
        elif self.waiting:
            self.waiting.popleft().set_result(None)
        else:
            self.active -= 1
        self._emit()


async def answer_events(service, context, question, ticket, deadline, knowledge=None, trace_timings=False, archive=None, mode="normal"):
    queued_at = perf_counter()
    try:
        yield {"type": "queued", "question": question}
        try:
            await asyncio.wait_for(asyncio.shield(ticket), timeout=deadline - asyncio.get_running_loop().time())
        finally:
            waited = perf_counter() - queued_at
            observe("answer_queue_seconds", waited, {"service": "answer", "mode": mode})
            if archive is not None:
                archive.event["metrics"]["queue_ms"] = round(waited * 1000)
    except TimeoutError:
        inc("answer_queue_timeout_total", {"service": "answer", "mode": mode})
        yield {"type": "error", "code": "answer_queue_timeout", "message": "等待回答超时，请稍后提交"}
        return
    yield {"type": "start", "question": question, "model": service.model, "styleName": context.style_name}
    if knowledge is None:
        knowledge = {"enabled": False, "strict": False, "sources": []}
    yield {"type": "knowledge", **knowledge}
    messages = build_messages(context, question, knowledge)
    upstream = service.iter_deltas(messages, on_usage=archive.record_usage) if archive is not None else service.iter_deltas(messages)
    batches = coalesce(upstream)
    upstream_started = perf_counter()
    first_body_seen = False
    try:
        async for delta in batches:
            event = {"type": "delta", "delta": delta}
            if delta.strip() and not first_body_seen:
                first_body_seen = True
                observe("answer_upstream_first_seconds", perf_counter() - upstream_started, {"service": "answer", "mode": mode})
            if trace_timings and delta.strip():
                event["upstreamFirstMs"] = (perf_counter() - upstream_started) * 1000
                trace_timings = False
            yield event
    except UpstreamError as error:
        inc("answer_upstream_errors_total", {"service": "answer", "mode": mode, "code": error.code})
        yield {"type": "error", "code": error.code, "message": error.message}
        return
    finally:
        observe("answer_generation_seconds", perf_counter() - upstream_started, {"service": "answer", "mode": mode})
        if archive is not None:
            archive.event["generation_ms"] = round((perf_counter() - upstream_started) * 1000)
        with anyio.CancelScope(shield=True):
            try:
                await batches.aclose()
            finally:
                await upstream.aclose()
    yield {"type": "done"}


async def rag_answer_events(service, context, question, gateway, request_id, capacity, trace_timings=False, archive=None, question_id=None, knowledge_version=None):
    yield {"type": "queued", "question": question, "stage": "rag"}
    rag_started = perf_counter()
    sources, reason, timings = [], "index_unavailable", {}
    if gateway is not None and context.user_id != "legacy":
        retrieving = asyncio.create_task(gateway.retrieve(context.user_id, question, request_id, knowledge_version))
        try:
            expires = asyncio.get_running_loop().time() + float(os.environ.get("RAG_RETRIEVAL_TIMEOUT_SECONDS", "15"))
            while not retrieving.done():
                remaining = expires - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError
                if not (await asyncio.wait((retrieving,), timeout=min(10, remaining)))[0] and remaining > 10:
                    yield None
            sources, reason, timings = retrieving.result()
        except RagOverloaded:
            reason = "rag_queue_full"
        except TimeoutError:
            reason = "rag_timeout"
        finally:
            retrieving.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(retrieving, return_exceptions=True)

    inc("rag_client_total", {"service": "answer", "reason": reason, "hit": "1" if sources else "0"})
    if "total" in timings:
        observe("rag_client_retrieval_seconds", float(timings["total"]) / 1000.0,
                {"service": "answer", "reason": reason})
    if archive is not None:
        metrics = archive.event["metrics"]
        metrics.update(rag_hit=bool(sources), rag_fallback=not sources, rag_recall_count=len(sources))
        if reason in {"grounded", "no_evidence", "knowledge_changed", "knowledge_not_ready", "index_unavailable", "rag_unavailable", "rag_queue_full", "rag_timeout"}:
            metrics["rag_reason"] = reason
        for source, key in (("total", "rag_retrieval_ms"), ("reranker_request", "rag_rerank_ms"),
                            ("rag_queue", "rag_queue_ms")):
            if source in timings:
                metrics[key] = timings[source]

    knowledge = {"enabled": True, "strict": False, "sources": sources, "mode": "server",
                 "reason": reason, "timingsMs": timings}
    # Retrieval has completed above; only now is an Answer execution slot borrowed.
    inc("answer_rag_before_slot_total", {"service": "answer", "result": reason})
    observe("answer_rag_before_slot_seconds", perf_counter() - rag_started,
            {"service": "answer", "result": reason})
    phase4_event("answer_rag_before_slot", service="answer", mode="rag",
                 question_id=question_id, request_id=request_id, rag_reason=reason, slot="not_reserved")
    try:
        ticket = capacity.reserve()
        inc("answer_slot_acquired_total", {"service": "answer", "mode": "rag"})
    except HTTPException as error:
        yield {"type": "error", **error.detail}
        return
    deadline = asyncio.get_running_loop().time() + capacity.wait_seconds
    try:
        async with aclosing(answer_events(service, context, question, ticket, deadline, knowledge, trace_timings, archive, mode="rag")) as events:
            async for event in events:
                yield event
    finally:
        capacity.release(ticket)


async def interview_answer_events(events, request):
    grant = InterviewAuthorization(request, authenticate_interview)
    async with aclosing(events):
        while True:
            try:
                event = await grant.wait(anext(events))
                if not grant.body_started and event and event["type"] == "delta" and event["delta"].strip():
                    await grant.refresh(first_body=True)
            except StopAsyncIteration:
                return
            except HTTPException as error:
                detail = error.detail if isinstance(error.detail, dict) else {"message": error.detail}
                message = "本场时长用完" if detail.get("code") == "balance_exhausted" else "本场面试已结束"
                yield {"type": "error", "message": message, **detail}
                return
            yield event


class AnswerResponse(StreamingResponse):
    def __init__(self, events, ids, capacity=None, ticket=None, archive=None, mode="normal", started_at=None):
        self.capacity = capacity
        self.ticket = ticket
        self.events = events
        self.archive = archive
        self.ids = ids
        self.mode = mode
        self.started_at = started_at if started_at is not None else perf_counter()
        self.first_body_seen = False
        self.terminal = None
        inc("answer_sse_started_total", {"service": "answer", "mode": self.mode})

        def finish_terminal(result, code=""):
            if self.terminal is not None:
                return
            self.terminal = result
            labels = {"service": "answer", "mode": self.mode, "result": result}
            if code:
                labels["code"] = code
            inc("answer_sse_terminal_total", labels)
            phase4_event("answer_terminal", service="answer", mode=self.mode, result=result,
                         code=code, question_id=ids.get("question_id"),
                         request_id=ids.get("answer_request_id"))

        self._finish_terminal = finish_terminal

        async def body():
            async for event in events:
                if event is None:
                    yield ": keep-alive\n\n"
                else:
                    kind = event.get("type")
                    if kind == "delta" and str(event.get("delta", "")).strip() and not self.first_body_seen:
                        self.first_body_seen = True
                        elapsed = perf_counter() - self.started_at
                        observe("answer_first_body_seconds", elapsed, {"service": "answer", "mode": self.mode})
                        phase4_event("answer_first_body", service="answer", mode=self.mode,
                                     first_body_ms=round(elapsed * 1000), question_id=ids.get("question_id"),
                                     request_id=ids.get("answer_request_id"))
                    elif kind == "error":
                        finish_terminal("error", _safe_code(event.get("code")))
                    elif kind == "done":
                        if event.get("skipped"):
                            finish_terminal("skipped")
                        elif self.first_body_seen:
                            finish_terminal("success")
                        else:
                            finish_terminal("no_body", "empty_body")
                    yield "data: " + json.dumps({**event, **ids}, ensure_ascii=False, separators=(",", ":")) + "\n\n"
                    if archive is not None:
                        archive.observe_answer(event)

        super().__init__(body(), media_type="text/event-stream",
                         headers={**SSE_HEADERS, "X-Request-ID": ids["answer_request_id"]})

    async def __call__(self, scope, receive, send):
        failure = None
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            raise
        except Exception as error:
            failure = error
            raise
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.body_iterator.aclose()
                    await self.events.aclose()
            finally:
                if self.ticket is not None:
                    self.capacity.release(self.ticket)
                if self.terminal is None:
                    self._finish_terminal("interrupted", "client_or_server_disconnect")
                observe("answer_total_seconds", perf_counter() - self.started_at,
                        {"service": "answer", "mode": self.mode, "result": self.terminal or "unknown"})
                if self.archive is not None:
                    archive_started = perf_counter()
                    await finish_archive(self.archive, failure)
                    elapsed = perf_counter() - archive_started
                    observe("answer_archive_handoff_seconds", elapsed, {"service": "answer"})
                    phase4_event("answer_archive_handoff", service="answer", mode=self.mode,
                                 archive_ms=round(elapsed * 1000),
                                 question_id=self.ids.get("question_id"),
                                 request_id=self.ids.get("answer_request_id"))


@asynccontextmanager
async def lifespan(application):
    configure_auth(application)
    application.state.capacity = AnswerCapacity(
        max_active=int(os.environ.get("ANSWER_MAX_ACTIVE", "50")),
        max_waiting=int(os.environ.get("ANSWER_MAX_WAITING", "75")),
        wait_seconds=float(os.environ.get("ANSWER_QUEUE_TIMEOUT_SECONDS", "30")),
    )
    application.state.answers = AnswerService.from_env()
    async with AsyncExitStack() as stack:
        await configure_account_auth(application, stack)
        accounts = getattr(application.state, "accounts", None)
        if accounts is not None:
            watch_pg_pool(accounts.pool, "answer_accounts85", asynchronous=True)
        await stack.enter_async_context(observe_event_loop("answer"))
        rag_url = os.environ.get("RAG_INTERNAL_URL")
        if accounts is None:
            raise RuntimeError("The campus Answer worker requires account authentication")
        application.state.rag = None
        if rag_url:
            token = os.environ["RAG_INTERNAL_TOKEN"]
            if not token:
                raise ValueError("RAG_INTERNAL_TOKEN must not be empty")
            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url=rag_url, timeout=httpx.Timeout(30, connect=3, read=None, pool=5),
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8), trust_env=False,
            ))
            application.state.rag = RagGateway(client, token)
        await application.state.answers.start()
        try:
            yield
        finally:
            await application.state.answers.close()


app = FastAPI(title="InterviewMate Answer API", lifespan=lifespan)


_SAFE_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}
_SAFE_CODES = {"balance_exhausted", "interview_ended", "upstream_error", "rag_unavailable",
               "rag_queue_full", "rag_timeout", "queue_full", "timeout", "cancelled",
               "client_disconnect", "server_error", "empty_body", "ai_unavailable",
               "invalid_request", "unauthorized", "not_found", "rate_limited"}


def _safe_method(value):
    method = str(value or "").upper()
    return method if method in _SAFE_METHODS else "other"


def _safe_code(value):
    code = str(value or "upstream_error").split(":", 1)[0]
    return code if code in _SAFE_CODES else "other"


def _route_label(scope, request):
    route = scope.get("route")
    route_path = getattr(route, "path", None)
    if route_path:
        for prefix in ("/v1/answers", "/health"):
            if route_path.startswith(prefix):
                return prefix
        return "other"
    path = request.url.path
    for prefix in ("/v1/answers", "/health"):
        if path.startswith(prefix):
            return prefix
    return "other"


@app.middleware("http")
async def phase4_http(request: Request, call_next):
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = _route_label(request.scope, request)
        method = _safe_method(request.method)
        labels = {"service": "answer", "route": route, "method": method, "status": str(status)}
        inc("http_requests_total", labels)
        observe("http_request_headers_seconds", perf_counter() - started,
                {"service": "answer", "route": route, "method": method})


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


@app.post("/v1/answers")
@app.post("/v1/answers/stream")
async def answers(
    request: Request, payload: CampusAnswerRequest,
    user_id: Annotated[str, Depends(authenticate_interview)],
):
    started_at = perf_counter()
    capacity = app.state.capacity
    server_knowledge = payload.knowledge_mode == "server"
    ids = {"question_id": payload.question_id or uuid4().hex, "answer_request_id": uuid4().hex}
    if payload.request_id is not None:
        ids["request_id"] = payload.request_id
    archive = begin_capture(
        request, user_id, "answer", ids["question_id"], ids["answer_request_id"],
        question=payload.question, model=app.state.answers.model, client_request_id=payload.request_id,
        style=payload.settings.styleName,
        metrics={"rag_requested": server_knowledge},
    )
    ticket = None
    try:
        service = require_answer_service()
        if not server_knowledge:
            ticket = capacity.reserve()
            deadline = asyncio.get_running_loop().time() + capacity.wait_seconds
        context = AnswerContext(
            context_id=None, user_id=user_id, system_prompt=payload.settings.systemPrompt,
            style_name=payload.settings.styleName,
        )
        if archive is not None:
            archive.event["style"] = context.style_name
        answer_mode = "rag" if server_knowledge else "normal"
        if server_knowledge:
            events = rag_answer_events(service, context, payload.question, app.state.rag,
                                       ids["answer_request_id"], capacity, payload.trace_timings, archive,
                                       question_id=ids["question_id"], knowledge_version=payload.knowledge_version)
        else:
            events = answer_events(service, context, payload.question, ticket, deadline,
                                   trace_timings=payload.trace_timings, archive=archive, mode=answer_mode)
        if hasattr(request.state, "interview_deadline"):
            events = interview_answer_events(events, request)
        inc("answer_requests_total", {"service": "answer", "mode": answer_mode,
                                      "knowledge": "server" if server_knowledge else "off"})
        phase4_event("answer_request", service="answer", mode=answer_mode,
                     question_id=ids.get("question_id"), request_id=ids.get("answer_request_id"))
        return AnswerResponse(events, ids, capacity, ticket, archive, mode=answer_mode, started_at=started_at)
    except BaseException as error:
        if ticket is not None:
            capacity.release(ticket)
        if archive is not None:
            await finish_archive(archive, error)
        raise
