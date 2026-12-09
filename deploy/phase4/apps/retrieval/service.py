"""Private RAG API: one scheduler shared by all Answer workers."""

import hmac
import logging
import os
from rag.access import unavailable_reason
from contextlib import asynccontextmanager, contextmanager
from pathlib import PurePosixPath
from time import perf_counter
from typing import Annotated
from uuid import UUID, uuid4

import httpx
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from psycopg import Error as DatabaseError
from psycopg_pool import PoolTimeout

from api_common import ClientGone, while_connected
from phase4_metrics import event as phase4_event, inc, observe
from phase4_runtime_observers import observe_event_loop, watch_pg_pool

from .models import DocumentBatch, DocumentKind, ModelUnavailable, PoolingModels, RagQuery, TOP_CANDIDATES
from .scheduler import QueueFull, RagScheduler
from .storage import CONTENT_TYPES, DocumentConflict, DocumentMissing, KnowledgeStore, MAX_FILE_BYTES, ObjectStore, record_query_timings
from . import lexical

logger = logging.getLogger(__name__)


async def authorize(request: Request, authorization: Annotated[str, Header()] = ""):
    if not hmac.compare_digest(authorization.encode(), request.app.state.authorization):
        raise HTTPException(401, "Invalid internal RAG credential")


async def tenant(user: Annotated[str, Header(
    alias="X-InterviewMate-User", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
)]):
    if user == "legacy":
        raise HTTPException(403, {"code": "personal_key_required", "message": "个人知识库需要独立访问密钥"})
    return user


InternalTenant = Annotated[str, Depends(tenant)]


@contextmanager
def record_stage_failure(stage, subsystem):
    try:
        yield
    except Exception as exc:
        if isinstance(exc, PoolTimeout):
            result = "database_pool_timeout"
        elif isinstance(exc, (TimeoutError, httpx.TimeoutException)) or isinstance(
                exc.__cause__, (TimeoutError, httpx.TimeoutException)):
            result = "timeout"
        elif isinstance(exc, (ModelUnavailable, DatabaseError, httpx.HTTPError)):
            result = subsystem + "_failure"
        else:
            result = "unexpected"
        inc("rag_stage_failure_total", {"stage": stage, "result": result})
        raise


class RagRuntime:
    def __init__(self, store, models, scheduler, min_score: float, hybrid: bool = False):
        if not 0 < min_score <= 1:
            raise ValueError("RAG_MIN_SCORE must be in (0, 1]")
        self.store = store
        self.models = models
        self.scheduler = scheduler
        self.min_score = min_score
        self.hybrid = hybrid

    async def retrieve(self, user, query):
        started = perf_counter()
        timings = {}
        sources = []
        before = perf_counter()
        async with self.scheduler.checking_readiness():
            with record_stage_failure("readiness", "database"):
                blocked = await unavailable_reason(self.store, user, query.knowledge_version)
        timings["check_ready"] = (perf_counter() - before) * 1000
        detail = "index_not_ready"
        if blocked is None:
            detail = "no_candidates"
            async with self.scheduler.retrieve() as wait:
                timings["rag_queue"] = wait
                async with self.scheduler.embed(realtime=True) as wait:
                    timings["embedding_queue"] = wait
                    before = perf_counter()
                    with record_stage_failure("embedding", "embedding"):
                        embedding = (await self.models.embed([query.question], query=True))[0]
                    timings["embedding_request"] = (perf_counter() - before) * 1000
                with record_query_timings(timings):
                    before = perf_counter()
                    with record_stage_failure("pgvector", "database"):
                        rows = await self.store.nearest(user, embedding)
                    timings["pgvector"] = (perf_counter() - before) * 1000
                    if self.hybrid:
                        before = perf_counter()
                        with record_stage_failure("lexical", "database"):
                            lexical_rows = await self.store.lexical_candidates(user, query.question)
                        timings["lexical"] = (perf_counter() - before) * 1000
                if self.hybrid:
                    before = perf_counter()
                    rows = lexical.rrf_fuse([rows, lexical_rows], TOP_CANDIDATES)
                    timings["fusion"] = (perf_counter() - before) * 1000
                if rows:
                    detail = "reranker_no_trusted_evidence"
                    async with self.scheduler.rerank() as wait:
                        timings["reranker_queue"] = wait
                        observe("rag_rerank_input_pairs", len(rows), {"service": "retrieval"})
                        before = perf_counter()
                        with record_stage_failure("reranker", "reranker"):
                            sources = await self.models.rerank(query.question, rows, self.min_score)
                        timings["reranker_request"] = (perf_counter() - before) * 1000
                if sources:
                    before = perf_counter()
                    with record_stage_failure("version_check", "database"):
                        blocked = await unavailable_reason(self.store, user, query.knowledge_version,
                                                           source_revisions=[s.revision_id for s in sources])
                    timings["source_version_check"] = (perf_counter() - before) * 1000
                    if not blocked:
                        detail = "grounded"
                    else:
                        detail = "revision_changed"
                        sources = []
        timings["total"] = (perf_counter() - started) * 1000
        reason = "grounded" if sources else (blocked or "no_evidence")
        mode = "hybrid" if self.hybrid else "vector"
        inc("rag_requests_total", {"service": "retrieval", "reason": reason, "mode": mode,
                                   "hit": "1" if sources else "0"})
        for key, value in timings.items():
            if key == "total":
                observe("rag_total_seconds", float(value) / 1000.0,
                        {"service": "retrieval", "mode": mode, "reason": reason})
            else:
                observe(f"rag_{key}_seconds", float(value) / 1000.0, {"service": "retrieval"})
        inc("rag_outcome_detail_total", {"service": "retrieval", "result": detail})
        observe("rag_sources_count", len(sources), {"service": "retrieval"})
        phase4_event("rag_retrieve", service="retrieval", mode=mode, result=reason,
                     request_id=getattr(query, "request_id", None),
                     duration_ms=round(timings["total"]), rag_ms=round(timings.get("total", 0)),
                     queue_ms=round(timings.get("rag_queue", 0)))
        return {
            "request_id": query.request_id, "sources": sources, "timings_ms": timings,
            "mode": mode, "reason": reason,
        }

    async def embed_documents(self, texts):
        started = perf_counter()
        async with self.scheduler.embed(realtime=False) as wait:
            observe("rag_embed_documents_queue_seconds", wait / 1000.0, {"service": "retrieval"})
            result = {"embeddings": await self.models.embed(texts), "model_version": self.store.model_version}
        observe("rag_embed_documents_seconds", perf_counter() - started, {"service": "retrieval"})
        return result


@asynccontextmanager
async def lifespan(application: FastAPI):
    token = os.environ["RAG_INTERNAL_TOKEN"]
    if not token:
        raise ValueError("RAG_INTERNAL_TOKEN must not be empty")
    application.state.authorization = f"Bearer {token}".encode()
    store = KnowledgeStore.from_env(default_max_size=16)
    watch_pg_pool(store.pool, "retrieval_knowledge81", asynchronous=True)
    application.state.objects = None if os.environ.get("RAG_READ_ONLY") == "1" else ObjectStore()
    scheduler = RagScheduler(
        capacity=int(os.environ.get("RAG_REALTIME_CAPACITY", "1600")),
        pipelines=int(os.environ.get("RAG_PIPELINES", "64")),
        embedding=int(os.environ.get("RAG_EMBEDDING_CONCURRENCY", "32")),
        reranking=int(os.environ.get("RAG_RERANK_CONCURRENCY", "32")),
    )
    async with observe_event_loop("retrieval"), store.pool, httpx.AsyncClient(
        timeout=httpx.Timeout(90, connect=3),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        trust_env=False,
    ) as clients:
        await store.pool.wait()
        models = PoolingModels(clients, os.environ["RAG_EMBEDDING_URL"], os.environ["RAG_RERANKER_URL"])
        hybrid = os.environ.get("RAG_HYBRID", "0") == "1"
        application.state.rag = RagRuntime(store, models, scheduler, float(os.environ.get("RAG_MIN_SCORE", "0.6")),
                                           hybrid=hybrid)
        logger.info("RAG retrieval mode: %s", "hybrid" if hybrid else "vector")
        yield


app = FastAPI(title="InterviewMate RAG", lifespan=lifespan, dependencies=[Depends(authorize)])


def _route_label(path):
    for prefix in ("/internal/health", "/internal/retrieve", "/internal/embed-documents",
                   "/internal/knowledge"):
        if path.startswith(prefix):
            return prefix
    return "other"


_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}


def _method(value):
    value = str(value or "").upper()
    return value if value in _METHODS else "other"


@app.middleware("http")
async def phase4_http(request: Request, call_next):
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = _route_label(request.url.path)
        method = _method(request.method)
        inc("http_requests_total", {"service": "retrieval", "route": route,
                                    "method": method, "status": str(status)})
        observe("http_request_headers_seconds", perf_counter() - started,
                {"service": "retrieval", "route": route, "method": _method(request.method)})


@app.get("/internal/health")
async def health(request: Request):
    return {"ready": True, "scheduler": request.app.state.rag.scheduler.stats()}


@app.get("/internal/knowledge/documents")
async def list_documents(request: Request, user: InternalTenant):
    return {"documents": await request.app.state.rag.store.documents(user)}


@app.post("/internal/knowledge/documents", status_code=202)
async def upload_document(
    request: Request, user: InternalTenant, file: Annotated[UploadFile, File()],
    kind: Annotated[DocumentKind, Form()] = "reference",
    document_id: Annotated[UUID | None, Form()] = None,
):
    if request.app.state.objects is None:
        await file.close()
        raise HTTPException(405, {"code": "documents_managed_by_django"}, headers={"Allow": "GET"})
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    file_type = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    try:
        if not filename or len(filename) > 255 or "\x00" in filename or file_type not in CONTENT_TYPES:
            raise HTTPException(400, {"code": "invalid_document_type", "message": "仅支持 PDF、DOCX 和 Markdown 文件"})
        data = await file.read(MAX_FILE_BYTES + 1)
        if not 0 < len(data) <= MAX_FILE_BYTES:
            raise HTTPException(413, {"code": "invalid_document_size", "message": "文件须非空且不超过 15 MiB"})
    finally:
        await file.close()
    replacing = document_id is not None
    document_id = document_id or uuid4()
    revision_id = uuid4()
    key = f"interviewmate-rag/{user}/{document_id}/{revision_id}.{file_type}"
    objects = request.app.state.objects
    try:
        await objects.put(key, data, CONTENT_TYPES[file_type])
        try:
            return await request.app.state.rag.store.register(
                user, filename, kind, file_type, key, document_id, revision_id, replacing,
            )
        except (DocumentMissing, DocumentConflict, QueueFull) as error:
            try:
                await objects.delete(key)
            except (BotoCoreError, ClientError):
                logger.warning("Could not clean up refused upload %s", revision_id)
            if isinstance(error, DocumentMissing):
                raise HTTPException(404, {"code": "document_not_found", "message": "找不到该文档"}) from error
            if isinstance(error, DocumentConflict):
                raise HTTPException(409, {"code": "document_processing", "message": "文档已有待处理版本"}) from error
            raise HTTPException(503, {"code": "rag_document_queue_full", "message": "文档队列已满"}) from error
    except (BotoCoreError, ClientError, DatabaseError, PoolTimeout) as error:
        logger.warning("Knowledge upload failed for revision %s: %s", revision_id, type(error).__name__)
        raise HTTPException(503, {"code": "rag_storage_unavailable", "message": "资料存储暂不可用"}) from error


async def run_connected(request, operation):
    try:
        return await while_connected(operation, request.receive, "http.disconnect")
    except ClientGone as error:
        raise HTTPException(499, "Client disconnected") from error
    except QueueFull as error:
        raise HTTPException(503, {"code": "rag_queue_full", "message": "实时知识库队列已满"},
                            headers={"Retry-After": "1"}) from error
    except ModelUnavailable as error:
        raise HTTPException(503, {"code": "rag_model_unavailable", "message": "检索模型暂不可用"}) from error
    except (DatabaseError, PoolTimeout) as error:
        raise HTTPException(503, {"code": "rag_storage_unavailable", "message": "检索存储暂不可用"}) from error


@app.post("/internal/retrieve")
async def retrieve(request: Request, query: RagQuery, user: InternalTenant):
    return await run_connected(request, request.app.state.rag.retrieve(user, query))


@app.post("/internal/embed-documents")
async def embed_documents(request: Request, batch: DocumentBatch):
    return await run_connected(request, request.app.state.rag.embed_documents(batch.texts))
