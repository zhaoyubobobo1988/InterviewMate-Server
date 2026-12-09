"""Login-scoped knowledge library: draft staging, batch writes, active download."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid5

from botocore.exceptions import BotoCoreError, ClientError
from django.http import HttpResponse, JsonResponse
from pydantic import BaseModel, ConfigDict

from rag.scheduler import QueueFull
from rag.source_assets import asset_prefix, remove_directory
from rag.storage import MAX_FILE_BYTES, DocumentConflict, DocumentMissing, KnowledgeStore, ObjectStore
from .archive_cleanup import delete_audio_object
from .knowledge_batches import (BatchRequest, discard_draft, discard_stage, get_batch,
                                get_batch_by_key, limits, list_batches, stage_file, submit_batch)
from .store import AccountError, session_for
from .views import api, payload, token

logger = logging.getLogger(__name__)


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision_id: UUID


class CampusKnowledge:
    def __init__(self, pool):
        self.store = KnowledgeStore.configured(pool)
        self.objects = ObjectStore()
        self.directory = Path(os.environ["RAG_UPLOAD_DIR"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.user_limit = int(os.environ["RAG_MAX_DOCUMENTS_PER_USER"])
        self.capacity_bytes = int(os.getenv("RAG_MAX_TOTAL_BYTES_PER_USER", self.user_limit * MAX_FILE_BYTES))
        if min(self.user_limit, self.capacity_bytes) < 1:
            raise ValueError("Knowledge library limits must be positive")

    async def clean_one(self):
        async with self.store.pool.connection() as db:
            row = await (await db.execute("""
                SELECT revision_id, object_key, delete_object, asset_prefix FROM interviewmate_rag.file_cleanup
                WHERE available_at <= now() ORDER BY available_at LIMIT 1 FOR UPDATE SKIP LOCKED
            """)).fetchone()
            if row is None:
                return False
            revision = row["revision_id"]
            spool = self.directory / str(revision)
            try:
                # A failed revision can be retried manually after its original spool has gone.
                state = None
                if not row["delete_object"]:
                    state = await (await db.execute("""
                        SELECT user_id,document_id,revision_id,index_status,evidence_manifest
                        FROM interviewmate_rag.knowledge_revisions
                        WHERE revision_id=%s AND object_key=%s
                        FOR SHARE SKIP LOCKED
                    """, (revision, row["object_key"]))).fetchone()
                    if state is None and await (await db.execute("""
                        SELECT 1 FROM interviewmate_rag.knowledge_revisions WHERE revision_id=%s AND object_key=%s
                    """, (revision, row["object_key"]))).fetchone():
                        await db.execute("""
                            UPDATE interviewmate_rag.file_cleanup SET available_at=now()+interval '1 second'
                            WHERE revision_id=%s
                        """, (revision,))
                        return True
                retain_checkpoint = state is not None and state["index_status"] != "ready"
                prefix = row["asset_prefix"] or (asset_prefix(state) if state else None)
                if prefix and not retain_checkpoint:
                    manifest = (state or {}).get("evidence_manifest") or {}
                    retained = {a["object_key"] for a in manifest.get("assets", []) if "object_key" in a}
                    await asyncio.to_thread(self.remove_unused_assets, prefix, retained)
                if row["delete_object"]:
                    await asyncio.to_thread(delete_audio_object, self.objects.client, self.objects.bucket, row["object_key"])
                await asyncio.to_thread(spool.unlink, missing_ok=True)
                if not retain_checkpoint:
                    for suffix in (".evidence", ".parsing"):
                        await asyncio.to_thread(remove_directory, spool.with_suffix(suffix))
            except (BotoCoreError, ClientError, OSError) as error:
                logger.warning("Document cleanup deferred for %s (%s)", revision, type(error).__name__)
                await db.execute("""
                    UPDATE interviewmate_rag.file_cleanup SET available_at = now() + interval '10 seconds'
                    WHERE revision_id = %s
                """, (revision,))
            else:
                await db.execute("DELETE FROM interviewmate_rag.file_cleanup WHERE revision_id = %s", (revision,))
            return True

    def remove_unused_assets(self, prefix, retained):
        client, bucket = self.objects.client, self.objects.bucket
        pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for page in pages:
            for item in page.get("Contents", []):
                if item["Key"] not in retained:
                    delete_audio_object(client, bucket, item["Key"])


async def authorized(request, accounts):
    user = str(await accounts.authorize_login(token(request)))
    knowledge = request.scope["app"].state.knowledge
    if knowledge is None:
        raise AccountError("rag_unavailable", 503)
    return user, knowledge


@asynccontextmanager
async def user_write_lock(request, accounts, *, allow_during_interview=False):
    """Serialize active knowledge writes with login/interview on the same users row.

    The caller's business transaction owns the row lock until the knowledge
    database transaction has committed.  Reads and the exit-only draft discard
    are allowed during an interview; every other write is fail-closed.
    """
    async with accounts.pool.connection() as db:
        login = await session_for(db, token(request), lock_user=True)
        if not allow_during_interview:
            running = await (await db.execute("""
                SELECT 1 FROM interviewmate.interview_sessions
                WHERE user_id=%s AND ended_at IS NULL LIMIT 1
            """, (login["user_id"],))).fetchone()
            if running is not None:
                raise AccountError("interview_in_progress", 409,
                                   "面试进行中不能修改知识库；请结束后再提交")
        try:
            yield login
            await db.commit()
        except BaseException:
            await db.rollback()
            raise


def _draft_scope(login, draft_id):
    """The same client UUID on another login cannot target this session's files."""
    return uuid5(login["login_session_id"], str(draft_id))


async def interview_active(accounts, user):
    async with accounts.pool.connection() as db:
        row = await (await db.execute("""
            SELECT 1 FROM interviewmate.interview_sessions
            WHERE user_id=%s AND ended_at IS NULL LIMIT 1
        """, (user,))).fetchone()
    return row is not None


def _library_response(view, batch_view, active, knowledge):
    return {
        "documents": view["documents"],
        "ready": view["ready"],
        "knowledge_version": view["knowledge_version"],
        "blocked_reason": view["blocked_reason"],
        "interview_active": active,
        "used_bytes": view["used_bytes"],
        "remaining_today": batch_view["remaining_today"],
        "limits": limits(knowledge),
    }


@api("GET")
async def documents(request, accounts):
    user, knowledge = await authorized(request, accounts)
    view = await knowledge.store.library(user)
    batch_view = await list_batches(knowledge, user)
    active = await interview_active(accounts, user)
    return JsonResponse(_library_response(view, batch_view, active, knowledge))


@api("POST")
async def activate(request, accounts):
    user, knowledge = await authorized(request, accounts)
    view = await knowledge.store.library(user)
    if not view["ready"]:
        raise AccountError("knowledge_not_ready", 409, "知识库尚未就绪",
                           {"blocked_reason": view["blocked_reason"],
                            "knowledge_version": view["knowledge_version"]})
    return JsonResponse({"knowledge_version": view["knowledge_version"], "ready": True})


@api("GET")
async def download(request, accounts, document_id):
    user, knowledge = await authorized(request, accounts)
    row = await knowledge.store.active_object(user, document_id)
    if row is None:
        raise AccountError("document_not_found", 404, "文档不存在或没有可用版本")
    try:
        content = await knowledge.objects.get(row["object_key"])
    except (ClientError, BotoCoreError) as error:
        raise AccountError("original_unavailable", 503, "原件暂时无法下载，请稍后重试") from error
    active_filename = row["active_filename"]
    response = HttpResponse(content, content_type=_content_type(row["active_file_type"]))
    response["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(active_filename, safe="")
    response["Content-Length"] = str(len(content))
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


def _content_type(file_type):
    return {"pdf": "application/pdf",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "md": "text/markdown"}.get(file_type, "application/octet-stream")


@api("POST")
async def retry(request, accounts, document_id):
    details = payload(request, RevisionRequest)
    async with user_write_lock(request, accounts) as login:
        user = str(login["user_id"])
        knowledge = request.scope["app"].state.knowledge
        if knowledge is None:
            raise AccountError("rag_unavailable", 503)
        try:
            row = await knowledge.store.retry_document(user, document_id, details.revision_id)
        except DocumentMissing as error:
            raise AccountError("document_not_found", 404) from error
        except QueueFull as error:
            raise AccountError("rag_document_queue_full", 429, "有其他批次在处理或任务名额不足，请稍后再试") from error
        except DocumentConflict as error:
            raise AccountError("revision_not_retryable", 409,
                               "只有失败且未撤回、且未超过重试次数的当前版本可以重试") from error
    return JsonResponse({"document_id": str(document_id), "revision_id": str(row["revision_id"]),
                         "stage": row["stage"], "retry_count": row["retry_count"]}, status=202)


@api("POST")
async def cancel(request, accounts, document_id):
    details = payload(request, RevisionRequest)
    async with user_write_lock(request, accounts) as login:
        user = str(login["user_id"])
        knowledge = request.scope["app"].state.knowledge
        if knowledge is None:
            raise AccountError("rag_unavailable", 503)
        try:
            result = await knowledge.store.cancel_document(user, document_id, details.revision_id)
        except DocumentMissing as error:
            raise AccountError("document_not_found", 404) from error
        except DocumentConflict as error:
            raise AccountError("revision_not_cancellable", 409,
                               "只有失败且未撤回的当前版本可以撤销") from error
    return JsonResponse(result)


@api("POST")
async def staged(request, accounts):
    if request.content_type != "multipart/form-data":
        raise AccountError("multipart_required", 415)
    async with user_write_lock(request, accounts) as login:
        user = str(login["user_id"])
        knowledge = request.scope["app"].state.knowledge
        if knowledge is None:
            raise AccountError("rag_unavailable", 503)
        raw = await asyncio.to_thread(lambda: (request.FILES.get("file"), request.POST.get("draft_id")))
        upload, draft = raw
        if upload is None:
            raise AccountError("file_required", 422)
        try:
            draft_id = UUID(str(draft))
        except (TypeError, ValueError) as error:
            raise AccountError("invalid_draft_id", 422) from error
        stage = await stage_file(knowledge, user, upload, _draft_scope(login, draft_id))
        return JsonResponse({**stage, "draft_id": str(draft_id)}, status=201)


@api("DELETE")
async def discard(request, accounts, stage_id):
    raw = request.GET.get("draft_id")
    try:
        draft_id = UUID(str(raw))
    except (TypeError, ValueError) as error:
        raise AccountError("invalid_draft_id", 422) from error
    async with user_write_lock(request, accounts) as login:
        user = str(login["user_id"])
        knowledge = request.scope["app"].state.knowledge
        if knowledge is None:
            raise AccountError("rag_unavailable", 503)
        await discard_stage(knowledge, user, stage_id, _draft_scope(login, draft_id))
    return HttpResponse(status=204)


@api("POST")
async def draft_discard(request, accounts, draft_id):
    # Exit cleanup is deliberately limited to this user's unsubmitted draft and
    # is the only write allowed while an interview is running.
    async with user_write_lock(request, accounts, allow_during_interview=True) as login:
        user = str(login["user_id"])
        knowledge = request.scope["app"].state.knowledge
        if knowledge is None:
            raise AccountError("rag_unavailable", 503)
        result = await discard_draft(knowledge, user, _draft_scope(login, draft_id))
    return JsonResponse({**result, "draft_id": str(draft_id)})


@api("GET", "POST")
async def batch_collection(request, accounts):
    user, knowledge = await authorized(request, accounts)
    if request.method == "GET":
        return JsonResponse(await list_batches(knowledge, user))
    details = payload(request, BatchRequest)
    async with user_write_lock(request, accounts) as login:
        if str(login["user_id"]) != user:
            raise AccountError("invalid_session", 401)
        details.draft_id = _draft_scope(login, details.draft_id)
        result = await submit_batch(knowledge, user, details)
    return JsonResponse(result, status=202)


@api("GET")
async def batch_by_key(request, accounts, idempotency_key):
    user, knowledge = await authorized(request, accounts)
    return JsonResponse(await get_batch_by_key(knowledge, user, idempotency_key))


@api("GET")
async def batch_status(request, accounts, batch_id):
    user, knowledge = await authorized(request, accounts)
    return JsonResponse(await get_batch(knowledge, user, batch_id))
