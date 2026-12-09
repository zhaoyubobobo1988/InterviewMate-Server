"""Draft-scoped staged uploads and atomic multi-operation knowledge batches.

Business owns admission, the user-row mutex and the idempotency receipt.  The
knowledge database owns revisions, versions and async cleanup.  A submit bumps
the monotonic version exactly once; replaying the same idempotency key never
charges the daily quota twice.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import UUID, uuid4

from botocore.exceptions import BotoCoreError, ClientError
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, Field

from rag.batches import MAX_BATCHES, mark_operation, refresh_batch
from rag.storage import (CONTENT_TYPES, MAX_FILE_BYTES, DocumentConflict, DocumentMissing,
                         DocumentNameConflict, DocumentQuotaExceeded, DocumentStorageExceeded)

from .store import AccountError

MAX_OPERATIONS = 20
DAILY_LIMIT = 3


class BatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["add", "replace", "delete"]
    stage_id: UUID | None = None
    document_id: UUID | None = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft_id: UUID
    idempotency_key: UUID
    operations: list[BatchOperation] = Field(min_length=1, max_length=MAX_OPERATIONS)


class BatchFailure(AccountError):
    def __init__(self, code, status, message, **extra):
        super().__init__(code, status, message, extra)


def _failure(error, default_code="invalid_batch", default_status=422):
    if isinstance(error, BatchFailure):
        return error
    if isinstance(error, DocumentMissing):
        return BatchFailure("document_not_found", 404, "目标文档不存在")
    if isinstance(error, DocumentNameConflict):
        return BatchFailure("document_name_conflict", 409, "目标文件名与其他文档冲突")
    if isinstance(error, DocumentConflict):
        return BatchFailure("document_processing", 409, "目标文档仍在处理中")
    if isinstance(error, DocumentStorageExceeded):
        return BatchFailure("document_storage_quota_reached", 409, "最终文档总大小超过每人上限")
    if isinstance(error, DocumentQuotaExceeded):
        return BatchFailure("document_quota_reached", 409, "最终文档数量超过每人上限")
    if isinstance(error, (BotoCoreError, ClientError, OSError, OperationalError, PoolTimeout)):
        return BatchFailure("rag_storage_unavailable", 503, "知识库存储暂不可用")
    return BatchFailure(default_code, default_status, "批量提交无效")


def _canonical(request):
    return json.dumps({
        "draft_id": str(request.draft_id),
        "operations": [op.model_dump(mode="json", exclude_none=True) for op in request.operations],
    }, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _clean_name(name):
    filename = PurePosixPath((name or "").replace("\\", "/")).name
    return filename, Path(filename).suffix[1:].lower()


def _validate_shape(operations):
    seen_stage, seen_document = set(), set()
    for op in operations:
        if op.op == "add":
            if op.stage_id is None or op.document_id is not None:
                raise BatchFailure("invalid_batch_operation", 422, "add 必须且只能提供 stage_id")
            if op.stage_id in seen_stage:
                raise BatchFailure("duplicate_stage", 409, "同一暂存文件不能重复使用")
            seen_stage.add(op.stage_id)
        elif op.op == "replace":
            if op.stage_id is None or op.document_id is None:
                raise BatchFailure("invalid_batch_operation", 422, "replace 必须同时提供 stage_id 和 document_id")
            if op.stage_id in seen_stage:
                raise BatchFailure("duplicate_stage", 409, "同一暂存文件不能重复使用")
            if op.document_id in seen_document:
                raise BatchFailure("duplicate_document", 409, "同一批次不能重复操作同一文档")
            seen_stage.add(op.stage_id)
            seen_document.add(op.document_id)
        else:
            if op.document_id is None or op.stage_id is not None:
                raise BatchFailure("invalid_batch_operation", 422, "delete 必须且只能提供 document_id")
            if op.document_id in seen_document:
                raise BatchFailure("duplicate_document", 409, "同一批次不能重复操作同一文档")
            seen_document.add(op.document_id)


def limits(knowledge):
    return {
        "formats": sorted(CONTENT_TYPES),
        "max_file_bytes": MAX_FILE_BYTES,
        "max_documents": knowledge.user_limit,
        "max_total_bytes": knowledge.capacity_bytes,
        "max_staged_files": int(os.environ.get("RAG_MAX_STAGED_FILES_PER_USER", "5")),
        "max_staged_bytes": int(os.environ.get("RAG_MAX_STAGED_BYTES_PER_USER", str(20 * 1024 * 1024))),
        "max_operations": MAX_OPERATIONS,
        "daily_batches": DAILY_LIMIT,
        "max_retries": int(os.environ.get("RAG_MAX_MANUAL_RETRIES", "2")),
    }


async def _view(db, batch_id):
    batch = await (await db.execute("""
        SELECT batch_id,user_id,status,operation_count,submitted_day,created_at,completed_at,draft_id
        FROM interviewmate_rag.knowledge_batches WHERE batch_id=%s
    """, (batch_id,))).fetchone()
    if batch is None:
        return None
    operations = await (await db.execute("""
        SELECT operation_index,op,stage_id,document_id,revision_id,status,error_code
        FROM interviewmate_rag.knowledge_batch_operations
        WHERE batch_id=%s ORDER BY operation_index
    """, (batch_id,))).fetchall()
    version = await (await db.execute("""
        SELECT version FROM interviewmate_rag.knowledge_versions WHERE user_id=%s
    """, (batch["user_id"],))).fetchone() if "user_id" in batch else None
    return {
        "batch_id": str(batch["batch_id"]),
        "status": batch["status"],
        "operations": [{
            "operation_index": row["operation_index"],
            "op": row["op"],
            "stage_id": str(row["stage_id"]) if row["stage_id"] else None,
            "document_id": str(row["document_id"]) if row["document_id"] else None,
            "revision_id": str(row["revision_id"]) if row["revision_id"] else None,
            "status": row["status"],
            "error_code": row["error_code"],
        } for row in operations],
        "submitted_day": batch["submitted_day"].isoformat(),
        "created_at": batch["created_at"].isoformat(),
        "completed_at": batch["completed_at"].isoformat() if batch["completed_at"] else None,
        "knowledge_version": str(version["version"]) if version else None,
    }


async def stage_file(knowledge, user, upload, draft_id):
    filename, file_type = _clean_name(upload.name)
    if file_type not in CONTENT_TYPES or len(filename) > 255 or "\x00" in filename:
        raise BatchFailure("invalid_document_type", 400, "仅支持 pdf/docx/md，文件名不超过 255 字符")
    if not 0 < upload.size <= MAX_FILE_BYTES:
        raise BatchFailure("invalid_document_size", 413, "文件必须大于 0 且不超过 15 MiB")

    stage_id = uuid4()
    path = knowledge.directory / str(stage_id)
    object_key = f"interviewmate-rag/{user}/uploads/{stage_id}.{file_type}"
    ttl = int(os.environ.get("RAG_STAGE_TTL_SECONDS", "86400"))
    reserve_seconds = max(30, int(os.environ.get("RAG_STAGE_RESERVATION_SECONDS", "900")))
    max_files = int(os.environ.get("RAG_MAX_STAGED_FILES_PER_USER", "5"))
    max_bytes = int(os.environ.get("RAG_MAX_STAGED_BYTES_PER_USER", str(20 * 1024 * 1024)))

    def spool():
        with path.open("xb") as dest:
            for chunk in upload.chunks():
                dest.write(chunk)

    async def write():
        await asyncio.to_thread(spool)
        with path.open("rb") as content:
            await knowledge.objects.put(object_key, content, CONTENT_TYPES[file_type])

    async with knowledge.store.pool.connection() as db:
        async with db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_stage:' || %s))", (user,))
            staged = await (await db.execute("""
                SELECT count(*) AS files, coalesce(sum(size_bytes),0) AS bytes
                FROM interviewmate_rag.knowledge_staged_files
                WHERE user_id=%s AND consumed_at IS NULL AND expires_at > now()
            """, (user,))).fetchone()
            if staged["files"] >= max_files or staged["bytes"] + upload.size > max_bytes:
                raise BatchFailure("staged_quota_reached", 409, "暂存文件数量或总大小超过上限")
            await db.execute("""
                INSERT INTO interviewmate_rag.knowledge_staged_files
                    (stage_id,user_id,draft_id,filename,kind,file_type,object_key,size_bytes,
                     upload_state,expires_at)
                VALUES (%s,%s,%s,%s,'reference',%s,%s,%s,'pending',now() + make_interval(secs => %s))
            """, (stage_id, user, draft_id, filename, file_type, object_key, upload.size, reserve_seconds))
            await db.execute("""
                INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,available_at)
                VALUES (%s,%s,true, now() + make_interval(secs => %s))
            """, (stage_id, object_key, reserve_seconds + 300))
        writer = asyncio.create_task(write())
        try:
            await asyncio.shield(writer)
        except asyncio.CancelledError:
            with suppress(BaseException):
                await writer
            with suppress(BaseException):
                async with db.transaction():
                    await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (stage_id,))
                    await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at=now() WHERE revision_id=%s", (stage_id,))
            raise
        except Exception as error:
            with suppress(BaseException):
                await writer
            with suppress(BaseException):
                async with db.transaction():
                    await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (stage_id,))
                    await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at=now() WHERE revision_id=%s", (stage_id,))
            raise _failure(error, "rag_storage_unavailable", 503) from error
        try:
            async with db.transaction():
                receipt = await (await db.execute("""
                    SELECT 1 FROM interviewmate_rag.file_cleanup WHERE revision_id=%s FOR UPDATE
                """, (stage_id,))).fetchone()
                if receipt is None:
                    raise BatchFailure("upload_expired", 503, "暂存上传已过期")
                ready = await db.execute("""
                    UPDATE interviewmate_rag.knowledge_staged_files
                       SET upload_state='ready', expires_at=now() + make_interval(secs => %s)
                     WHERE stage_id=%s AND user_id=%s AND consumed_at IS NULL
                       AND upload_state='pending' AND expires_at > now()
                """, (ttl, stage_id, user))
                if ready.rowcount != 1:
                    raise BatchFailure("upload_expired", 503, "暂存上传已过期")
                await db.execute("""
                    UPDATE interviewmate_rag.file_cleanup
                    SET available_at = now() + make_interval(secs => %s) WHERE revision_id=%s
                """, (ttl + 300, stage_id))
        except asyncio.CancelledError:
            with suppress(BaseException):
                async with db.transaction():
                    await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (stage_id,))
                    await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at=now() WHERE revision_id=%s", (stage_id,))
            raise
        except Exception as error:
            with suppress(BaseException):
                async with db.transaction():
                    await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (stage_id,))
                    await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at=now() WHERE revision_id=%s", (stage_id,))
            raise _failure(error, "rag_storage_unavailable", 503) from error
    return {"stage_id": str(stage_id), "filename": filename, "draft_id": str(draft_id)}


async def discard_stage(knowledge, user, stage_id, draft_id):
    async with knowledge.store.pool.connection() as db:
        async with db.transaction():
            row = await (await db.execute("""
                SELECT object_key,draft_id FROM interviewmate_rag.knowledge_staged_files
                WHERE stage_id=%s AND user_id=%s AND consumed_at IS NULL FOR UPDATE
            """, (stage_id, user))).fetchone()
            if row is None or row["draft_id"] != draft_id:
                raise BatchFailure("staged_file_not_found", 404, "暂存文件不存在或已消费")
            await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (stage_id,))
            await db.execute("""
                INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,available_at)
                VALUES (%s,%s,true,now()) ON CONFLICT (revision_id) DO UPDATE
                SET delete_object=true, available_at=now()
            """, (stage_id, row["object_key"]))


async def discard_draft(knowledge, user, draft_id):
    """Exit-only cleanup: unsubmitted stages of this draft, never committed data."""
    async with knowledge.store.pool.connection() as db:
        async with db.transaction():
            rows = await (await db.execute("""
                SELECT stage_id,object_key FROM interviewmate_rag.knowledge_staged_files
                WHERE user_id=%s AND draft_id=%s AND consumed_at IS NULL
                ORDER BY created_at FOR UPDATE
            """, (user, draft_id))).fetchall()
            for row in rows:
                await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s", (row["stage_id"],))
                await db.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,available_at)
                    VALUES (%s,%s,true,now()) ON CONFLICT (revision_id) DO UPDATE
                    SET delete_object=true, available_at=now()
                """, (row["stage_id"], row["object_key"]))
            return {"discarded": len(rows), "draft_id": str(draft_id)}


async def submit_batch(knowledge, user, request):
    _validate_shape(request.operations)
    payload_sha = hashlib.sha256(_canonical(request).encode()).hexdigest()
    batch_id = uuid4()
    stage_ids = [op.stage_id for op in request.operations if op.stage_id is not None]
    consumed_spools = []

    async with knowledge.store.pool.connection() as db:
        try:
            async with db.transaction():
                await db.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_batch_admission'))")
                existing = await (await db.execute("""
                    SELECT batch_id,payload_sha256 FROM interviewmate_rag.knowledge_batches
                    WHERE user_id=%s AND idempotency_key=%s FOR UPDATE
                """, (user, request.idempotency_key))).fetchone()
                if existing:
                    if existing["payload_sha256"] != payload_sha:
                        raise BatchFailure("idempotency_conflict", 409, "同一幂等键对应不同载荷")
                    return await _view(db, existing["batch_id"])

                unfinished = await (await db.execute("""
                    SELECT 1 FROM interviewmate_rag.knowledge_batches
                    WHERE user_id=%s AND status IN ('queued','processing') FOR UPDATE
                """, (user,))).fetchone()
                if unfinished:
                    raise BatchFailure("batch_in_progress", 409, "每人同时只能有 1 个未完成批次")
                global_unfinished = await (await db.execute("""
                    SELECT count(*) AS n FROM interviewmate_rag.knowledge_batches
                    WHERE status IN ('queued','processing')
                """)).fetchone()
                if global_unfinished["n"] >= MAX_BATCHES:
                    raise BatchFailure("batch_capacity_full", 429, "全局未完成批次已达 400")

                day = (await (await db.execute("""
                    SELECT (now() AT TIME ZONE 'Asia/Shanghai')::date AS day
                """)).fetchone())["day"]
                await db.execute("""
                    INSERT INTO interviewmate_rag.knowledge_batch_daily_quota (user_id,quota_day,used)
                    VALUES (%s,%s,0) ON CONFLICT DO NOTHING
                """, (user, day))
                quota = await (await db.execute("""
                    SELECT used FROM interviewmate_rag.knowledge_batch_daily_quota
                    WHERE user_id=%s AND quota_day=%s FOR UPDATE
                """, (user, day))).fetchone()
                if quota["used"] >= DAILY_LIMIT:
                    raise BatchFailure("daily_batch_limit_reached", 429, "今天已完成 3 次知识库调整")

                docs = await (await db.execute("""
                    SELECT d.document_id,d.latest_revision_id,d.active_revision_id,
                           r.filename,r.size_bytes,r.index_status
                    FROM interviewmate_rag.knowledge_documents d
                    JOIN interviewmate_rag.knowledge_revisions r
                      ON (r.user_id,r.document_id,r.revision_id)=(d.user_id,d.document_id,d.latest_revision_id)
                    WHERE d.user_id=%s FOR UPDATE OF d
                """, (user,))).fetchall()
                docs_by_id = {row["document_id"]: row for row in docs}
                by_name = {row["filename"].casefold(): row for row in docs}

                stages = []
                if stage_ids:
                    stages = await (await db.execute("""
                        SELECT stage_id,filename,file_type,object_key,size_bytes
                        FROM interviewmate_rag.knowledge_staged_files
                        WHERE user_id=%s AND draft_id=%s AND stage_id = ANY(%s::uuid[])
                          AND consumed_at IS NULL AND upload_state='ready' AND expires_at > now()
                        FOR UPDATE
                    """, (user, request.draft_id, stage_ids))).fetchall()
                    if len(stages) != len(set(stage_ids)):
                        raise BatchFailure("staged_file_not_found", 409, "暂存文件不存在、已消费或不属于当前草稿")
                stages_by_id = {row["stage_id"]: row for row in stages}

                final = {row["document_id"]: {"filename": row["filename"], "size": row["size_bytes"] or 0}
                         for row in docs}
                generated = {}
                replacements = {}
                resolved_targets = set()
                for index, op in enumerate(request.operations):
                    if op.op == "delete":
                        if op.document_id not in docs_by_id:
                            raise BatchFailure("document_not_found", 404, "目标文档不存在")
                        if op.document_id in resolved_targets:
                            raise BatchFailure("duplicate_document", 409, "同一批次不能重复操作同一文档")
                        resolved_targets.add(op.document_id)
                        final.pop(op.document_id, None)
                        continue
                    stage = stages_by_id.get(op.stage_id)
                    if stage is None:
                        raise BatchFailure("staged_file_not_found", 409, "暂存文件不存在、已消费或不属于当前草稿")
                    if op.op == "replace":
                        if op.document_id not in docs_by_id:
                            raise BatchFailure("document_not_found", 404, "目标文档不存在")
                        document_id = op.document_id
                        replacements[index] = True
                    else:
                        existing = by_name.get(stage["filename"].casefold())
                        if existing is not None:
                            if existing["index_status"] in ("queued", "processing"):
                                raise BatchFailure("document_processing", 409, "同名文档仍在处理中")
                            document_id = existing["document_id"]
                            replacements[index] = True
                        else:
                            document_id = uuid4()
                            generated[index] = document_id
                            replacements[index] = False
                    if document_id in resolved_targets:
                        raise BatchFailure("duplicate_document", 409, "同一批次不能重复操作同一文档")
                    resolved_targets.add(document_id)
                    if docs_by_id.get(document_id, {}).get("index_status") in ("queued", "processing"):
                        raise BatchFailure("document_processing", 409, "目标文档仍在处理中")
                    generated[index] = document_id
                    final[document_id] = {"filename": stage["filename"], "size": stage["size_bytes"]}
                if len(final) > knowledge.user_limit:
                    raise BatchFailure("document_quota_reached", 409, "最终文档数量超过每人上限")
                if sum(item["size"] for item in final.values()) > knowledge.capacity_bytes:
                    raise BatchFailure("document_storage_quota_reached", 409, "最终文档总大小超过每人上限")
                names = {}
                for doc_id, item in final.items():
                    name = item["filename"].casefold()
                    if name in names and names[name] != doc_id:
                        raise BatchFailure("document_name_conflict", 409, "目标文件名与其他文档冲突")
                    names[name] = doc_id

                await db.execute("""
                    INSERT INTO interviewmate_rag.knowledge_batches
                        (batch_id,user_id,draft_id,idempotency_key,payload_sha256,status,operation_count,submitted_day)
                    VALUES (%s,%s,%s,%s,%s,'queued',%s,%s)
                """, (batch_id, user, request.draft_id, request.idempotency_key, payload_sha,
                      len(request.operations), day))
                for index, op in enumerate(request.operations):
                    await db.execute("""
                        INSERT INTO interviewmate_rag.knowledge_batch_operations
                            (batch_id,operation_index,op,stage_id,document_id,status)
                        VALUES (%s,%s,%s,%s,%s,'pending')
                    """, (batch_id, index, op.op, op.stage_id, generated.get(index, op.document_id)))
                await db.execute("""
                    UPDATE interviewmate_rag.knowledge_batch_daily_quota
                    SET used=used+1 WHERE user_id=%s AND quota_day=%s
                """, (user, day))

                for index, op in enumerate(request.operations):
                    if op.op == "delete":
                        await knowledge.store.delete_document(user, op.document_id, connection=db)
                        await mark_operation(db, batch_id, index, "deleted", finished=True)
                        continue
                    stage = stages_by_id[op.stage_id]
                    revision_id = uuid4()
                    document_id = generated.get(index, op.document_id)
                    await knowledge.store.register(
                        user, stage["filename"], "reference", stage["file_type"], stage["object_key"],
                        document_id, revision_id, bool(replacements[index]), local_upload=True,
                        user_limit=knowledge.user_limit, connection=db, size_bytes=stage["size_bytes"],
                        capacity_bytes=knowledge.capacity_bytes, match_filename=False,
                        batch_id=batch_id, batch_operation_index=index,
                    )
                    await db.execute("DELETE FROM interviewmate_rag.file_cleanup WHERE revision_id=%s",
                                     (stage["stage_id"],))
                    await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s",
                                     (stage["stage_id"],))
                    await db.execute("""
                        INSERT INTO interviewmate_rag.file_cleanup
                            (revision_id,object_key,delete_object,available_at)
                        VALUES (%s,%s,false,now())
                    """, (stage["stage_id"], stage["object_key"]))
                    await mark_operation(db, batch_id, index, "queued", revision_id=revision_id)
                    consumed_spools.append(knowledge.directory / str(stage["stage_id"]))

                version = await knowledge.store.bump_version(db, user)
                await refresh_batch(db, batch_id)
                view = await _view(db, batch_id)
                view["knowledge_version"] = str(version)
            for path in consumed_spools:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            return view
        except AccountError:
            raise
        except (DocumentMissing, DocumentConflict, DocumentQuotaExceeded,
                OperationalError, PoolTimeout) as error:
            raise _failure(error) from error


async def expire_staged(knowledge, limit=100):
    async with knowledge.store.pool.connection() as db:
        async with db.transaction():
            rows = await (await db.execute("""
                SELECT stage_id,object_key FROM interviewmate_rag.knowledge_staged_files
                WHERE consumed_at IS NULL AND expires_at <= now()
                ORDER BY expires_at LIMIT %s FOR UPDATE SKIP LOCKED
            """, (limit,))).fetchall()
            for row in rows:
                await db.execute("DELETE FROM interviewmate_rag.knowledge_staged_files WHERE stage_id=%s",
                                 (row["stage_id"],))
                await db.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,available_at)
                    VALUES (%s,%s,true,now()) ON CONFLICT (revision_id) DO UPDATE
                    SET delete_object=true, available_at=now()
                """, (row["stage_id"], row["object_key"]))
            return len(rows)


async def get_batch(knowledge, user, batch_id):
    async with knowledge.store.pool.connection() as db:
        row = await (await db.execute("""
            SELECT 1 FROM interviewmate_rag.knowledge_batches WHERE batch_id=%s AND user_id=%s
        """, (batch_id, user))).fetchone()
        if row is None:
            raise BatchFailure("batch_not_found", 404, "批次不存在")
        return await _view(db, batch_id)


async def get_batch_by_key(knowledge, user, idempotency_key):
    async with knowledge.store.pool.connection() as db:
        row = await (await db.execute("""
            SELECT batch_id FROM interviewmate_rag.knowledge_batches
            WHERE user_id=%s AND idempotency_key=%s
        """, (user, idempotency_key))).fetchone()
        if row is None:
            raise BatchFailure("batch_not_found", 404, "批次不存在")
        return await _view(db, row["batch_id"])


async def list_batches(knowledge, user):
    async with knowledge.store.pool.connection() as db:
        active = await (await db.execute("""
            SELECT batch_id,status,operation_count,submitted_day,created_at,completed_at
            FROM interviewmate_rag.knowledge_batches
            WHERE user_id=%s AND status IN ('queued','processing')
            ORDER BY created_at DESC
        """, (user,))).fetchall()
        history = await (await db.execute("""
            SELECT batch_id,status,operation_count,submitted_day,created_at,completed_at
            FROM interviewmate_rag.knowledge_batches
            WHERE user_id=%s AND status NOT IN ('queued','processing')
            ORDER BY created_at DESC LIMIT 20
        """, (user,))).fetchall()
        quota = await (await db.execute("""
            SELECT used FROM interviewmate_rag.knowledge_batch_daily_quota
            WHERE user_id=%s AND quota_day=(now() AT TIME ZONE 'Asia/Shanghai')::date
        """, (user,))).fetchone()
        used = quota["used"] if quota else 0
        batches = [{
            "batch_id": str(row["batch_id"]),
            "status": row["status"],
            "operation_count": row["operation_count"],
            "submitted_day": row["submitted_day"].isoformat(),
            "created_at": row["created_at"].isoformat(),
            "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
        } for row in list(active) + list(history)]
        return {"batches": batches, "remaining_today": max(0, DAILY_LIMIT - used)}
