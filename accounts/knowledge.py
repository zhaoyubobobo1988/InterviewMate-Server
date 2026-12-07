"""Login-scoped document management and delivery of committed indexing jobs."""

import asyncio
import logging
import os
from pathlib import Path, PurePosixPath
from uuid import UUID, uuid4

from botocore.exceptions import BotoCoreError, ClientError
from django.http import HttpResponse, JsonResponse

from rag.source_assets import asset_prefix, remove_directory
from rag.storage import (CONTENT_TYPES, MAX_FILE_BYTES, DocumentConflict, DocumentMissing, DocumentNameConflict,
                         DocumentQuotaExceeded, DocumentStorageExceeded, KnowledgeStore, ObjectStore)
from .archive_cleanup import delete_audio_object
from .store import AccountError
from .knowledge_batches import (BatchRequest, discard_stage, get_batch, list_batches,
                                stage_file, submit_batch)
from .views import api, payload, token

logger = logging.getLogger(__name__)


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

    async def upload(self, user, upload, kind, target):
        filename = PurePosixPath(upload.name.replace("\\", "/")).name
        file_type = Path(filename).suffix[1:].lower()
        if file_type not in CONTENT_TYPES or len(filename) > 255 or "\x00" in filename:
            raise AccountError("invalid_document_type", 400)
        if not 0 < upload.size <= MAX_FILE_BYTES:
            raise AccountError("invalid_document_size", 413)
        if kind not in {"reference", "experience"}:
            raise AccountError("invalid_document_kind", 422)
        try:
            document_id = UUID(target) if target else uuid4()
        except ValueError as error:
            raise AccountError("invalid_document_id", 422) from error
        revision = uuid4()
        path = self.directory / str(revision)
        object_key = f"interviewmate-rag/{user}/uploads/{revision}.{file_type}"

        def spool():
            with path.open("xb") as dest:
                for chunk in upload.chunks():
                    dest.write(chunk)

        async def store_original():
            await asyncio.to_thread(spool)
            with path.open("rb") as content:
                await self.objects.put(object_key, content, CONTENT_TYPES[file_type])

        async with self.store.pool.connection() as db:
            if target:
                await self.store.check_admission(db, user, document_id, True, self.user_limit)
            # Keep a durable cleanup intent if the uploader exits before PG publishes the revision.
            await db.execute("""
                INSERT INTO interviewmate_rag.file_cleanup (revision_id, object_key, delete_object, available_at)
                VALUES (%s, %s, true, now() + interval '1 minute')
            """, (revision, object_key))
            await db.commit()
            async with db.transaction():
                receipt = await (await db.execute("""
                    SELECT 1 FROM interviewmate_rag.file_cleanup WHERE revision_id = %s FOR UPDATE
                """, (revision,))).fetchone()
                if receipt is None:
                    raise AccountError("upload_expired", 503)
                # A disconnect must not release the cleanup lock while the S3 thread is still writing.
                writer = asyncio.create_task(store_original())
                try:
                    await asyncio.shield(writer)
                except asyncio.CancelledError:
                    await writer
                    raise
                row = await self.store.register(user, filename, kind, file_type, object_key, document_id,
                                                revision, bool(target), local_upload=True, user_limit=self.user_limit,
                                                connection=db, size_bytes=upload.size, capacity_bytes=self.capacity_bytes,
                                                match_filename=True)
                await db.execute("DELETE FROM interviewmate_rag.file_cleanup WHERE revision_id = %s", (revision,))
        return row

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
                    # Publication takes the revision lock before inserting its cleanup receipt.
                    # Never consume a previous failed attempt's receipt while publication owns that lock.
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


@api("GET", "POST")
async def documents(request, accounts):
    user, knowledge = await authorized(request, accounts)
    if request.method == "GET":
        return JsonResponse(await knowledge.store.library(user))
    raise AccountError(
        "batch_required", 409,
        "逐文件写入/重试/删除已关闭；请先 POST /v1/knowledge/staged-files，再 POST /v1/knowledge/batches",
        {"batch_endpoint": "/v1/knowledge/batches", "staged_endpoint": "/v1/knowledge/staged-files"},
    )


@api("POST")
async def retry(request, accounts, document_id):
    await authorized(request, accounts)
    raise AccountError(
        "batch_required", 409,
        "重试不能绕过批次准入；请用 replace 操作提交新批次",
        {"batch_endpoint": "/v1/knowledge/batches"},
    )


@api("DELETE")
async def delete(request, accounts, document_id):
    await authorized(request, accounts)
    raise AccountError(
        "batch_required", 409,
        "删除不能绕过批次准入；请用 delete 操作提交新批次",
        {"batch_endpoint": "/v1/knowledge/batches"},
    )


@api("POST")
async def staged(request, accounts):
    user, knowledge = await authorized(request, accounts)
    if request.content_type != "multipart/form-data":
        raise AccountError("multipart_required", 415)
    upload, kind = await asyncio.to_thread(
        lambda: (request.FILES.get("file"), request.POST.get("kind", "reference"))
    )
    if upload is None:
        raise AccountError("file_required", 422)
    return JsonResponse(await stage_file(knowledge, user, upload, kind), status=201)


@api("DELETE")
async def discard(request, accounts, stage_id):
    user, knowledge = await authorized(request, accounts)
    await discard_stage(knowledge, user, stage_id)
    return HttpResponse(status=204)


@api("GET", "POST")
async def batch_collection(request, accounts):
    user, knowledge = await authorized(request, accounts)
    if request.method == "GET":
        return JsonResponse(await list_batches(knowledge, user))
    details = payload(request, BatchRequest)
    result = await submit_batch(knowledge, user, details)
    return JsonResponse(result, status=202)


@api("GET")
async def batch_status(request, accounts, batch_id):
    user, knowledge = await authorized(request, accounts)
    return JsonResponse(await get_batch(knowledge, user, batch_id))
