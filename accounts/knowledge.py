"""Login-scoped document management and delivery of committed indexing jobs."""

import asyncio
import logging
import os
from pathlib import Path, PurePosixPath
from uuid import UUID, uuid4

from botocore.exceptions import BotoCoreError, ClientError
from django.http import HttpResponse, JsonResponse
from kombu.exceptions import OperationalError as BrokerError
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from rag.broker import create_broker, dispatch_one
from rag.scheduler import QueueFull
from rag.storage import (CONTENT_TYPES, MAX_FILE_BYTES, DocumentConflict, DocumentMissing,
                         DocumentQuotaExceeded, KnowledgeStore, ObjectStore)
from .archive_cleanup import delete_audio_object
from .store import AccountError
from .views import api, token

logger = logging.getLogger(__name__)


class CampusKnowledge:
    def __init__(self, pool):
        self.store = KnowledgeStore.configured(pool)
        self.objects = ObjectStore()
        self.broker = create_broker()
        self.directory = Path(os.environ["RAG_UPLOAD_DIR"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.user_limit = int(os.environ["RAG_MAX_DOCUMENTS_PER_USER"])
        if self.user_limit < 1:
            raise ValueError("RAG_MAX_DOCUMENTS_PER_USER must be positive")
        self.changed = asyncio.Event()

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
        object_key = f"interviewmate-rag/{user}/{document_id}/{revision}.{file_type}"

        def spool():
            with path.open("xb") as dest:
                for chunk in upload.chunks():
                    dest.write(chunk)

        async def store_original():
            await asyncio.to_thread(spool)
            with path.open("rb") as content:
                await self.objects.put(object_key, content, CONTENT_TYPES[file_type])

        async with self.store.pool.connection() as db:
            await self.store.check_admission(db, user, document_id, bool(target), self.user_limit)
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
                                                connection=db)
                await db.execute("DELETE FROM interviewmate_rag.file_cleanup WHERE revision_id = %s", (revision,))
        self.changed.set()
        return row

    async def clean_one(self):
        async with self.store.pool.connection() as db:
            row = await (await db.execute("""
                SELECT revision_id, object_key, delete_object FROM interviewmate_rag.file_cleanup
                WHERE available_at <= now() ORDER BY available_at LIMIT 1 FOR UPDATE SKIP LOCKED
            """)).fetchone()
            if row is None:
                return False
            revision = row["revision_id"]
            try:
                if row["delete_object"]:
                    await asyncio.to_thread(delete_audio_object, self.objects.client, self.objects.bucket, row["object_key"])
                await asyncio.to_thread((self.directory / str(revision)).unlink, missing_ok=True)
            except (BotoCoreError, ClientError, OSError) as error:
                logger.warning("Document cleanup deferred for %s (%s)", revision, type(error).__name__)
                await db.execute("""
                    UPDATE interviewmate_rag.file_cleanup SET available_at = now() + interval '10 seconds'
                    WHERE revision_id = %s
                """, (revision,))
            else:
                await db.execute("DELETE FROM interviewmate_rag.file_cleanup WHERE revision_id = %s", (revision,))
            return True

    async def deliver(self):
        while True:
            self.changed.clear()
            try:
                cleaned = await self.clean_one()
                sent = await dispatch_one(self.store, self.broker)
                if cleaned or sent:
                    continue
            except (BrokerError, OperationalError, PoolTimeout) as error:
                logger.warning("Document dispatcher deferred (%s)", type(error).__name__)
            try:
                await asyncio.wait_for(self.changed.wait(), timeout=1)
            except TimeoutError:
                pass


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
    if request.content_type != "multipart/form-data":
        raise AccountError("multipart_required", 415)
    upload, kind, target = await asyncio.to_thread(
        lambda: (request.FILES.get("file"), request.POST.get("kind", "reference"), request.POST.get("document_id"))
    )
    if upload is None:
        raise AccountError("file_required", 422)
    try:
        row = await knowledge.upload(user, upload, kind, target)
    except DocumentMissing as error:
        raise AccountError("document_not_found", 404) from error
    except DocumentConflict as error:
        raise AccountError("document_processing", 409) from error
    except DocumentQuotaExceeded as error:
        raise AccountError("document_quota_reached", 409) from error
    except QueueFull as error:
        raise AccountError("rag_document_queue_full", 503) from error
    except (BotoCoreError, ClientError, OSError, OperationalError, PoolTimeout) as error:
        logger.warning("Document upload unavailable (%s)", type(error).__name__)
        raise AccountError("rag_storage_unavailable", 503) from error
    return JsonResponse(row, status=202)


@api("DELETE")
async def delete(request, accounts, document_id):
    user, knowledge = await authorized(request, accounts)
    try:
        await knowledge.store.delete_document(user, document_id)
    except DocumentMissing as error:
        raise AccountError("document_not_found", 404) from error
    knowledge.changed.set()
    return HttpResponse(status=204)
