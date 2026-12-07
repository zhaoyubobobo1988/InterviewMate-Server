"""Celery transport for campus documents. PostgreSQL owns job state."""

import asyncio
import os

from celery import Celery

from .storage import MAX_ATTEMPTS
from .batches import mark_operation

QUEUE = "interviewmate.knowledge"
BUSINESS_QUEUE = "interviewmate.business"
INDEX_TASK = "interviewmate.index_document"


def create_broker():
    app = Celery("interviewmate_indexer", broker=os.environ["RAG_BROKER_URL"])
    app.conf.update(
        task_default_queue=QUEUE,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        task_ignore_result=True,
        task_serializer="json",
        accept_content=["json"],
        broker_connection_timeout=3,
        broker_connection_retry_on_startup=True,
        broker_connection_max_retries=100,
        task_publish_retry=True,
        task_publish_retry_policy={"max_retries": 20, "interval_start": 0, "interval_step": 1, "interval_max": 5},
    )
    return app


async def dispatch_one(store, broker):
    async with store.pool.connection() as db:
        row = await (await db.execute("""
            SELECT user_id, document_id, revision_id, index_status, attempt, object_key,
                   batch_id, batch_operation_index
            FROM interviewmate_rag.knowledge_revisions WHERE local_upload AND
             ((index_status = 'queued' AND (broker_sent_at IS NULL OR broker_sent_at < now() - interval '3 minutes')
                AND available_at <= now())
               OR (index_status = 'processing' AND lease_until <= now()))
            ORDER BY available_at, created_at LIMIT 1 FOR UPDATE SKIP LOCKED
        """)).fetchone()
        if row is None:
            return False
        key = (row["user_id"], row["document_id"], row["revision_id"])
        if row["index_status"] == "processing" and row["attempt"] >= MAX_ATTEMPTS:
            await db.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                SET index_status = 'failed', error_code = 'worker_interrupted', lease_until = NULL, claim_token = NULL
                WHERE (user_id, document_id, revision_id) = (%s, %s, %s)
            """, key)
            await db.execute("""
                INSERT INTO interviewmate_rag.processing_errors
                    (user_id,document_id,revision_id,attempt,error_code,will_retry)
                VALUES (%s,%s,%s,%s,'worker_interrupted',false)
            """, (*key, row["attempt"]))
            await db.execute("""
                INSERT INTO interviewmate_rag.file_cleanup (revision_id, object_key, delete_object)
                VALUES (%s, %s, false) ON CONFLICT DO NOTHING
            """, (row["revision_id"], row["object_key"]))
            if row.get("batch_id") is not None:
                await mark_operation(db, row["batch_id"], row["batch_operation_index"], "failed",
                                     error_code="worker_interrupted", finished=True)
            return True
        # A duplicate delivery after a crash is harmless: only the PG claim holder can publish.
        await asyncio.to_thread(broker.send_task, INDEX_TASK, args=list(map(str, key)),
                                task_id=str(key[2]), retry=False)
        await db.execute("""
            UPDATE interviewmate_rag.knowledge_revisions SET index_status = 'queued', broker_sent_at = now(),
                claim_token = NULL, lease_until = NULL
            WHERE (user_id, document_id, revision_id) = (%s, %s, %s)
        """, key)
        return True
