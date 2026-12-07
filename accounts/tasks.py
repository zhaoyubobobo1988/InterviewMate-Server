"""Business Celery app: replace the Phase 1 API background loops.

Every task creates its own asyncio loop and PostgreSQL pool inside the forked
Celery child.  The pools are intentionally tiny (max_size=2 per actual DB) and
are closed before the task returns; nothing is inherited across fork and no pool
or asyncio loop is reused between tasks.  Beat options are finite and PostgreSQL
task_locks are the second line of defense against duplicate/backlogged runs.
"""

from __future__ import annotations

import asyncio
import os
import socket
from uuid import uuid4

import django
from celery import Celery
from celery.schedules import schedule
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

django.setup()

from rag.batches import (acquire_task_lock, refresh_active_batches, release_task_lock)
from rag.broker import create_broker, dispatch_one
from rag.storage import KnowledgeStore

from .archive_cleanup import remove_next_object
from .archive_sink import audio_storage
from .knowledge import CampusKnowledge
from .knowledge_batches import expire_staged
from .store import AccountStore

BUSINESS_QUEUE = "interviewmate.business"
ARCHIVE_QUEUE = "interviewmate.archive"
BUSINESS_APP = "interviewmate_business"

app = Celery(BUSINESS_APP, broker=os.environ["RAG_BROKER_URL"])
app.conf.update(
    task_default_queue=BUSINESS_QUEUE,
    task_routes={
        "interviewmate.archive": {"queue": ARCHIVE_QUEUE},
        "interviewmate.archive_scan": {"queue": ARCHIVE_QUEUE},
        "interviewmate.archive_health": {"queue": ARCHIVE_QUEUE},
    },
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
    timezone="Asia/Shanghai",
    enable_utc=True,
    beat_schedule={
        "sweep-disconnected-interviews": {
            "task": "interviewmate.sweep_interviews",
            "schedule": schedule(run_every=1.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 5},
        },
        "dispatch-knowledge": {
            "task": "interviewmate.dispatch_knowledge",
            "schedule": schedule(run_every=1.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 5},
        },
        "cleanup-knowledge": {
            "task": "interviewmate.cleanup_knowledge",
            "schedule": schedule(run_every=5.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 30},
        },
        "cleanup-archive-objects": {
            "task": "interviewmate.cleanup_archive",
            "schedule": schedule(run_every=5.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 30},
        },
        "expire-staged-files": {
            "task": "interviewmate.expire_staged",
            "schedule": schedule(run_every=30.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 120},
        },
        "refresh-batches": {
            "task": "interviewmate.refresh_batches",
            "schedule": schedule(run_every=10.0),
            "options": {"queue": BUSINESS_QUEUE, "expires": 60},
        },
        "scan-archive-spool": {
            "task": "interviewmate.archive_scan",
            "schedule": schedule(run_every=10.0),
            "options": {"queue": ARCHIVE_QUEUE, "expires": 30},
        },
    },
)


def _runner(database_url, work):
    async def execute():
        async with AsyncConnectionPool(
            database_url, open=False, min_size=1, max_size=2,
            kwargs={"row_factory": dict_row, "connect_timeout": 5},
        ) as pool:
            await pool.wait()
            return await work(pool)
    return asyncio.run(execute())


def _leased(database_url, name, ttl, work, schema, lock_url=None):
    """Run work under a finite PG lease.

    Business tasks keep their work pool on the Business database.  Their only
    available, DDL-privileged lease table is in the RAG database, so they use a
    separate one-connection lock pool; a child never exceeds two connections to
    its actual work database and one to the lease database.
    """
    lock_url = lock_url or database_url
    owner = f"{socket.gethostname()}:{os.getpid()}:{uuid4()}"

    async def execute(pool):
        if lock_url == database_url:
            async with pool.connection() as db:
                async with db.transaction():
                    acquired = await acquire_task_lock(db, name, owner, ttl, schema)
                if not acquired:
                    return {"skipped": "lease_held"}
            try:
                return await work(pool)
            finally:
                async with pool.connection() as db:
                    async with db.transaction():
                        await release_task_lock(db, name, owner, schema)
        async with AsyncConnectionPool(
            lock_url, open=False, min_size=1, max_size=1,
            kwargs={"row_factory": dict_row, "connect_timeout": 5},
        ) as lock_pool:
            await lock_pool.wait()
            async with lock_pool.connection() as db:
                async with db.transaction():
                    acquired = await acquire_task_lock(db, name, owner, ttl, schema)
                if not acquired:
                    return {"skipped": "lease_held"}
            try:
                return await work(pool)
            finally:
                async with lock_pool.connection() as db:
                    async with db.transaction():
                        await release_task_lock(db, name, owner, schema)

    return _runner(database_url, execute)


def _business_url():
    return os.environ["IM_ACCOUNTS_DATABASE_URL"]


def _knowledge_url():
    return os.environ["RAG_DATABASE_URL"]


@app.task(name="interviewmate.sweep_interviews")
def sweep_interviews():
    async def work(pool):
        await AccountStore(pool).sweep_interviews()
        return {"status": "ok"}
    return _leased(_business_url(), "business:sweep_interviews", 30, work, "interviewmate_rag", _knowledge_url())


@app.task(name="interviewmate.dispatch_knowledge")
def dispatch_knowledge():
    async def work(pool):
        broker = create_broker()
        try:
            sent = await dispatch_one(KnowledgeStore.configured(pool), broker)
            return {"sent": bool(sent)}
        finally:
            broker.close()
    return _leased(_knowledge_url(), "knowledge:dispatch", 30, work, "interviewmate_rag")


@app.task(name="interviewmate.cleanup_knowledge")
def cleanup_knowledge():
    async def work(pool):
        knowledge = CampusKnowledge(pool)
        cleaned = retired = 0
        try:
            for _ in range(20):
                if not await knowledge.clean_one():
                    break
                cleaned += 1
            for _ in range(5):
                if not await knowledge.store.retire_superseded():
                    break
                retired += 1
            return {"cleaned": cleaned, "retired": retired}
        finally:
            knowledge.objects.client.close()
    return _leased(_knowledge_url(), "knowledge:cleanup", 120, work, "interviewmate_rag")


@app.task(name="interviewmate.cleanup_archive")
def cleanup_archive():
    async def work(pool):
        audio = audio_storage()
        if audio is None:
            return {"skipped": "archive_unconfigured"}
        try:
            removed = 0
            for _ in range(20):
                if not await remove_next_object(pool, audio):
                    break
                removed += 1
            return {"removed": removed}
        finally:
            audio[0].close()
    return _leased(_business_url(), "business:archive_cleanup", 120, work, "interviewmate_rag", _knowledge_url())


@app.task(name="interviewmate.expire_staged")
def expire_staged_task():
    async def work(pool):
        knowledge = CampusKnowledge(pool)
        try:
            return {"expired": await expire_staged(knowledge)}
        finally:
            knowledge.objects.client.close()
    return _leased(_knowledge_url(), "knowledge:expire_staged", 300, work, "interviewmate_rag")


@app.task(name="interviewmate.refresh_batches")
def refresh_batches():
    async def work(pool):
        return {"refreshed": await refresh_active_batches(pool)}
    return _leased(_knowledge_url(), "knowledge:refresh_batches", 60, work, "interviewmate_rag")
