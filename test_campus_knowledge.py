"""Transactions at the boundary between campus uploads, delivery, cancellation and publishing."""

import asyncio
import os
from uuid import uuid4

import pytest
from kombu.exceptions import OperationalError as BrokerError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rag.broker import dispatch_one
from rag.migrate import migrate
from rag.storage import DocumentConflict, DocumentMissing, DocumentQuotaExceeded, KnowledgeStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio", {"loop_factory": asyncio.SelectorEventLoop}


@pytest.fixture
async def store():
    database = os.getenv("RAG_CAMPUS_TEST_DATABASE_URL")
    if not database:
        pytest.skip("RAG_CAMPUS_TEST_DATABASE_URL must point to a separate disposable database with no workers")
    migrate(database)
    async with AsyncConnectionPool(database, min_size=1, max_size=4, open=False, kwargs={"row_factory": dict_row}) as pool:
        yield KnowledgeStore(pool, "campus-test:v1", 16)


async def register(store, user, doc, rev, *, replace=False, limit=1):
    return await store.register(user, "sample.md", "reference", "md", str(rev), doc, rev, replace,
                                local_upload=True, user_limit=limit)


async def test_quota_is_atomic_and_deletion_cancels_claim(store):
    user = uuid4().hex
    identities = [(user, uuid4(), uuid4()) for _ in range(2)]
    outcomes = await asyncio.gather(*(register(store, *ids) for ids in identities), return_exceptions=True)
    assert sum(isinstance(result, DocumentQuotaExceeded) for result in outcomes) == 1
    _, doc, rev = next(ids for ids, result in zip(identities, outcomes, strict=True) if isinstance(result, dict))
    assert await store.claim() is None
    with pytest.raises(DocumentConflict):
        await register(store, user, doc, uuid4(), replace=True)
    with pytest.raises(DocumentMissing):
        await store.delete_document("other", doc)
    jobs = await asyncio.gather(store.claim((user, doc, rev)), store.claim((user, doc, rev)))
    job, = (item for item in jobs if item)
    await store.delete_document(user, doc)
    assert not await store.renew(job) and not await store.claim((user, doc, rev))
    assert not await store.publish(job, [("title", "old")], [[0] * 2560])
    assert await store.library(user) == {"ready": False, "documents": []}
    async with store.pool.connection() as db:
        cleanup = await (await db.execute("SELECT delete_object FROM interviewmate_rag.file_cleanup WHERE revision_id=%s",
                                          (rev,))).fetchone()
        assert cleanup["delete_object"] is True


async def test_broker_failure_can_redeliver_without_duplicate_claim(store):
    user, doc, revision = uuid4().hex, uuid4(), uuid4()
    key = (user, doc, revision)
    await register(store, *key)

    class Broker:
        def __init__(self):
            self.sent = []

        def send_task(self, name, *, args, task_id, retry):
            if not self.sent:
                self.sent.append(None)
                raise BrokerError()
            self.sent.append((args, task_id))

    broker = Broker()
    with pytest.raises(BrokerError):
        await dispatch_one(store, broker)
    assert await dispatch_one(store, broker)
    assert broker.sent[-1] == (list(map(str, key)), str(revision))
    assert not await dispatch_one(store, broker)
    job = await store.claim(key)
    assert job and not await store.claim(key)
    await store.fail(job, "upstream_unavailable", retry=True)
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate_rag.knowledge_revisions SET available_at=now() WHERE revision_id=%s",
                         (revision,))
    assert await dispatch_one(store, broker)
    retried = await store.claim(key)
    assert retried["attempt"] == 2
    assert not await store.publish(job, [("s", "stale claim")], [[0] * 2560])
    await store.fail(retried, "invalid_document", retry=False)
    assert not await store.has_ready(user)
    await store.delete_document(user, doc)


async def test_latest_versions_gate_the_whole_library_and_replacement_reuses_quota(store):
    user, doc, first = uuid4().hex, uuid4(), uuid4()
    vector = [1] + [0] * 2559
    await register(store, user, doc, first)
    assert await store.publish(await store.claim((user, doc, first)), [("old", "old content")], [vector])
    assert (await store.library(user))["ready"] and await store.has_ready(user)
    replacement = uuid4()
    await register(store, user, doc, replacement, replace=True)
    assert not await store.has_ready(user)
    assert await store.publish(await store.claim((user, doc, replacement)), [("new", "new content")], [vector])
    assert (await store.nearest(user, vector))[0]["revision_id"] == replacement
    other, second = uuid4(), uuid4()
    await register(store, user, other, second, limit=2)
    assert not (await store.library(user))["ready"]
    await store.fail(await store.claim((user, other, second)), "invalid_document", retry=False)
    assert not await store.has_ready(user)
    await store.delete_document(user, other)
    assert await store.has_ready(user)
    await store.delete_document(user, doc)


async def test_cancelled_upload_waits_for_storage_before_cleanup(store, tmp_path, monkeypatch):
    import django
    from django.core.files.uploadedfile import SimpleUploadedFile

    monkeypatch.setenv("DJANGO_SETTINGS_MODULE", "accounts.settings")
    monkeypatch.setenv("IM_DJANGO_SECRET_KEY", "isolated-knowledge-test")
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_MAX_DOCUMENTS_PER_USER", "2")
    monkeypatch.setenv("RAG_EMBEDDING_REVISION", "test")
    django.setup()
    from accounts import knowledge

    started, finish = asyncio.Event(), asyncio.Event()

    class SlowObjectStore:
        async def put(self, key, data, content_type):
            started.set()
            await finish.wait()
            assert data.read() == b"sample"

    monkeypatch.setattr(knowledge, "ObjectStore", SlowObjectStore)
    monkeypatch.setattr(knowledge, "create_broker", object)
    catalog = knowledge.CampusKnowledge(store.pool)
    user = uuid4().hex
    task = asyncio.create_task(catalog.upload(user, SimpleUploadedFile("example.md", b"sample"), "reference", None))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not await store.documents(user)
    async with store.pool.connection() as db:
        receipt = await (await db.execute("""
            SELECT delete_object FROM interviewmate_rag.file_cleanup WHERE object_key LIKE %s
        """, (f"interviewmate-rag/{user}/%",))).fetchone()
        assert receipt["delete_object"]
    # Reject foreign replacements before writing another local or MinIO object.
    before = set(tmp_path.iterdir())
    with pytest.raises(DocumentMissing):
        await catalog.upload(user, SimpleUploadedFile("foreign.md", b"foreign"), "reference", str(uuid4()))
    assert set(tmp_path.iterdir()) == before
