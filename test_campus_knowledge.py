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
from rag.storage import (DocumentConflict, DocumentMissing, DocumentNameConflict, DocumentQuotaExceeded,
                         DocumentStorageExceeded, KnowledgeStore)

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


async def test_active_versions_gate_the_whole_library_and_replacement_reuses_quota(store):
    user, doc, first = uuid4().hex, uuid4(), uuid4()
    vector = [1] + [0] * 2559
    await register(store, user, doc, first)
    assert await store.publish(await store.claim((user, doc, first)), [("old", "old content")], [vector])
    assert (await store.library(user))["ready"] and await store.has_ready(user)
    replacement = uuid4()
    await register(store, user, doc, replacement, replace=True)
    assert await store.has_ready(user, source_revisions=[first])
    assert not await store.has_ready(user, source_revisions=[replacement])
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


async def test_personal_replacement_quota_retry_and_evidence_lifetime(store):
    owner, stranger = uuid4().hex, uuid4().hex
    vector = [1.0] + [0.0] * 2559

    async def upload(filename, size, target=None):
        revision = uuid4()
        return await store.register(owner, filename, "reference", "md", str(revision), target or uuid4(),
                                    revision, bool(target), local_upload=True, user_limit=2,
                                    size_bytes=size, capacity_bytes=20, match_filename=True)

    first = await upload("Plan.md", 11)
    doc, rev = first["document_id"], first["revision_id"]
    with pytest.raises(DocumentConflict):
        await upload("plan.md", 12)
    await store.publish(await store.claim((owner, doc, rev)), [("title", "first")], [vector])
    assert await store.has_ready(owner, source_revisions=[rev])
    assert not await store.has_ready(stranger, source_revisions=[rev])
    replacement = await upload("PLAN.md", 15)
    assert replacement["document_id"] == doc and replacement["active_revision_id"] == rev
    second = replacement["revision_id"]
    with pytest.raises(DocumentStorageExceeded):
        await upload("other.md", 6)
    job = await store.claim((owner, doc, second))
    assert await store.save_batch(job, [(0, "saved-hash", vector)])
    await store.fail(job, "indexing_unavailable", retry=False)
    with pytest.raises(DocumentMissing):
        await store.retry_document(stranger, doc)
    await store.retry_document(owner, doc, second)
    new_job = await store.claim((owner, doc, second))
    assert not await store.save_batch(job, [(0, "obsolete", vector)])
    assert (await store.saved_embeddings(new_job))[0][0] == "saved-hash"
    assert await store.publish(new_job, [("title", "new text")], [vector])
    assert not await store.saved_embeddings(new_job)
    assert not await store.has_ready(owner, source_revisions=[rev])
    assert await store.has_ready(owner, source_revisions=[second])
    assert await store.retire_superseded()
    foreign_file = await upload("other.md", 5)
    with pytest.raises(DocumentNameConflict):
        await upload("other.md", 5, doc)
    await store.delete_document(owner, foreign_file["document_id"])
    await store.delete_document(owner, doc)
    assert not await store.has_ready(owner, source_revisions=[second])


async def test_cleanup_receipt_survives_a_retry_that_holds_the_revision_lock(store, tmp_path, monkeypatch):
    import django
    from types import SimpleNamespace

    monkeypatch.setenv("DJANGO_SETTINGS_MODULE", "accounts.settings")
    monkeypatch.setenv("IM_DJANGO_SECRET_KEY", "storage-test-only")
    django.setup()
    from accounts.knowledge import CampusKnowledge

    user, doc, rev = uuid4().hex, uuid4(), uuid4()
    await register(store, user, doc, rev)
    await store.fail(await store.claim((user, doc, rev)), "indexing_unavailable", retry=False)
    checkpoint = tmp_path / f"{rev}.evidence"
    checkpoint.mkdir()
    cleaner = CampusKnowledge.__new__(CampusKnowledge)
    cleaner.store, cleaner.directory = store, tmp_path
    cleaner.objects = SimpleNamespace(bucket="test", client=SimpleNamespace(
        get_paginator=lambda method: SimpleNamespace(paginate=lambda **params: []),
        delete_object=lambda **params: {}))
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at='-infinity' WHERE revision_id=%s", (rev,))
    async with store.pool.connection() as db:
        await db.execute("SELECT 1 FROM interviewmate_rag.knowledge_revisions WHERE revision_id=%s FOR UPDATE", (rev,))
        assert await cleaner.clean_one()
        assert await (await db.execute("SELECT 1 FROM interviewmate_rag.file_cleanup WHERE revision_id=%s", (rev,))).fetchone()
    assert checkpoint.is_dir()
    await store.retry_document(user, doc, rev)
    assert await store.publish(await store.claim((user, doc, rev)), [("s", "new")], [[1.0] + [0.0] * 2559])
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate_rag.file_cleanup SET available_at='-infinity' WHERE revision_id=%s", (rev,))
    assert await cleaner.clean_one()
    assert not checkpoint.exists()
    await store.delete_document(user, doc)
    await cleaner.clean_one()


async def test_expired_worker_claim_resumes_only_committed_batches(store):
    user, doc, rev = uuid4().hex, uuid4(), uuid4()
    key = (user, doc, rev)
    vector = [1.0] + [0.0] * 2559
    await register(store, *key)
    abandoned = await store.claim(key)
    assert await store.save_batch(abandoned, [(0, "first-batch", vector)])
    async with store.pool.connection() as db:
        await db.execute("""
            UPDATE interviewmate_rag.knowledge_revisions SET lease_until=now()-interval '1 second'
            WHERE (user_id,document_id,revision_id)=(%s,%s,%s)
        """, key)
    recovered = await store.claim(key)
    assert recovered["attempt"] == 2 and recovered["claim_token"] != abandoned["claim_token"]
    assert not await store.renew(abandoned)
    assert not await store.publish(abandoned, [("s", "unpublished")], [vector])
    assert not await store.has_ready(user)
    assert (await store.saved_embeddings(recovered))[0] == ("first-batch", vector)
    assert await store.publish(recovered, [("s", "new knowledge")], [vector])
    assert await store.has_ready(user, source_revisions=[rev])
    await store.delete_document(user, doc)
