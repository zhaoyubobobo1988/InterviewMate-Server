"""PostgreSQL revision queue and tenant-scoped pgvector search, plus MinIO I/O."""

import asyncio
import base64
import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter
from pathlib import Path
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from . import lexical
from .evidence import read_lines
from .scheduler import QueueFull
from .batches import MAX_BATCHES, mark_operation
from .source_assets import asset_prefix, cache_bundle, finish_io, read_manifest

_query_timings = ContextVar("rag_query_timings", default=None)


@contextmanager
def record_query_timings(timings):
    token = _query_timings.set(timings)
    try:
        yield
    finally:
        _query_timings.reset(token)


SCHEMA = "interviewmate_rag"
NEAREST = Path(__file__).with_name("retrieve.sql").read_text(encoding="utf-8")
LEXICAL_FROM = """
FROM interviewmate_rag.knowledge_chunks c
JOIN interviewmate_rag.knowledge_documents d
  ON (d.user_id, d.document_id, d.active_revision_id) = (c.user_id, c.document_id, c.revision_id)
JOIN interviewmate_rag.knowledge_revisions r
  ON (r.user_id, r.document_id, r.revision_id) = (c.user_id, c.document_id, c.revision_id)
WHERE c.user_id = %s
  AND r.index_status = 'ready'
  AND c.embedding_model_version = %s
"""
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_ATTEMPTS = 3
LEASE_SECONDS = 180
CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
}

DOCUMENT_FIELDS = """d.document_id, d.active_revision_id, r.revision_id, r.filename,
       r.kind, r.index_status, r.stage, r.retry_count, r.chunk_count, r.error_code,
       r.embedding_model_version, r.size_bytes, r.attempt, r.batch_id, r.batch_operation_index,
       r.object_key"""
DOCUMENT_FROM = """
FROM interviewmate_rag.knowledge_documents d
JOIN interviewmate_rag.knowledge_revisions r
  ON (r.user_id, r.document_id, r.revision_id) = (d.user_id, d.document_id, d.latest_revision_id)
"""
DOCUMENT_LIST = "SELECT " + DOCUMENT_FIELDS + DOCUMENT_FROM + " WHERE d.user_id = %s"
ACTIVE_FROM = DOCUMENT_FROM + """
LEFT JOIN interviewmate_rag.knowledge_revisions a ON
  (a.user_id,a.document_id,a.revision_id)=(d.user_id,d.document_id,d.active_revision_id)
WHERE d.user_id = %s"""
READY_REVISION = """a.index_status='ready' AND a.embedding_model_version=%s
                    AND (r.local_upload OR r.revision_id=a.revision_id)"""


class DocumentConflict(Exception):
    pass


class DocumentMissing(Exception):
    pass


class DocumentQuotaExceeded(Exception):
    pass


class DocumentStorageExceeded(DocumentQuotaExceeded):
    pass


class DocumentNameConflict(DocumentConflict):
    pass


class KnowledgeStore:
    def __init__(self, pool: AsyncConnectionPool, model_version: str, document_capacity: int):
        self.pool = pool
        self.model_version = model_version
        self.document_capacity = document_capacity

    @classmethod
    def configured(cls, pool):
        return cls(pool, f"Qwen/Qwen3-Embedding-4B@{os.environ['RAG_EMBEDDING_REVISION']}:2560:l2:v1",
                   int(os.environ.get("RAG_DOCUMENT_CAPACITY", "128")))

    @classmethod
    def from_env(cls, *, default_max_size=8):
        return cls.configured(
            AsyncConnectionPool(
                os.environ["RAG_DATABASE_URL"], open=False, min_size=1,
                max_size=int(os.environ.get("RAG_DB_CONNECTIONS", default_max_size)),
                kwargs={"row_factory": dict_row},
            )
        )

    async def documents(self, user_id):
        async with self.pool.connection() as conn:
            return await (await conn.execute(
                DOCUMENT_LIST + " ORDER BY d.created_at DESC, d.document_id", (user_id,)
            )).fetchall()

    async def has_ready(self, user_id, *, source_revisions=()):
        # A replacement or deletion can commit while the reranker is running.
        revisions = list(set(source_revisions))
        async with self.pool.connection() as conn:
            row = await (await conn.execute(f"""
                SELECT coalesce(bool_and(({READY_REVISION}) IS TRUE), false)
                   AND count(DISTINCT a.revision_id) FILTER (WHERE a.revision_id=ANY(%s::uuid[]))=%s AS ready
                {ACTIVE_FROM}
            """, (self.model_version, revisions, len(revisions), user_id))).fetchone()
        return row["ready"]

    async def library(self, user_id):
        """Return the fail-closed library view used by Business and Retrieval.

        Readiness is intentionally not "any old revision is ready": a pending or
        unresolved failed latest revision blocks the whole library until it is
        retried or cancelled.  knowledge_version is monotonic per user.
        """
        async with self.pool.connection() as conn:
            # Documents and the released version must be from one snapshot; a
            # READ COMMITTED pair could otherwise combine an old ready library
            # with a newly committed version and falsely pass activation.
            async with conn.transaction():
                await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                docs = await (await conn.execute(f"""
                    SELECT {DOCUMENT_FIELDS},
                           a.index_status AS active_status, a.filename AS active_filename,
                           a.embedding_model_version AS active_model
                    {ACTIVE_FROM} ORDER BY d.created_at DESC, d.document_id
                """, (user_id,))).fetchall()
                version_row = await (await conn.execute("""
                    SELECT version FROM interviewmate_rag.knowledge_versions WHERE user_id=%s
                """, (user_id,))).fetchone()
        documents = []
        for row in docs:
            active_ready = (row["active_revision_id"] is not None
                            and row["active_status"] == "ready"
                            and row["active_model"] == self.model_version)
            documents.append({
                "document_id": str(row["document_id"]),
                "filename": row["filename"],
                "active_filename": row["active_filename"],
                "size_bytes": row["size_bytes"] or 0,
                "active_revision_id": str(row["active_revision_id"]) if row["active_revision_id"] else None,
                "latest_revision_id": str(row["revision_id"]),
                "index_status": row["index_status"],
                "stage": row["stage"],
                "error_code": row["error_code"],
                "retry_count": row["retry_count"],
                "_active_ready": active_ready,
            })
        blocked = None
        if not documents:
            blocked = "no_documents"
        elif any(d["index_status"] == "failed" for d in documents):
            blocked = "failed"
        elif any(d["index_status"] in ("queued", "processing") for d in documents):
            blocked = "indexing"
        elif not any(d["_active_ready"] for d in documents):
            blocked = "no_published_documents"
        ready = blocked is None and any(d["_active_ready"] for d in documents)
        used_bytes = sum(d["size_bytes"] for d in documents)  # Same reservation basis as batch admission.
        for d in documents:
            d.pop("_active_ready", None)
        return {
            "ready": ready,
            "documents": documents,
            "knowledge_version": str((version_row or {}).get("version", 0)),
            "blocked_reason": blocked,
            "used_bytes": used_bytes,
        }

    async def nearest(self, user_id, embedding):
        from .models import TOP_CANDIDATES
        timings = _query_timings.get()

        pool_started = perf_counter()
        async with self.pool.connection() as conn:
            if timings is not None:
                timings["pg_pool_wait"] = (perf_counter() - pool_started) * 1000
            sql_started = perf_counter()
            rows = await (await conn.execute(
                NEAREST, (user_id, self.model_version, json.dumps(embedding, separators=(",", ":")), TOP_CANDIDATES)
            )).fetchall()
            if timings is not None:
                timings["pg_sql"] = (perf_counter() - sql_started) * 1000
            return rows

    async def lexical_candidates(self, user_id, question, limit=lexical.LEXICAL_LIMIT):
        timings = _query_timings.get()

        tokens = list(dict.fromkeys(lexical.tokenize(question)))[:lexical.MAX_QUERY_TOKENS]
        if not tokens:
            return []
        pool_started = perf_counter()
        async with self.pool.connection() as conn:
            if timings is not None:
                timings["lexical_pg_pool_wait"] = (perf_counter() - pool_started) * 1000
            sql_started = perf_counter()
            stats = (await (await conn.execute(
                "SELECT count(*) AS total, coalesce(avg(c.token_length), 0) AS average "
                + LEXICAL_FROM + " AND c.term_counts IS NOT NULL",
                (user_id, self.model_version),
            )).fetchone())
            total = stats["total"]
            if not total:
                if timings is not None:
                    timings["lexical_sql"] = (perf_counter() - sql_started) * 1000
                    timings["bm25_python"] = 0.0
                return []
            frequency_rows = (await (await conn.execute(
                "SELECT term, count(*) AS df FROM ("
                "  SELECT jsonb_object_keys(c.term_counts) AS term "
                + LEXICAL_FROM + " AND c.term_counts IS NOT NULL"
                + ") terms WHERE term = ANY(%s) GROUP BY term",
                (user_id, self.model_version, tokens),
            )).fetchall())
            frequency = {row["term"]: row["df"] for row in frequency_rows}
            rows = (await (await conn.execute(
                "SELECT c.document_id, c.revision_id, c.chunk_id, c.section_title, c.content, "
                "c.chunk_index, r.kind, r.filename, c.term_counts, c.token_length "
                + LEXICAL_FROM + " AND c.term_counts ?| %s LIMIT %s",
                (user_id, self.model_version, tokens, lexical.LEXICAL_SCAN),
            )).fetchall())
            if timings is not None:
                timings["lexical_sql"] = (perf_counter() - sql_started) * 1000
        python_started = perf_counter()
        scored = []
        for row in rows:
            value = lexical.score(tokens, row["term_counts"] or {}, row["token_length"] or 0,
                                  float(stats["average"]), frequency, total)
            if value > 0:
                scored.append((value, row))
        scored.sort(key=lambda item: (-item[0], str(item[1]["chunk_id"])))
        if timings is not None:
            timings["bm25_python"] = (perf_counter() - python_started) * 1000
        return [{field: row[field] for field in lexical.SOURCE_FIELDS} for _, row in scored[:limit]]

    def _chunk_rows(self, key, chunks, embeddings):
        for index,(chunk,vector) in enumerate(zip(chunks,embeddings,strict=True)):
            if isinstance(chunk,dict):
                section,text=chunk["section_title"],chunk["content"]
                chunk_id=chunk["chunk_id"]
                provenance=json.dumps({k:v for k,v in chunk.items() if k not in
                    {"content","document_id","revision_id","chunk_id","chunk_index","section_title"}},ensure_ascii=False)
            else:
                section,text=chunk
                chunk_id=uuid4()
                provenance=None
            term_counts, token_length = lexical.counts(text)
            yield (*key[:3], chunk_id, section, text,
                   json.dumps(term_counts, ensure_ascii=False), token_length,
                   json.dumps(vector, separators=(",", ":")), self.model_version, index,provenance)

    async def check_admission(self, conn, user_id, document_id, replace, user_limit, *, lock=False):
        if replace:
            query = DOCUMENT_LIST + " AND d.document_id = %s" + (" FOR UPDATE OF d" if lock else "")
            row = await (await conn.execute(query, (user_id, document_id))).fetchone()
            if row is None:
                raise DocumentMissing
            if row["index_status"] in {"queued", "processing"}:
                raise DocumentConflict
        elif user_limit is not None:
            row = await (await conn.execute(
                "SELECT count(*) AS n FROM interviewmate_rag.knowledge_documents WHERE user_id = %s", (user_id,)
            )).fetchone()
            if row["n"] >= user_limit:
                raise DocumentQuotaExceeded

    async def check_queue_capacity(self, conn):
        row = await (await conn.execute("""
            SELECT count(*) AS pending FROM interviewmate_rag.knowledge_revisions
            WHERE index_status IN ('queued', 'processing')
        """)).fetchone()
        if row["pending"] >= self.document_capacity:
            raise QueueFull

    async def register(self, user_id, filename, kind="reference", file_type=None, object_key=None,
                       document_id=None, revision_id=None, replace=False,
                       *, local_upload=False, user_limit=None, connection=None,
                       size_bytes=None, capacity_bytes=None, match_filename=False,
                       batch_id=None, batch_operation_index=None):
        async with (self.pool.connection() if connection is None else nullcontext(connection)) as conn:
            # Recheck under the admission lock: another upload or deletion may have committed during storage I/O.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_ingest_admission'))")
            if match_filename:
                existing = await (await conn.execute(
                    DOCUMENT_LIST + " AND lower(r.filename) = lower(%s) ORDER BY d.created_at LIMIT 1",
                    (user_id, filename),
                )).fetchone()
                if existing:
                    if replace and existing["document_id"] != document_id:
                        raise DocumentNameConflict
                    document_id, replace = existing["document_id"], True
            if batch_id is None:
                await self.check_admission(conn, user_id, document_id, replace, user_limit, lock=True)
                if capacity_bytes is not None:
                    row = await (await conn.execute("""
                        SELECT coalesce(sum(greatest(a.size_bytes,
                            CASE WHEN d.document_id=%s THEN %s::bigint ELSE r.size_bytes END)),0) AS used
                        FROM interviewmate_rag.knowledge_documents d
                        JOIN interviewmate_rag.knowledge_revisions r ON
                            (r.user_id,r.document_id,r.revision_id)=(d.user_id,d.document_id,d.latest_revision_id)
                        LEFT JOIN interviewmate_rag.knowledge_revisions a ON
                            (a.user_id,a.document_id,a.revision_id)=(d.user_id,d.document_id,d.active_revision_id)
                        WHERE d.user_id=%s
                    """, (document_id, size_bytes, user_id))).fetchone()
                    if row["used"] + (0 if replace else size_bytes) > capacity_bytes:
                        raise DocumentStorageExceeded
                await self.check_queue_capacity(conn)
            elif replace:
                # submit_batch already validated the final library and holds the
                # document lock.  Recheck only replace identity/processing state;
                # do not apply per-operation quota checks that depend on order.
                await self.check_admission(conn, user_id, document_id, True, None, lock=False)
            if replace:
                await conn.execute("""
                    UPDATE interviewmate_rag.knowledge_documents SET latest_revision_id = %s
                    WHERE user_id = %s AND document_id = %s
                """, (revision_id, user_id, document_id))
            else:
                await conn.execute("""
                    INSERT INTO interviewmate_rag.knowledge_documents (user_id, document_id, latest_revision_id)
                    VALUES (%s, %s, %s)
                """, (user_id, document_id, revision_id))
            await conn.execute("""
                INSERT INTO interviewmate_rag.knowledge_revisions
                    (user_id, document_id, revision_id, filename, object_key, kind, file_type,
                     index_status, stage, local_upload, size_bytes, batch_id, batch_operation_index)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued', 'queued', %s, %s, %s, %s)
            """, (user_id, document_id, revision_id, filename, object_key, kind, file_type,
                  local_upload, size_bytes, batch_id, batch_operation_index))
            return await (await conn.execute(DOCUMENT_LIST + " AND d.document_id = %s",
                                             (user_id, document_id))).fetchone()

    async def retry_document(self, user_id, document_id, revision_id=None):
        """Reuse the failed revision, checkpoint and original Celery task identity."""
        max_retries = int(os.environ.get("RAG_MAX_MANUAL_RETRIES", "2"))
        async with self.pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_batch_admission'))")
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_ingest_admission'))")
            query = DOCUMENT_LIST + " AND d.document_id = %s"
            row = await (await conn.execute(query + " FOR UPDATE OF d,r", (user_id, document_id))).fetchone()
            if row is None:
                raise DocumentMissing
            if (row["index_status"] != "failed"
                    or (revision_id and row["revision_id"] != revision_id)):
                raise DocumentConflict
            if int(row["retry_count"] or 0) >= max_retries:
                raise DocumentConflict
            if row.get("batch_id") is not None:
                other = await (await conn.execute("""
                    SELECT count(*) AS total, bool_or(user_id=%s) AS same_user
                      FROM interviewmate_rag.knowledge_batches
                     WHERE batch_id<>%s AND status IN ('queued','processing')
                """, (user_id, row["batch_id"]))).fetchone()
                if other["same_user"] or other["total"] >= MAX_BATCHES:
                    raise QueueFull
            await self.check_queue_capacity(conn)
            await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                   SET index_status='queued', stage='queued', attempt=0, retry_count=retry_count+1,
                       available_at=now(), error_code=NULL, broker_sent_at=NULL,
                       claim_token=NULL, lease_until=NULL
                 WHERE (user_id,document_id,revision_id)=(%s,%s,%s)
            """, (user_id, document_id, row["revision_id"]))
            if row.get("batch_id") is not None:
                await conn.execute("""
                    UPDATE interviewmate_rag.knowledge_batches
                       SET status='queued', completed_at=NULL
                     WHERE batch_id=%s AND status IN ('failed','partial','cancelled')
                """, (row["batch_id"],))
                await mark_operation(conn, row["batch_id"], row["batch_operation_index"], "queued",
                                     revision_id=row["revision_id"])
            return await (await conn.execute(query, (user_id, document_id))).fetchone()

    async def cancel_document(self, user_id, document_id, revision_id=None):
        """Withdraw a failed latest revision and restore the previous active version."""
        async with self.pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_ingest_admission'))")
            query = DOCUMENT_LIST + " AND d.document_id = %s"
            row = await (await conn.execute(query + " FOR UPDATE OF d,r", (user_id, document_id))).fetchone()
            if row is None:
                raise DocumentMissing
            if (row["index_status"] != "failed"
                    or (revision_id and row["revision_id"] != revision_id)):
                raise DocumentConflict
            failed = row["revision_id"]
            active = row["active_revision_id"]
            if active is not None and active != failed:
                await conn.execute("""
                    UPDATE interviewmate_rag.knowledge_documents SET latest_revision_id=%s
                     WHERE (user_id,document_id)=(%s,%s)
                """, (active, user_id, document_id))
                await conn.execute("""
                    DELETE FROM interviewmate_rag.knowledge_revisions
                     WHERE (user_id,document_id,revision_id)=(%s,%s,%s)
                """, (user_id, document_id, failed))
                await self.queue_revision_removal(conn, {**row, "user_id": user_id})
            else:
                # Includes superseded failed attempts and their source-asset prefixes.
                await self.delete_document(user_id, document_id, connection=conn)
            if row.get("batch_id") is not None:
                await mark_operation(conn, row["batch_id"], row["batch_operation_index"], "cancelled",
                                     finished=True)
            return {"document_id": str(document_id), "restored_revision_id": str(active) if active else None}

    async def bump_version(self, conn, user_id):
        row = await (await conn.execute("""
            INSERT INTO interviewmate_rag.knowledge_versions (user_id,version,updated_at)
            VALUES (%s,1,now())
            ON CONFLICT (user_id) DO UPDATE SET version=knowledge_versions.version+1, updated_at=now()
            RETURNING version
        """, (user_id,))).fetchone()
        return int(row["version"])

    async def active_object(self, user_id, document_id):
        async with self.pool.connection() as conn:
            return await (await conn.execute("""
                SELECT a.object_key,a.filename AS active_filename,a.file_type AS active_file_type
                FROM interviewmate_rag.knowledge_documents d
                JOIN interviewmate_rag.knowledge_revisions a
                  ON (a.user_id,a.document_id,a.revision_id)=(d.user_id,d.document_id,d.active_revision_id)
                WHERE d.user_id=%s AND d.document_id=%s AND a.index_status='ready'
            """, (user_id, document_id))).fetchone()

    async def set_stage(self, job, stage):
        async with self.pool.connection() as conn:
            result = await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions SET stage=%s
                 WHERE (user_id,document_id,revision_id,claim_token)=(%s,%s,%s,%s)
                   AND index_status='processing'
            """, (stage, *self.claimed_key(job)))
            return result.rowcount == 1

    async def delete_document(self, user_id, document_id, *, connection=None):
        key = (user_id, document_id)
        async with (self.pool.connection() if connection is None else nullcontext(connection)) as conn:
            doc = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_documents
                WHERE (user_id, document_id) = (%s, %s) FOR UPDATE
            """, key)).fetchone()
            if not doc:
                raise DocumentMissing
            revisions = await (await conn.execute("""
                SELECT user_id,document_id,revision_id,object_key FROM interviewmate_rag.knowledge_revisions
                WHERE (user_id, document_id) = (%s, %s) FOR UPDATE
            """, key)).fetchall()
            for revision in revisions:
                await self.queue_revision_removal(conn, revision)
            for table in ("knowledge_chunks", "knowledge_revisions", "knowledge_documents"):
                await conn.execute(f"DELETE FROM {SCHEMA}.{table} WHERE (user_id, document_id) = (%s, %s)", key)

    @staticmethod
    async def queue_revision_removal(conn, revision):
        await conn.execute("""
            INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,asset_prefix,delete_object)
            VALUES (%s,%s,%s,true) ON CONFLICT (revision_id) DO UPDATE
            SET delete_object=true, asset_prefix=excluded.asset_prefix, available_at=now()
        """, (revision["revision_id"], revision["object_key"], asset_prefix(revision)))

    async def retire_superseded(self):
        # Only originals admitted by the personal library use size_bytes and this retention policy.
        async with self.pool.connection() as conn:
            row = await (await conn.execute("""
                SELECT r.user_id,r.document_id,r.revision_id,r.object_key
                FROM interviewmate_rag.knowledge_revisions r
                JOIN interviewmate_rag.knowledge_documents d USING (user_id,document_id)
                WHERE r.local_upload AND r.size_bytes IS NOT NULL
                  AND r.revision_id<>d.latest_revision_id AND r.revision_id IS DISTINCT FROM d.active_revision_id
                ORDER BY r.created_at LIMIT 1 FOR UPDATE OF d,r SKIP LOCKED
            """)).fetchone()
            if row is None:
                return False
            key = row["user_id"], row["document_id"], row["revision_id"]
            await self.queue_revision_removal(conn, row)
            for table in ("knowledge_chunks", "knowledge_revisions"):
                await conn.execute(f"DELETE FROM {SCHEMA}.{table} WHERE (user_id,document_id,revision_id)=(%s,%s,%s)", key)
            return True

    async def claim(self, identity=None):
        async with self.pool.connection() as conn:
            if identity is None:
                await conn.execute("""
                    UPDATE interviewmate_rag.knowledge_revisions
                    SET index_status = 'failed', claim_token = NULL, lease_until = NULL, error_code = 'worker_interrupted'
                    WHERE NOT local_upload AND index_status = 'processing' AND lease_until <= now() AND attempt >= %s
                """, (MAX_ATTEMPTS,))
            scope = "local_upload AND (user_id, document_id, revision_id) = (%s, %s, %s)" if identity else "NOT local_upload"
            # A Celery delivery may arrive while its dispatcher still holds this row.
            lock = "FOR UPDATE" if identity else "FOR UPDATE SKIP LOCKED"
            job = await (await conn.execute(f"""
                WITH job AS (
                    SELECT user_id, document_id, revision_id
                    FROM interviewmate_rag.knowledge_revisions
                    WHERE {scope} AND ((index_status = 'queued' AND available_at <= now())
                       OR (index_status = 'processing' AND lease_until <= now() AND attempt < %s))
                    ORDER BY available_at, created_at, revision_id
                    LIMIT 1 {lock}
                )
                UPDATE interviewmate_rag.knowledge_revisions r
                SET index_status = 'processing', stage = 'parsing', attempt = r.attempt + 1, claim_token = %s,
                    lease_until = now() + make_interval(secs => %s), error_code = NULL
                FROM job
                WHERE (r.user_id, r.document_id, r.revision_id) = (job.user_id, job.document_id, job.revision_id)
                RETURNING r.user_id, r.document_id, r.revision_id, r.object_key, r.filename, r.file_type,
                          r.attempt, r.claim_token, r.local_upload, r.batch_id, r.batch_operation_index
            """, (*(identity or ()), MAX_ATTEMPTS, uuid4(), LEASE_SECONDS))).fetchone()
            if job is not None and job.get("batch_id") is not None:
                await mark_operation(conn, job["batch_id"], job["batch_operation_index"], "processing", started=True)
            return job

    @staticmethod
    def claimed_key(job):
        return tuple(job[key] for key in ("user_id", "document_id", "revision_id", "claim_token"))

    async def saved_embeddings(self, job):
        async with self.pool.connection() as conn:
            rows = await (await conn.execute("""
                SELECT chunk_index, content_hash, embedding::text AS vector
                FROM interviewmate_rag.embedding_progress
                WHERE (user_id,document_id,revision_id)=(%s,%s,%s) AND model_version=%s
            """, (*self.claimed_key(job)[:3], self.model_version))).fetchall()
        return {r["chunk_index"]: (r["content_hash"], json.loads(r["vector"])) for r in rows}

    async def save_batch(self, job, entries):
        key = self.claimed_key(job)
        async with self.pool.connection() as conn:
            claimed = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_revisions WHERE
                (user_id,document_id,revision_id,claim_token)=(%s,%s,%s,%s)
                AND index_status='processing' FOR UPDATE
            """, key)).fetchone()
            if claimed is None:
                return False
            async with conn.cursor() as cursor:
                await cursor.executemany("""
                    INSERT INTO interviewmate_rag.embedding_progress
                        (user_id,document_id,revision_id,chunk_index,content_hash,model_version,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
                    ON CONFLICT (user_id,document_id,revision_id,chunk_index) DO UPDATE SET
                        content_hash=excluded.content_hash, model_version=excluded.model_version,
                        embedding=excluded.embedding
                """, ((*key[:3], i, digest, self.model_version, json.dumps(vector))
                       for i, digest, vector in entries))
            return True

    async def renew(self, job):
        async with self.pool.connection() as conn:
            updated = await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions SET lease_until = now() + make_interval(secs => %s)
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
                  AND index_status = 'processing'
            """, (LEASE_SECONDS, *self.claimed_key(job)))
            return updated.rowcount == 1

    async def save_parse_checkpoint(self, job, bundle, checkpoint):
        async with self.pool.connection() as conn:
            claimed = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_revisions
                WHERE (user_id,document_id,revision_id,claim_token)=(%s,%s,%s,%s)
                  AND index_status='processing' FOR UPDATE
            """, self.claimed_key(job))).fetchone()
            if claimed is None:
                return False
            if not checkpoint.exists():
                await finish_io(asyncio.to_thread(cache_bundle, bundle, checkpoint))
            return True

    async def publish(self, job, chunks, embeddings, *, bundle=None, objects=None):
        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("Cannot publish an incomplete revision")
        key = self.claimed_key(job)
        async with self.pool.connection() as conn:
            # Admission, deletion and publishing take the document lock first.
            current = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_documents
                WHERE (user_id, document_id, latest_revision_id) = (%s, %s, %s) FOR UPDATE
            """, key[:3])).fetchone()
            if not current:
                return False
            claimed = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_revisions
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
                  AND index_status = 'processing'
                FOR UPDATE
            """, key)).fetchone()
            if claimed is None:
                return False
            if bundle is not None:
                manifest = read_manifest(bundle)
                blocks = read_lines(bundle / "blocks.jsonl")
                for asset in manifest["assets"]:
                    path = bundle / asset.pop("path")
                    object_key = job["object_key"]
                    if asset["kind"] != "original":
                        object_key = asset_prefix(job) + asset["asset_id"]
                        await finish_io(objects.ensure_asset(object_key, path, asset))
                    asset["object_key"] = object_key
                    await conn.execute("""
                        INSERT INTO interviewmate_rag.knowledge_source_assets
                            (user_id,document_id,revision_id,asset_id,mime,object_key,size_bytes,asset_kind)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    """, (*key[:3], asset["asset_id"], asset["mime"], object_key, asset["bytes"], asset["kind"]))
                await conn.execute("""
                    UPDATE interviewmate_rag.knowledge_revisions SET evidence_manifest=%s::jsonb
                    WHERE (user_id,document_id,revision_id)=(%s,%s,%s)
                """,(json.dumps(manifest,ensure_ascii=False),*key[:3]))
                async with conn.cursor() as cursor:
                    await cursor.executemany("""
                        INSERT INTO interviewmate_rag.knowledge_blocks(user_id,document_id,revision_id,block_id,content,metadata)
                        VALUES (%s,%s,%s,%s,%s,%s::jsonb)
                    """,((*key[:3],b["block_id"],b["content"],json.dumps({k:v for k,v in b.items() if k not in
                           {"document_id","revision_id","block_id","content"}},ensure_ascii=False)) for b in blocks))
            async with conn.cursor() as cursor:
                await cursor.executemany("""
                    INSERT INTO interviewmate_rag.knowledge_chunks
                        (user_id, document_id, revision_id, chunk_id, section_title, content,
                         term_counts, token_length, embedding, embedding_model_version, chunk_index, provenance)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::vector, %s, %s,%s::jsonb)
                """, self._chunk_rows(key, chunks, embeddings))
            await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                SET index_status = 'ready', stage = 'ready', embedding_model_version = %s, chunk_count = %s,
                    claim_token = NULL, lease_until = NULL
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
            """, (self.model_version, len(chunks), *key))
            await conn.execute("""
                UPDATE interviewmate_rag.knowledge_documents SET active_revision_id = %s
                WHERE (user_id, document_id, latest_revision_id) = (%s, %s, %s)
            """, (key[2], *key[:3]))
            if job.get("local_upload"):
                await conn.execute("""
                    DELETE FROM interviewmate_rag.embedding_progress
                    WHERE (user_id,document_id,revision_id)=(%s,%s,%s)
                """, key[:3])
                await conn.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,asset_prefix)
                    VALUES (%s,%s,false,%s) ON CONFLICT DO NOTHING
                """, (job["revision_id"], job["object_key"], asset_prefix(job)))
            if job.get("batch_id") is not None:
                await mark_operation(conn, job["batch_id"], job["batch_operation_index"], "ready", finished=True)
            return True

    async def fail(self, job, code, *, retry):
        can_retry = retry and job["attempt"] < MAX_ATTEMPTS
        async with self.pool.connection() as conn:
            updated = await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                SET index_status = %s, stage = %s, error_code = %s,
                    available_at = now() + make_interval(secs => %s),
                    claim_token = NULL, lease_until = NULL, broker_sent_at = NULL
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
                  AND index_status = 'processing'
            """, ("queued" if can_retry else "failed",
                  "queued" if can_retry else "failed", code, 5 * job["attempt"], *self.claimed_key(job)))
            if updated.rowcount and job.get("local_upload"):
                await conn.execute("""
                    INSERT INTO interviewmate_rag.processing_errors
                        (user_id,document_id,revision_id,attempt,error_code,will_retry)
                    VALUES (%s,%s,%s,%s,%s,%s)
                """, (*self.claimed_key(job)[:3], job["attempt"], code, can_retry))
            if updated.rowcount and not can_retry and job.get("local_upload"):
                await conn.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id,object_key,delete_object,asset_prefix)
                    VALUES (%s,%s,false,%s) ON CONFLICT DO NOTHING
                """, (job["revision_id"], job["object_key"], asset_prefix(job)))
            if updated.rowcount and not can_retry and job.get("batch_id") is not None:
                await mark_operation(conn, job["batch_id"], job["batch_operation_index"], "failed",
                                     error_code=code, finished=True)


class ObjectStore:
    def __init__(self):
        self.bucket = os.environ["RAG_S3_BUCKET"]
        self.client = boto3.client(
            "s3", endpoint_url=os.environ["RAG_S3_ENDPOINT"],
            aws_access_key_id=os.environ["RAG_S3_ACCESS_KEY"],
            aws_secret_access_key=os.environ["RAG_S3_SECRET_KEY"],
            config=Config(
                signature_version="s3v4", connect_timeout=5, read_timeout=30,
                retries={"max_attempts": 2}, s3={"addressing_style": "path"},
            ),
        )

    async def put(self, key, data, content_type):
        await asyncio.to_thread(
            self.client.put_object, Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )

    async def ensure_asset(self, key, path, asset):
        def store():
            try:
                head = self.client.head_object(Bucket=self.bucket, Key=key)
            except ClientError as error:
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                    raise
            else:
                if (head["ContentLength"] != asset["bytes"]
                        or head.get("Metadata", {}).get("sha256") != asset["asset_id"]):
                    raise ValueError("Stored evidence object failed integrity check")
                return
            data = path.read_bytes()
            if len(data) != asset["bytes"] or hashlib.sha256(data).hexdigest() != asset["asset_id"]:
                raise ValueError("Evidence file failed integrity check")
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType=asset["mime"],
                ContentMD5=base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode("ascii"),
                Metadata={"sha256": asset["asset_id"]},
            )
        await asyncio.to_thread(store)

    async def get(self, key):
        def read():
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            with response["Body"] as body:
                return body.read(MAX_FILE_BYTES + 1)
        return await asyncio.to_thread(read)

    async def delete(self, key):
        await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
