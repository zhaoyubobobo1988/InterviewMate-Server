"""PostgreSQL revision queue and tenant-scoped pgvector search, plus MinIO I/O."""

import asyncio
import json
import os
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

import boto3
from botocore.config import Config
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from . import lexical
from .evidence import read_lines
from .scheduler import QueueFull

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

DOCUMENT_LIST = """
SELECT d.document_id, d.active_revision_id, r.revision_id, r.filename,
       r.kind, r.index_status, r.chunk_count, r.error_code, r.embedding_model_version
FROM interviewmate_rag.knowledge_documents d
JOIN interviewmate_rag.knowledge_revisions r
  ON (r.user_id, r.document_id, r.revision_id) = (d.user_id, d.document_id, d.latest_revision_id)
WHERE d.user_id = %s
"""

READY_REVISION = """index_status = 'ready' AND embedding_model_version = %s
                    AND active_revision_id = revision_id"""


class DocumentConflict(Exception):
    pass


class DocumentMissing(Exception):
    pass


class DocumentQuotaExceeded(Exception):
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
    def from_env(cls):
        return cls.configured(
            AsyncConnectionPool(
                os.environ["RAG_DATABASE_URL"], open=False, min_size=1,
                max_size=int(os.environ.get("RAG_DB_CONNECTIONS", "8")),
                kwargs={"row_factory": dict_row},
            )
        )

    async def documents(self, user_id):
        async with self.pool.connection() as conn:
            return await (await conn.execute(
                DOCUMENT_LIST + " ORDER BY d.created_at DESC, d.document_id", (user_id,)
            )).fetchall()

    async def has_ready(self, user_id):
        async with self.pool.connection() as conn:
            row = await (await conn.execute(f"""
                SELECT coalesce(bool_and(({READY_REVISION}) IS TRUE), false) AS ready
                FROM ({DOCUMENT_LIST}) docs
            """, (self.model_version, user_id))).fetchone()
        return row["ready"]

    async def library(self, user_id):
        async with self.pool.connection() as conn:
            docs = await (await conn.execute(f"""
                SELECT docs.*, bool_and(({READY_REVISION}) IS TRUE) OVER () AS library_ready
                FROM ({DOCUMENT_LIST} ORDER BY d.created_at DESC, d.document_id) docs
            """, (self.model_version, user_id))).fetchall()
        ready = docs[0]["library_ready"] if docs else False
        for doc in docs:
            del doc["library_ready"]
        return {"ready": ready, "documents": docs}

    async def nearest(self, user_id, embedding):
        from .models import TOP_CANDIDATES

        async with self.pool.connection() as conn:
            return await (await conn.execute(
                NEAREST, (user_id, self.model_version, json.dumps(embedding, separators=(",", ":")), TOP_CANDIDATES)
            )).fetchall()

    async def lexical_candidates(self, user_id, question, limit=lexical.LEXICAL_LIMIT):
        tokens = list(dict.fromkeys(lexical.tokenize(question)))[:lexical.MAX_QUERY_TOKENS]
        if not tokens:
            return []
        async with self.pool.connection() as conn:
            stats = (await (await conn.execute(
                "SELECT count(*) AS total, coalesce(avg(c.token_length), 0) AS average "
                + LEXICAL_FROM + " AND c.term_counts IS NOT NULL",
                (user_id, self.model_version),
            )).fetchone())
            total = stats["total"]
            if not total:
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
        scored = []
        for row in rows:
            value = lexical.score(tokens, row["term_counts"] or {}, row["token_length"] or 0,
                                  float(stats["average"]), frequency, total)
            if value > 0:
                scored.append((value, row))
        scored.sort(key=lambda item: (-item[0], str(item[1]["chunk_id"])))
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
            term_counts, token_length = lexical.counts(f"{section}\n{text}")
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

    async def register(self, user_id, filename, kind, file_type, object_key, document_id, revision_id, replace,
                       *, local_upload=False, user_limit=None, connection=None):
        async with (self.pool.connection() if connection is None else nullcontext(connection)) as conn:
            # Recheck under the admission lock: another upload or deletion may have committed during storage I/O.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate_rag_ingest_admission'))")
            await self.check_admission(conn, user_id, document_id, replace, user_limit, lock=True)
            counts = await (await conn.execute("""
                SELECT count(*) AS pending FROM interviewmate_rag.knowledge_revisions
                WHERE index_status IN ('queued', 'processing')
            """)).fetchone()
            if counts["pending"] >= self.document_capacity:
                raise QueueFull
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
                    (user_id, document_id, revision_id, filename, object_key, kind, file_type, index_status, local_upload)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued', %s)
            """, (user_id, document_id, revision_id, filename, object_key, kind, file_type, local_upload))
            return await (await conn.execute(DOCUMENT_LIST + " AND d.document_id = %s",
                                             (user_id, document_id))).fetchone()

    async def delete_document(self, user_id, document_id):
        key = (user_id, document_id)
        async with self.pool.connection() as conn:
            doc = await (await conn.execute("""
                SELECT 1 FROM interviewmate_rag.knowledge_documents
                WHERE (user_id, document_id) = (%s, %s) FOR UPDATE
            """, key)).fetchone()
            if not doc:
                raise DocumentMissing
            await conn.execute("""
                SELECT revision_id FROM interviewmate_rag.knowledge_revisions
                WHERE (user_id, document_id) = (%s, %s) FOR UPDATE
            """, key)
            await conn.execute("""
                INSERT INTO interviewmate_rag.file_cleanup (revision_id, object_key, delete_object)
                SELECT revision_id, object_key, true FROM interviewmate_rag.knowledge_revisions
                WHERE (user_id, document_id) = (%s, %s)
                ON CONFLICT (revision_id) DO UPDATE SET delete_object = true, available_at = now()
            """, key)
            for table in ("knowledge_chunks", "knowledge_revisions", "knowledge_documents"):
                await conn.execute(f"DELETE FROM {SCHEMA}.{table} WHERE (user_id, document_id) = (%s, %s)", key)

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
            return await (await conn.execute(f"""
                WITH job AS (
                    SELECT user_id, document_id, revision_id
                    FROM interviewmate_rag.knowledge_revisions
                    WHERE {scope} AND ((index_status = 'queued' AND available_at <= now())
                       OR (index_status = 'processing' AND lease_until <= now() AND attempt < %s))
                    ORDER BY available_at, created_at, revision_id
                    LIMIT 1 {lock}
                )
                UPDATE interviewmate_rag.knowledge_revisions r
                SET index_status = 'processing', attempt = r.attempt + 1, claim_token = %s,
                    lease_until = now() + make_interval(secs => %s), error_code = NULL
                FROM job
                WHERE (r.user_id, r.document_id, r.revision_id) = (job.user_id, job.document_id, job.revision_id)
                RETURNING r.user_id, r.document_id, r.revision_id, r.object_key, r.filename, r.file_type,
                          r.attempt, r.claim_token, r.local_upload
            """, (*(identity or ()), MAX_ATTEMPTS, uuid4(), LEASE_SECONDS))).fetchone()

    @staticmethod
    def claimed_key(job):
        return tuple(job[key] for key in ("user_id", "document_id", "revision_id", "claim_token"))

    async def renew(self, job):
        async with self.pool.connection() as conn:
            updated = await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions SET lease_until = now() + make_interval(secs => %s)
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
                  AND index_status = 'processing'
            """, (LEASE_SECONDS, *self.claimed_key(job)))
            return updated.rowcount == 1

    async def publish(self, job, chunks, embeddings, *, bundle=None):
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
                manifest=json.loads((bundle/"document.json").read_text(encoding="utf8"))
                blocks=read_lines(bundle/"blocks.jsonl")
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
                for a in manifest["assets"]:
                    payload=await asyncio.to_thread((bundle/a["path"]).read_bytes)
                    await conn.execute("""
                        INSERT INTO interviewmate_rag.knowledge_source_assets(user_id,document_id,revision_id,asset_id,mime,payload)
                        VALUES (%s,%s,%s,%s,%s,%s)
                    """,(*key[:3],a["asset_id"],a["mime"],payload))
            async with conn.cursor() as cursor:
                await cursor.executemany("""
                    INSERT INTO interviewmate_rag.knowledge_chunks
                        (user_id, document_id, revision_id, chunk_id, section_title, content,
                         term_counts, token_length, embedding, embedding_model_version, chunk_index, provenance)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::vector, %s, %s,%s::jsonb)
                """, self._chunk_rows(key, chunks, embeddings))
            await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                SET index_status = 'ready', embedding_model_version = %s, chunk_count = %s,
                    claim_token = NULL, lease_until = NULL
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
            """, (self.model_version, len(chunks), *key))
            await conn.execute("""
                UPDATE interviewmate_rag.knowledge_documents SET active_revision_id = %s
                WHERE (user_id, document_id, latest_revision_id) = (%s, %s, %s)
            """, (key[2], *key[:3]))
            if job.get("local_upload"):
                await conn.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id, object_key, delete_object)
                    VALUES (%s, %s, false) ON CONFLICT DO NOTHING
                """, (job["revision_id"], job["object_key"]))
            return True

    async def fail(self, job, code, *, retry):
        can_retry = retry and job["attempt"] < MAX_ATTEMPTS
        async with self.pool.connection() as conn:
            updated = await conn.execute("""
                UPDATE interviewmate_rag.knowledge_revisions
                SET index_status = %s, error_code = %s, available_at = now() + make_interval(secs => %s),
                    claim_token = NULL, lease_until = NULL, broker_sent_at = NULL
                WHERE (user_id, document_id, revision_id, claim_token) = (%s, %s, %s, %s)
                  AND index_status = 'processing'
            """, ("queued" if can_retry else "failed", code, 5 * job["attempt"], *self.claimed_key(job)))
            if updated.rowcount and not can_retry and job.get("local_upload"):
                await conn.execute("""
                    INSERT INTO interviewmate_rag.file_cleanup (revision_id, object_key, delete_object)
                    VALUES (%s, %s, false) ON CONFLICT DO NOTHING
                """, (job["revision_id"], job["object_key"]))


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

    async def get(self, key):
        def read():
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            with response["Body"] as body:
                return body.read(MAX_FILE_BYTES + 1)
        return await asyncio.to_thread(read)

    async def delete(self, key):
        await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
