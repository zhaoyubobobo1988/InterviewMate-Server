"""PostgreSQL-only batch finalization and finite task leases.

The Business API owns admission; this module is shared by the API and the
Indexer so a finish/fail transition and the batch state change are one SQL
transaction.  It has no Django or Celery imports.
"""

from __future__ import annotations

MAX_BATCHES = 400


async def refresh_batch(conn, batch_id):
    """Recompute one batch after taking its parent row lock.

    The explicit lock is a separate statement on purpose.  Under READ COMMITTED,
    evaluating a count CTE in the same UPDATE statement uses the snapshot taken
    before the parent lock wait; two workers finishing the final two operations
    could then both see the other operation as unfinished.  Locking the parent
    first makes the next statement see every committed sibling operation.
    """
    parent = await (await conn.execute("""
        SELECT 1 FROM interviewmate_rag.knowledge_batches WHERE batch_id = %s FOR UPDATE
    """, (batch_id,))).fetchone()
    if parent is None:
        return
    await conn.execute("""
        WITH counts AS (
            SELECT count(*) AS total,
                   count(*) FILTER (WHERE status IN ('ready','deleted')) AS success,
                   count(*) FILTER (WHERE status = 'failed') AS failed,
                   count(*) FILTER (WHERE status = 'cancelled') AS cancelled,
                   count(*) FILTER (WHERE status IN ('pending','queued','processing')) AS unfinished,
                   count(*) FILTER (WHERE status = 'processing') AS processing
            FROM interviewmate_rag.knowledge_batch_operations
            WHERE batch_id = %s
        )
        UPDATE interviewmate_rag.knowledge_batches b
           SET status = CASE
                   WHEN c.total = 0 THEN 'failed'
                   WHEN c.unfinished > 0 AND c.processing > 0 THEN 'processing'
                   WHEN c.unfinished > 0 THEN 'queued'
                   WHEN c.failed > 0 AND c.success = 0 THEN 'failed'
                   WHEN c.failed = 0 AND c.success = 0 AND c.cancelled > 0 THEN 'cancelled'
                   WHEN c.failed > 0 OR c.cancelled > 0 THEN 'partial'
                   ELSE 'completed'
               END,
               completed_at = CASE WHEN c.unfinished = 0 THEN coalesce(b.completed_at, now()) ELSE NULL END
          FROM counts c
         WHERE b.batch_id = %s
           AND b.status IN ('queued','processing','partial','failed')
    """, (batch_id, batch_id))


async def mark_operation(conn, batch_id, operation_index, status, *, revision_id=None,
                         error_code=None, started=False, finished=False):
    """Move one operation; callers must update the revision/doc in the same transaction."""
    await conn.execute("""
        UPDATE interviewmate_rag.knowledge_batch_operations
           SET status = %s,
               revision_id = coalesce(%s, revision_id),
               error_code = %s,
               started_at = CASE WHEN %s THEN coalesce(started_at, now()) ELSE started_at END,
               finished_at = CASE WHEN %s THEN now() ELSE NULL END
         WHERE batch_id = %s AND operation_index = %s
    """, (status, revision_id, error_code, started, finished, batch_id, operation_index))
    await refresh_batch(conn, batch_id)


async def reconcile_operations(conn):
    """Fail operations whose revision disappeared (for example a delete won a race)."""
    await conn.execute("""
        UPDATE interviewmate_rag.knowledge_batch_operations o
           SET status = 'failed', error_code = 'revision_missing', finished_at = now()
          FROM interviewmate_rag.knowledge_batches b
         WHERE b.batch_id = o.batch_id
           AND o.status IN ('queued','processing')
           AND o.revision_id IS NOT NULL
           AND NOT EXISTS (
               SELECT 1 FROM interviewmate_rag.knowledge_revisions r
               WHERE r.user_id = b.user_id
                 AND r.document_id = o.document_id
                 AND r.revision_id = o.revision_id
           )
    """)


async def refresh_active_batches(pool, limit=100):
    async with pool.connection() as conn:
        await reconcile_operations(conn)
        rows = await (await conn.execute("""
            SELECT batch_id FROM interviewmate_rag.knowledge_batches
            WHERE status IN ('queued','processing') ORDER BY created_at LIMIT %s
        """, (limit,))).fetchall()
        for row in rows:
            await refresh_batch(conn, row["batch_id"])
        return len(rows)


async def acquire_task_lock(conn, name, owner, ttl_seconds, schema="interviewmate_rag"):
    """Acquire/renew a finite lease; commits are the caller's responsibility."""
    if schema not in {"interviewmate", "interviewmate_rag"}:
        raise ValueError("invalid task lock schema")
    row = await (await conn.execute(f"""
        INSERT INTO {schema}.task_locks (task_name, owner, acquired_at, expires_at)
        VALUES (%s, %s, now(), now() + make_interval(secs => %s))
        ON CONFLICT (task_name) DO UPDATE
           SET owner = excluded.owner, acquired_at = excluded.acquired_at, expires_at = excluded.expires_at
         WHERE {schema}.task_locks.expires_at <= now()
        RETURNING task_name
    """, (name, owner, ttl_seconds))).fetchone()
    return row is not None


async def release_task_lock(conn, name, owner, schema="interviewmate_rag"):
    if schema not in {"interviewmate", "interviewmate_rag"}:
        raise ValueError("invalid task lock schema")
    await conn.execute(f"""
        DELETE FROM {schema}.task_locks WHERE task_name=%s AND owner=%s
    """, (name, owner))
