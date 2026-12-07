-- Phase 2: atomic batch admission, staged files, per-user/global quotas, task leases.
-- Additive only. Phase 1 code can still read/write its existing tables if this
-- migration is applied before a rollback; no destructive down migration is used.
BEGIN;
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_staged_files (
    stage_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    filename text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('reference', 'experience')),
    file_type text NOT NULL CHECK (file_type IN ('pdf', 'docx', 'md')),
    object_key text NOT NULL UNIQUE,
    size_bytes bigint NOT NULL CHECK (size_bytes > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    consumed_at timestamptz,
    batch_id uuid
);
CREATE INDEX IF NOT EXISTS knowledge_staged_active_user
    ON interviewmate_rag.knowledge_staged_files (user_id, expires_at)
    WHERE consumed_at IS NULL;

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_batches (
    batch_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    idempotency_key uuid NOT NULL,
    payload_sha256 text NOT NULL CHECK (length(payload_sha256) = 64),
    status text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'processing', 'completed', 'partial', 'failed', 'cancelled')),
    operation_count smallint NOT NULL CHECK (operation_count BETWEEN 1 AND 20),
    submitted_day date NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    UNIQUE (user_id, idempotency_key)
);
CREATE UNIQUE INDEX IF NOT EXISTS knowledge_batches_one_unfinished_user
    ON interviewmate_rag.knowledge_batches (user_id)
    WHERE status IN ('queued', 'processing');
CREATE INDEX IF NOT EXISTS knowledge_batches_active
    ON interviewmate_rag.knowledge_batches (created_at)
    WHERE status IN ('queued', 'processing');
CREATE INDEX IF NOT EXISTS knowledge_batches_history_user
    ON interviewmate_rag.knowledge_batches (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_batch_operations (
    batch_id uuid NOT NULL REFERENCES interviewmate_rag.knowledge_batches (batch_id) ON DELETE CASCADE,
    operation_index smallint NOT NULL CHECK (operation_index BETWEEN 0 AND 19),
    op text NOT NULL CHECK (op IN ('add', 'replace', 'delete')),
    stage_id uuid,
    document_id uuid,
    kind text CHECK (kind IN ('reference', 'experience')),
    revision_id uuid,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'queued', 'processing', 'ready', 'failed', 'deleted', 'cancelled')),
    error_code text,
    created_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    finished_at timestamptz,
    PRIMARY KEY (batch_id, operation_index)
);
CREATE INDEX IF NOT EXISTS knowledge_batch_operations_revision
    ON interviewmate_rag.knowledge_batch_operations (revision_id)
    WHERE revision_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_batch_daily_quota (
    user_id text NOT NULL,
    quota_day date NOT NULL,
    used smallint NOT NULL DEFAULT 0 CHECK (used >= 0),
    PRIMARY KEY (user_id, quota_day)
);

CREATE TABLE IF NOT EXISTS interviewmate_rag.task_locks (
    task_name text PRIMARY KEY,
    owner text NOT NULL,
    acquired_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS task_locks_expiry ON interviewmate_rag.task_locks (expires_at);

ALTER TABLE interviewmate_rag.knowledge_revisions
    ADD COLUMN IF NOT EXISTS batch_id uuid,
    ADD COLUMN IF NOT EXISTS batch_operation_index smallint;

CREATE INDEX IF NOT EXISTS knowledge_revisions_batch
    ON interviewmate_rag.knowledge_revisions (batch_id, batch_operation_index)
    WHERE batch_id IS NOT NULL;

COMMIT;
