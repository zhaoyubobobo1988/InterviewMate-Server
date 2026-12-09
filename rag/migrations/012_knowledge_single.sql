-- Campus single-library backend: draft staging, monotonic knowledge version,
-- actual processing stages, manual retry/cancel and fail-closed readiness.
BEGIN;
SET LOCAL lock_timeout = '5s';

ALTER TABLE interviewmate_rag.knowledge_revisions
    ADD COLUMN IF NOT EXISTS stage text NOT NULL DEFAULT 'queued'
        CHECK (stage IN ('queued','parsing','chunking','embedding','publishing','ready','failed')),
    ADD COLUMN IF NOT EXISTS retry_count smallint NOT NULL DEFAULT 0
        CHECK (retry_count BETWEEN 0 AND 100);

UPDATE interviewmate_rag.knowledge_revisions
   SET stage = CASE index_status
       WHEN 'ready' THEN 'ready'
       WHEN 'failed' THEN 'failed'
       WHEN 'processing' THEN 'parsing'
       ELSE 'queued' END
 WHERE stage = 'queued' AND index_status <> 'queued';

ALTER TABLE interviewmate_rag.knowledge_staged_files
    ADD COLUMN IF NOT EXISTS draft_id uuid;
ALTER TABLE interviewmate_rag.knowledge_batches
    ADD COLUMN IF NOT EXISTS draft_id uuid;

CREATE INDEX IF NOT EXISTS knowledge_staged_draft
    ON interviewmate_rag.knowledge_staged_files (user_id, draft_id)
    WHERE consumed_at IS NULL;
CREATE INDEX IF NOT EXISTS knowledge_batches_draft
    ON interviewmate_rag.knowledge_batches (user_id, draft_id);

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_versions (
    user_id text PRIMARY KEY,
    version bigint NOT NULL DEFAULT 0 CHECK (version >= 0),
    updated_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO interviewmate_rag.knowledge_versions (user_id, version)
SELECT DISTINCT user_id, 0 FROM interviewmate_rag.knowledge_documents
ON CONFLICT (user_id) DO NOTHING;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'impr_django') THEN
        GRANT SELECT, INSERT, UPDATE ON interviewmate_rag.knowledge_versions TO impr_django;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'impr_read') THEN
        GRANT SELECT ON interviewmate_rag.knowledge_versions TO impr_read;
    END IF;
END $$;
COMMIT;
