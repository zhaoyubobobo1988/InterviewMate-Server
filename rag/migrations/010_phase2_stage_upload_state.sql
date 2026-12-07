-- A staged upload must consume its reservation before S3 finishes.  Without
-- this persistent pending row, concurrent stage requests all observe the old
-- count and can jointly exceed the per-user staging limit.
BEGIN;
ALTER TABLE interviewmate_rag.knowledge_staged_files
    ADD COLUMN IF NOT EXISTS upload_state text NOT NULL DEFAULT 'ready';
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'interviewmate_rag.knowledge_staged_files'::regclass
          AND conname = 'knowledge_staged_files_upload_state_check'
    ) THEN
        ALTER TABLE interviewmate_rag.knowledge_staged_files
            ADD CONSTRAINT knowledge_staged_files_upload_state_check
            CHECK (upload_state IN ('pending','ready'));
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS knowledge_staged_files_active
    ON interviewmate_rag.knowledge_staged_files (user_id, expires_at)
    WHERE consumed_at IS NULL;
COMMIT;
