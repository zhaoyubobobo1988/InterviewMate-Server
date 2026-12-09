-- Rollback is intentionally conservative: keep version rows (they are inert for
-- older code) and only drop the additive columns/indexes that older code ignores.
BEGIN;
SET LOCAL lock_timeout = '5s';
-- For a fresh, unused migration only. For a live rollback, retain additive columns.
LOCK TABLE interviewmate_rag.knowledge_staged_files, interviewmate_rag.knowledge_batches,
           interviewmate_rag.knowledge_revisions IN ACCESS EXCLUSIVE MODE;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM interviewmate_rag.knowledge_batches WHERE draft_id IS NOT NULL)
       OR EXISTS (SELECT 1 FROM interviewmate_rag.knowledge_staged_files WHERE draft_id IS NOT NULL)
       OR EXISTS (SELECT 1 FROM interviewmate_rag.knowledge_revisions WHERE retry_count > 0) THEN
        RAISE EXCEPTION 'New knowledge data present. Roll back application only and keep schema 012.';
    END IF;
END $$;
DROP INDEX IF EXISTS interviewmate_rag.knowledge_batches_draft;
DROP INDEX IF EXISTS interviewmate_rag.knowledge_staged_draft;
ALTER TABLE interviewmate_rag.knowledge_batches DROP COLUMN IF EXISTS draft_id;
ALTER TABLE interviewmate_rag.knowledge_staged_files DROP COLUMN IF EXISTS draft_id;
ALTER TABLE interviewmate_rag.knowledge_revisions
    DROP COLUMN IF EXISTS retry_count,
    DROP COLUMN IF EXISTS stage;
COMMIT;
