BEGIN;
ALTER TABLE interviewmate_rag.knowledge_chunks
    ADD COLUMN IF NOT EXISTS term_counts jsonb,
    ADD COLUMN IF NOT EXISTS token_length integer;
COMMIT;