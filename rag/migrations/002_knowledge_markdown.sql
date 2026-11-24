BEGIN;
ALTER TABLE interviewmate_rag.knowledge_revisions
    DROP CONSTRAINT IF EXISTS knowledge_revisions_file_type_check,
    ADD CONSTRAINT knowledge_revisions_file_type_check CHECK (file_type IN ('pdf', 'docx', 'md'));
COMMIT;
