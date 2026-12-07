-- Restore old-writer compatibility only before object-backed revisions are in use.
BEGIN;
SET LOCAL lock_timeout = '3s';
LOCK TABLE interviewmate_rag.knowledge_revisions, interviewmate_rag.file_cleanup,
    interviewmate_rag.knowledge_source_assets IN ACCESS EXCLUSIVE MODE;
DO $$
BEGIN
    IF EXISTS (SELECT FROM interviewmate_rag.knowledge_source_assets WHERE object_key IS NOT NULL)
       OR EXISTS (SELECT FROM interviewmate_rag.file_cleanup WHERE asset_prefix IS NOT NULL)
       OR EXISTS (SELECT FROM interviewmate_rag.knowledge_revisions WHERE index_status IN ('queued','processing','failed'))
    THEN
        RAISE EXCEPTION 'Keep the object-aware worker and cleaner; revisions or cleanup are outstanding';
    END IF;
END $$;
ALTER TABLE interviewmate_rag.knowledge_source_assets ADD COLUMN IF NOT EXISTS payload bytea,
    ALTER COLUMN object_key DROP NOT NULL, ALTER COLUMN size_bytes DROP NOT NULL,
    ALTER COLUMN asset_kind DROP NOT NULL;
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='interviewmate_rag.knowledge_source_assets'::regclass
                   AND conname='asset_has_source') THEN
        ALTER TABLE interviewmate_rag.knowledge_source_assets ADD CONSTRAINT asset_has_source
            CHECK (payload IS NOT NULL OR object_key IS NOT NULL);
    END IF;
END $$;
COMMIT;
