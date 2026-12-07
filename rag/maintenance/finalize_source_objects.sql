-- Run after all writers and the file cleaner use object storage. No backfill or data deletion.
BEGIN;
SET LOCAL lock_timeout = '3s';
LOCK TABLE interviewmate_rag.knowledge_source_assets IN ACCESS EXCLUSIVE MODE;
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid='interviewmate_rag.knowledge_source_assets'::regclass
               AND attname='payload' AND NOT attisdropped) THEN
        IF EXISTS (SELECT FROM interviewmate_rag.knowledge_source_assets WHERE payload IS NOT NULL) THEN
            RAISE EXCEPTION 'Legacy bytes remain; transfer and verify each object before finalization';
        END IF;
    END IF;
END $$;
ALTER TABLE interviewmate_rag.knowledge_source_assets
    ALTER COLUMN object_key SET NOT NULL, ALTER COLUMN size_bytes SET NOT NULL,
    ALTER COLUMN asset_kind SET NOT NULL, DROP CONSTRAINT IF EXISTS asset_has_source,
    DROP COLUMN IF EXISTS payload;
COMMIT;
