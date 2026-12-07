-- Expand first. Existing writers can still publish payload-only rows.
BEGIN;
SET LOCAL lock_timeout = '3s';
ALTER TABLE interviewmate_rag.file_cleanup ADD COLUMN IF NOT EXISTS asset_prefix text;
ALTER TABLE interviewmate_rag.knowledge_source_assets
    ADD COLUMN IF NOT EXISTS object_key text,
    ADD COLUMN IF NOT EXISTS size_bytes bigint,
    ADD COLUMN IF NOT EXISTS asset_kind text;
DO $$
DECLARE
    assets regclass := 'interviewmate_rag.knowledge_source_assets'::regclass;
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid=assets AND conname='asset_object_complete') THEN
        ALTER TABLE interviewmate_rag.knowledge_source_assets ADD CONSTRAINT asset_object_complete CHECK (
            (object_key IS NULL AND size_bytes IS NULL AND asset_kind IS NULL) OR
            (object_key IS NOT NULL AND length(object_key)>0 AND size_bytes IS NOT NULL AND size_bytes>=0
             AND asset_kind IS NOT NULL AND length(asset_kind)>0 AND asset_id ~ '^[0-9a-f]{64}$'));
    END IF;
    IF EXISTS (SELECT FROM pg_attribute WHERE attrelid=assets AND attname='payload' AND NOT attisdropped) THEN
        ALTER TABLE interviewmate_rag.knowledge_source_assets ALTER COLUMN payload DROP NOT NULL;
        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid=assets AND conname='asset_has_source') THEN
            ALTER TABLE interviewmate_rag.knowledge_source_assets ADD CONSTRAINT asset_has_source
                CHECK (payload IS NOT NULL OR object_key IS NOT NULL);
        END IF;
    END IF;
END $$;
COMMIT;
