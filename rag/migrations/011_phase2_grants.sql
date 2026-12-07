-- The Phase 2 tables are created by the migration role.  The API uses
-- impr_django, the Indexer uses impr_worker and the legacy app role is
-- impr_app; grant only the CRUD they need.  Conditional so disposable
-- databases without those production roles can still run this migration.
DO $$
DECLARE
    role_name text;
    table_name text;
BEGIN
    FOREACH role_name IN ARRAY ARRAY['impr_django','impr_worker','impr_app'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name) THEN
            FOREACH table_name IN ARRAY ARRAY[
                'knowledge_staged_files','knowledge_batches','knowledge_batch_operations',
                'knowledge_batch_daily_quota','task_locks'
            ] LOOP
                EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON interviewmate_rag.%I TO %I',
                               table_name, role_name);
            END LOOP;
        END IF;
    END LOOP;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'impr_read') THEN
        FOREACH table_name IN ARRAY ARRAY[
            'knowledge_staged_files','knowledge_batches','knowledge_batch_operations',
            'knowledge_batch_daily_quota','task_locks'
        ] LOOP
            EXECUTE format('GRANT SELECT ON interviewmate_rag.%I TO impr_read', table_name);
        END LOOP;
    END IF;
END $$;
