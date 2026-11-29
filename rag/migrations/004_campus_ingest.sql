BEGIN;
ALTER TABLE interviewmate_rag.knowledge_revisions
    ADD COLUMN IF NOT EXISTS local_upload boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS broker_sent_at timestamptz;

-- Uploads are identified by server-generated revision IDs. A deletion can
-- commit immediately even when MinIO is unavailable or a task is running.
CREATE TABLE IF NOT EXISTS interviewmate_rag.file_cleanup (
    revision_id uuid PRIMARY KEY,
    object_key text NOT NULL,
    delete_object boolean NOT NULL,
    available_at timestamptz NOT NULL DEFAULT now()
);
COMMIT;
