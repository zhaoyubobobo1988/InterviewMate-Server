BEGIN;
ALTER TABLE interviewmate_rag.knowledge_revisions ADD COLUMN IF NOT EXISTS evidence_manifest jsonb;
ALTER TABLE interviewmate_rag.knowledge_chunks ADD COLUMN IF NOT EXISTS provenance jsonb;
CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_blocks (
    user_id text NOT NULL, document_id uuid NOT NULL, revision_id uuid NOT NULL,
    block_id uuid NOT NULL, content text NOT NULL, metadata jsonb NOT NULL,
    PRIMARY KEY (user_id, document_id, revision_id, block_id),
    FOREIGN KEY (user_id, document_id, revision_id) REFERENCES interviewmate_rag.knowledge_revisions
        (user_id, document_id, revision_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_source_assets (
    user_id text NOT NULL, document_id uuid NOT NULL, revision_id uuid NOT NULL,
    asset_id text NOT NULL, mime text NOT NULL, payload bytea NOT NULL,
    PRIMARY KEY (user_id, document_id, revision_id, asset_id),
    FOREIGN KEY (user_id, document_id, revision_id) REFERENCES interviewmate_rag.knowledge_revisions
        (user_id, document_id, revision_id) ON DELETE CASCADE
);
COMMIT;
