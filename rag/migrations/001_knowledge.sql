BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS interviewmate_rag;

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_documents (
    user_id text NOT NULL,
    document_id uuid NOT NULL,
    latest_revision_id uuid NOT NULL,
    active_revision_id uuid,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, document_id)
);

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_revisions (
    user_id text NOT NULL,
    document_id uuid NOT NULL,
    revision_id uuid NOT NULL,
    filename text NOT NULL,
    object_key text NOT NULL UNIQUE,
    kind text NOT NULL CHECK (kind IN ('reference', 'experience')),
    file_type text NOT NULL CHECK (file_type IN ('pdf', 'docx')),
    index_status text NOT NULL CHECK (index_status IN ('queued', 'processing', 'ready', 'failed')),
    embedding_model_version text,
    attempt smallint NOT NULL DEFAULT 0,
    available_at timestamptz NOT NULL DEFAULT now(),
    lease_until timestamptz,
    claim_token uuid,
    chunk_count integer NOT NULL DEFAULT 0,
    error_code text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, document_id, revision_id),
    FOREIGN KEY (user_id, document_id)
        REFERENCES interviewmate_rag.knowledge_documents (user_id, document_id)
);

CREATE TABLE IF NOT EXISTS interviewmate_rag.knowledge_chunks (
    user_id text NOT NULL,
    document_id uuid NOT NULL,
    revision_id uuid NOT NULL,
    chunk_id uuid NOT NULL UNIQUE,
    section_title text NOT NULL,
    content text NOT NULL,
    embedding vector(2560) NOT NULL,
    embedding_model_version text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    PRIMARY KEY (user_id, document_id, revision_id, chunk_index),
    FOREIGN KEY (user_id, document_id, revision_id)
        REFERENCES interviewmate_rag.knowledge_revisions (user_id, document_id, revision_id)
);

CREATE INDEX IF NOT EXISTS knowledge_pending_jobs
    ON interviewmate_rag.knowledge_revisions (available_at, created_at)
    WHERE index_status IN ('queued', 'processing');
COMMIT;
