-- One row per actual request. Retries share a question, not a request ID.
CREATE TABLE interviewmate.analysis_requests (
    archive_id uuid PRIMARY KEY,
    user_id uuid NOT NULL,
    interview_session_id uuid NOT NULL,
    question_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('asr', 'answer')),
    request_id text NOT NULL,
    status text NOT NULL CHECK (status IN ('success', 'failed', 'interrupted')),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    source text, client_version text, model text, style text, client_request_id text,
    question text, transcript text, answer text, error_code text,
    audio_bytes bigint, duration_ms bigint, elapsed_ms bigint, first_body_ms bigint,
    generation_ms bigint, tokens bigint, metrics jsonb NOT NULL DEFAULT '{}',
    object_key text,
    audio_ready boolean NOT NULL DEFAULT false CHECK (NOT audio_ready OR object_key IS NOT NULL),
    FOREIGN KEY (user_id, interview_session_id)
        REFERENCES interviewmate.interview_sessions (user_id, interview_session_id),
    UNIQUE (user_id, interview_session_id, kind, request_id)
);
CREATE INDEX analysis_requests_question_idx
    ON interviewmate.analysis_requests (user_id, interview_session_id, question_id, created_at);
CREATE INDEX analysis_requests_time_idx ON interviewmate.analysis_requests (created_at);

-- Includes sessions with work still in flight, even when they have no archive rows yet.
CREATE TABLE interviewmate.analysis_erased_sessions (
    interview_session_id uuid PRIMARY KEY REFERENCES interviewmate.interview_sessions,
    erased_at timestamptz NOT NULL DEFAULT statement_timestamp()
);
CREATE TABLE interviewmate.analysis_object_deletions (
    object_key text PRIMARY KEY,
    attempts integer NOT NULL DEFAULT 0,
    next_attempt_at timestamptz NOT NULL DEFAULT statement_timestamp()
);
CREATE INDEX analysis_object_deletions_due ON interviewmate.analysis_object_deletions (next_attempt_at);

CREATE TABLE interviewmate.analysis_audit (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    actor text NOT NULL, action text NOT NULL CHECK (action IN ('read', 'play', 'erase_user', 'erase_session')),
    user_id uuid NOT NULL, interview_session_id uuid, archive_id uuid, reason text
);
CREATE TABLE interviewmate.analysis_access (
    user_id uuid PRIMARY KEY REFERENCES interviewmate.users,
    can_review boolean NOT NULL DEFAULT false,
    can_erase boolean NOT NULL DEFAULT false
);
