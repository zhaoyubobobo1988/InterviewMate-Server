ALTER TABLE interviewmate.interview_sessions
    ADD COLUMN start_request_id uuid,
    ADD COLUMN last_heartbeat_seq bigint NOT NULL DEFAULT 0 CHECK (last_heartbeat_seq >= 0),
    ADD COLUMN authorized_until timestamptz,
    ADD COLUMN reserved_seconds bigint NOT NULL DEFAULT 0 CHECK (reserved_seconds >= 0),
    ADD CONSTRAINT interview_start_request_unique UNIQUE (login_session_id, start_request_id);

UPDATE interviewmate.interview_sessions AS s
SET reserved_seconds = budget.seconds,
    authorized_until = s.started_at + budget.seconds * interval '1 second'
FROM (
    SELECT i.interview_session_id,
           i.charged_seconds + coalesce(b.gift_seconds + b.paid_seconds, 0) AS seconds
    FROM interviewmate.interview_sessions AS i
    LEFT JOIN interviewmate.minute_balances AS b USING (user_id)
    WHERE i.ended_at IS NULL AND i.billing_mode = 'minutes'
) AS budget
WHERE s.interview_session_id = budget.interview_session_id;

DROP INDEX interviewmate.interview_sessions_running_user_idx;
CREATE UNIQUE INDEX interview_sessions_running_user_idx
    ON interviewmate.interview_sessions (user_id) WHERE ended_at IS NULL;

WITH ranked AS (
    SELECT l.login_session_id, row_number() OVER (
        PARTITION BY l.user_id
        ORDER BY (s.interview_session_id IS NOT NULL) DESC,
                 (l.expires_at > statement_timestamp()) DESC,
                 l.issued_at DESC, l.login_session_id DESC
    ) AS position
    FROM interviewmate.login_sessions l
    LEFT JOIN interviewmate.interview_sessions s
        ON s.login_session_id = l.login_session_id AND s.ended_at IS NULL
    WHERE l.revoked_at IS NULL
)
UPDATE interviewmate.login_sessions AS l SET revoked_at = statement_timestamp()
FROM ranked AS r WHERE l.login_session_id = r.login_session_id AND r.position > 1;

CREATE UNIQUE INDEX login_sessions_one_unrevoked_user_idx
    ON interviewmate.login_sessions (user_id) WHERE revoked_at IS NULL;

CREATE INDEX interview_sessions_last_seen_idx
    ON interviewmate.interview_sessions (last_seen_at) WHERE ended_at IS NULL;
