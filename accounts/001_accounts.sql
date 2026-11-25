CREATE TABLE interviewmate.users (
    user_id uuid PRIMARY KEY,
    phone_e164 text NOT NULL UNIQUE CHECK (phone_e164 ~ '^[+][1-9][0-9]{1,14}$'),
    wechat_open_id text NOT NULL UNIQUE,
    nickname text NOT NULL,
    status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled')),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp()
);

CREATE TABLE interviewmate.user_devices (
    device_binding_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES interviewmate.users (user_id),
    device_credential_hash bytea NOT NULL,
    device_name text NOT NULL,
    slot_no smallint NOT NULL CHECK (slot_no BETWEEN 1 AND 3),
    bound_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    last_login_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    unbound_at timestamptz,
    UNIQUE (user_id, device_credential_hash),
    UNIQUE (user_id, device_binding_id),
    CHECK (last_login_at >= bound_at),
    CHECK (unbound_at IS NULL OR unbound_at >= bound_at)
);

CREATE UNIQUE INDEX user_devices_active_slot_uidx
    ON interviewmate.user_devices (user_id, slot_no)
    WHERE unbound_at IS NULL;

CREATE TABLE interviewmate.login_sessions (
    login_session_id uuid PRIMARY KEY,
    user_id uuid NOT NULL,
    device_binding_id uuid NOT NULL,
    token_hash bytea NOT NULL UNIQUE,
    issued_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    expires_at timestamptz NOT NULL,
    revoked_at timestamptz,
    FOREIGN KEY (user_id, device_binding_id)
        REFERENCES interviewmate.user_devices (user_id, device_binding_id),
    UNIQUE (user_id, device_binding_id, login_session_id),
    CHECK (expires_at > issued_at),
    CHECK (revoked_at IS NULL OR revoked_at >= issued_at)
);

CREATE INDEX login_sessions_unrevoked_binding_idx
    ON interviewmate.login_sessions (user_id, device_binding_id)
    WHERE revoked_at IS NULL;

CREATE TABLE interviewmate.admin_audit_log (
    admin_action_id uuid PRIMARY KEY,
    actor_identifier text NOT NULL CHECK (btrim(actor_identifier) <> ''),
    target_user_id uuid NOT NULL REFERENCES interviewmate.users (user_id),
    device_binding_id uuid,
    action text NOT NULL CHECK (action IN ('account_disable', 'account_restore', 'device_unbind')),
    reason text,
    before_values jsonb,
    after_values jsonb,
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    UNIQUE (target_user_id, admin_action_id),
    FOREIGN KEY (target_user_id, device_binding_id)
        REFERENCES interviewmate.user_devices (user_id, device_binding_id),
    CHECK (action <> 'device_unbind' OR device_binding_id IS NOT NULL)
);

CREATE INDEX admin_audit_log_target_history_idx
    ON interviewmate.admin_audit_log (target_user_id, created_at DESC);
