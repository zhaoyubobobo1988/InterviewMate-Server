-- GiST equality for the user UUID in unlimited_periods_nonoverlap.
CREATE EXTENSION IF NOT EXISTS btree_gist WITH SCHEMA public;

CREATE TABLE interviewmate.login_attempts (
    attempt_id uuid PRIMARY KEY,
    oauth_state_hash bytea NOT NULL UNIQUE,
    claim_token_hash bytea NOT NULL UNIQUE,
    device_credential_hash bytea NOT NULL,
    wechat_open_id text,
    wechat_nickname text,
    phone_e164 text,
    sms_request_ref text,
    phone_verified_at timestamptz,
    user_id uuid REFERENCES interviewmate.users (user_id),
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at timestamptz NOT NULL,
    claimed_at timestamptz,
    CONSTRAINT login_attempts_expiration CHECK (expires_at > created_at),
    CONSTRAINT login_attempts_phone_verification CHECK (
        phone_verified_at IS NULL
        OR (phone_e164 IS NOT NULL AND sms_request_ref IS NOT NULL)
    ),
    CONSTRAINT login_attempts_claim CHECK (
        claimed_at IS NULL
        OR (user_id IS NOT NULL AND claimed_at >= created_at AND claimed_at < expires_at)
    )
);

CREATE INDEX login_attempts_expiration_idx ON interviewmate.login_attempts (expires_at);

-- Keep existing audit actions and add the actions referenced by membership records.
ALTER TABLE interviewmate.admin_audit_log
    DROP CONSTRAINT admin_audit_log_action_check,
    ADD CONSTRAINT admin_audit_log_action_check CHECK (action IN (
        'account_disable', 'account_restore', 'device_unbind',
        'gift_minutes', 'grant_trial', 'refund_register', 'refund_apply'
    )),
    ADD CONSTRAINT admin_audit_log_grant_reason_check CHECK (
        action NOT IN ('gift_minutes', 'grant_trial')
        OR (reason IS NOT NULL AND btrim(reason) <> '')
    );

CREATE TABLE interviewmate.billing_prices (
    purchase_type text PRIMARY KEY CHECK (purchase_type IN ('monthly', 'minutes')),
    valid_days integer CHECK (valid_days > 0),
    unit_price_fen bigint CHECK (unit_price_fen > 0),
    updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((purchase_type = 'monthly') = (valid_days IS NOT NULL))
);

CREATE TABLE interviewmate.payment_orders (
    order_no text PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES interviewmate.users (user_id),
    purchase_type text NOT NULL REFERENCES interviewmate.billing_prices (purchase_type),
    valid_days integer CHECK (valid_days > 0),
    purchased_minutes integer CHECK (purchased_minutes > 0),
    unit_price_fen bigint NOT NULL CHECK (unit_price_fen > 0),
    amount_fen bigint NOT NULL CHECK (amount_fen > 0),
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'paid', 'closed')),
    wechat_transaction_id text UNIQUE,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    checkout_expires_at timestamptz NOT NULL,
    paid_at timestamptz,
    applied_at timestamptz,
    UNIQUE (user_id, order_no),
    UNIQUE (user_id, order_no, purchase_type),
    CHECK (checkout_expires_at > created_at),
    CONSTRAINT payment_orders_purchase_snapshot CHECK (
        (purchase_type = 'monthly' AND valid_days IS NOT NULL
            AND purchased_minutes IS NULL AND amount_fen = unit_price_fen)
        OR (purchase_type = 'minutes' AND valid_days IS NULL
            AND purchased_minutes IS NOT NULL
            AND amount_fen = unit_price_fen::numeric * purchased_minutes)
    ),
    CONSTRAINT payment_orders_payment_details CHECK (
        (status = 'paid'
            AND wechat_transaction_id IS NOT NULL AND paid_at IS NOT NULL)
        OR (status IN ('pending', 'closed')
            AND wechat_transaction_id IS NULL AND paid_at IS NULL AND applied_at IS NULL)
    ),
    CHECK (applied_at IS NULL OR applied_at >= created_at)
);

CREATE INDEX payment_orders_user_history_idx
    ON interviewmate.payment_orders (user_id, created_at DESC);

CREATE UNIQUE INDEX payment_orders_pending_monthly_uidx ON interviewmate.payment_orders (user_id)
    WHERE purchase_type = 'monthly' AND status = 'pending';

CREATE TABLE interviewmate.unlimited_periods (
    period_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES interviewmate.users (user_id),
    period_type text NOT NULL CHECK (period_type IN ('monthly', 'trial')),
    payment_order_no text UNIQUE,
    admin_action_id uuid UNIQUE,
    starts_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    ended_early_at timestamptz,
    UNIQUE (user_id, period_id),
    FOREIGN KEY (user_id, payment_order_no, period_type)
        REFERENCES interviewmate.payment_orders (user_id, order_no, purchase_type),
    FOREIGN KEY (user_id, admin_action_id)
        REFERENCES interviewmate.admin_audit_log (target_user_id, admin_action_id),
    CONSTRAINT unlimited_periods_source CHECK (
        (period_type = 'monthly' AND payment_order_no IS NOT NULL AND admin_action_id IS NULL)
        OR (period_type = 'trial' AND payment_order_no IS NULL AND admin_action_id IS NOT NULL)
    ),
    CHECK (expires_at > starts_at),
    CHECK (ended_early_at IS NULL OR (ended_early_at >= starts_at AND ended_early_at <= expires_at)),
    CONSTRAINT unlimited_periods_nonoverlap EXCLUDE USING gist (
        user_id WITH =,
        tstzrange(starts_at, COALESCE(ended_early_at, expires_at), '[)') WITH &&
    )
);

CREATE TABLE interviewmate.minute_balances (
    user_id uuid PRIMARY KEY REFERENCES interviewmate.users (user_id),
    paid_seconds bigint NOT NULL DEFAULT 0 CHECK (paid_seconds >= 0),
    gift_seconds bigint NOT NULL DEFAULT 0 CHECK (gift_seconds >= 0),
    updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE interviewmate.refund_records (
    refund_record_id uuid PRIMARY KEY,
    user_id uuid NOT NULL,
    payment_order_no text NOT NULL,
    purchase_type text NOT NULL,
    wechat_refund_id text NOT NULL UNIQUE,
    amount_fen bigint NOT NULL CHECK (amount_fen > 0),
    unused_seconds bigint NOT NULL CHECK (unused_seconds > 0),
    calculated_at timestamptz NOT NULL,
    refunded_at timestamptz NOT NULL,
    registration_action_id uuid NOT NULL UNIQUE,
    adjustment_status text NOT NULL DEFAULT 'needs_review'
        CHECK (adjustment_status IN ('needs_review', 'applied')),
    adjustment_action_id uuid UNIQUE,
    applied_at timestamptz,
    UNIQUE (user_id, refund_record_id),
    FOREIGN KEY (user_id, payment_order_no, purchase_type)
        REFERENCES interviewmate.payment_orders (user_id, order_no, purchase_type),
    FOREIGN KEY (user_id, registration_action_id)
        REFERENCES interviewmate.admin_audit_log (target_user_id, admin_action_id),
    FOREIGN KEY (user_id, adjustment_action_id)
        REFERENCES interviewmate.admin_audit_log (target_user_id, admin_action_id),
    CHECK (calculated_at <= refunded_at),
    CONSTRAINT refund_records_adjustment_details CHECK (
        (adjustment_status = 'needs_review' AND adjustment_action_id IS NULL AND applied_at IS NULL)
        OR (adjustment_status = 'applied' AND adjustment_action_id IS NOT NULL
            AND applied_at IS NOT NULL AND applied_at >= refunded_at)
    )
);

CREATE INDEX refund_records_order_history_idx
    ON interviewmate.refund_records (payment_order_no, refunded_at DESC);

CREATE UNIQUE INDEX refund_records_applied_monthly_uidx
    ON interviewmate.refund_records (payment_order_no)
    WHERE purchase_type = 'monthly' AND adjustment_status = 'applied';

CREATE TABLE interviewmate.interview_sessions (
    interview_session_id uuid PRIMARY KEY,
    user_id uuid NOT NULL,
    device_binding_id uuid NOT NULL,
    login_session_id uuid NOT NULL,
    billing_mode text NOT NULL CHECK (billing_mode IN ('unlimited', 'minutes')),
    period_id uuid,
    started_at timestamptz NOT NULL,
    last_seen_at timestamptz NOT NULL,
    ended_at timestamptz,
    end_reason text CHECK (end_reason IN ('normal', 'disconnected', 'revoked', 'balance_exhausted')),
    elapsed_seconds bigint CHECK (elapsed_seconds >= 0),
    charged_seconds bigint NOT NULL DEFAULT 0 CHECK (charged_seconds >= 0),
    recording_object_key text UNIQUE,
    recording_expires_at timestamptz,
    recording_status text NOT NULL DEFAULT 'pending'
        CHECK (recording_status IN ('pending', 'ready', 'empty', 'failed', 'expired')),
    UNIQUE (user_id, interview_session_id),
    FOREIGN KEY (user_id, device_binding_id, login_session_id)
        REFERENCES interviewmate.login_sessions (user_id, device_binding_id, login_session_id),
    FOREIGN KEY (user_id, period_id) REFERENCES interviewmate.unlimited_periods (user_id, period_id),
    CONSTRAINT interview_sessions_billing CHECK (
        (billing_mode = 'unlimited' AND period_id IS NOT NULL AND charged_seconds = 0)
        OR (billing_mode = 'minutes' AND period_id IS NULL)
    ),
    CHECK (last_seen_at >= started_at),
    CONSTRAINT interview_sessions_settlement CHECK (
        (
            ended_at IS NULL AND end_reason IS NULL AND elapsed_seconds IS NULL
            AND recording_expires_at IS NULL AND recording_status = 'pending'
        )
        OR (
            ended_at IS NOT NULL AND ended_at >= started_at
            AND end_reason IS NOT NULL AND elapsed_seconds IS NOT NULL
            AND elapsed_seconds = floor(extract(epoch FROM ended_at - started_at))
            AND charged_seconds <= elapsed_seconds
            AND recording_expires_at IS NOT NULL
            AND recording_expires_at = ended_at + interval '720 hours'
        )
    ),
    CHECK (end_reason <> 'disconnected' OR ended_at = last_seen_at),
    CHECK (end_reason <> 'balance_exhausted' OR billing_mode = 'minutes'),
    CONSTRAINT interview_sessions_recording_key CHECK (
        (recording_status = 'ready' AND recording_object_key IS NOT NULL)
        OR (recording_status <> 'ready' AND recording_object_key IS NULL)
    )
);

CREATE UNIQUE INDEX interview_sessions_active_device_uidx
    ON interviewmate.interview_sessions (device_binding_id)
    WHERE ended_at IS NULL;

CREATE INDEX interview_sessions_user_history_idx
    ON interviewmate.interview_sessions (user_id, started_at DESC);

CREATE INDEX interview_sessions_running_user_idx
    ON interviewmate.interview_sessions (user_id)
    WHERE ended_at IS NULL;

CREATE INDEX interview_sessions_recording_expiration_idx
    ON interviewmate.interview_sessions (recording_expires_at)
    WHERE recording_status = 'ready';

CREATE TABLE interviewmate.minute_ledger (
    entry_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES interviewmate.minute_balances (user_id),
    entry_kind text NOT NULL CHECK (entry_kind IN ('purchase', 'gift', 'usage', 'refund')),
    paid_delta_seconds bigint NOT NULL DEFAULT 0,
    gift_delta_seconds bigint NOT NULL DEFAULT 0,
    payment_order_no text UNIQUE,
    admin_action_id uuid UNIQUE,
    interview_session_id uuid,
    charged_through_seconds bigint CHECK (charged_through_seconds > 0),
    refund_record_id uuid UNIQUE,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (interview_session_id, charged_through_seconds),
    FOREIGN KEY (user_id, payment_order_no)
        REFERENCES interviewmate.payment_orders (user_id, order_no),
    FOREIGN KEY (user_id, admin_action_id)
        REFERENCES interviewmate.admin_audit_log (target_user_id, admin_action_id),
    FOREIGN KEY (user_id, interview_session_id)
        REFERENCES interviewmate.interview_sessions (user_id, interview_session_id),
    FOREIGN KEY (user_id, refund_record_id)
        REFERENCES interviewmate.refund_records (user_id, refund_record_id),
    CONSTRAINT minute_ledger_one_source CHECK (
        num_nonnulls(payment_order_no, admin_action_id, interview_session_id, refund_record_id) = 1
        AND (entry_kind = 'usage') = (charged_through_seconds IS NOT NULL)
    ),
    CONSTRAINT minute_ledger_changes CHECK (
        CASE entry_kind
            WHEN 'purchase' THEN payment_order_no IS NOT NULL
                AND paid_delta_seconds > 0 AND gift_delta_seconds = 0
            WHEN 'gift' THEN admin_action_id IS NOT NULL
                AND paid_delta_seconds = 0 AND gift_delta_seconds > 0
            WHEN 'usage' THEN interview_session_id IS NOT NULL
                AND paid_delta_seconds <= 0 AND gift_delta_seconds <= 0
                AND (paid_delta_seconds < 0 OR gift_delta_seconds < 0)
                AND charged_through_seconds >= -(paid_delta_seconds::numeric + gift_delta_seconds)
            WHEN 'refund' THEN refund_record_id IS NOT NULL
                AND paid_delta_seconds < 0 AND gift_delta_seconds = 0
        END
    )
);

CREATE INDEX minute_ledger_user_history_idx ON interviewmate.minute_ledger (user_id, created_at DESC);

INSERT INTO interviewmate.billing_prices (purchase_type, valid_days)
VALUES
    ('monthly', 30),
    ('minutes', NULL);
