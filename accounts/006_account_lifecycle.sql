ALTER TABLE interviewmate.users
    ADD COLUMN must_change_password boolean NOT NULL DEFAULT false,
    DROP CONSTRAINT users_status_check,
    ADD CONSTRAINT users_status_check CHECK (status IN ('active', 'disabled', 'deleted')),
    ADD CONSTRAINT users_deleted_identity_check CHECK (status <> 'deleted' OR (
        username IS NULL AND phone_e164 IS NULL AND wechat_open_id IS NULL
        AND nickname = '已注销用户' AND password = '!' AND last_login IS NULL
        AND NOT must_change_password AND NOT is_staff AND NOT is_superuser
    ));

-- Closed sessions and devices referenced by billing keep their UUIDs only.
ALTER TABLE interviewmate.login_sessions
    ALTER COLUMN token_hash DROP NOT NULL,
    ADD CONSTRAINT login_sessions_erased_token_check CHECK (token_hash IS NOT NULL OR revoked_at IS NOT NULL);
ALTER TABLE interviewmate.user_devices
    ALTER COLUMN device_credential_hash DROP NOT NULL,
    ADD CONSTRAINT user_devices_erased_credential_check CHECK (
        device_credential_hash IS NOT NULL OR (unbound_at IS NOT NULL AND device_name = '')
    );

ALTER TABLE interviewmate.admin_audit_log
    DROP CONSTRAINT admin_audit_log_action_check,
    ADD CONSTRAINT admin_audit_log_action_check CHECK (action IN (
        'account_disable', 'account_restore', 'device_unbind',
        'gift_minutes', 'grant_trial', 'refund_register', 'refund_apply',
        'password_reset', 'account_delete'
    )),
    ADD CONSTRAINT admin_audit_log_lifecycle_reason_check CHECK (
        action NOT IN ('password_reset', 'account_delete') OR (reason IS NOT NULL AND btrim(reason) <> '')
    );
