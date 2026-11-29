ALTER TABLE interviewmate.admin_audit_log
    DROP CONSTRAINT admin_audit_log_action_check,
    ADD CONSTRAINT admin_audit_log_action_check CHECK (action IN (
        'account_disable', 'account_restore', 'device_unbind',
        'gift_minutes', 'grant_trial', 'refund_register', 'refund_apply',
        'password_reset', 'account_delete', 'deduct_minutes'
    )),
    ADD CONSTRAINT admin_audit_log_deduction_reason_check CHECK (
        action <> 'deduct_minutes' OR (reason IS NOT NULL AND btrim(reason) <> '')
    );

ALTER TABLE interviewmate.minute_ledger
    DROP CONSTRAINT minute_ledger_entry_kind_check,
    ADD CONSTRAINT minute_ledger_entry_kind_check CHECK (entry_kind IN ('gift', 'usage', 'deduction')),
    DROP CONSTRAINT minute_ledger_changes,
    ADD CONSTRAINT minute_ledger_changes CHECK (
        CASE entry_kind
            WHEN 'gift' THEN admin_action_id IS NOT NULL
                AND paid_delta_seconds = 0 AND gift_delta_seconds > 0
            WHEN 'deduction' THEN admin_action_id IS NOT NULL
                AND paid_delta_seconds <= 0 AND gift_delta_seconds <= 0
                AND (paid_delta_seconds < 0 OR gift_delta_seconds < 0)
            WHEN 'usage' THEN interview_session_id IS NOT NULL
                AND paid_delta_seconds <= 0 AND gift_delta_seconds <= 0
                AND (paid_delta_seconds < 0 OR gift_delta_seconds < 0)
                AND charged_through_seconds >= -(paid_delta_seconds::numeric + gift_delta_seconds)
            ELSE false
        END
    );
