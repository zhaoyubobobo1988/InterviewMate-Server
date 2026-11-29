-- Run once with psql after both migration commands. Supply distinct non-owner
-- login roles with no inherited privileges. The archive writer needs no core-table grant.
\set ON_ERROR_STOP on
BEGIN;
GRANT CONNECT ON DATABASE :"DBNAME" TO :"django_role", :"asr_role", :"answer_role", :"archive_role";
GRANT USAGE ON SCHEMA interviewmate TO :"django_role", :"asr_role", :"answer_role", :"archive_role";

GRANT SELECT, INSERT, UPDATE ON interviewmate.users, interviewmate.user_devices,
    interviewmate.login_sessions, interviewmate.interview_sessions, interviewmate.minute_balances TO :"django_role";
GRANT DELETE ON interviewmate.login_sessions, interviewmate.user_devices TO :"django_role";
GRANT SELECT, INSERT ON interviewmate.minute_ledger, interviewmate.admin_audit_log,
    interviewmate.django_admin_log, interviewmate.analysis_audit TO :"django_role";
GRANT UPDATE (object_repr, change_message) ON interviewmate.django_admin_log TO :"django_role";
GRANT SELECT ON interviewmate.django_content_type, interviewmate.auth_permission TO :"django_role";
GRANT SELECT, INSERT, UPDATE, DELETE ON interviewmate.django_session, interviewmate.auth_group,
    interviewmate.auth_group_permissions, interviewmate.analysis_access,
    interviewmate.analysis_object_deletions TO :"django_role";
GRANT USAGE ON SEQUENCE interviewmate.django_admin_log_id_seq, interviewmate.auth_group_id_seq,
    interviewmate.auth_group_permissions_id_seq, interviewmate.analysis_audit_id_seq TO :"django_role";
GRANT SELECT, INSERT ON interviewmate.analysis_erased_sessions TO :"django_role";
GRANT SELECT, DELETE ON interviewmate.analysis_requests TO :"django_role";

GRANT SELECT (user_id, status, must_change_password) ON interviewmate.users TO :"asr_role", :"answer_role";
GRANT SELECT (user_id, device_binding_id, unbound_at) ON interviewmate.user_devices TO :"asr_role", :"answer_role";
GRANT SELECT (login_session_id, user_id, device_binding_id, token_hash, revoked_at, expires_at)
    ON interviewmate.login_sessions TO :"asr_role", :"answer_role";
GRANT SELECT (interview_session_id, login_session_id, ended_at, end_reason, last_seen_at, authorized_until)
    ON interviewmate.interview_sessions TO :"asr_role", :"answer_role";

GRANT INSERT, UPDATE (audio_ready), SELECT (archive_id, user_id, interview_session_id, kind, request_id)
    ON interviewmate.analysis_requests TO :"archive_role";
GRANT SELECT (interview_session_id) ON interviewmate.analysis_erased_sessions TO :"archive_role";
COMMIT;
