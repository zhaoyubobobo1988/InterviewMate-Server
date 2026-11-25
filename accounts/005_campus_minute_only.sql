-- Apply the approved campus cleanup as one transaction. Lock the source
-- tables before checking that no workflow records would be lost.
LOCK TABLE interviewmate.login_attempts, interviewmate.billing_prices,
    interviewmate.payment_orders, interviewmate.refund_records, interviewmate.unlimited_periods
    IN ACCESS EXCLUSIVE MODE;

DO $cleanup$
BEGIN
    IF EXISTS (SELECT 1 FROM interviewmate.login_attempts)
       OR EXISTS (SELECT 1 FROM interviewmate.payment_orders)
       OR EXISTS (SELECT 1 FROM interviewmate.refund_records)
       OR EXISTS (SELECT 1 FROM interviewmate.unlimited_periods) THEN
        RAISE EXCEPTION 'Campus cleanup requires empty scan, order, refund, and unlimited entitlement tables';
    END IF;
END;
$cleanup$;

ALTER TABLE interviewmate.interview_sessions
    DROP CONSTRAINT interview_sessions_user_id_period_id_fkey,
    DROP CONSTRAINT interview_sessions_billing,
    ADD CONSTRAINT interview_sessions_billing CHECK (billing_mode = 'minutes' AND period_id IS NULL);

ALTER TABLE interviewmate.minute_ledger
    DROP CONSTRAINT minute_ledger_user_id_payment_order_no_fkey,
    DROP CONSTRAINT minute_ledger_user_id_refund_record_id_fkey,
    DROP CONSTRAINT minute_ledger_entry_kind_check,
    ADD CONSTRAINT minute_ledger_entry_kind_check CHECK (entry_kind IN ('gift', 'usage'));

DROP TABLE interviewmate.login_attempts, interviewmate.billing_prices,
    interviewmate.payment_orders, interviewmate.refund_records, interviewmate.unlimited_periods RESTRICT;
