-- Phase 3 additive migration.  Must be run by the 85 database owner (postgres)
-- through the formal operations entry, not by an application role.
BEGIN;
SET lock_timeout = '5s';
ALTER TABLE interviewmate.analysis_requests
    ADD COLUMN IF NOT EXISTS segment_no integer;
ALTER TABLE interviewmate.analysis_requests
    DROP CONSTRAINT IF EXISTS analysis_requests_segment_no_check;
ALTER TABLE interviewmate.analysis_requests
    ADD CONSTRAINT analysis_requests_segment_no_check
    CHECK (segment_no IS NULL OR (segment_no >= 1 AND segment_no <= 2147483647));
COMMENT ON COLUMN interviewmate.analysis_requests.segment_no IS
    'Phase 3 client-assigned audio segment number; NULL for historical rows.';
COMMIT;
