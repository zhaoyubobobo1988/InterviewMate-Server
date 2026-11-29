"""Time-window totals from the billing ledger and the best-effort analytics archive."""

from django.db import connection


def statistics(start, end):
    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT (SELECT count(*) FROM interviewmate.users WHERE NOT is_staff AND created_at < %s),
                   (SELECT count(*) FROM interviewmate.users WHERE NOT is_staff AND created_at >= %s AND created_at < %s),
                   count(DISTINCT user_id), count(*), count(*) FILTER (WHERE ended_at IS NOT NULL),
                   coalesce(sum(charged_seconds), 0),
                   (SELECT count(*) FROM interviewmate.interview_sessions WHERE ended_at IS NULL)
            FROM interviewmate.interview_sessions WHERE started_at >= %s AND started_at < %s
        """, (end, start, end, start, end))
        total, new, active, sessions, ended, seconds, running = cursor.fetchone()
        cursor.execute("""
            SELECT entry_kind, sum(gift_delta_seconds::numeric + paid_delta_seconds)
            FROM interviewmate.minute_ledger WHERE created_at >= %s AND created_at < %s GROUP BY entry_kind
        """, (start, end))
        ledger = dict(cursor.fetchall())
        cursor.execute("""
            SELECT kind, count(*) AS attempts, count(DISTINCT (user_id,interview_session_id,question_id)) AS questions,
                   count(*) FILTER (WHERE status='success') AS successes,
                   count(*) FILTER (WHERE status='failed') AS failures,
                   count(*) FILTER (WHERE status='interrupted') AS interrupted,
                   count(*) FILTER (WHERE error_code ILIKE '%%timeout%%' OR error_code ILIKE '%%deadline%%') AS timeouts,
                   percentile_cont(ARRAY[0.50,0.95,0.99]) WITHIN GROUP (ORDER BY elapsed_ms)
                       FILTER (WHERE status='success') AS latency,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY first_body_ms) AS first_ms,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY generation_ms) AS generation,
                   sum(tokens) AS tokens, sum((metrics->>'input_tokens')::bigint) AS input_tokens,
                   sum((metrics->>'output_tokens')::bigint) AS output_tokens,
                   count(*) FILTER (WHERE metrics->'rag_requested'='true'::jsonb) AS rag_requests,
                   count(*) FILTER (WHERE metrics->'rag_hit'='true'::jsonb) AS hits,
                   count(*) FILTER (WHERE metrics->'rag_fallback'='true'::jsonb) AS fallbacks,
                   avg((metrics->>'rag_retrieval_ms')::float) AS retrieval_ms,
                   avg((metrics->>'rag_rerank_ms')::float) AS rerank_ms
            FROM interviewmate.analysis_requests WHERE created_at >= %s AND created_at < %s GROUP BY kind ORDER BY kind
        """, (start, end))
        stages = [dict(zip([col.name for col in cursor.description], row)) for row in cursor.fetchall()]
    for stage in stages:
        stage["retries"] = stage["attempts"] - stage["questions"]
        stage["success_rate"] = 100 * stage["successes"] / stage["attempts"]
        stage["latency"] = " / ".join(str(round(value)) for value in stage["latency"]) if stage["latency"] else "—"
        stage["rag_rate"] = 100 * stage["rag_requests"] / stage["attempts"]
        for key in ("hit", "fallback"):
            stage[key + "_rate"] = 100 * stage[key + "s"] / stage["rag_requests"] if stage["rag_requests"] else None
    return {
        "business": (("累计注册用户", total), ("新增用户", new), ("开过场的用户", active), ("开场次数", sessions),
                     ("其中已结束", ended), ("当前进行中", running), ("这些场次已结算时长（秒）", seconds),
                     ("赠送（秒）", ledger.get("gift", 0)), ("管理扣减（秒）", -ledger.get("deduction", 0)),
                     ("实际消耗（秒）", -ledger.get("usage", 0))),
        "stages": stages,
    }
