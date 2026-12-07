"""Interview timing and settlement inside an existing account transaction."""

from datetime import timedelta
from uuid import uuid4

from .db import fetch_one
from phase4_metrics import inc


OFFLINE_GRACE = timedelta(seconds=30)


def is_disconnected(interview, now):
    return now - interview["last_seen_at"] >= OFFLINE_GRACE


async def active_interview(db, user_id):
    return await fetch_one(db, """
        SELECT * FROM interviewmate.interview_sessions
        WHERE user_id = %s AND ended_at IS NULL
    """, (user_id,))


async def expire_interview(db, interview, now):
    if interview is not None and interview["ended_at"] is None and is_disconnected(interview, now):
        return await settle_interview(db, interview, interview["last_seen_at"], "disconnected")
    return interview


async def settle_interview(db, interview, end, reason):
    deadline = interview["authorized_until"]
    if deadline is not None and end >= deadline:
        end, reason = deadline, "balance_exhausted"
        inc("business_settlement_rejected_total", {"operation": "settle_interview", "reason": "balance_exhausted"})

    elapsed = int((end - interview["started_at"]).total_seconds())
    charged = interview["charged_seconds"]
    if elapsed > charged:
        balance = await fetch_one(db, """
            SELECT gift_seconds, paid_seconds FROM interviewmate.minute_balances
            WHERE user_id = %s FOR UPDATE
        """, (interview["user_id"],))
        gift = min(balance["gift_seconds"], elapsed - charged)
        paid = min(balance["paid_seconds"], elapsed - charged - gift)
        if gift or paid:
            charged += gift + paid
            await db.execute("""
                UPDATE interviewmate.minute_balances
                SET gift_seconds = gift_seconds - %s, paid_seconds = paid_seconds - %s,
                    updated_at = clock_timestamp()
                WHERE user_id = %s
            """, (gift, paid, interview["user_id"]))
            await db.execute("""
                INSERT INTO interviewmate.minute_ledger
                    (entry_id, user_id, entry_kind, gift_delta_seconds, paid_delta_seconds,
                     interview_session_id, charged_through_seconds)
                VALUES (%s, %s, 'usage', %s, %s, %s, %s)
            """, (uuid4(), interview["user_id"], -gift, -paid, interview["interview_session_id"], charged))

    return await fetch_one(db, """
        UPDATE interviewmate.interview_sessions
        SET ended_at = %(end)s, end_reason = %(reason)s, elapsed_seconds = %(elapsed)s,
            charged_seconds = %(charged)s, recording_expires_at = %(end)s + interval '720 hours'
        WHERE interview_session_id = %(id)s
        RETURNING *
    """, {"end": end, "reason": reason, "elapsed": elapsed, "charged": charged,
          "id": interview["interview_session_id"]})


def interview_view(interview, now):
    end = interview["ended_at"] or now
    if interview["authorized_until"] is not None:
        end = min(end, interview["authorized_until"])
    return {
        "interview_session_id": interview["interview_session_id"],
        "billing_mode": interview["billing_mode"],
        "started_at": interview["started_at"],
        "last_seen_at": interview["last_seen_at"],
        "last_heartbeat_seq": interview["last_heartbeat_seq"],
        "authorized_until": interview["authorized_until"],
        "reserved_seconds": interview["reserved_seconds"],
        "ended_at": interview["ended_at"],
        "end_reason": interview["end_reason"],
        "elapsed_seconds": int((end - interview["started_at"]).total_seconds()),
        "charged_seconds": interview["charged_seconds"],
    }
