"""Erase structured data transactionally and retry private object deletion after commit."""

import asyncio
import logging

from botocore.exceptions import BotoCoreError, ClientError
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from .archive_sink import lock_archive
from .db import fetch_one

logger = logging.getLogger(__name__)


async def erase_user_archive(db, user_id, *, actor, reason, interview_session_id=None):
    await lock_archive(db, user_id)
    params = {"user_id": user_id, "session": interview_session_id}
    scope = "user_id = %(user_id)s"
    if interview_session_id is not None:
        scope += " AND interview_session_id = %(session)s"
    await db.execute(f"""
        INSERT INTO interviewmate.analysis_erased_sessions (interview_session_id)
        SELECT interview_session_id FROM interviewmate.interview_sessions WHERE {scope}
        ON CONFLICT DO NOTHING
    """, params)
    await db.execute(f"""
        WITH removed AS (
            DELETE FROM interviewmate.analysis_requests WHERE {scope} RETURNING object_key
        )
        INSERT INTO interviewmate.analysis_object_deletions (object_key)
        SELECT object_key FROM removed WHERE object_key IS NOT NULL ON CONFLICT DO NOTHING
    """, params)
    await db.execute("""
        INSERT INTO interviewmate.analysis_audit (actor, action, user_id, interview_session_id, reason)
        VALUES (%s,%s,%s,%s,%s)
    """, (str(actor), "erase_session" if interview_session_id else "erase_user", user_id, interview_session_id, reason))


async def remove_next_object(pool, audio):
    client, bucket = audio
    async with pool.connection() as db:
        row = await fetch_one(db, """
            SELECT object_key FROM interviewmate.analysis_object_deletions
            WHERE next_attempt_at <= clock_timestamp() ORDER BY next_attempt_at
            LIMIT 1 FOR UPDATE SKIP LOCKED
        """)
        if not row:
            return False
        key = row["object_key"]
        try:
            await asyncio.to_thread(delete_audio_object, client, bucket, key)
        except (ClientError, BotoCoreError) as error:
            logger.warning("Archive object cleanup deferred (%s)", type(error).__name__)
            await db.execute("""
                UPDATE interviewmate.analysis_object_deletions SET attempts=attempts+1,
                    next_attempt_at=clock_timestamp() + interval '15 seconds' * least(attempts + 1, 40)
                WHERE object_key=%s
            """, (key,))
        else:
            await db.execute("DELETE FROM interviewmate.analysis_object_deletions WHERE object_key=%s", (key,))
        return True


def delete_audio_object(client, bucket, key):
    result = client.delete_object(Bucket=bucket, Key=key)
    if result.get("DeleteMarker"):
        # In a versioned bucket a plain DELETE merely hides the bytes. Remove the
        # versions of this exact key too; on partial failure the durable job remains.
        pages = client.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=key)
        for page in pages:
            for version in page.get("Versions", []) + page.get("DeleteMarkers", []):
                if version["Key"] == key:
                    client.delete_object(Bucket=bucket, Key=key, VersionId=version["VersionId"])


async def sweep_archive_objects(pool, audio):
    while True:
        try:
            if await remove_next_object(pool, audio):
                continue
        except (OperationalError, PoolTimeout) as error:
            logger.warning("Archive cleanup database unavailable (%s)", type(error).__name__)
        await asyncio.sleep(5)
