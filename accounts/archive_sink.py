"""Persist request-level analysis using a connection separate from account authorization."""

import asyncio
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from .db import fetch_one


def audio_storage():
    """The bucket is private and provisioned by the operator, independently of the knowledge base."""
    bucket = os.environ.get("IM_ARCHIVE_S3_BUCKET")
    if not bucket:
        return None
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3", endpoint_url=os.environ["IM_ARCHIVE_S3_ENDPOINT"],
        aws_access_key_id=os.environ["IM_ARCHIVE_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["IM_ARCHIVE_S3_SECRET_KEY"],
        region_name="us-east-1",
        config=Config(connect_timeout=3, read_timeout=6, retries={"total_max_attempts": 2},
                      s3={"addressing_style": "path"}),
    )
    return client, bucket


async def lock_archive(db, user_id):
    # Separate lock namespace from account/billing. Also taken by erasure before tombstoning.
    await db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 6718))", (str(user_id),))


class ArchiveSink:
    fields = (
        "user_id", "interview_session_id", "question_id", "kind", "request_id", "status",
        "source", "client_version", "model", "style", "client_request_id", "question",
        "transcript", "answer", "error_code", "audio_bytes", "duration_ms", "elapsed_ms",
        "first_body_ms", "generation_ms", "tokens",
    )

    def __init__(self, pool, audio):
        self.pool = pool
        self.audio = audio

    async def write(self, event, wav=None):
        user = event["user_id"]
        archive_id = uuid4()
        key = f"interviews/{user}/{event['interview_session_id']}/{archive_id}.wav" if wav and self.audio else None
        params = {name: event.get(name) for name in self.fields}
        params.update(archive_id=archive_id, object_key=key, metrics=Jsonb(event.get("metrics") or {}))
        columns = ", ".join(params)
        values = ", ".join(f"%({name})s" for name in params)
        async with self.pool.connection() as db:
            await lock_archive(db, user)
            inserted = await fetch_one(db, f"""
                INSERT INTO interviewmate.analysis_requests ({columns})
                SELECT {values} WHERE NOT EXISTS (
                    SELECT 1 FROM interviewmate.analysis_erased_sessions WHERE interview_session_id = %(interview_session_id)s
                )
                ON CONFLICT (user_id, interview_session_id, kind, request_id) DO NOTHING RETURNING archive_id
            """, params)
        if key is None or inserted is None:
            return
        # Commit the index/key before uploading. A crash or failed upload always leaves a
        # discoverable key for cleanup. Serialize only the background upload with erasure.
        client, bucket = self.audio
        async with self.pool.connection() as db:
            await lock_archive(db, user)
            if not await fetch_one(db, "SELECT 1 FROM interviewmate.analysis_requests WHERE archive_id=%s", (archive_id,)):
                return
            upload = asyncio.create_task(asyncio.to_thread(client.put_object, Bucket=bucket, Key=key, Body=wav, ContentType="audio/wav"))
            try:
                await asyncio.shield(upload)
            except asyncio.CancelledError:
                # A synchronous transport already sending the WAV cannot be cancelled.
                # Do not release the erasure lock while its PUT could still finish.
                await upload
                raise
            await db.execute("UPDATE interviewmate.analysis_requests SET audio_ready=true WHERE archive_id=%s", (archive_id,))


@asynccontextmanager
async def open_archive_sink():
    url = os.environ.get("IM_ARCHIVE_DATABASE_URL")
    if not url:
        yield None
        return
    audio = audio_storage()
    try:
        # No startup wait: an unavailable analytics DB must not gate the real-time service.
        async with AsyncConnectionPool(url, min_size=0, max_size=2, timeout=4, open=False,
                                       kwargs={"connect_timeout": 3, "row_factory": dict_row}) as pool:
            yield ArchiveSink(pool, audio)
    finally:
        if audio:
            audio[0].close()
