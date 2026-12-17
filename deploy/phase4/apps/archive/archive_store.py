"""Short synchronous database transactions for the Archive worker.

Two tiny pools are created lazily in each prefork child: one SELECT-only pool
using the existing Django role and one INSERT/UPDATE pool using the existing
archive role.  Together they are capped at two connections per child.  No
connection is held while MinIO is called.
"""

from __future__ import annotations

import os

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from phase4_runtime_observers import watch_pg_pool

FIELDS = (
    "user_id", "interview_session_id", "question_id", "kind", "request_id", "status",
    "source", "client_version", "model", "style", "client_request_id", "question",
    "transcript", "answer", "error_code", "audio_bytes", "duration_ms", "elapsed_ms",
    "first_body_ms", "generation_ms", "tokens",
)


class ArchiveStore:
    def __init__(self, read_url=None, write_url=None):
        self.read_url = read_url or os.environ.get("IM_ACCOUNTS_DATABASE_URL")
        self.write_url = write_url or os.environ.get("IM_ARCHIVE_DATABASE_URL")
        if not self.read_url or not self.write_url:
            raise RuntimeError("archive database roles are not configured")
        self._read = None
        self._write = None
        self._has_segment = None
        self._closed = False

    def _read_pool(self):
        if self._read is None:
            self._read = ConnectionPool(
                self.read_url, min_size=0, max_size=1, open=False,
                kwargs={"row_factory": dict_row, "connect_timeout": 3, "autocommit": True},
                timeout=4,
            )
            self._read.open()
            watch_pg_pool(self._read, "archive_pg_read", asynchronous=False)
        return self._read

    def _write_pool(self):
        if self._write is None:
            self._write = ConnectionPool(
                self.write_url, min_size=0, max_size=1, open=False,
                kwargs={"row_factory": dict_row, "connect_timeout": 3},
                timeout=4,
            )
            self._write.open()
            watch_pg_pool(self._write, "archive_pg_write", asynchronous=False)
        return self._write

    @property
    def has_segment(self):
        if self._has_segment is None:
            with self._read_pool().connection() as db:
                row = db.execute(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_schema='interviewmate' AND table_name='analysis_requests' "
                    "AND column_name='segment_no'"
                ).fetchone()
            self._has_segment = bool(row)
        return self._has_segment

    def close(self):
        self._closed = True
        for pool in (self._read, self._write):
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass

    def erased(self, session_id):
        with self._read_pool().connection() as db:
            return db.execute(
                "SELECT 1 FROM interviewmate.analysis_erased_sessions WHERE interview_session_id=%s",
                (session_id,),
            ).fetchone() is not None

    def existing(self, event):
        # Prefer the stable archive id, then the request uniqueness key.  Both
        # are owned by the request, never by a worker-local sequence.
        selected = "archive_id, object_key, audio_ready, status"
        if self.has_segment:
            selected += ", segment_no"
        sql = (
            f"SELECT {selected} FROM interviewmate.analysis_requests WHERE archive_id=%s "
            "OR (user_id=%s AND interview_session_id=%s AND kind=%s AND request_id=%s) "
            "ORDER BY (archive_id=%s) DESC LIMIT 1"
        )
        with self._read_pool().connection() as db:
            return db.execute(sql, (
                event["archive_id"], event["user_id"], event["interview_session_id"],
                event["kind"], event["request_id"], event["archive_id"],
            )).fetchone()

    def insert(self, manifest):
        event = manifest["event"]
        audio = manifest.get("audio") or {}
        key = event.get("object_key")
        params = {name: event.get(name) for name in FIELDS}
        params.update(
            archive_id=manifest["archive_id"],
            object_key=key,
            audio_bytes=int(audio.get("bytes") or event.get("audio_bytes") or 0) or None,
            metrics=Jsonb(event.get("metrics") or {}),
        )
        if self.has_segment and manifest.get("segment_no") is not None:
            params["segment_no"] = int(manifest["segment_no"])
        columns = list(params)
        placeholders = ", ".join(f"%({name})s" for name in columns)
        names = ", ".join(columns)
        sql = (
            f"INSERT INTO interviewmate.analysis_requests ({names}) VALUES ({placeholders}) "
            "ON CONFLICT DO NOTHING"
        )
        # The same user-scoped advisory lock used by erase_user_archive is held
        # for this short write.  The write role may not see tombstone columns, so
        # the existing account read connection checks under that lock.  An erase
        # that committed between the caller's first look and this INSERT is thus
        # observed before any Answer body can be written back.
        with self._write_pool().connection() as db:
            with db.transaction():
                db.execute("SET LOCAL lock_timeout = '3s'")
                db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 6718))",
                           (str(event["user_id"]),))
                if self.erased(event["interview_session_id"]):
                    return False
                result = db.execute(sql, params)
        return result.rowcount == 1

    def mark_ready(self, archive_id, object_key):
        with self._write_pool().connection() as db:
            with db.transaction():
                result = db.execute(
                    "UPDATE interviewmate.analysis_requests SET audio_ready=true "
                    "WHERE archive_id=%s",
                    (archive_id,),
                )
        return result.rowcount == 1

    def delete_unready(self, archive_id):
        """Remove a failed/quarantined association only if no object is ready."""
        with self._read_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM interviewmate.analysis_requests WHERE archive_id=%s AND audio_ready=false", (archive_id,))
                return cur.rowcount

    def enqueue_delete(self, object_key):
        if not object_key:
            return
        with self._read_pool().connection() as db:
            with db.transaction():
                db.execute(
                    "INSERT INTO interviewmate.analysis_object_deletions (object_key) VALUES (%s) "
                    "ON CONFLICT (object_key) DO NOTHING",
                    (object_key,),
                )

    def session_exists(self, user_id, session_id):
        with self._read_pool().connection() as db:
            return db.execute(
                "SELECT 1 FROM interviewmate.interview_sessions "
                "WHERE user_id=%s AND interview_session_id=%s",
                (user_id, session_id),
            ).fetchone() is not None
