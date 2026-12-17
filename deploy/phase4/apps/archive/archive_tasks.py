"""Celery Archive worker and the single coordinated local-spool scanner.

Task messages carry only the stable archive UUID.  The durable manifest and WAV
on the shared archive volume are the recovery source of truth.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from uuid import UUID

from celery import Celery
from redis import Redis
from botocore.exceptions import ClientError

from archive_spool import from_env
from phase4_celery import install as phase4_install
from phase4_metrics import event as phase4_event, inc, observe
phase4_install("archive", "interviewmate.archive")

logger = logging.getLogger(__name__)
QUEUE = "interviewmate.archive"
SCAN_LOCK = "interviewmate:archive:scan"

app = Celery("interviewmate_archive", broker=os.environ.get("RAG_BROKER_URL"))
app.conf.update(
    task_default_queue=QUEUE,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_acks_on_failure_or_timeout=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    task_serializer="json",
    accept_content=["json"],
    broker_connection_timeout=3,
    broker_connection_retry_on_startup=True,
    broker_connection_max_retries=10,
    task_publish_retry=False,
    # Standalone Compose Beat must not schedule unrelated business or RAG jobs.
    beat_schedule={
        "scan-archive-spool": {
            "task": "interviewmate.archive_scan",
            "schedule": 10.0,
            "options": {"queue": QUEUE, "expires": 30},
        },
    },
    timezone="Asia/Shanghai",
    enable_utc=True,
)

_spool = None
_store = None
_audio = None


def spool():
    global _spool
    if _spool is None:
        _spool = from_env(os.environ.get("IM_ARCHIVE_SPOOL_DIR", "/test/archive"))
    return _spool


def store():
    global _store
    if _store is None:
        from archive_store import ArchiveStore
        _store = ArchiveStore()
    return _store


def audio_storage():
    global _audio
    if _audio is None:
        import boto3
        from botocore.config import Config
        bucket = os.environ.get("IM_ARCHIVE_S3_BUCKET")
        if not bucket:
            raise RuntimeError("IM_ARCHIVE_S3_BUCKET is not configured")
        config = Config(connect_timeout=3, read_timeout=8, retries={"total_max_attempts": 2},
                        s3={"addressing_style": "path"})
        read = boto3.client(
            "s3", endpoint_url=os.environ["IM_ARCHIVE_S3_ENDPOINT"],
            aws_access_key_id=os.environ["IM_ARCHIVE_S3_ACCESS_KEY"],
            aws_secret_access_key=os.environ["IM_ARCHIVE_S3_SECRET_KEY"],
            region_name="us-east-1", config=config,
        )
        # Production's project roles are split: the ASR/archive-writer key can
        # PUT, while the cleanup/read key can HEAD/GET/DELETE.  Keep one client
        # surface but route writes through the write identity and all reads and
        # deletes through the read identity; never grant one role the other's
        # power.  Isolated tests without the WRITE variables use one client.
        write = read
        if os.environ.get("IM_ARCHIVE_S3_WRITE_ACCESS_KEY"):
            write = boto3.client(
                "s3", endpoint_url=os.environ.get("IM_ARCHIVE_S3_WRITE_ENDPOINT") or os.environ["IM_ARCHIVE_S3_ENDPOINT"],
                aws_access_key_id=os.environ["IM_ARCHIVE_S3_WRITE_ACCESS_KEY"],
                aws_secret_access_key=os.environ["IM_ARCHIVE_S3_WRITE_SECRET_KEY"],
                region_name="us-east-1", config=config,
            )
        _audio = (_DualS3(write, read), bucket)
    return _audio


class _DualS3:
    """Route PUT to the write identity and verification/cleanup to the read one."""
    def __init__(self, write, read):
        self._write = write
        self._read = read

    def put_object(self, **kwargs):
        return self._write.put_object(**kwargs)

    def __getattr__(self, name):
        return getattr(self._read, name)


def object_key(event, archive_id):
    segment = event.get("segment_no")
    if isinstance(segment, int) and 1 <= segment <= 2147483647:
        return f"interviews/{event['user_id']}/{event['interview_session_id']}/{segment:06d}_{archive_id}.wav"
    return f"interviews/{event['user_id']}/{event['interview_session_id']}/{archive_id}.wav"


def _delete_object(client, bucket, key):
    try:
        client.delete_object(Bucket=bucket, Key=key)
        # Remove versioned copies produced by a delete-marker bucket, but only
        # for this exact deterministic key.
        pages = client.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=key)
        for page in pages:
            for version in page.get("Versions", []) + page.get("DeleteMarkers", []):
                if version.get("Key") == key:
                    client.delete_object(Bucket=bucket, Key=key, VersionId=version["VersionId"])
    except Exception as error:
        logger.warning("archive object delete deferred (%s)", type(error).__name__)


def _object_state(client, bucket, key, expected_size, expected_sha):
    """Return missing/match/mismatch without creating a new S3 version."""
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = str((error.response or {}).get("Error", {}).get("Code", ""))
        status = (error.response or {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in ("404", "NoSuchKey", "NotFound") or status == 404:
            return "missing"
        raise
    if int(head.get("ContentLength", -1)) != int(expected_size):
        return "mismatch"
    meta = (head.get("Metadata") or {}).get("sha256")
    if meta:
        return "match" if meta == expected_sha else "mismatch"
    body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return "match" if hashlib.sha256(body).hexdigest() == expected_sha else "mismatch"


def _check_object(client, bucket, key, expected_size, expected_sha):
    head = client.head_object(Bucket=bucket, Key=key)
    size = int(head.get("ContentLength", -1))
    if size != int(expected_size):
        raise RuntimeError("archive object size mismatch")
    meta = (head.get("Metadata") or {}).get("sha256")
    if meta and meta != expected_sha:
        raise RuntimeError("archive object hash mismatch")
    if not meta:
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if hashlib.sha256(body).hexdigest() != expected_sha:
            raise RuntimeError("archive object hash mismatch")


def _quarantine(archive_id, reason, object_key_value=None, purge=False):
    if object_key_value and _audio is not None:
        _delete_object(_audio[0], _audio[1], object_key_value)
    try:
        store().delete_unready(archive_id)
    except Exception:
        pass
    store().enqueue_delete(object_key_value)
    if purge or reason.startswith("session_erased") or reason.startswith("row_deleted") or reason == "missing_audio":
        # Never retain an erased owner's WAV/body in quarantine.
        spool().purge(archive_id)
    else:
        spool().quarantine_dir(archive_id, reason)
    return {"ok": False, "archive_id": archive_id, "action": "quarantine", "reason": reason}


def process(archive_id):
    started = time.perf_counter()
    s = spool()
    lock_path = s.ready / archive_id / ".worker.lock"
    try:
        lock = open(lock_path, "a+b")
    except OSError:
        return {"ok": False, "archive_id": archive_id, "action": "missing"}
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": True, "archive_id": archive_id, "action": "busy"}
        return _process_locked(s, archive_id)
    finally:
        try:
            lock.close()
        except OSError:
            pass


_ASR_STAGE_KEYS = ("admission_ms", "read_ms", "queue_ms", "prepare_queue_ms", "prepare_ms", "engine_ms", "inference_ms", "hotword_retry_ms")


def _record_archived_asr(event, archive_id, spool_root):
    """Read only the whitelisted numeric ASR timing fields from an archived manifest.

    This runs at the first successful INSERT (rowcount == 1), so a replay that
    finds the row already present cannot be counted twice.  Hotwords, transcript,
    answer and all free text are deliberately never read or logged.
    """
    if event.get("kind") != "asr" or event.get("status") != "success":
        return
    metrics = event.get("metrics") or {}
    numeric = {}
    for key in _ASR_STAGE_KEYS:
        value = metrics.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            numeric[key] = float(value)
    duration_ms = event.get("duration_ms")
    audio_seconds = None
    if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool) and duration_ms > 0:
        audio_seconds = float(duration_ms) / 1000.0
        observe("asr_archive_audio_seconds", audio_seconds, {"service": "asr", "source": "archive"})
    for key, value in numeric.items():
        stage = key[:-3] if key.endswith("_ms") else key
        observe("asr_archive_stage_seconds", value / 1000.0,
                {"service": "asr", "source": "archive", "stage": stage})
        if key in ("inference_ms", "hotword_retry_ms") and audio_seconds:
            observe("asr_archive_stage_ratio", (value / 1000.0) / audio_seconds,
                    {"service": "asr", "source": "archive", "stage": stage})
    if audio_seconds and "inference_ms" in numeric:
        rtf = (numeric["inference_ms"] / 1000.0) / audio_seconds
        observe("asr_archive_rtf", rtf, {"service": "asr", "source": "archive"},
                buckets=(0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0))
    inc("asr_hotword_retry_observed_total", {"service": "asr", "source": "archive"})
    if numeric.get("hotword_retry_ms", 0) > 0:
        inc("asr_hotword_retry_total", {"service": "asr", "source": "archive"})
    for key in _ASR_STAGE_KEYS + ("duration_ms",):
        if key == "duration_ms":
            present = audio_seconds is not None
        else:
            present = key in numeric
        if not present:
            inc("asr_archive_missing_total", {"service": "asr", "field": key})
    try:
        lag = max(0.0, time.time() - (spool_root / archive_id).stat().st_mtime)
        observe("asr_archive_ingest_lag_seconds", lag, {"service": "asr", "source": "archive"})
    except OSError:
        pass
    inc("asr_archive_observed_total", {"service": "asr", "source": "archive", "result": "success"})
    phase4_event("asr_archived", service="asr", kind="asr", status="success",
                 archive_id=archive_id, request_id=event.get("request_id"),
                 question_id=event.get("question_id"), duration_ms=duration_ms,
                 queue_ms=numeric.get("queue_ms"), rag_ms=None, archive_ms=None)


def _process_locked(s, archive_id):
    m = s.read_manifest(archive_id)
    if m is None:
        s.quarantine_dir(archive_id, "invalid_or_missing_manifest")
        return {"ok": False, "archive_id": archive_id, "action": "quarantine", "reason": "manifest"}
    event = m.get("event") or {}
    event["archive_id"] = archive_id
    phase4_event("archive_manifest", service="archive", archive_id=archive_id,
                 request_id=event.get("request_id"), question_id=event.get("question_id"),
                 kind=event.get("kind"))
    for required in ("user_id", "interview_session_id", "request_id", "kind"):
        if not event.get(required):
            s.quarantine_dir(archive_id, "missing_manifest_field")
            return {"ok": False, "archive_id": archive_id, "action": "quarantine"}

    audio = m.get("audio")
    st = store()
    key = object_key(event, archive_id) if audio else None
    event["object_key"] = key

    if st.erased(event["interview_session_id"]):
        return _quarantine(archive_id, "session_erased_before_upload", key, purge=True)

    row = st.existing(event)
    if row is not None:
        if row.get("object_key"):
            key = row["object_key"]
            event["object_key"] = key
        if row.get("segment_no") is not None:
            event["segment_no"] = row["segment_no"]
            if audio and not row.get("object_key"):
                key = object_key(event, archive_id)
                event["object_key"] = key
        if audio and key is None:
            return _quarantine(archive_id, "row_missing_object_key", None, purge=True)
    else:
        insert_started = time.perf_counter()
        inserted = st.insert({**m, "event": event,
                              "segment_no": event.get("segment_no", m.get("segment_no"))})
        observe("archive_pg_insert_seconds", time.perf_counter() - insert_started,
                {"service": "archive", "result": "inserted" if inserted else "existing"})
        if not inserted:
            row = st.existing(event)
            if row is None:
                if st.erased(event["interview_session_id"]):
                    return _quarantine(archive_id, "session_erased_before_insert", key, purge=True)
                return {"ok": False, "archive_id": archive_id, "action": "retry", "reason": "insert_race"}
            if row.get("object_key"):
                key = row["object_key"]
                event["object_key"] = key
        elif not st.session_exists(event["user_id"], event["interview_session_id"]):
            return _quarantine(archive_id, "session_missing", key, purge=True)
        else:
            # First successful INSERT only (rowcount == 1); replay is excluded.
            _record_archived_asr(event, archive_id, s.ready)

    if not audio:
        if event.get("kind") == "asr" and event.get("status") == "success":
            return _quarantine(archive_id, "missing_audio", None, purge=True)
        s.finish(archive_id)
        return {"ok": True, "archive_id": archive_id, "action": "metadata_only"}

    wav_path = s.ready / archive_id / audio.get("filename", "audio.wav")
    try:
        data = wav_path.read_bytes()
    except OSError:
        return _quarantine(archive_id, "audio_file_missing", key, purge=False)
    if len(data) != int(audio.get("bytes", -1)) or hashlib.sha256(data).hexdigest() != audio.get("sha256"):
        return _quarantine(archive_id, "audio_corrupt", key, purge=False)

    client, bucket = audio_storage()
    try:
        state = _object_state(client, bucket, key, audio["bytes"], audio["sha256"])
        if state == "missing":
            put_started = time.perf_counter()
            client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="audio/wav",
                              Metadata={"sha256": audio["sha256"]})
            observe("archive_s3_put_seconds", time.perf_counter() - put_started,
                    {"service": "archive", "result": "ok"})
            inc("archive_s3_put_bytes_total", {"service": "archive"}, value=len(data))
            _check_object(client, bucket, key, audio["bytes"], audio["sha256"])
        elif state != "match":
            return _quarantine(archive_id, "existing_object_mismatch", key, purge=False)
    except Exception:
        raise

    if st.erased(event["interview_session_id"]):
        return _quarantine(archive_id, "session_erased_during_upload", key, purge=True)
    current = st.existing(event)
    if current is None:
        return _quarantine(archive_id, "row_deleted_during_upload", key, purge=True)
    if current.get("object_key") and current["object_key"] != key:
        key = current["object_key"]
        event["object_key"] = key
    if not current.get("audio_ready"):
        if not st.mark_ready(archive_id, key):
            if st.erased(event["interview_session_id"]) or st.existing(event) is None:
                return _quarantine(archive_id, "row_deleted_before_ready", key, purge=True)
            raise RuntimeError("archive row was not marked ready")
        _check_object(client, bucket, key, audio["bytes"], audio["sha256"])
    elif current.get("object_key"):
        state = _object_state(client, bucket, key, audio["bytes"], audio["sha256"])
        if state == "missing":
            put_started = time.perf_counter()
            client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="audio/wav",
                              Metadata={"sha256": audio["sha256"]})
            observe("archive_s3_put_seconds", time.perf_counter() - put_started,
                    {"service": "archive", "result": "ok"})
            inc("archive_s3_put_bytes_total", {"service": "archive"}, value=len(data))
            _check_object(client, bucket, key, audio["bytes"], audio["sha256"])
        elif state != "match":
            return _quarantine(archive_id, "ready_object_mismatch", key, purge=False)
        s.finish(archive_id)
        return {"ok": True, "archive_id": archive_id, "action": "already_complete"}
    s.finish(archive_id)
    return {"ok": True, "archive_id": archive_id, "action": "uploaded"}


def _canonical_uuid(value):
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except (AttributeError, TypeError, ValueError):
        return False


@app.task(bind=True, name="interviewmate.archive", acks_late=True,
          reject_on_worker_lost=True, ignore_result=True)
def archive_task(self, archive_id):
    # Validate before process() or note_failure(): a malformed broker message
    # must not create a retry file or mutate any spool entry.
    if not _canonical_uuid(archive_id):
        logger.warning("archive task rejected non-canonical id type=%s length=%s",
                       type(archive_id).__name__,
                       len(archive_id) if isinstance(archive_id, (str, bytes)) else -1)
        return {"ok": False, "archive_id": None, "action": "rejected", "reason": "invalid_archive_id"}
    started = time.perf_counter()
    try:
        result = process(archive_id)
        observe("archive_process_seconds", time.perf_counter() - started, {"service": "archive"})
        inc("archive_process_total", {"service": "archive", "result": str(result.get("action", "unknown"))})
        phase4_event("archive_process", service="archive", archive_id=archive_id,
                     status=result.get("action"), code=result.get("reason"))
        return result
    except Exception as error:
        try:
            attempts, delay = spool().note_failure(archive_id, type(error).__name__)
        except Exception:
            attempts, delay = 1, 5
        logger.warning("archive task deferred id=%s attempts=%s delay=%s error=%s",
                       archive_id, attempts, delay, type(error).__name__)
        # Ack now; the durable spool + scanner provide the retry.  A worker kill
        # before this point leaves the message unacked for broker redelivery.
        return {"ok": False, "archive_id": archive_id, "action": "retry", "attempts": attempts}


@app.task(name="interviewmate.archive_scan", ignore_result=True)
def archive_scan():
    url = os.environ.get("RAG_BROKER_URL")
    if not url:
        return {"ok": False, "reason": "broker_unconfigured"}
    redis = Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
    token = f"{os.getpid()}:{time.time_ns()}"
    try:
        if not redis.set(SCAN_LOCK, token, nx=True, ex=15):
            return {"ok": True, "skipped": "locked"}
    except Exception:
        return {"ok": False, "reason": "redis_unavailable"}
    try:
        s = spool()
        removed = s.sweep_tmp()
        orphaned = s.sweep_orphans()
        now = time.time()
        # Fair bounded scan: rotate a persistent cursor; filter retry/claim before
        # choosing work.  A long prefix of backed-off items cannot starve later
        # ready items.  Local capture is capped at 128, but the scan itself is
        # bounded at 2000 examined / 200 sent.
        names = s.ids(0)
        sent = skipped = 0
        examined = 0
        start = s.scan_cursor() % max(1, len(names))
        for offset in range(len(names)):
            if examined >= 2000 or sent >= 200:
                break
            archive_id = names[(start + offset) % len(names)]
            examined += 1
            attempts, next_at = s.retry_state(archive_id)
            if next_at > now or s.sent_state(archive_id) > now:
                skipped += 1
                continue
            try:
                path = s.ready / archive_id
                if now - path.stat().st_mtime < 1:
                    continue
            except OSError:
                continue
            # If erasure won while the request was still local, purge now even
            # before a worker picks the manifest up.
            try:
                m = s.read_manifest(archive_id)
                if m and store().erased((m.get("event") or {}).get("interview_session_id")):
                    store().enqueue_delete((m.get("event") or {}).get("object_key"))
                    s.purge(archive_id)
                    skipped += 1
                    continue
            except Exception:
                # DB unavailable: do not delete a local copy based on a guess.
                skipped += 1
                continue
            try:
                app.send_task("interviewmate.archive", args=[archive_id], task_id=archive_id,
                              queue=QUEUE, retry=False)
                s.mark_sent(archive_id, ttl=300)
                sent += 1
            except Exception:
                skipped += 1
        s.set_scan_cursor((start + examined) % max(1, len(names)))
        return {"ok": True, "sent": sent, "skipped": skipped, "examined": examined,
                "tmp_removed": removed, "orphaned": orphaned, "spool": s.snapshot()}
    finally:
        try:
            # Delete only our lock; a late worker cannot clear a newer lock.
            if redis.get(SCAN_LOCK) == token.encode():
                redis.delete(SCAN_LOCK)
        except Exception:
            pass


@app.task(name="interviewmate.archive_health", ignore_result=True)
def archive_health():
    try:
        return {"ok": True, "spool": spool().snapshot(), "pid": os.getpid()}
    except Exception as error:
        return {"ok": False, "error": type(error).__name__}
