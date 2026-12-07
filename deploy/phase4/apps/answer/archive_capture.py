"""Durable, bounded capture for the authenticated ASR and Answer endpoints.

Phase 3 removes the in-process archive consumer.  At request completion the
event is written to a shared local spool (outside the event loop), atomically
published, and only then is a best-effort Celery notification attempted.  A
lost Redis notification is recovered by the unified spool scanner.
"""

import asyncio
import json
import logging
import os
import re
import wave
from time import perf_counter
from uuid import uuid4
from phase4_metrics import event as phase4_event, inc, observe

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from .archive_spool import from_env, kick_publish

logger = logging.getLogger(__name__)


def _event_bytes(event):
    return len(json.dumps(event, ensure_ascii=False, default=str).encode("utf-8"))


def _read_wav(stream, event):
    # The upload and its duplicated descriptor share an offset. The request has
    # finished using the upload before the writer is allowed to seek it.
    stream.seek(0)
    header = stream.read(12)
    if header[:4] not in (b"RIFF", b"RIFX", b"RF64") or header[8:] != b"WAVE":
        return None
    if "duration_ms" not in event:
        # A request may fail on model/format before the ASR decoder sees the WAV.
        stream.seek(0)
        try:
            with wave.open(stream, "rb") as audio:
                rate = audio.getframerate()
                if rate > 0:
                    event["duration_ms"] = round(audio.getnframes() * 1000 / rate)
        except (wave.Error, EOFError):
            pass  # Corrupt or unsupported header: duration is unknown.
    stream.seek(0)
    return stream.read()


class ArchiveQueue:
    """Local admission budget; persistence is done under the shared spool lock."""

    def __init__(self, spool, max_items=128, max_bytes=64 * 1024 * 1024):
        self.spool = spool
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.pending = set()
        self.pending_bytes = 0
        self.closed = False

    def begin(self, event, wav_size=0):
        size = wav_size + _event_bytes(event)
        if self.closed or len(self.pending) >= self.max_items or self.pending_bytes + size > self.max_bytes:
            logger.warning("Archive capacity exceeded for request %s", event["request_id"])
            return None
        attempt = ArchiveAttempt(self, event, wav_size, size)
        self.pending.add(attempt)
        self.pending_bytes += size
        return attempt

    async def close(self):
        self.closed = True
        for attempt in list(self.pending):
            attempt.release()


class ArchiveAttempt:
    def __init__(self, queue, event, wav_size, size):
        self.queue = queue
        self.event = event
        self.wav_size = wav_size
        self.size = size
        self.audio_file = None
        self.body = []
        self.body_bytes = 0
        self.started = perf_counter()
        self._finished = False

    def release(self):
        if self in self.queue.pending:
            self.queue.pending.remove(self)
            self.queue.pending_bytes -= self.size
        if self.audio_file is not None:
            try:
                self.audio_file.close()
            except OSError:
                pass
            self.audio_file = None
        self.body.clear()

    def resize(self, size):
        if self.queue.pending_bytes + size - self.size > self.queue.max_bytes:
            logger.warning("Archive capacity exceeded for request %s", self.event["request_id"])
            self.release()
            return False
        self.queue.pending_bytes += size - self.size
        self.size = size
        return True

    async def retain_upload(self, upload):
        if self.wav_size:
            try:
                await run_in_threadpool(upload.file.rollover)
                if self in self.queue.pending:
                    self.audio_file = os.fdopen(os.dup(upload.file.fileno()), "rb")
            except (OSError, ValueError) as error:
                logger.error("Archive WAV capture failed for %s (%s)", self.event["request_id"], type(error).__name__)

    def observe_answer(self, event):
        if self._finished or self not in self.queue.pending:
            return
        if event["type"] == "delta":
            delta = event["delta"]
            size = len(delta.encode("utf-8"))
            if self.resize(self.size + size):
                self.body.append(delta)
                self.body_bytes += size
                if "first_body_ms" not in self.event and delta.strip():
                    self.event["first_body_ms"] = round((perf_counter() - self.started) * 1000)
        elif event["type"] == "error":
            self.event.update(status="failed", error_code=event.get("code", "answer_error"))
        elif event["type"] == "done":
            self.event.update(status="success", error_code=None)

    def record_usage(self, usage):
        metrics = self.event["metrics"]
        for key, field in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"),
                           ("total_tokens", "tokens")):
            value = usage.get(key)
            if type(value) is int and value >= 0:
                if field == "tokens":
                    self.event["tokens"] = value
                else:
                    metrics[field] = value
                if field in ("input_tokens", "output_tokens"):
                    observe("answer_tokens", value, {"service": "answer", "direction": field})
                    phase4_event("answer_usage", service="answer", question_id=self.event.get("question_id"),
                                 request_id=self.event.get("request_id"), archive_id=self.event.get("archive_id"),
                                 tokens_in=(value if field == "input_tokens" else None),
                                 tokens_out=(value if field == "output_tokens" else None))

    async def finish(self, error=None):
        """Publish the completed archive once; never let archive errors escape.

        An attempt that was moved out of ``pending`` (capacity resize, shutdown)
        must not publish: its body/audio buffers have already been released, so a
        later successful ``finish`` would otherwise create an empty success row.
        """
        if self._finished or self not in self.queue.pending:
            return False
        self._finished = True
        try:
            if isinstance(error, HTTPException):
                code = error.detail.get("code") if isinstance(error.detail, dict) else None
                interrupted = error.status_code == 499
                self.event.update(status="interrupted" if interrupted else "failed",
                                  error_code=code or ("client_disconnected" if interrupted else f"http_{error.status_code}"))
            elif isinstance(error, asyncio.CancelledError):
                self.event.update(status="interrupted", error_code="request_cancelled")
            elif error is not None:
                self.event.update(status="failed", error_code="internal_error")
            if self.event.get("kind") == "answer":
                self.event["answer"] = "".join(self.body)
            metrics = self.event["metrics"]
            if "tokens" not in self.event and "input_tokens" in metrics and "output_tokens" in metrics:
                self.event["tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
            self.event["elapsed_ms"] = round((perf_counter() - self.started) * 1000)
            wav = None
            if self.audio_file is not None:
                try:
                    wav = await run_in_threadpool(_read_wav, self.audio_file, self.event)
                except (OSError, ValueError) as error:
                    logger.error("Archive WAV read failed for %s (%s)", self.event["request_id"], type(error).__name__)
            ok, reason = await run_in_threadpool(self.queue.spool.publish, self.event, wav)
            inc("answer_archive_publish_total", {"service": "answer", "result": "ok" if ok else "deferred"})
            phase4_event("answer_archive_finish", service="answer", status=self.event.get("status"),
                         question_id=self.event.get("question_id"), request_id=self.event.get("request_id"),
                         archive_id=self.event.get("archive_id"), duration_ms=self.event.get("elapsed_ms"),
                         kind=self.event.get("kind"))
            if ok:
                # Persistence is complete.  Redis delivery is intentionally not
                # awaited: the scanner is the recovery path if this send is lost.
                kick_publish(self.event["archive_id"])
            else:
                logger.warning("Archive spool not published for %s (%s)", self.event["request_id"], reason)
            return ok
        except BaseException as error:
            logger.error("Archive publish failed for %s (%s)", self.event["request_id"], type(error).__name__)
            return False
        finally:
            self.release()


def begin_capture(request, user_id, kind, question_id, request_id, *, wav_size=0, segment_no=None, **fields):
    session = getattr(request.state, "interview_session_id", None)
    if session is None:
        return None
    queue = getattr(request.app.state, "archive_queue", None)
    if queue is None:
        return None
    event = {
        "archive_id": str(uuid4()),
        "user_id": user_id, "interview_session_id": session, "kind": kind,
        "question_id": question_id or uuid4().hex, "request_id": request_id,
        "status": "interrupted", "error_code": "client_disconnected", "metrics": {}, **fields,
    }
    if segment_no is not None:
        event["segment_no"] = segment_no
    version = request.headers.get("x-client-version", "")
    if len(version) <= 64 and re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}(?:[-+][A-Za-z0-9.+-]+)?", version):
        event["client_version"] = version
    return queue.begin(event, wav_size)


async def configure_archive_capture(application, resources):
    if os.environ.get("IM_ARCHIVE_SPOOL_ENABLED", "1").lower() in ("0", "false", "no"):
        return
    try:
        spool = await run_in_threadpool(from_env)
        spool.sweep_tmp()
    except Exception as error:
        logger.error("Archive spool unavailable (%s)", type(error).__name__)
        return
    queue = application.state.archive_queue = ArchiveQueue(
        spool,
        max_items=int(os.environ.get("IM_ARCHIVE_LOCAL_MAX_ITEMS", "128")),
        max_bytes=int(os.environ.get("IM_ARCHIVE_LOCAL_MAX_BYTES", str(64 * 1024 * 1024))),
    )
    resources.callback(delattr, application.state, "archive_queue")
    resources.push_async_callback(queue.close)
