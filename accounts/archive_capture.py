"""Bounded, best-effort capture for the two authenticated interview endpoints."""

import asyncio
import json
import logging
import os
import re
import wave
from time import perf_counter
from uuid import uuid4

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool


logger = logging.getLogger(__name__)


def _event_bytes(event):
    return len(json.dumps(event, ensure_ascii=False).encode("utf-8"))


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
    """Budget includes unfinished requests, queued events and the active write."""

    def __init__(self, sink, max_items=128, max_bytes=64 * 1024 * 1024):
        self.sink = sink
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.pending = set()
        self.pending_bytes = 0
        self.jobs = asyncio.Queue()
        self.closed = False
        self.worker = asyncio.create_task(self._run())

    def begin(self, event, wav_size=0):
        size = wav_size + _event_bytes(event)
        if self.closed or len(self.pending) >= self.max_items or self.pending_bytes + size > self.max_bytes:
            logger.warning("Archive capacity exceeded for request %s", event["request_id"])
            return None
        attempt = ArchiveAttempt(self, event, wav_size, size)
        self.pending.add(attempt)
        self.pending_bytes += size
        return attempt

    async def _run(self):
        while True:
            attempt = await self.jobs.get()
            try:
                wav = None
                if attempt.event["kind"] == "answer":
                    attempt.event["answer"] = await run_in_threadpool("".join, attempt.body)
                    attempt.body.clear()
                if attempt.audio_file is not None:
                    try:
                        wav = await run_in_threadpool(_read_wav, attempt.audio_file, attempt.event)
                    except (OSError, ValueError) as error:
                        logger.error("Archive WAV read failed for %s (%s)", attempt.event["request_id"], type(error).__name__)
                await self.sink.write(attempt.event, wav)
            except Exception as error:
                # Driver exceptions may contain credentials or complete SQL parameters.
                logger.error("Archive write failed for %s (%s)", attempt.event["request_id"], type(error).__name__)
            finally:
                wav = None
                attempt.release()
                del attempt
                self.jobs.task_done()

    async def close(self, drain_seconds=3):
        self.closed = True
        try:
            await asyncio.wait_for(self.jobs.join(), drain_seconds)
        except TimeoutError:
            logger.warning("Archive shutdown timed out with %d unfinished requests", len(self.pending))
        finally:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
            for attempt in list(self.pending):
                attempt.release()
            while not self.jobs.empty():
                self.jobs.get_nowait()
                self.jobs.task_done()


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

    def release(self):
        self.queue.pending.remove(self)
        self.queue.pending_bytes -= self.size
        if self.audio_file is not None:
            self.audio_file.close()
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
        if self not in self.queue.pending:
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

    def finish(self, error=None):
        if self not in self.queue.pending:
            return
        if isinstance(error, HTTPException):
            code = error.detail.get("code") if isinstance(error.detail, dict) else None
            interrupted = error.status_code == 499
            self.event.update(status="interrupted" if interrupted else "failed",
                              error_code=code or ("client_disconnected" if interrupted else f"http_{error.status_code}"))
        elif isinstance(error, asyncio.CancelledError):
            self.event.update(status="interrupted", error_code="request_cancelled")
        elif error is not None:
            self.event.update(status="failed", error_code="internal_error")
        metrics = self.event["metrics"]
        if "tokens" not in self.event and "input_tokens" in metrics and "output_tokens" in metrics:
            self.event["tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
        self.event["elapsed_ms"] = round((perf_counter() - self.started) * 1000)
        if self.resize(_event_bytes(self.event) + self.wav_size + self.body_bytes):
            self.queue.jobs.put_nowait(self)


def begin_capture(request, user_id, kind, question_id, request_id, *, wav_size=0, **fields):
    session = getattr(request.state, "interview_session_id", None)
    if session is None:
        return None
    queue = getattr(request.app.state, "archive_queue", None)
    if queue is None:
        return None
    event = {
        "user_id": user_id, "interview_session_id": session, "kind": kind,
        "question_id": question_id or uuid4().hex, "request_id": request_id,
        "status": "interrupted", "error_code": "client_disconnected", "metrics": {}, **fields,
    }
    version = request.headers.get("x-client-version", "")
    if len(version) <= 64 and re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}(?:[-+][A-Za-z0-9.+-]+)?", version):
        event["client_version"] = version
    return queue.begin(event, wav_size)


async def configure_archive_capture(application, resources):
    from .archive_sink import open_archive_sink

    try:
        sink = await resources.enter_async_context(open_archive_sink())
    except Exception as error:
        logger.error("Archive writer unavailable (%s)", type(error).__name__)
        return
    if sink is not None:
        queue = application.state.archive_queue = ArchiveQueue(sink)
        resources.callback(delattr, application.state, "archive_queue")
        resources.push_async_callback(queue.close)
