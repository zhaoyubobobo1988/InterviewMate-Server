"""Bounded per-user queues for fixed batches or continuous inference."""

import asyncio
import inspect
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field, replace
import logging
import os
import re
import time
from types import SimpleNamespace
import unicodedata
import uuid

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("qwen_asr_service")


_HOTWORD_PREFIX = "the following words may appear in the audio:"
_HOTWORD_FILLER_PREFIX = re.compile(r"^\s*(?:[嗯呃额唔啊哦]+[\s,，、;；。.!?！？…]+)+")
_LIST_SEPARATOR = re.compile(r"[,，、;；]")
_LIST_SPACING = re.compile(r"[\s,，、;；]+")


def _hotword_list_key(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    return _LIST_SPACING.sub("", text.removeprefix(_HOTWORD_PREFIX)).rstrip(".。!?！？")


def _echoes_hotwords(text, context):
    if not text:
        return False
    lists = [
        line.split(":", 1)[1]
        for line in context.splitlines()
        if line.casefold().startswith(_HOTWORD_PREFIX)
    ]
    if len(lists) > 1:
        lists.append(",".join(lists))
    keys = {_hotword_list_key(text)}
    if filler := _HOTWORD_FILLER_PREFIX.match(text):
        keys.add(_hotword_list_key(text[filler.end():]))
    return any(
        len([word for word in _LIST_SEPARATOR.split(words) if word.strip()]) >= 3
        and _hotword_list_key(words) in keys
        for words in lists
    )


def _clean_result(result, hinted_context):
    if _echoes_hotwords(result.text, hinted_context):
        return SimpleNamespace(text="", language=result.language)
    return result


@dataclass(frozen=True)
class Limits:
    batch_size: int = 4
    batch_wait_ms: int = 10
    max_pending: int = 12
    max_per_user: int = 2
    max_audio_seconds: int = 900
    batch_audio_seconds: int = 300

    def __post_init__(self):
        for name in ("batch_size", "max_pending", "max_per_user", "max_audio_seconds", "batch_audio_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be nonnegative")
        if self.batch_audio_seconds < 30 or self.max_audio_seconds < 30:
            raise ValueError("audio budgets must accommodate one 30-second WAV")

    @classmethod
    def from_env(cls):
        return cls(**{name: int(os.environ.get("ASR_" + name.upper(), default))
                      for name, default in cls().__dict__.items()})


def busy(code, message, status=503):
    return HTTPException(status, {"code": code, "message": message})


@dataclass(eq=False)
class Job:
    user_id: str
    samples: object
    context: str
    seconds: float
    started_at: float
    future: asyncio.Future
    queued_at: float
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    queue_ms: float = 0
    admission_ms: float = 0
    read_ms: float = 0
    prepare_queue_ms: float = 0
    prepare_ms: float = 0
    hotword_retry_ms: float = 0
    engine_ms: float | None = None


async def finish_native(awaitable):
    """Keep admission and file ownership until a submitted native call has actually ended."""
    work = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not work.cancelled():
            work.exception()
        raise


class Scheduler:
    def __init__(self, infer, limits):
        self.infer = infer
        self.limits = limits
        self.queues = OrderedDict()
        self.users = Counter()
        self.audio_seconds = 0.0
        self.queued = 0
        self.running = 0
        self.counts = Counter()
        self.closing = False
        self.wake = asyncio.Event()
        self.capacity = asyncio.Event()
        self.waiting_for_capacity = 0
        # A decoding job owns its user slot and audio budget before the native
        # reader starts.  It is deliberately not in the inference queue yet.
        self.decoding = 0
        self.decoding_drained = asyncio.Event()
        self.decoding_drained.set()
        self.worker = asyncio.create_task(self._run())

    async def enqueue(self, user_id, seconds, read_samples, context, started_at):
        admission_started = time.perf_counter()
        self.waiting_for_capacity += 1
        try:
            while not self.closing and (
                self.users[user_id] >= self.limits.max_per_user
                or self.queued + self.running >= self.limits.max_pending
                or (self.queued + self.running > 0 and self.audio_seconds + seconds > self.limits.max_audio_seconds)
            ):
                self.capacity.clear()
                await self.capacity.wait()
            if self.closing:
                raise busy("service_stopping", "语音服务正在停止")
            # Reserve before the first await.  Decoding is part of the
            # outstanding count and audio budget; otherwise two callers could
            # both pass the old counters while their readers are in flight.
            loop = asyncio.get_running_loop()
            job = Job(user_id, None, context, seconds, started_at, loop.create_future(),
                      admission_started)
            job.admission_ms = (time.perf_counter() - admission_started) * 1000
            job.state = "decoding"
            self.users[user_id] += 1
            self.queued += 1
            self.audio_seconds += seconds
            self.counts["accepted"] += 1
            self.decoding += 1
            self.decoding_drained.clear()
        finally:
            self.waiting_for_capacity -= 1

        read_started = time.perf_counter()
        try:
            samples = read_samples()
            job.samples = await finish_native(samples) if inspect.isawaitable(samples) else samples
            job.read_ms = (time.perf_counter() - read_started) * 1000
            if self.closing:
                raise busy("service_stopping", "语音服务正在停止")
        except BaseException:
            self.queued -= 1
            job.future.cancel()
            self._release(job)
            raise
        finally:
            self.decoding -= 1
            if not self.decoding:
                self.decoding_drained.set()

        job.state = "queued"
        self.queues.setdefault(user_id, deque()).append(job)
        self.wake.set()
        return job

    def _release(self, job):
        self.users[job.user_id] -= 1
        if not self.users[job.user_id]:
            del self.users[job.user_id]
        self.audio_seconds = max(0.0, self.audio_seconds - job.seconds)
        job.state = "done"
        self.capacity.set()

    def _remove_queued(self, job):
        jobs = self.queues[job.user_id]
        jobs.remove(job)
        if not jobs:
            del self.queues[job.user_id]
        self.queued -= 1
        self._release(job)
        self.wake.set()

    def cancel(self, job):
        if job.state == "done" or job.future.cancelled():
            return
        self.counts["cancelled"] += 1
        if job.state == "queued":
            self._remove_queued(job)
        # Running GPU work keeps its capacity until the actual call returns.
        job.future.cancel()

    def _take(self, slots, audio_budget=None):
        batch, seconds = [], 0.0
        while self.queues and len(batch) < slots:
            user_id = next(iter(self.queues))
            job = self.queues[user_id][0]
            # The fixed-batch budget limits grouping. A valid long recording
            # can use a batch on its own.
            if batch and audio_budget is not None and seconds + job.seconds > audio_budget:
                break
            jobs = self.queues.pop(user_id)
            jobs.popleft()
            if jobs:
                self.queues[user_id] = jobs
            job.state = "running"
            job.queue_ms = (time.perf_counter() - job.queued_at) * 1000
            self.queued -= 1
            self.running += 1
            seconds += job.seconds
            batch.append(job)
        return batch

    def _complete(self, job, result, inference_ms, batch_size):
        self.counts["processed"] += 1
        if not job.future.done():
            self.counts["completed"] += 1
            job.future.set_result({
                "result": result, "request_id": job.request_id,
                "admission_ms": round(job.admission_ms, 1),
                "read_ms": round(job.read_ms, 1),
                "queue_ms": round(job.queue_ms, 1),
                "prepare_queue_ms": round(job.prepare_queue_ms, 1),
                "prepare_ms": round(job.prepare_ms, 1),
                "inference_ms": round(inference_ms, 1),
                **({"engine_ms": round(job.engine_ms, 1)} if job.engine_ms is not None else {}),
                "hotword_retry_ms": round(job.hotword_retry_ms, 1),
                "batch_size": batch_size,
                "elapsed_ms": round((time.perf_counter() - job.started_at) * 1000),
            })
        else:
            self.counts["abandoned"] += 1
        logger.info("ASR request=%s user=%s batch=%d audio_s=%.2f admission_ms=%.1f read_ms=%.1f queue_ms=%.1f inference_ms=%.1f hotword_retry_ms=%.1f abandoned=%s",
                    job.request_id, job.user_id, batch_size, job.seconds, job.admission_ms, job.read_ms,
                    job.queue_ms, inference_ms, job.hotword_retry_ms, job.future.cancelled())

    def _fail(self, job):
        self.counts["failed"] += 1
        if not job.future.done():
            job.future.set_exception(busy("inference_failed", "语音识别执行失败", 500))

    def _execute(self, batch):
        started = time.perf_counter()
        results = self.infer(batch)
        if len(results) != len(batch):
            raise RuntimeError("Model result count does not match batch size")
        echoes = [
            index for index, (job, result) in enumerate(zip(batch, results))
            if not job.future.done() and _echoes_hotwords(result.text, job.context)
        ]
        retry_ms = 0.0
        if echoes:
            logger.info("Retrying %d ASR hotword echoes without hints", len(echoes))
            retry_started = time.perf_counter()
            results = list(results)
            try:
                retried = self.infer([replace(batch[index], context="") for index in echoes])
                if len(retried) != len(echoes):
                    raise RuntimeError("ASR retry result count does not match batch size")
            except Exception:
                logger.exception("ASR hotword retry failed")
                for index in echoes:
                    results[index] = SimpleNamespace(text="", language=results[index].language)
            else:
                for index, result in zip(echoes, retried):
                    results[index] = _clean_result(result, batch[index].context)
            retry_ms = (time.perf_counter() - retry_started) * 1000
        for index in echoes:
            batch[index].hotword_retry_ms = retry_ms
        return results, (time.perf_counter() - started) * 1000

    async def _run(self):
        while not self.closing:
            await self.wake.wait()
            self.wake.clear()
            if self.closing:
                break
            if self.queues and self.limits.batch_wait_ms:
                await asyncio.sleep(self.limits.batch_wait_ms / 1000)
            batch = self._take(self.limits.batch_size, self.limits.batch_audio_seconds)
            if not batch:
                continue
            try:
                results, inference_ms = await run_in_threadpool(self._execute, batch)
            except Exception:
                logger.exception("ASR batch inference failed")
                for job in batch:
                    self._fail(job)
            else:
                self.counts["batches"] += 1
                for job, result in zip(batch, results):
                    self._complete(job, result, inference_ms, len(batch))
            finally:
                for job in batch:
                    self.running -= 1
                    self._release(job)
            if self.queues:
                self.wake.set()

    def snapshot(self, user_id=None, admin=False):
        result = {
            "queued": self.queued, "decoding": self.decoding, "running": self.running,
            "waiting_for_capacity": self.waiting_for_capacity,
            "outstanding_audio_seconds": round(self.audio_seconds, 2),
            "limits": self.limits.__dict__, "counts": dict(self.counts),
        }
        if user_id is not None:
            result["user_outstanding"] = self.users[user_id]
        if admin:
            result["users_outstanding"] = dict(self.users)
        return result

    async def close(self):
        self.closing = True
        self.capacity.set()
        for jobs in list(self.queues.values()):
            for job in list(jobs):
                self._remove_queued(job)
                if not job.future.done():
                    job.future.set_exception(busy("service_stopping", "语音服务正在停止"))
        self.wake.set()
        await self.worker
        # Native readers are not interruptible.  Wait for every reservation to
        # finish before the caller shuts the preprocessing pool down.
        await self.decoding_drained.wait()


class ContinuousScheduler(Scheduler):
    """Keep engine slots filled and complete each request as it finishes."""

    def __init__(self, infer, limits):
        self.active = {}
        super().__init__(infer, limits)

    def cancel(self, job):
        task = self.active.get(job) if not job.future.done() else None
        super().cancel(job)
        if task is not None:
            # vLLM aborts an individual request when its generation task is cancelled.
            task.cancel()
            task.add_done_callback(lambda _: self._release_active(job))

    async def _run(self):
        while not self.closing:
            await self.wake.wait()
            self.wake.clear()
            if self.closing:
                break
            slots = self.limits.batch_size - self.running
            for job in self._take(slots):
                self.active[job] = asyncio.create_task(self._transcribe(job))
        await asyncio.gather(*self.active.values(), return_exceptions=True)

    def _release_active(self, job):
        if self.active.pop(job, None) is not None:
            self.running -= 1
            self._release(job)
            self.wake.set()

    async def _transcribe(self, job):
        started = time.perf_counter()
        try:
            result = await self.infer(job.samples, job.context, job.request_id)
            job.prepare_queue_ms = float(getattr(result, "prepare_queue_ms", 0.0))
            job.prepare_ms = float(getattr(result, "prepare_ms", 0.0))
            job.engine_ms = getattr(result, "engine_ms", None)
            if not job.future.done() and _echoes_hotwords(result.text, job.context):
                logger.info("Retrying ASR request %s without hotword hints", job.request_id)
                retry_started = time.perf_counter()
                result = await self.infer(job.samples, "", job.request_id + "-plain")
                result = _clean_result(result, job.context)
                job.hotword_retry_ms = (time.perf_counter() - retry_started) * 1000
        except Exception:
            logger.exception("ASR inference failed for request=%s", job.request_id)
            self._fail(job)
        else:
            # Each engine submission carries one audio and has its own result.
            self._complete(job, result, (time.perf_counter() - started) * 1000, batch_size=1)
        finally:
            self._release_active(job)
