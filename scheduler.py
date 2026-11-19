"""Bounded per-user queues for fixed batches or continuous inference."""

import asyncio
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
import logging
import os
import time
import uuid

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("qwen_asr_service")


@dataclass(frozen=True)
class Limits:
    batch_size: int = 4
    batch_wait_ms: int = 10
    queue_timeout_ms: int = 500
    max_pending: int = 12
    max_per_user: int = 2
    max_audio_seconds: int = 180
    batch_audio_seconds: int = 180

    def __post_init__(self):
        for name in ("batch_size", "queue_timeout_ms", "max_pending", "max_per_user", "max_audio_seconds", "batch_audio_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.batch_wait_ms < self.queue_timeout_ms:
            raise ValueError("batch_wait_ms must be nonnegative and below queue_timeout_ms")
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
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    queued_at: float = field(default_factory=time.perf_counter)
    state: str = "queued"
    timer: object = None
    queue_ms: float = 0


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
        self.worker = asyncio.create_task(self._run())

    def enqueue(self, user_id, samples, context, started_at):
        if self.closing:
            raise busy("service_stopping", "语音服务正在停止")
        if self.users[user_id] >= self.limits.max_per_user:
            self.counts["rejected_user"] += 1
            raise busy("user_limit", "该用户尚有未完成的语音请求", 429)
        seconds = len(samples) / 16000
        if seconds > self.limits.batch_audio_seconds:
            self.counts["rejected_audio"] += 1
            raise busy("audio_budget_exceeded", "单条音频超过当前服务批次预算", 400)
        if self.queued + self.running >= self.limits.max_pending or self.audio_seconds + seconds > self.limits.max_audio_seconds:
            self.counts["rejected_capacity"] += 1
            raise busy("server_busy", "语音服务繁忙，请稍后再试")
        loop = asyncio.get_running_loop()
        job = Job(user_id, samples, context, seconds, started_at, loop.create_future())
        self.queues.setdefault(user_id, deque()).append(job)
        self.users[user_id] += 1
        self.queued += 1
        self.audio_seconds += seconds
        self.counts["accepted"] += 1
        job.timer = loop.call_later(self.limits.queue_timeout_ms / 1000, self._expire, job)
        self.wake.set()
        return job

    def _release(self, job):
        self.users[job.user_id] -= 1
        if not self.users[job.user_id]:
            del self.users[job.user_id]
        self.audio_seconds = max(0.0, self.audio_seconds - job.seconds)
        job.state = "done"

    def _remove_queued(self, job):
        jobs = self.queues[job.user_id]
        jobs.remove(job)
        if not jobs:
            del self.queues[job.user_id]
        self.queued -= 1
        job.timer.cancel()
        self._release(job)
        self.wake.set()

    def _expire(self, job):
        if job.state != "queued":
            return
        self._remove_queued(job)
        self.counts["expired"] += 1
        if not job.future.done():
            job.future.set_exception(busy("queue_deadline_exceeded", "语音请求等待超时，未开始识别"))

    def cancel(self, job):
        if job.state == "done" or job.future.cancelled():
            return
        self.counts["cancelled"] += 1
        if job.state == "queued":
            self._remove_queued(job)
        # Running GPU work keeps its capacity until the actual call returns.
        job.future.cancel()

    def _take(self, slots, audio_budget):
        batch, seconds = [], 0.0
        while self.queues and len(batch) < slots:
            user_id = next(iter(self.queues))
            job = self.queues[user_id][0]
            if (time.perf_counter() - job.queued_at) * 1000 >= self.limits.queue_timeout_ms:
                self._expire(job)
                continue
            if seconds + job.seconds > audio_budget:
                break
            jobs = self.queues.pop(user_id)
            jobs.popleft()
            if jobs:
                self.queues[user_id] = jobs
            job.timer.cancel()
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
                "queue_ms": round(job.queue_ms),
                "inference_ms": round(inference_ms), "batch_size": batch_size,
                "elapsed_ms": round((time.perf_counter() - job.started_at) * 1000),
            })
        else:
            self.counts["abandoned"] += 1
        logger.info("ASR request=%s user=%s batch=%d audio_s=%.2f queue_ms=%.1f inference_ms=%.1f abandoned=%s",
                    job.request_id, job.user_id, batch_size, job.seconds, job.queue_ms, inference_ms, job.future.cancelled())

    def _fail(self, job):
        self.counts["failed"] += 1
        if not job.future.done():
            job.future.set_exception(busy("inference_failed", "语音识别执行失败", 500))

    def _execute(self, batch):
        started = time.perf_counter()
        results = self.infer(batch)
        if len(results) != len(batch):
            raise RuntimeError("Model result count does not match batch size")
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
            "queued": self.queued, "running": self.running,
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
        for jobs in list(self.queues.values()):
            for job in list(jobs):
                self._remove_queued(job)
                if not job.future.done():
                    job.future.set_exception(busy("service_stopping", "语音服务正在停止"))
        self.wake.set()
        await self.worker


class ContinuousScheduler(Scheduler):
    """Keep engine slots filled and complete each request as it finishes."""

    def __init__(self, infer, limits):
        self.active = {}
        super().__init__(infer, limits)

    async def _run(self):
        while not self.closing:
            await self.wake.wait()
            self.wake.clear()
            if self.closing:
                break
            slots = self.limits.batch_size - self.running
            audio_budget = self.limits.batch_audio_seconds - sum(job.seconds for job in self.active)
            for job in self._take(slots, audio_budget):
                self.active[job] = asyncio.create_task(self._transcribe(job))
        await asyncio.gather(*self.active.values())

    async def _transcribe(self, job):
        started = time.perf_counter()
        try:
            result = await self.infer(job.samples, job.context, job.request_id)
        except Exception:
            logger.exception("ASR inference failed for request=%s", job.request_id)
            self._fail(job)
        else:
            # Each engine submission carries one audio and has its own result.
            self._complete(job, result, (time.perf_counter() - started) * 1000, batch_size=1)
        finally:
            del self.active[job]
            self.running -= 1
            self._release(job)
            self.wake.set()
