import asyncio
import threading
import time
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
from scheduler import ContinuousScheduler, Limits, Scheduler


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.schedulers = []
        self.gates = []

    async def asyncTearDown(self):
        for gate in self.gates:
            gate.set()
        for scheduler in self.schedulers:
            await scheduler.close()

    def scheduler(self, infer=None, **options):
        defaults = {"batch_wait_ms": 0, "queue_timeout_ms": 2000, **options}
        scheduler = Scheduler(infer or (lambda batch: [SimpleNamespace(text=job.context, language="Chinese") for job in batch]), Limits(**defaults))
        self.schedulers.append(scheduler)
        return scheduler

    def enqueue(self, scheduler, user, context, seconds=1):
        return scheduler.enqueue(user, range(int(seconds * 16000)), context, time.perf_counter())

    async def block_executor(self, **options):
        gate = threading.Event()
        self.gates.append(gate)
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        calls = []

        def infer(batch):
            calls.extend(job.context for job in batch)
            if batch[0].context == "running":
                loop.call_soon_threadsafe(entered.set)
                if not gate.wait(4):
                    raise TimeoutError("Test gate was not released")
            return [SimpleNamespace(text=job.context, language="Chinese") for job in batch]

        scheduler = self.scheduler(infer, batch_size=1, **options)
        running = self.enqueue(scheduler, "seed", "running")
        await asyncio.wait_for(entered.wait(), 2)
        return scheduler, running, gate, calls

    async def test_simultaneous_users_are_batched_with_independent_results(self):
        seen = []

        def infer(batch):
            seen.append([(job.user_id, job.context) for job in batch])
            return [SimpleNamespace(text=job.context, language="Chinese") for job in batch]

        scheduler = self.scheduler(infer, batch_size=4, batch_wait_ms=10)
        jobs = [self.enqueue(scheduler, user, term) for user, term in [("a", "MySQL"), ("b", "机械公差"), ("c", "Python")]]
        results = await asyncio.gather(*(job.future for job in jobs))
        self.assertEqual(len(seen), 1)
        self.assertEqual([item["result"].text for item in results], ["MySQL", "机械公差", "Python"])
        self.assertTrue(all(item["batch_size"] == 3 for item in results))
        self.assertEqual(scheduler.snapshot()["running"], 0)
        self.assertEqual(scheduler.snapshot()["queued"], 0)

    async def test_single_job_at_batch_budget_runs_alone(self):
        scheduler = self.scheduler(batch_size=4, batch_audio_seconds=180, max_audio_seconds=180)
        job = self.enqueue(scheduler, "long", "ctx", seconds=180)
        result = await asyncio.wait_for(job.future, timeout=5)
        self.assertEqual(result["batch_size"], 1)
        self.assertEqual(result["result"].text, "ctx")

    async def test_job_over_batch_budget_is_rejected_before_queueing(self):
        scheduler = self.scheduler(batch_size=4, batch_audio_seconds=30, max_audio_seconds=1500)
        with self.assertRaises(HTTPException) as error:
            self.enqueue(scheduler, "long", "ctx", seconds=180)
        self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(error.exception.detail["code"], "audio_budget_exceeded")
        snapshot = scheduler.snapshot()
        self.assertEqual((snapshot["queued"], snapshot["running"]), (0, 0))

    def test_continuous_scheduler_reuses_admission_rules(self):
        self.assertIs(ContinuousScheduler.enqueue, Scheduler.enqueue)

    async def test_round_robin_does_not_let_one_user_jump_ahead(self):
        scheduler, running, gate, calls = await self.block_executor(max_per_user=3)
        waiting = [self.enqueue(scheduler, user, label) for user, label in [("a", "a1"), ("a", "a2"), ("b", "b1"), ("c", "c1")]]
        gate.set()
        await asyncio.gather(running.future, *(job.future for job in waiting))
        self.assertEqual(calls, ["running", "a1", "b1", "c1", "a2"])

    async def test_per_user_and_global_capacity_are_rejected_immediately(self):
        scheduler, running, gate, _ = await self.block_executor(max_pending=4)
        jobs = [self.enqueue(scheduler, "a", label) for label in ["a1", "a2"]]
        with self.assertRaises(HTTPException) as error:
            self.enqueue(scheduler, "a", "a3")
        self.assertEqual(error.exception.status_code, 429)
        jobs.append(self.enqueue(scheduler, "b", "b1"))
        with self.assertRaises(HTTPException) as error:
            self.enqueue(scheduler, "c", "c1")
        self.assertEqual(error.exception.detail["code"], "server_busy")
        gate.set()
        await asyncio.gather(running.future, *(job.future for job in jobs))

    async def test_expiry_does_not_wait_for_running_model(self):
        scheduler, running, gate, calls = await self.block_executor(queue_timeout_ms=30)
        queued = self.enqueue(scheduler, "b", "expired")
        with self.assertRaises(HTTPException) as error:
            await asyncio.wait_for(queued.future, 1)
        self.assertEqual(error.exception.detail["code"], "queue_deadline_exceeded")
        self.assertEqual(scheduler.running, 1)
        self.assertEqual(scheduler.queued, 0)
        gate.set()
        await running.future
        self.assertEqual(calls, ["running"])

    async def test_cancelled_queued_request_never_executes(self):
        scheduler, running, gate, calls = await self.block_executor()
        queued = self.enqueue(scheduler, "b", "cancelled")
        scheduler.cancel(queued)
        self.assertTrue(queued.future.cancelled())
        self.assertEqual(scheduler.queued, 0)
        gate.set()
        await running.future
        self.assertEqual(calls, ["running"])

    async def test_cancelled_running_request_keeps_real_capacity(self):
        scheduler, running, gate, _ = await self.block_executor(max_pending=1)
        scheduler.cancel(running)
        self.assertTrue(running.future.cancelled())
        self.assertEqual(scheduler.running, 1)
        with self.assertRaises(HTTPException):
            self.enqueue(scheduler, "b", "too early")
        gate.set()
        await scheduler.close()
        self.assertEqual(scheduler.running, 0)
        self.assertEqual(sum(scheduler.users.values()), 0)

    async def test_audio_budget_bounds_batch_size(self):
        sizes = []

        def infer(batch):
            sizes.append(len(batch))
            return [SimpleNamespace(text=job.context, language="Chinese") for job in batch]

        scheduler = self.scheduler(infer, batch_size=4, batch_audio_seconds=30)
        jobs = [self.enqueue(scheduler, user, user, seconds=20) for user in ["a", "b", "c"]]
        await asyncio.gather(*(job.future for job in jobs))
        self.assertEqual(sizes, [1, 1, 1])

    async def test_engine_failure_releases_capacity_for_next_request(self):
        calls = 0

        def infer(batch):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("expected engine failure")
            return [SimpleNamespace(text="recovered", language="Chinese")]

        scheduler = self.scheduler(infer, batch_size=1)
        failed = self.enqueue(scheduler, "a", "first")
        with self.assertRaises(HTTPException):
            await failed.future
        succeeded = await self.enqueue(scheduler, "a", "next").future
        self.assertEqual(succeeded["result"].text, "recovered")
        self.assertEqual(scheduler.running, 0)

    async def test_result_count_violation_is_visible(self):
        scheduler = self.scheduler(lambda batch: [], batch_size=1)
        with self.assertRaises(HTTPException) as error:
            await self.enqueue(scheduler, "a", "invalid").future
        self.assertEqual(error.exception.status_code, 500)

    async def test_continuous_refills_as_soon_as_one_request_finishes(self):
        seconds = {"A": 5, "B": 10, "C": 20, "D": 30, "E": 5}
        started = {label: asyncio.Event() for label in seconds}
        finish = {label: asyncio.Event() for label in seconds}
        self.gates.extend(finish.values())

        async def infer(_samples, context, _request_id):
            started[context].set()
            await finish[context].wait()
            return SimpleNamespace(text=context, language="Chinese")

        scheduler = ContinuousScheduler(infer, Limits(batch_size=4, batch_audio_seconds=65, queue_timeout_ms=2000))
        self.schedulers.append(scheduler)
        jobs = {label: self.enqueue(scheduler, label, label, duration) for label, duration in seconds.items()}
        await asyncio.wait_for(asyncio.gather(*(started[label].wait() for label in "ABCD")), 1)
        self.assertEqual(scheduler.running, 4)
        self.assertEqual(scheduler.queued, 1)
        self.assertFalse(started["E"].is_set())

        finish["A"].set()
        self.assertEqual((await asyncio.wait_for(jobs["A"].future, 1))["result"].text, "A")
        await asyncio.wait_for(started["E"].wait(), 1)
        finish["E"].set()
        self.assertEqual((await asyncio.wait_for(jobs["E"].future, 1))["result"].text, "E")
        self.assertTrue(all(not jobs[label].future.done() for label in "BCD"))
        for label in "BCD":
            finish[label].set()
        await asyncio.wait_for(asyncio.gather(*(jobs[label].future for label in "BCD")), 1)
        self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 0)

    async def test_continuous_admits_32_requests_with_the_compose_audio_budgets(self):
        limits = Limits(
            batch_size=32, batch_audio_seconds=180, queue_timeout_ms=3000,
            max_pending=50, max_audio_seconds=1500,
        )
        for seconds, expected_running in [(3.75, 32), (30, 6)]:
            with self.subTest(seconds=seconds):
                release = asyncio.Event()
                self.gates.append(release)

                async def infer(_samples, context, _request_id):
                    await release.wait()
                    return SimpleNamespace(text=context, language="Chinese")

                scheduler = ContinuousScheduler(infer, limits)
                self.schedulers.append(scheduler)
                jobs = [self.enqueue(scheduler, f"user-{index}", str(index), seconds) for index in range(32)]
                await asyncio.sleep(0)
                self.assertEqual(scheduler.running, expected_running)
                self.assertEqual(scheduler.queued, 32 - expected_running)
                self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 32 * seconds)
                release.set()
                results = await asyncio.wait_for(asyncio.gather(*(job.future for job in jobs)), 1)
                self.assertEqual([row["result"].text for row in results], [str(index) for index in range(32)])

    async def test_continuous_respects_audio_budget_and_releases_failed_slot(self):
        started = asyncio.Event()
        release = asyncio.Event()
        self.gates.append(release)

        async def infer(_samples, context, _request_id):
            if context == "long":
                started.set()
                await release.wait()
                raise RuntimeError("expected engine failure")
            return SimpleNamespace(text=context, language="Chinese")

        scheduler = ContinuousScheduler(infer, Limits(batch_size=4, batch_audio_seconds=30, queue_timeout_ms=2000))
        self.schedulers.append(scheduler)
        long = self.enqueue(scheduler, "a", "long", 30)
        short = self.enqueue(scheduler, "b", "short", 5)
        await asyncio.wait_for(started.wait(), 1)
        self.assertEqual(scheduler.running, 1)
        self.assertEqual(scheduler.queued, 1)

        release.set()
        with self.assertRaises(HTTPException) as error:
            await asyncio.wait_for(long.future, 1)
        self.assertEqual(error.exception.detail["code"], "inference_failed")
        result = await asyncio.wait_for(short.future, 1)
        self.assertEqual(result["result"].text, "short")
        self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
