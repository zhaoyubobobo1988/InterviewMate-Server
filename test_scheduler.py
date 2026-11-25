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
        defaults = {"batch_wait_ms": 0, **options}
        scheduler = Scheduler(infer or (lambda batch: [SimpleNamespace(text=job.context, language="Chinese") for job in batch]), Limits(**defaults))
        self.schedulers.append(scheduler)
        return scheduler

    async def enqueue(self, scheduler, user, context, seconds=1):
        return await scheduler.enqueue(
            user, seconds, lambda: range(int(seconds * 16000)), context, time.perf_counter()
        )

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
        running = await self.enqueue(scheduler, "seed", "running")
        await asyncio.wait_for(entered.wait(), 2)
        return scheduler, running, gate, calls

    async def test_simultaneous_users_are_batched_with_independent_results(self):
        seen = []

        def infer(batch):
            seen.append([(job.user_id, job.context) for job in batch])
            return [SimpleNamespace(text=job.context, language="Chinese") for job in batch]

        scheduler = self.scheduler(infer, batch_size=4, batch_wait_ms=10)
        jobs = [await self.enqueue(scheduler, user, term) for user, term in [("a", "MySQL"), ("b", "机械公差"), ("c", "Python")]]
        results = await asyncio.gather(*(job.future for job in jobs))
        self.assertEqual(len(seen), 1)
        self.assertEqual([item["result"].text for item in results], ["MySQL", "机械公差", "Python"])
        self.assertTrue(all(item["batch_size"] == 3 for item in results))
        self.assertEqual(scheduler.snapshot()["running"], 0)
        self.assertEqual(scheduler.snapshot()["queued"], 0)

    async def test_single_job_at_batch_budget_runs_alone(self):
        scheduler = self.scheduler(batch_size=4)
        job = await self.enqueue(scheduler, "long", "ctx", seconds=300)
        result = await asyncio.wait_for(job.future, timeout=5)
        self.assertEqual(result["batch_size"], 1)
        self.assertEqual(result["result"].text, "ctx")

    async def test_valid_audio_over_both_budgets_runs_alone(self):
        scheduler = self.scheduler(batch_size=4, batch_audio_seconds=30, max_audio_seconds=30)
        job = await self.enqueue(scheduler, "long", "ctx", seconds=300)
        result = await asyncio.wait_for(job.future, 1)
        self.assertEqual(result["batch_size"], 1)
        self.assertEqual(result["result"].text, "ctx")

    def test_continuous_scheduler_reuses_admission_rules(self):
        self.assertIs(ContinuousScheduler.enqueue, Scheduler.enqueue)

    async def test_round_robin_does_not_let_one_user_jump_ahead(self):
        scheduler, running, gate, calls = await self.block_executor(max_per_user=3)
        waiting = [await self.enqueue(scheduler, user, label) for user, label in [("a", "a1"), ("a", "a2"), ("b", "b1"), ("c", "c1")]]
        gate.set()
        await asyncio.gather(running.future, *(job.future for job in waiting))
        self.assertEqual(calls, ["running", "a1", "b1", "c1", "a2"])

    async def test_per_user_and_global_capacity_wait_then_finish(self):
        scheduler, running, gate, _ = await self.block_executor(max_pending=4)
        jobs = [await self.enqueue(scheduler, "a", label) for label in ("a1", "a2")]
        per_user = asyncio.create_task(self.enqueue(scheduler, "a", "a3"))
        await asyncio.sleep(0)
        self.assertFalse(per_user.done())
        self.assertEqual(scheduler.waiting_for_capacity, 1)

        jobs.append(await self.enqueue(scheduler, "b", "b1"))
        global_waiter = asyncio.create_task(self.enqueue(scheduler, "c", "c1"))
        await asyncio.sleep(0)
        self.assertFalse(global_waiter.done())
        self.assertEqual(scheduler.waiting_for_capacity, 2)
        self.assertEqual(scheduler.queued + scheduler.running, 4)

        gate.set()
        jobs.extend(await asyncio.wait_for(asyncio.gather(per_user, global_waiter), 2))
        results = await asyncio.wait_for(asyncio.gather(running.future, *(job.future for job in jobs)), 2)
        self.assertEqual(len(results), 6)
        self.assertEqual(scheduler.snapshot()["waiting_for_capacity"], 0)

    async def test_queued_request_still_runs_after_the_old_deadline(self):
        scheduler, running, gate, calls = await self.block_executor()
        queued = await self.enqueue(scheduler, "b", "waiting")
        queued.queued_at -= 4
        gate.set()
        await running.future
        result = await asyncio.wait_for(queued.future, 1)
        self.assertGreaterEqual(result["queue_ms"], 4000)
        self.assertEqual(calls, ["running", "waiting"])

    async def test_audio_is_loaded_only_after_admission_and_can_be_cancelled(self):
        scheduler, running, gate, calls = await self.block_executor(max_audio_seconds=30)
        loaded = []

        def load_samples():
            loaded.append(True)
            return range(30 * 16000)

        waiting = asyncio.create_task(scheduler.enqueue("b", 30, load_samples, "waiting", time.perf_counter()))
        await asyncio.sleep(0)
        self.assertEqual(scheduler.waiting_for_capacity, 1)
        self.assertEqual(loaded, [])
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(scheduler.waiting_for_capacity, 0)

        gate.set()
        await running.future
        self.assertEqual(loaded, [])
        self.assertEqual(calls, ["running"])

    async def test_cancelled_queued_request_never_executes(self):
        scheduler, running, gate, calls = await self.block_executor()
        queued = await self.enqueue(scheduler, "b", "cancelled")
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
        waiting = asyncio.create_task(self.enqueue(scheduler, "b", "next"))
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        gate.set()
        job = await asyncio.wait_for(waiting, 1)
        self.assertEqual((await asyncio.wait_for(job.future, 1))["result"].text, "next")
        self.assertEqual(scheduler.running, 0)
        self.assertEqual(sum(scheduler.users.values()), 0)

    async def test_audio_budget_bounds_batch_size(self):
        sizes = []

        def infer(batch):
            sizes.append(len(batch))
            return [SimpleNamespace(text=job.context, language="Chinese") for job in batch]

        scheduler = self.scheduler(infer, batch_size=4, batch_audio_seconds=30)
        jobs = [await self.enqueue(scheduler, user, user, seconds=20) for user in ["a", "b", "c"]]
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
        failed = await self.enqueue(scheduler, "a", "first")
        with self.assertRaises(HTTPException):
            await failed.future
        next_job = await self.enqueue(scheduler, "a", "next")
        succeeded = await next_job.future
        self.assertEqual(succeeded["result"].text, "recovered")
        self.assertEqual(scheduler.running, 0)

    async def test_result_count_violation_is_visible(self):
        scheduler = self.scheduler(lambda batch: [], batch_size=1)
        invalid = await self.enqueue(scheduler, "a", "invalid")
        with self.assertRaises(HTTPException) as error:
            await invalid.future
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

        scheduler = ContinuousScheduler(infer, Limits(batch_size=4, batch_audio_seconds=65))
        self.schedulers.append(scheduler)
        jobs = {label: await self.enqueue(scheduler, label, label, duration) for label, duration in seconds.items()}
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

    async def test_vllm_fills_all_slots_with_short_or_long_audio(self):
        limits = Limits(
            batch_size=32, batch_audio_seconds=180,
            max_pending=50, max_audio_seconds=1500,
        )
        for seconds in (3.75, 30):
            with self.subTest(seconds=seconds):
                release = asyncio.Event()
                self.gates.append(release)

                async def infer(_samples, context, _request_id):
                    await release.wait()
                    return SimpleNamespace(text=context, language="Chinese")

                scheduler = ContinuousScheduler(infer, limits)
                self.schedulers.append(scheduler)
                jobs = [await self.enqueue(scheduler, f"user-{index}", str(index), seconds) for index in range(32)]
                await asyncio.sleep(0)
                self.assertEqual(scheduler.running, 32)
                self.assertEqual(scheduler.queued, 0)
                self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 32 * seconds)
                release.set()
                results = await asyncio.wait_for(asyncio.gather(*(job.future for job in jobs)), 1)
                self.assertEqual([row["result"].text for row in results], [str(index) for index in range(32)])

    async def test_continuous_retries_list_echo_with_leading_filler(self):
        personal = "MySQL, Redis, PostgreSQL, Node.js"
        context = ("The following words may appear in the audio: Docker, Java, Git\n"
                   "The following words may appear in the audio: " + personal)
        echo = "嗯，" + personal
        question = "嗯，我想问 MySQL、Redis、PostgreSQL 和 Node.js 在这里分别起什么作用？"

        for first, retry, expected, expected_contexts in (
            (echo, "MySQL 为什么要用索引？", "MySQL 为什么要用索引？", [context, ""]),
            (echo, "呃，" + personal, "", [context, ""]),
            (question, "", question, [context]),
        ):
            with self.subTest(first=first, retry=retry):
                contexts = []

                async def infer(_samples, hints, _request_id):
                    contexts.append(hints)
                    return SimpleNamespace(text=first if hints else retry, language="Chinese")

                scheduler = ContinuousScheduler(infer, Limits(batch_size=1))
                self.schedulers.append(scheduler)
                job = await self.enqueue(scheduler, "alice", context, seconds=2.7)
                result = await asyncio.wait_for(job.future, 1)
                self.assertEqual(result["result"].text, expected)
                self.assertEqual(contexts, expected_contexts)
                self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 0)

    async def test_continuous_failure_releases_slot_for_next_request(self):
        started = asyncio.Event()
        release = asyncio.Event()
        self.gates.append(release)

        async def infer(_samples, context, _request_id):
            if context == "long":
                started.set()
                await release.wait()
                raise RuntimeError("expected engine failure")
            return SimpleNamespace(text=context, language="Chinese")

        scheduler = ContinuousScheduler(infer, Limits(batch_size=1))
        self.schedulers.append(scheduler)
        long = await self.enqueue(scheduler, "a", "long", 30)
        short = await self.enqueue(scheduler, "b", "short", 5)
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

    async def test_continuous_cancellation_aborts_request_and_releases_slot(self):
        entered, cleaned = asyncio.Event(), asyncio.Event()

        async def infer(_samples, context, _request_id):
            if context == "cancel me":
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    cleaned.set()
            return SimpleNamespace(text=context, language="Chinese")

        scheduler = ContinuousScheduler(infer, Limits(batch_size=1))
        self.schedulers.append(scheduler)
        cancelled = await self.enqueue(scheduler, "a", "cancel me")
        successor = await self.enqueue(scheduler, "b", "next")
        await asyncio.wait_for(entered.wait(), 1)
        scheduler.cancel(cancelled)
        self.assertTrue(cancelled.future.cancelled())
        self.assertEqual(scheduler.running, 1)
        await asyncio.wait_for(cleaned.wait(), 1)
        self.assertEqual((await asyncio.wait_for(successor.future, 1))["result"].text, "next")
        self.assertEqual(scheduler.snapshot()["outstanding_audio_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
