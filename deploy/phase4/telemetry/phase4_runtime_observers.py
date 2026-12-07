"""In-process measurements for existing psycopg pools and ASGI event loops."""

import asyncio
import os
import threading
import time
import weakref
from contextlib import asynccontextmanager, contextmanager, suppress


_pools = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _reset_after_fork():
    global _lock, _pools
    _lock = threading.Lock()
    _pools = weakref.WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def watch_pg_pool(pool, name: str, *, asynchronous: bool):
    """Register once after constructing the pool, before giving it to callers.

    `name` is a static logical pool name. The original context manager owns all
    waiting, checkout, commit/rollback, error propagation and returning the lease.
    """
    from phase4_metrics import observe

    with _lock:
        if pool in _pools:
            return pool
        state = {"name": name, "held": 0}
        _pools[pool] = state

    connection = pool.connection

    @contextmanager
    def measure():
        requested = time.monotonic()
        acquired = None

        def granted():
            nonlocal acquired
            acquired = time.monotonic()
            with _lock:
                state["held"] += 1
            observe("app_pg_pool_acquire_seconds", acquired - requested,
                    {"pool": name, "result": "granted"})

        try:
            yield granted
        finally:
            now = time.monotonic()
            if acquired is None:
                observe("app_pg_pool_acquire_seconds", now - requested,
                        {"pool": name, "result": "not_granted"})
            else:
                with _lock:
                    state["held"] -= 1
                observe("app_pg_pool_hold_seconds", now - acquired, {"pool": name})

    @asynccontextmanager
    async def async_connection(*args, **kwargs):
        with measure() as granted:
            async with connection(*args, **kwargs) as conn:
                granted()
                yield conn

    @contextmanager
    def sync_connection(*args, **kwargs):
        with measure() as granted:
            with connection(*args, **kwargs) as conn:
                granted()
                yield conn

    pool.connection = async_connection if asynchronous else sync_connection
    # Publish one real, immediately-visible sample so short-lived tasks still
    # expose pool capacity; subsequent snapshots refresh it while alive.
    try:
        from phase4_metrics import gauge
        stats = pool.get_stats()
        labels = {"pool": name, "worker": str(os.getpid())}
        gauge("app_pg_pool_capacity", stats["pool_max"], labels, mode="sum")
        gauge("app_pg_pool_idle", stats.get("pool_available", 0), labels, mode="sum")
        gauge("app_pg_pool_held", 0, labels, mode="sum")
        gauge("app_pg_pool_waiters", stats.get("requests_waiting", 0), labels, mode="sum")
    except Exception:
        pass
    return pool


def snapshot_pool_gauges():
    """Read pool counters in memory. No SQL, connector checkout or network I/O."""
    with _lock:
        current = [(pool, state["name"], state["held"]) for pool, state in _pools.items()]
    totals = {}
    for pool, name, held in current:
        if pool.closed:
            continue
        try:
            stats = pool.get_stats()
        except Exception:
            continue
        values = totals.setdefault(name, {"capacity": 0, "idle": 0, "held": 0, "waiters": 0})
        values["capacity"] += stats["pool_max"]
        values["idle"] += stats.get("pool_available", 0)
        values["held"] += held
        values["waiters"] += stats.get("requests_waiting", 0)
    return [
        {"n": "app_pg_pool_" + metric, "l": {"pool": name, "worker": str(os.getpid())},
         "m": "sum", "v": value}
        for name, values in totals.items() for metric, value in values.items()
    ]


@asynccontextmanager
async def observe_event_loop(service: str, interval_seconds: float = 1.0):
    from phase4_metrics import observe

    async def sample():
        loop = asyncio.get_running_loop()
        while True:
            expected = loop.time() + interval_seconds
            await asyncio.sleep(interval_seconds)
            delay = max(0.0, loop.time() - expected)
            observe("app_event_loop_lag_seconds", delay, {"service": service},
                    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0))

    task = asyncio.create_task(sample(), name="phase4-event-loop-lag")
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
