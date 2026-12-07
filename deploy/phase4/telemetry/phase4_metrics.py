"""Phase 4 per-worker cumulative snapshot client.

The process keeps cumulative counters/histograms and current gauges in memory.
A daemon writes one atomic JSON snapshot per worker every second.  The collector
pulls and sums those snapshots; nothing is cleared after sending, so a lost
scrape cannot lose or double-count a counter.  Dead workers' snapshots stop
refreshing, and the collector expires their live gauges and reports them dead.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

_DIR = os.environ.get("PHASE4_METRICS_DIR", "/test/metrics")
_ROLE = os.environ.get("PHASE4_ROLE", "unknown")
_PID = os.getpid()
_STARTED_AT = time.time()
_GENERATION = f"{int(_STARTED_AT * 1_000_000)}-{_PID}-{uuid.uuid4().hex[:8]}"
_ALIVE = True
_FLUSH_SECONDS = float(os.environ.get("PHASE4_METRICS_FLUSH_SECONDS", "1.0"))
_RETAIN_SECONDS = float(os.environ.get("PHASE4_SNAPSHOT_RETAIN_SECONDS", str(7 * 24 * 3600)))
_MAX_FILES = int(os.environ.get("PHASE4_SNAPSHOT_MAX_FILES", "4096"))
_LAST_CLEANUP = 0.0
_LOCK = threading.Lock()
_COUNTERS: dict[tuple, float] = defaultdict(float)
_HISTS: dict[tuple, list] = {}
_GAUGES: dict[tuple, float] = {}
_STARTED = False
_STOP = False
_MAX_SERIES = 5000
_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 120.0)
_log = logging.getLogger("phase4.events")
if not _log.handlers:
    _log.setLevel(logging.INFO)


def _labels(labels):
    return tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))


def inc(name: str, labels: dict | None = None, value: float = 1.0):
    key = (str(name), _labels(labels))
    with _LOCK:
        if len(_COUNTERS) < _MAX_SERIES:
            _COUNTERS[key] += float(value)


def observe(name: str, value: float, labels: dict | None = None, buckets=_BUCKETS):
    key = (str(name), _labels(labels), tuple(float(x) for x in buckets))
    with _LOCK:
        if key not in _HISTS and len(_HISTS) >= _MAX_SERIES:
            return
        entry = _HISTS.get(key)
        if entry is None:
            entry = [[0] * (len(buckets) + 1), 0.0]
            _HISTS[key] = entry
        n = 0
        for i, bound in enumerate(buckets):
            if value <= bound:
                n = i
                break
        else:
            n = len(buckets)
        entry[0][n] += 1
        entry[1] += float(value)


def gauge(name: str, value: float | None, labels: dict | None = None, mode: str = "last", ttl: float = 0.0):
    # ttl is accepted for API compatibility; the collector applies the snapshot TTL.
    # None removes an unavailable gauge instead of publishing a synthetic zero.
    key = (str(name), _labels(labels), str(mode))
    with _LOCK:
        if value is None:
            _GAUGES.pop(key, None)
            return
        if key not in _GAUGES and len(_GAUGES) >= _MAX_SERIES:
            return
        _GAUGES[key] = float(value)


def live_gauge(name: str, value: float, labels: dict | None = None, mode: str = "sum", ttl: float = 30.0):
    gauge(name, value, {**(labels or {}), "worker": str(_PID)}, mode=mode)


def event(name: str, **fields):
    allowed = {
        "event", "service", "kind", "mode", "status", "code", "request_id",
        "question_id", "archive_id", "interview_session_id", "duration_ms",
        "queue_ms", "first_body_ms", "rag_ms", "archive_ms", "tokens_in",
        "tokens_out", "attempt", "worker", "queue", "task", "task_id", "role", "result",
    }
    payload = {"event": name, "ts": round(time.time(), 3)}
    for key, value in fields.items():
        if key not in allowed or value is None:
            continue
        if isinstance(value, str):
            value = value[:96]
        payload[key] = value
    try:
        _log.info(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    except Exception:
        pass


def _snapshot():
    with _LOCK:
        counters = [(name, dict(labels), value) for (name, labels), value in _COUNTERS.items()]
        hists = [(name, dict(labels), list(buckets), list(counts), total)
                 for (name, labels, buckets), (counts, total) in _HISTS.items()]
        gauges = [(name, dict(labels), mode, value) for (name, labels, mode), value in _GAUGES.items()]
    payload = {
        "role": _ROLE,
        "pid": _PID,
        "generation": _GENERATION,
        "alive": _ALIVE,
        "ts": time.time(),
        "started_at": _STARTED_AT,
        "counters": [{"n": n, "l": l, "v": v} for n, l, v in counters],
        "hists": [{"n": n, "l": l, "b": b, "bc": c, "s": s} for n, l, b, c, s in hists],
        "gauges": [{"n": n, "l": l, "m": m, "v": v} for n, l, m, v in gauges],
    }
    # Pool gauges are read from the live objects in this process.  Import
    # lazily so a release without the observer module still exports metrics.
    try:
        from phase4_runtime_observers import snapshot_pool_gauges
        payload["gauges"].extend(snapshot_pool_gauges())
    except Exception:
        pass
    try:
        from phase4_process_metrics import process_snapshot
        process_counters, process_gauges = process_snapshot()
        payload["counters"].extend(process_counters)
        payload["gauges"].extend(process_gauges)
    except Exception:
        pass
    return payload


def flush():
    """Force one snapshot immediately (used at the end of a short task)."""
    try:
        _write_once(final=False)
    except Exception:
        pass


def _write_once(final=False):
    try:
        os.makedirs(_DIR, exist_ok=True)
        target = os.path.join(_DIR, f"{_ROLE}.{_GENERATION}.json")
        fd, tmp = tempfile.mkstemp(prefix=f".{_ROLE}.", suffix=".tmp", dir=_DIR)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(json.dumps(_snapshot(), separators=(",", ":"), ensure_ascii=False).encode())
                if final:
                    handle.flush()
                    os.fsync(handle.fileno())
            os.chmod(tmp, 0o640)
            os.replace(tmp, target)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        _cleanup()
    except Exception:
        # Monitoring must never affect the core request path.
        return


def _cleanup():
    global _LAST_CLEANUP
    now = time.time()
    if not _MAX_FILES and not _RETAIN_SECONDS:
        return
    if now - _LAST_CLEANUP < 60:
        return
    _LAST_CLEANUP = now
    try:
        files = sorted(Path(_DIR).glob(f"{_ROLE}.*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[_MAX_FILES:]:
            try:
                old.unlink()
            except OSError:
                pass
        for old in files:
            try:
                if now - old.stat().st_mtime > _RETAIN_SECONDS:
                    old.unlink()
            except OSError:
                pass
    except Exception:
        pass


def _loop():
    while not _STOP:
        _write_once()
        time.sleep(_FLUSH_SECONDS)


def start():
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    _write_once()
    threading.Thread(target=_loop, name="phase4-metrics-snapshot", daemon=True).start()


def shutdown():
    global _STOP, _ALIVE
    _STOP = True
    _ALIVE = False
    _write_once(final=True)


def _after_fork():
    """Celery pre-fork imports this module in the parent; each child must own a
    fresh snapshot file, lock, counter set and writer thread."""
    global _PID, _STARTED, _STOP, _STARTED_AT, _LOCK, _GENERATION, _ALIVE, _LAST_CLEANUP
    _PID = os.getpid()
    _STARTED_AT = time.time()
    _GENERATION = f"{int(_STARTED_AT * 1_000_000)}-{_PID}-{uuid.uuid4().hex[:8]}"
    _ALIVE = True
    _STARTED = False
    _STOP = False
    _LAST_CLEANUP = 0.0
    _LOCK = threading.Lock()
    _COUNTERS.clear()
    _HISTS.clear()
    _GAUGES.clear()
    start()


os.register_at_fork(after_in_child=_after_fork)
start()
atexit.register(shutdown)
