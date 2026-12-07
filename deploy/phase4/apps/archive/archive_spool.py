"""Durable local spool for Phase 3 archive hand-off.

The writer publishes a complete directory atomically.  It never talks to
PostgreSQL, Redis or MinIO on the request path: Celery publication is a
best-effort follow-up and the scanner rebuilds anything Redis lost.
"""

from __future__ import annotations

import fcntl
from contextlib import contextmanager
import hashlib
import json
import logging
import os
import shutil
import stat
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from phase4_metrics import gauge as _metric_gauge, inc as _metric_inc, observe as _metric_observe

logger = logging.getLogger(__name__)

# In-flight reservations for this producer process. This never participates in quota decisions.
_pending_bytes = 0
_pending_tasks = 0
_pending_lock = threading.Lock()


def _record_reservation(byte_delta: int, task_delta: int):
    global _pending_bytes, _pending_tasks
    with _pending_lock:
        _pending_bytes += byte_delta
        _pending_tasks += task_delta
        _metric_gauge("spool_local_reserved_bytes", _pending_bytes, mode="sum")
        _metric_gauge("spool_local_reservations", _pending_tasks, mode="sum")


def _timed_fsync(fd, target):
    start = time.monotonic()
    try:
        os.fsync(fd)
    finally:
        _metric_observe("spool_fsync_seconds", time.monotonic() - start, {"target": target})


def _take_budget_lock(fd):
    start = time.monotonic()
    fcntl.flock(fd, fcntl.LOCK_EX)
    _metric_observe("spool_budget_lock_wait_seconds", time.monotonic() - start)


SCHEMA = 1
READY = "ready"
TMP = "tmp"
QUARANTINE = "quarantine"
LOCK = ".spool.lock"
BUDGET = ".budget.json"
BUDGET_LOCK = ".budget.lock"


def _int_env(name, default):
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value >= 0 else default


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _fsync_file(path: Path):
    fd = os.open(path, os.O_RDONLY)
    try:
        _timed_fsync(fd, "metadata")
    finally:
        os.close(fd)


def _fsync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _timed_fsync(fd, "directory")
    finally:
        os.close(fd)


def _write_file(path: Path, data: bytes):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            started = time.monotonic()
            out.write(data)
            out.flush()
            _metric_observe("spool_payload_write_seconds", time.monotonic() - started)
            _timed_fsync(out.fileno(), "payload")
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _dir_size(path: Path) -> int:
    total = 0
    try:
        for root, dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.stat(os.path.join(root, name), follow_symlinks=False).st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


@dataclass(frozen=True)
class SpoolConfig:
    root: Path
    high_bytes: int
    low_bytes: int
    min_free_bytes: int
    local_max_items: int
    local_max_bytes: int


class Reservation:
    """A reservation token holding one open shared-activity file descriptor."""

    __slots__ = ("size", "_activity_fd")

    def __init__(self, size: int, activity_fd: int):
        self.size = int(size)
        self._activity_fd = activity_fd
        _record_reservation(self.size, 1)

    def close(self):
        fd, self._activity_fd = self._activity_fd, None
        if fd is None:
            return
        _record_reservation(-self.size, -1)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


class SpoolBudget:
    """Cross-process accounting with one shared/exclusive activity lock.

    Normal accounting is cheap: reserve/commit/release only take the short
    ``.budget.lock`` and update the cached counter.  Every publish holds a
    shared lock on ``.activity.lock`` from before reserve until commit/release,
    and every delete holds it while removing bytes and subtracting the count.
    ``reconcile`` tries the exclusive activity lock; if any publish/delete is in
    flight it defers (keeping the shared counter) instead of scanning while a
    target is being written.  Only an idle spool is scanned and written back.
    The OS releases the activity lock automatically on process exit.
    """

    def __init__(self, root: Path, high: int, low: int, min_free: int):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.high = int(high)
        self.low = int(low)
        self.min_free = int(min_free)
        self.state = self.root / BUDGET
        self.lock = self.root / BUDGET_LOCK
        self.activity = self.root / ".activity.lock"
        try:
            fd = os.open(self.activity, os.O_RDWR | os.O_CREAT, 0o600)
            os.close(fd)
            os.chmod(self.activity, 0o600)
        except OSError:
            pass

    def _read(self):
        try:
            data = json.loads(self.state.read_text("utf-8"))
            return max(0, int(data.get("used", 0))), bool(data.get("low", False))
        except (OSError, ValueError, TypeError):
            return 0, False

    def _write(self, used: int, low: bool):
        tmp = self.state.with_name(f"{BUDGET}.{os.getpid()}.{time.time_ns()}")
        tmp.write_text(json.dumps({"used": max(0, used), "low": bool(low)}), "utf-8")
        os.chmod(tmp, 0o600)
        _fsync_file(tmp)
        os.replace(tmp, self.state)
        _fsync_dir(self.root)

    def _disk_free(self):
        try:
            return shutil.disk_usage(self.root).free
        except OSError:
            return 0

    def _scan_used(self) -> int:
        """One directory walk; caller holds the exclusive activity lock."""
        used = 0
        try:
            for entry in (self.root / READY).iterdir():
                try:
                    if entry.is_dir():
                        used += _dir_size(entry)
                    elif entry.is_file():
                        used += entry.stat().st_size
                except OSError:
                    continue
        except OSError:
            pass
        for name in (TMP, QUARANTINE):
            used += _dir_size(self.root / name)
        return used

    @contextmanager
    def activity_shared(self):
        fd = os.open(self.activity, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            yield fd
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _try_activity_exclusive(self):
        fd = os.open(self.activity, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            os.close(fd)
            return None

    def _low_now(self, used: int, low: bool, free: int) -> bool:
        if used > self.high or (self.min_free and free < self.min_free):
            return True
        if low and used <= self.low and (not self.min_free or free >= self.min_free * 2):
            return False
        return low

    def _snapshot(self, used: int, low: bool, free: int) -> dict:
        return {
            "root": str(self.root), "used_bytes": int(used), "free_bytes": free,
            "high_bytes": self.high, "low_bytes": self.low,
            "min_free_bytes": self.min_free, "low_mode": bool(low),
            "shield_ok": (not self.min_free or free >= self.min_free) and used <= self.high,
        }

    def reserve(self, size: int):
        """Acquire a shared activity lock, reserve bytes, return a token."""
        size = int(size)
        if size < 0:
            raise ValueError("size must be >= 0")
        activity_fd = os.open(self.activity, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(activity_fd, fcntl.LOCK_SH)
            with open(self.lock, "a+b") as lock:
                _take_budget_lock(lock.fileno())
                used, low = self._read()
                free = self._disk_free()
                if low and used <= self.low and (not self.min_free or free >= self.min_free * 2):
                    low = False
                if low:
                    self._write(used, True)
                    return None
                if (self.min_free and free < self.min_free) or used + size > self.high:
                    self._write(used, True)
                    return None
                self._write(used + size, False)
                token = Reservation(size, activity_fd)
                activity_fd = None
                return token
        finally:
            if activity_fd is not None:
                try:
                    fcntl.flock(activity_fd, fcntl.LOCK_UN)
                finally:
                    try:
                        os.close(activity_fd)
                    except OSError:
                        pass

    def commit(self, reservation: Reservation, actual: int):
        """Replace the reservation with exact written bytes; short lock only."""
        if not isinstance(reservation, Reservation):
            return self.reconcile()
        try:
            with open(self.lock, "a+b") as lock:
                _take_budget_lock(lock.fileno())
                used, low = self._read()
                used = max(0, used - reservation.size + max(0, int(actual)))
                free = self._disk_free()
                low = self._low_now(used, low, free)
                self._write(used, low)
                return self._snapshot(used, low, free)
        finally:
            reservation.close()

    def release(self, reservation: Reservation):
        """Release a reservation and its shared activity lock."""
        if not isinstance(reservation, Reservation):
            return self.reconcile()
        try:
            with open(self.lock, "a+b") as lock:
                _take_budget_lock(lock.fileno())
                used, low = self._read()
                used = max(0, used - reservation.size)
                free = self._disk_free()
                low = self._low_now(used, low, free)
                self._write(used, low)
                return self._snapshot(used, low, free)
        finally:
            reservation.close()

    def add_size(self, size: int):
        """Add bytes for metadata written while the shared activity lock is held."""
        with open(self.lock, "a+b") as lock:
            _take_budget_lock(lock.fileno())
            used, low = self._read()
            used = max(0, used + max(0, int(size)))
            free = self._disk_free()
            low = self._low_now(used, low, free)
            self._write(used, low)
            return self._snapshot(used, low, free)

    def remove_size(self, size: int):
        """Decrement after a delete; caller must hold activity_shared()."""
        with open(self.lock, "a+b") as lock:
            _take_budget_lock(lock.fileno())
            used, low = self._read()
            used = max(0, used - max(0, int(size)))
            free = self._disk_free()
            low = self._low_now(used, low, free)
            self._write(used, low)
            return self._snapshot(used, low, free)

    def reconcile(self):
        """Scan/write only when no publish or delete holds a shared lock."""
        fd = self._try_activity_exclusive()
        if fd is None:
            _metric_inc("spool_reconcile_total", {"result": "in_flight"})
            return self.snapshot()
        try:
            with open(self.lock, "a+b") as lock:
                _take_budget_lock(lock.fileno())
                # Compare only an existing numeric ledger with the existing exclusive scan.
                try:
                    previous = json.loads(self.state.read_text("utf-8"))["used"]
                except (OSError, ValueError, KeyError, TypeError):
                    previous = None
                used = self._scan_used()
                labels = {"worker": str(os.getpid())}
                _metric_gauge("spool_reconcile_actual_bytes", used, labels)
                if type(previous) is int:
                    _metric_gauge("spool_reconcile_difference_bytes", previous - used, labels)
                _metric_gauge("spool_reconcile_timestamp_seconds", time.time(), labels)
                _metric_inc("spool_reconcile_total", {"result": "scanned"})
                free = self._disk_free()
                low = used > self.high or (bool(self.min_free) and free < self.min_free)
                self._write(used, low)
                return self._snapshot(used, low, free)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def snapshot(self):
        used, low = self._read()
        return self._snapshot(used, low, self._disk_free())


class Spool:
    def __init__(self, config: SpoolConfig):
        self.config = config
        self.root = config.root
        self.ready = self.root / READY
        self.tmp = self.root / TMP
        self.quarantine = self.root / QUARANTINE
        for directory in (self.root, self.ready, self.tmp, self.quarantine):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                os.chmod(directory, 0o700)
            except OSError:
                logger.warning("archive spool chmod failed for %s", directory)
        self.budget = SpoolBudget(self.root, config.high_bytes, config.low_bytes, config.min_free_bytes)
        self.budget.reconcile()

    def snapshot(self):
        return self.budget.snapshot()

    def publish(self, event: dict, wav: bytes | None):
        """Write spool files, fsync, then atomically rename tmp -> ready.

        Returns (ok, reason).  Capacity/fs errors are local and never raised to
        the real-time request path.
        """
        archive_id = str(event.get("archive_id") or "")
        try:
            if str(UUID(archive_id)) != archive_id:
                return False, "invalid_archive_id"
        except (ValueError, TypeError):
            return False, "invalid_archive_id"
        if (self.ready / archive_id).exists():
            return True, "already_published"

        event = dict(event)
        audio_sha = hashlib.sha256(wav).hexdigest() if wav is not None else None
        manifest = {
            "schema": SCHEMA,
            "archive_id": archive_id,
            "created_at": event.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "kind": event.get("kind"),
            "user_id": event.get("user_id"),
            "interview_session_id": event.get("interview_session_id"),
            "question_id": event.get("question_id"),
            "request_id": event.get("request_id"),
            "segment_no": event.get("segment_no"),
            "event": event,
            "audio": (
                {"filename": "audio.wav", "bytes": len(wav), "sha256": audio_sha}
                if wav is not None else None
            ),
        }
        body = _json(manifest)
        reserve = len(body) + (len(wav) if wav is not None else 0) + 8192
        reservation = self.budget.reserve(reserve)
        if reservation is None:
            _metric_inc("spool_capacity_drop_total")
            return False, "capacity"
        target = self.ready / archive_id
        try:
            target.mkdir(mode=0o700, exist_ok=False)
            os.chmod(target, 0o700)
            if wav is not None:
                audio_tmp = target / "audio.wav.tmp"
                _write_file(audio_tmp, wav)
                os.rename(audio_tmp, target / "audio.wav")
            manifest_tmp = target / "manifest.json.tmp"
            _write_file(manifest_tmp, body)
            # The manifest rename is the atomic publication marker.  The
            # directory and audio may exist before it; the scanner ignores
            # directories without manifest.json and sweeps them as orphans.
            os.rename(manifest_tmp, target / "manifest.json")
            _fsync_dir(target)
            _fsync_dir(self.ready)
            _fsync_dir(self.root)
            actual = len(body) + (len(wav) if wav is not None else 0)
            self.budget.commit(reservation, actual)
            return True, "published"
        except FileExistsError:
            self.budget.release(reservation)
            return target.exists(), "race"
        except BaseException as error:
            shutil.rmtree(target, ignore_errors=True)
            self.budget.release(reservation)
            logger.error("archive spool publish failed for %s (%s)", archive_id, type(error).__name__)
            return False, "local_error"

    def ids(self, limit=100):
        """List published ids; limit<=0 means all for the bounded fair scanner."""
        try:
            names = sorted(os.listdir(self.ready))
        except OSError:
            return []
        if limit and limit > 0:
            names = names[:limit]
        return [name for name in names if (self.ready / name / "manifest.json").is_file()]

    def read_manifest(self, archive_id: str):
        path = self.ready / archive_id / "manifest.json"
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        if str(data.get("archive_id")) != archive_id or data.get("schema") != SCHEMA:
            return None
        return data

    def retry_state(self, archive_id: str):
        try:
            data = json.loads((self.ready / archive_id / "retry.json").read_text("utf-8"))
            return int(data.get("attempts", 0)), float(data.get("next_at", 0))
        except (OSError, ValueError, TypeError):
            return 0, 0.0

    def note_failure(self, archive_id: str, reason: str):
        attempts, _ = self.retry_state(archive_id)
        attempts += 1
        delay = min(300, 2 ** min(8, attempts))
        self.clear_sent(archive_id)
        data = {"attempts": attempts, "next_at": time.time() + delay,
                "reason": reason[:160], "updated_at": datetime.now(timezone.utc).isoformat()}
        path = self.ready / archive_id / "retry.json"
        try:
            with self.budget.activity_shared():
                old_size = path.stat().st_size if path.exists() else 0
                tmp = path.with_name(f"retry.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
                os.chmod(tmp, 0o600)
                _fsync_file(tmp)
                os.replace(tmp, path)
                _fsync_dir(path.parent)
                new_size = path.stat().st_size
                if new_size > old_size:
                    self.budget.add_size(new_size - old_size)
                elif old_size > new_size:
                    self.budget.remove_size(old_size - new_size)
        except OSError:
            pass
        return attempts, delay

    def clear_retry(self, archive_id: str):
        path = self.ready / archive_id / "retry.json"
        try:
            with self.budget.activity_shared():
                size = path.stat().st_size
                path.unlink()
                self.budget.remove_size(size)
        except OSError:
            pass

    def finish(self, archive_id: str):
        """Remove a completed ready directory and return released bytes."""
        path = self.ready / archive_id
        with self.budget.activity_shared():
            size = _dir_size(path)
            shutil.rmtree(path, ignore_errors=True)
            self.budget.remove_size(size)
        return size

    def quarantine_dir(self, archive_id: str, reason: str):
        src = self.ready / archive_id
        dest = self.quarantine / f"{int(time.time())}_{archive_id}"
        try:
            with self.budget.activity_shared():
                error = json.dumps({"reason": reason, "at": datetime.now(timezone.utc).isoformat()})
                (src / "error.json").write_text(error, "utf-8")
                self.budget.add_size(len(error.encode("utf-8")))
                shutil.move(str(src), str(dest))
            return True
        except OSError:
            return False

    def purge(self, archive_id: str):
        """Destroy local manifest/WAV/body for an erased owner or deleted row."""
        path = self.ready / archive_id
        with self.budget.activity_shared():
            size = _dir_size(path)
            shutil.rmtree(path, ignore_errors=True)
            self.budget.remove_size(size)
        return not path.exists()

    def sent_state(self, archive_id: str):
        try:
            data = json.loads((self.ready / archive_id / "sent.json").read_text("utf-8"))
            return float(data.get("next_at", 0))
        except (OSError, ValueError, TypeError):
            return 0.0

    def mark_sent(self, archive_id: str, ttl=300):
        path = self.ready / archive_id / "sent.json"
        try:
            with self.budget.activity_shared():
                old_size = path.stat().st_size if path.exists() else 0
                tmp = path.with_name(f"sent.{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"next_at": time.time() + ttl}), "utf-8")
                os.chmod(tmp, 0o600)
                _fsync_file(tmp)
                os.replace(tmp, path)
                _fsync_dir(path.parent)
                new_size = path.stat().st_size
                if new_size > old_size:
                    self.budget.add_size(new_size - old_size)
                elif old_size > new_size:
                    self.budget.remove_size(old_size - new_size)
        except OSError:
            pass

    def clear_sent(self, archive_id: str):
        path = self.ready / archive_id / "sent.json"
        try:
            with self.budget.activity_shared():
                size = path.stat().st_size
                path.unlink()
                self.budget.remove_size(size)
        except OSError:
            pass

    def scan_cursor(self):
        try:
            return int((self.root / ".scan_cursor").read_text().strip())
        except (OSError, ValueError):
            return 0

    def set_scan_cursor(self, value: int):
        path = self.root / ".scan_cursor"
        try:
            tmp = path.with_name(f".scan_cursor.{os.getpid()}.tmp")
            tmp.write_text(str(int(value)), "utf-8")
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
            _fsync_dir(self.root)
        except OSError:
            pass

    def sweep_tmp(self, older_than=3600):
        now = time.time()
        removed = 0
        with self.budget.activity_shared():
            for name in list(os.listdir(self.tmp)):
                path = self.tmp / name
                try:
                    if now - path.stat().st_mtime > older_than:
                        size = _dir_size(path)
                        shutil.rmtree(path, ignore_errors=True)
                        self.budget.remove_size(size)
                        removed += 1
                except OSError:
                    pass
        return removed

    def sweep_orphans(self, older_than=3600):
        """Preserve incomplete ready directories in quarantine, never publish them."""
        now = time.time()
        moved = 0
        for path in list(self.ready.iterdir()):
            try:
                if not path.is_dir() or (path / "manifest.json").is_file():
                    continue
                if now - path.stat().st_mtime <= older_than:
                    continue
                dest = self.quarantine / f"{path.name}.orphan.{int(now)}"
                with self.budget.activity_shared():
                    shutil.move(str(path), str(dest))
                    reason = json.dumps({"reason": "orphan_no_manifest", "archive_id": path.name})
                    (dest / "reason.json").write_text(reason)
                    self.budget.add_size(len(reason.encode("utf-8")))
                moved += 1
            except OSError:
                continue
        return moved


def from_env(root_default="/test/archive"):
    root = Path(os.environ.get("IM_ARCHIVE_SPOOL_DIR", root_default))
    return Spool(SpoolConfig(
        root=root,
        high_bytes=_int_env("IM_ARCHIVE_SPOOL_HIGH_BYTES", 32 * 1024 ** 3),
        low_bytes=_int_env("IM_ARCHIVE_SPOOL_LOW_BYTES", 8 * 1024 ** 3),
        min_free_bytes=_int_env("IM_ARCHIVE_SPOOL_MIN_FREE_BYTES", 256 * 1024 ** 3),
        local_max_items=_int_env("IM_ARCHIVE_LOCAL_MAX_ITEMS", 128),
        local_max_bytes=_int_env("IM_ARCHIVE_LOCAL_MAX_BYTES", 64 * 1024 * 1024),
    ))


# The publisher is deliberately tiny and best-effort.  A failed send is not an
# archive failure: the durable ready directory is the recovery source.
_publish_client = None
_publish_lock = threading.Lock()


def _client():
    global _publish_client
    with _publish_lock:
        if _publish_client is None:
            from celery import Celery
            url = os.environ.get("RAG_BROKER_URL")
            if not url:
                return None
            client = Celery("interviewmate_archive_publisher", broker=url)
            client.conf.update(
                task_default_queue="interviewmate.archive",
                task_ignore_result=True,
                broker_connection_timeout=2,
                broker_connection_retry_on_startup=False,
                task_publish_retry=False,
                task_serializer="json",
                accept_content=["json"],
            )
            _publish_client = client
        return _publish_client


def publish_archive(archive_id: str):
    client = _client()
    if client is None:
        return False
    try:
        client.send_task("interviewmate.archive", args=[archive_id], task_id=archive_id,
                         queue="interviewmate.archive", retry=False)
        return True
    except Exception as error:
        logger.warning("archive publish deferred for %s (%s)", archive_id, type(error).__name__)
        return False


_PUBLISH_PENDING = set()
MAX_PUBLISH_PENDING = 8


def publish_pending():
    return len(_PUBLISH_PENDING)


def kick_publish(archive_id: str):
    """Schedule a bounded best-effort notification.

    The durable manifest remains authoritative if the cap is hit; the scanner is
    the recovery path.  This avoids an unbounded task/thread queue during a Redis
    outage.
    """
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    if len(_PUBLISH_PENDING) >= MAX_PUBLISH_PENDING:
        return False
    task = loop.create_task(asyncio.to_thread(publish_archive, archive_id))
    _PUBLISH_PENDING.add(task)
    def _done(t):
        _PUBLISH_PENDING.discard(t)
        if not t.cancelled():
            t.exception()
    task.add_done_callback(_done)
    return True
