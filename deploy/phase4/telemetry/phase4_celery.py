"""Celery task metrics through the Phase 4 cumulative-snapshot client."""
from __future__ import annotations

import time

from phase4_metrics import event as phase4_event, inc, live_gauge, observe

_INSTALLED = False
_ROLE = "celery"
_QUEUE = "celery"
_STARTS: dict[str, float] = {}


def _short(task):
    return str(getattr(task, "name", "unknown")).rsplit(".", 1)[-1][:64]


def _before_publish(headers=None, **_kwargs):
    # Carries only a publish timestamp, never task arguments or payloads.
    if isinstance(headers, dict):
        headers["phase4_published_at"] = time.time()


def _prerun(task=None, task_id=None, request=None, **_kwargs):
    if task_id:
        _STARTS[task_id] = time.perf_counter()
        live_gauge("celery_active_tasks", len(_STARTS), {"role": _ROLE, "queue": _QUEUE}, mode="sum")
        request = request or getattr(task, "request", None)
        headers = getattr(request, "headers", None) or {}
        published = headers.get("phase4_published_at") if isinstance(headers, dict) else None
        if isinstance(published, (int, float)) and not isinstance(published, bool):
            observe("celery_publish_to_prerun_seconds", max(0.0, time.time() - float(published)),
                    {"role": _ROLE, "queue": _QUEUE})


def _retry(task=None, reason=None, **_kwargs):
    inc("celery_task_retry_total", {"role": _ROLE, "queue": _QUEUE,
                                    "task": _short(task), "reason": type(reason).__name__ if reason else "unknown"})


def _postrun(task=None, task_id=None, state=None, **_kwargs):
    started = _STARTS.pop(task_id, None)
    if started is not None:
        observe("celery_task_seconds", time.perf_counter() - started,
                {"role": _ROLE, "queue": _QUEUE, "task": _short(task)})
    label = str(state or "UNKNOWN").lower()
    inc("celery_tasks_total", {"role": _ROLE, "queue": _QUEUE, "task": _short(task), "state": label})
    live_gauge("celery_active_tasks", len(_STARTS), {"role": _ROLE, "queue": _QUEUE}, mode="sum")
    phase4_event("celery_task", service="celery", role=_ROLE, queue=_QUEUE, task=_short(task),
                 status=label, task_id=task_id)


def _failure(task=None, task_id=None, exception=None, **_kwargs):
    # The final state is counted in task_postrun; this event is for redacted logs only.
    phase4_event("celery_task_failure", service="celery", role=_ROLE, queue=_QUEUE,
                 task=_short(task), status="exception", task_id=task_id,
                 code=type(exception).__name__ if exception is not None else None)


def install(role: str, queue: str):
    global _INSTALLED, _ROLE, _QUEUE
    if _INSTALLED:
        return
    _INSTALLED = True
    _ROLE, _QUEUE = role, queue
    from celery.signals import before_task_publish, task_failure, task_postrun, task_prerun, task_retry
    before_task_publish.connect(_before_publish, weak=False, dispatch_uid=f"phase4-publish-{role}")
    task_retry.connect(_retry, weak=False, dispatch_uid=f"phase4-retry-{role}")
    task_prerun.connect(_prerun, weak=False, dispatch_uid=f"phase4-prerun-{role}")
    task_postrun.connect(_postrun, weak=False, dispatch_uid=f"phase4-postrun-{role}")
    task_failure.connect(_failure, weak=False, dispatch_uid=f"phase4-failure-{role}")
