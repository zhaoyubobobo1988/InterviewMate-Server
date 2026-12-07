"""Bounded Celery Beat scheduler for the small Business control queue.

Celery/Redis ``expires`` is checked by the consumer, not by the broker.  If all
Business consumers are down, an unguarded one-second Beat would append messages
without bound.  This scheduler refuses to publish once the control queue has
reached a small depth; the next Beat tick retries after consumers drain.
"""
from __future__ import annotations

import logging
import os

from celery.beat import PersistentScheduler
from redis import Redis

logger = logging.getLogger(__name__)


class BoundedScheduler(PersistentScheduler):
    def apply_entry(self, entry, producer=None):
        limit = max(1, int(os.environ.get("BUSINESS_QUEUE_MAX", "64")))
        queue = os.environ.get("BUSINESS_QUEUE_NAME", "interviewmate.business")
        try:
            client = Redis.from_url(os.environ["RAG_BROKER_URL"], socket_connect_timeout=1, socket_timeout=1)
            try:
                depth = int(client.llen(queue))
            finally:
                client.close()
        except Exception as error:
            # Do not turn a transient broker probe failure into an unbounded
            # local backlog; the next tick will probe again.
            logger.warning("Beat queue-depth probe failed (%s); skipping this tick", type(error).__name__)
            return None
        if depth >= limit:
            logger.warning("Beat queue %s at %s >= %s; merging/skipping this tick", queue, depth, limit)
            return None
        return super().apply_entry(entry, producer=producer)
