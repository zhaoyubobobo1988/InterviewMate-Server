"""Django ASGI entry point and lifetime of the shared account pool."""

import asyncio
import logging
import os
import time
from contextlib import AsyncExitStack, asynccontextmanager, suppress

from django.core.asgi import get_asgi_application
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.middleware.base import BaseHTTPMiddleware
from phase4_metrics import gauge, inc, observe
from phase4_runtime_observers import observe_event_loop, watch_pg_pool

from .archive_sink import audio_storage
from .store import open_store


logger = logging.getLogger(__name__)


def _route_label(path):
    for prefix in ("/health", "/v1/account", "/v1/interviews", "/v1/knowledge", "/admin", "/static"):
        if path.startswith(prefix):
            return prefix
    return "other"


_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}


def _method(value):
    value = str(value or "").upper()
    return value if value in _METHODS else "other"


class Phase4Middleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = _route_label(request.url.path)
            method = _method(request.method)
            inc("business_requests_total", {"service": "business", "route": route,
                                            "method": method, "status": str(status)})
            observe("business_request_headers_seconds", time.perf_counter() - started,
                    {"service": "business", "route": route, "method": method})



_ACCOUNT_STATS = ("pg_connections_total", "pg_connections_active", "pg_lock_wait_connections",
                  "pg_longest_query_seconds", "pg_xact_commit", "pg_xact_rollback",
                  "pg_blocks_read", "pg_blocks_hit")


async def _account_stats_loop(store):
    """Low-frequency, read-only aggregate of the existing 85 connection.

    Only this database is inspected. No SQL text, DSN, query parameter, user,
    session, or application content is exported or logged.
    """
    labels = {"target": "accounts85"}
    while True:
        try:
            async with store.pool.connection() as db:
                async with db.transaction():
                    await db.execute("SET TRANSACTION READ ONLY")
                    row = await (await db.execute(
                        "SELECT xact_commit, xact_rollback, blks_read, blks_hit "
                        "FROM pg_stat_database WHERE datname = current_database()"
                    )).fetchone()
                    activity = await (await db.execute(
                        "SELECT count(*) AS total, "
                        "count(*) FILTER (WHERE state = 'active') AS active, "
                        "count(*) FILTER (WHERE wait_event_type = 'Lock') AS lock_wait, "
                        "coalesce(greatest(max(extract(epoch FROM (now() - query_start))) "
                        "FILTER (WHERE state = 'active'), 0), 0) AS longest "
                        "FROM pg_stat_activity WHERE datname = current_database()"
                    )).fetchone()
            gauge("pg_up", 1, labels, mode="max")
            gauge("pg_xact_commit", row["xact_commit"], labels, mode="max")
            gauge("pg_xact_rollback", row["xact_rollback"], labels, mode="max")
            gauge("pg_blocks_read", row["blks_read"], labels, mode="max")
            gauge("pg_blocks_hit", row["blks_hit"], labels, mode="max")
            gauge("pg_connections_total", activity["total"], labels, mode="max")
            gauge("pg_connections_active", activity["active"], labels, mode="max")
            gauge("pg_lock_wait_connections", activity["lock_wait"], labels, mode="max")
            gauge("pg_longest_query_seconds", float(activity["longest"]), labels, mode="max")
        except Exception:
            gauge("pg_up", 0, labels, mode="max")
            for name in _ACCOUNT_STATS:
                gauge(name, None, labels, mode="max")
        await asyncio.sleep(60)

async def health(request):
    """Per-worker liveness/readiness probe; no business state is cached here."""
    store = request.app.state.accounts
    try:
        async with store.pool.connection() as db:
            await db.execute("SELECT 1")
            active_row = await (await db.execute(
                "SELECT count(*) AS count FROM interviewmate.interview_sessions WHERE ended_at IS NULL"
            )).fetchone()
            active = active_row["count"]
    except Exception as error:
        logger.warning("health query failed: %s", type(error).__name__)
        return JSONResponse({"status": "unavailable", "database": "down"}, status_code=503)
    gauge("business_active_sessions", int(active), {"service": "business"}, mode="max")
    return JSONResponse({"status": "ok", "database": "up", "workers": "independent", "active_sessions": int(active)},
                        headers={"X-Worker-Pid": str(os.getpid())})


def create_app(database_url=None, *, clock=None):
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "accounts.settings")
    django_app = get_asgi_application()

    @asynccontextmanager
    async def lifespan(application):
        async with open_store(database_url or os.environ["IM_ACCOUNTS_DATABASE_URL"], clock=clock, max_size=8) as store, AsyncExitStack() as resources:
            application.state.accounts = store
            watch_pg_pool(store.pool, "business_accounts85", asynchronous=True)
            await resources.enter_async_context(observe_event_loop("business"))
            stats_task = asyncio.create_task(_account_stats_loop(store), name="phase4-accounts85-stats")
            audio = None
            knowledge = None
            try:
                if os.environ.get("RAG_UPLOAD_DIR"):
                    from .knowledge import CampusKnowledge

                    pool = store.pool
                    if management_url := os.environ.get("RAG_MANAGEMENT_DATABASE_URL"):
                        from psycopg.rows import dict_row
                        from psycopg_pool import AsyncConnectionPool

                        pool = await resources.enter_async_context(AsyncConnectionPool(
                            management_url, open=False, min_size=1, max_size=4, kwargs={"row_factory": dict_row},
                        ))
                        watch_pg_pool(pool, "business_knowledge81", asynchronous=True)
                    knowledge = CampusKnowledge(pool)
                application.state.knowledge = knowledge
                try:
                    audio = audio_storage()
                except (KeyError, ValueError) as error:
                    logger.error("Archive object storage configuration is incomplete (%s)", type(error).__name__)
                application.state.archive_audio = audio
                yield
            finally:
                stats_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stats_task
                if audio:
                    audio[0].close()
                if knowledge:
                    knowledge.objects.client.close()

    app = Starlette(routes=[Route("/health", health), Mount("/", app=django_app)], lifespan=lifespan)
    app.add_middleware(Phase4Middleware)
    return app
