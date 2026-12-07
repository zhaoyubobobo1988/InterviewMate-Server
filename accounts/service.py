"""Django ASGI entry point and lifetime of the shared account pool."""

import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager

from django.core.asgi import get_asgi_application
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from .archive_sink import audio_storage
from .store import open_store


logger = logging.getLogger(__name__)


async def health(request):
    """Per-worker liveness/readiness probe; no business state is cached here."""
    store = request.app.state.accounts
    try:
        async with store.pool.connection() as db:
            await db.execute("SELECT 1")
    except Exception:
        return JSONResponse({"status": "unavailable", "database": "down"}, status_code=503)
    return JSONResponse({"status": "ok", "database": "up", "workers": "independent"},
                        headers={"X-Worker-Pid": str(os.getpid())})


def create_app(database_url=None, *, clock=None):
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "accounts.settings")
    django_app = get_asgi_application()

    @asynccontextmanager
    async def lifespan(application):
        async with open_store(database_url or os.environ["IM_ACCOUNTS_DATABASE_URL"], clock=clock, max_size=8) as store, AsyncExitStack() as resources:
            application.state.accounts = store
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
                    knowledge = CampusKnowledge(pool)
                application.state.knowledge = knowledge
                try:
                    audio = audio_storage()
                except (KeyError, ValueError) as error:
                    logger.error("Archive object storage configuration is incomplete (%s)", type(error).__name__)
                application.state.archive_audio = audio
                yield
            finally:
                if audio:
                    audio[0].close()
                if knowledge:
                    knowledge.objects.client.close()

    return Starlette(routes=[Route("/health", health), Mount("/", app=django_app)], lifespan=lifespan)
