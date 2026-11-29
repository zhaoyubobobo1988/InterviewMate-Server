"""Django ASGI entry point and lifetime of the shared account pool."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress

from django.core.asgi import get_asgi_application
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from starlette.applications import Starlette
from starlette.routing import Mount

from .archive_cleanup import sweep_archive_objects
from .archive_sink import audio_storage
from .store import open_store


logger = logging.getLogger(__name__)


async def sweep_disconnected(store):
    while True:
        await asyncio.sleep(1)
        try:
            await store.sweep_interviews()
        except (OperationalError, PoolTimeout):
            logger.exception("Could not settle disconnected interviews")


def create_app(database_url=None, *, clock=None):
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "accounts.settings")
    django_app = get_asgi_application()

    @asynccontextmanager
    async def lifespan(application):
        async with open_store(database_url or os.environ["IM_ACCOUNTS_DATABASE_URL"], clock=clock) as store:
            application.state.accounts = store
            tasks = [asyncio.create_task(sweep_disconnected(store))]
            audio = None
            knowledge = None
            try:
                if os.environ.get("RAG_UPLOAD_DIR"):
                    from .knowledge import CampusKnowledge

                    knowledge = CampusKnowledge(store.pool)
                    tasks.append(asyncio.create_task(knowledge.deliver()))
                application.state.knowledge = knowledge
                try:
                    audio = audio_storage()
                except (KeyError, ValueError) as error:
                    logger.error("Archive object storage configuration is incomplete (%s)", type(error).__name__)
                application.state.archive_audio = audio
                if audio:
                    tasks.append(asyncio.create_task(sweep_archive_objects(store.pool, audio)))
                yield
            finally:
                for task in tasks:
                    task.cancel()
                for task in tasks:
                    with suppress(asyncio.CancelledError):
                        await task
                if audio:
                    audio[0].close()
                if knowledge:
                    knowledge.broker.close()
                    knowledge.objects.client.close()

    return Starlette(routes=[Mount("/", app=django_app)], lifespan=lifespan)
