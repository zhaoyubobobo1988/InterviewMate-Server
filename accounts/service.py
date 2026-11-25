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
            sweeper = asyncio.create_task(sweep_disconnected(store))
            try:
                yield
            finally:
                sweeper.cancel()
                with suppress(asyncio.CancelledError):
                    await sweeper

    return Starlette(routes=[Mount("/", app=django_app)], lifespan=lifespan)
