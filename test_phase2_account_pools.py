import asyncio
from unittest.mock import AsyncMock, MagicMock

from accounts import service, store


def test_business_expands_only_its_own_account_pool(monkeypatch):
    pool = MagicMock()
    pool.__aenter__.return_value = pool
    pool.wait = AsyncMock()
    factory = MagicMock(return_value=pool)
    monkeypatch.setattr(store, "AsyncConnectionPool", factory)
    monkeypatch.setattr(service, "get_asgi_application", lambda: AsyncMock())
    monkeypatch.setattr(service, "audio_storage", lambda: None)
    monkeypatch.delenv("RAG_UPLOAD_DIR", raising=False)

    async def open_each_role():
        # The ASR and Answer startup path uses open_store without an override.
        async with store.open_store("dbname=unit_test"):
            pass
        business = service.create_app("dbname=unit_test")
        async with business.router.lifespan_context(business):
            assert business.state.accounts.pool is pool

    asyncio.run(open_each_role())
    assert [call.kwargs["max_size"] for call in factory.call_args_list] == [4, 8]
