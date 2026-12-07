"""Campus indexing worker (prefork). Start with -Q interviewmate.knowledge.

Each task owns its asyncio loop and small PostgreSQL pool.  Nothing is shared
across the prefork boundary; the PostgreSQL claim/lease remains authoritative.
"""

import asyncio

from .broker import INDEX_TASK, create_broker
from .storage import KnowledgeStore
from .worker import embedding_client, run_job
from phase4_celery import install as phase4_install
from phase4_metrics import flush
from phase4_runtime_observers import observe_event_loop, watch_pg_pool
phase4_install("indexer", "interviewmate.knowledge")

app = create_broker()


@app.task(name=INDEX_TASK)
def index_document(user_id, document_id, revision_id):
    async def execute():
        store = KnowledgeStore.from_env()
        watch_pg_pool(store.pool, "indexer_knowledge81", asynchronous=True)
        async with store.pool, embedding_client() as http:
            async with observe_event_loop("indexer"):
                job = await store.claim((user_id, document_id, revision_id))
                if job:
                    await run_job(job, store, None, http)
                    flush()

    asyncio.run(execute())
