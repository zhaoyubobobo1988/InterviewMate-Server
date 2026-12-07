"""Campus indexing worker (prefork). Start with -Q interviewmate.knowledge.

Each task owns its asyncio loop and small PostgreSQL pool.  Nothing is shared
across the prefork boundary; the PostgreSQL claim/lease remains authoritative.
"""

import asyncio

from .broker import INDEX_TASK, create_broker
from .storage import KnowledgeStore
from .worker import embedding_client, run_job

app = create_broker()


@app.task(name=INDEX_TASK)
def index_document(user_id, document_id, revision_id):
    async def execute():
        store = KnowledgeStore.from_env()
        async with store.pool, embedding_client() as http:
            job = await store.claim((user_id, document_id, revision_id))
            if job:
                await run_job(job, store, None, http)

    asyncio.run(execute())
