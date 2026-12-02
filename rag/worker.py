"""Parse and index one durable document job at a time."""

import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .documents import InvalidDocument, extract_revision
from .errors import TransientDocumentError
from .models import DIMENSIONS, EMBED_BATCH
from .storage import KnowledgeStore, LEASE_SECONDS, ObjectStore

logger = logging.getLogger(__name__)


class ClaimLost(Exception):
    pass


async def index(job, store, objects, http):
    if job.get("local_upload"):
        path = Path(os.environ["RAG_UPLOAD_DIR"]) / str(job["revision_id"])
        data = await asyncio.to_thread(path.read_bytes)
    else:
        data = await objects.get(job["object_key"])
    with TemporaryDirectory(prefix="interviewmate-evidence-") as directory:
        bundle,chunks=await asyncio.to_thread(extract_revision,data,job,directory)
        await embed_and_publish(job,store,http,bundle,chunks)


async def embed_and_publish(job,store,http,bundle,chunks):
    vectors = []
    for offset in range(0, len(chunks), EMBED_BATCH):
        if job.get("local_upload") and not await store.renew(job):
            raise ClaimLost
        batch = [chunk["content"] for chunk in chunks[offset:offset + EMBED_BATCH]]
        response = await http.post("/internal/embed-documents", json={"texts": batch})
        response.raise_for_status()
        payload = response.json()
        embeddings = payload["embeddings"]
        if (payload["model_version"] != store.model_version or len(embeddings) != len(batch)
                or any(len(vector) != DIMENSIONS for vector in embeddings)):
            raise ValueError("Document embedding response does not match its index version or batch")
        vectors.extend(embeddings)
    if not await store.publish(job, chunks, vectors, bundle=bundle):
        raise ClaimLost
    logger.info("Indexed revision %s with %d chunks", job["revision_id"], len(chunks))


async def index_with_lease(job, store, objects, http):
    async def renew():
        while True:
            await asyncio.sleep(LEASE_SECONDS / 3)
            if not await store.renew(job):
                raise ClaimLost

    work = asyncio.create_task(index(job, store, objects, http))
    lease = asyncio.create_task(renew())
    try:
        completed, _ = await asyncio.wait((work, lease), return_when=asyncio.FIRST_COMPLETED)
        await (work if work in completed else lease)
    finally:
        work.cancel()
        lease.cancel()
        await asyncio.gather(work, lease, return_exceptions=True)


def embedding_client():
    return httpx.AsyncClient(
        base_url=os.environ["RAG_INTERNAL_URL"],
        headers={"Authorization": f"Bearer {os.environ['RAG_INTERNAL_TOKEN']}"},
        timeout=httpx.Timeout(30, connect=3, read=None), trust_env=False,
    )


async def run_job(job, store, objects, http):
    try:
        await index_with_lease(job, store, objects, http)
    except InvalidDocument as error:
        await store.fail(job, str(error), retry=False)
    except TransientDocumentError as error:
        await store.fail(job, str(error), retry=True)
    except ClaimLost:
        logger.info("Lost indexing claim for %s", job["revision_id"])
    except Exception as error:
        logger.warning("Indexing revision %s failed: %s", job["revision_id"], type(error).__name__)
        await store.fail(job, "indexing_unavailable", retry=True)


async def run():
    store = KnowledgeStore.from_env()
    objects = ObjectStore()
    async with store.pool, embedding_client() as http:
        await store.pool.wait()
        while True:
            job = await store.claim()
            if job is None:
                await asyncio.sleep(0.5)
                continue
            await run_job(job, store, objects, http)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())
