"""Parse and index one durable document job at a time."""

import asyncio
import hashlib
import logging
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .documents import InvalidDocument, extract_revision
from .errors import TransientDocumentError
from .evidence import read_lines
from .models import DIMENSIONS, EMBED_BATCH
from .source_assets import read_manifest, validate_index_text
from .storage import KnowledgeStore, LEASE_SECONDS, ObjectStore
from phase4_metrics import observe

logger = logging.getLogger(__name__)


class ClaimLost(Exception):
    pass


async def index(job, store, objects, http):
    own_objects = None

    def object_store():
        nonlocal own_objects
        if objects is not None:
            return objects
        if own_objects is None:
            own_objects = ObjectStore()
        return own_objects

    try:
        stage_started = time.perf_counter()
        with TemporaryDirectory(prefix="interviewmate-evidence-") as directory:
            checkpoint = None
            if job.get("local_upload"):
                spool = Path(os.environ["RAG_UPLOAD_DIR"]) / str(job["revision_id"])
                checkpoint = spool.with_suffix(".evidence")
            if checkpoint is not None and checkpoint.is_dir():
                bundle = checkpoint
                chunks = await asyncio.to_thread(read_lines, bundle / "chunks.jsonl")
            else:
                if checkpoint is None:
                    data = await object_store().get(job["object_key"])
                else:
                    try:
                        data = await asyncio.to_thread(spool.read_bytes)
                    except FileNotFoundError:
                        data = await object_store().get(job["object_key"])
                bundle, chunks = await asyncio.to_thread(extract_revision, data, job, directory)
                await asyncio.to_thread(validate_index_text, bundle)
                if checkpoint is not None and not await store.save_parse_checkpoint(job, bundle, checkpoint):
                    raise ClaimLost
            assets = read_manifest(bundle)["assets"]
            destination = object_store() if any(a["kind"] != "original" for a in assets) else None
            observe("indexer_parse_seconds", time.perf_counter() - stage_started,
                    {"service": "indexer", "stage": "parse"})
            await embed_and_publish(job, store, http, bundle, chunks, destination)
    finally:
        if own_objects is not None:
            own_objects.client.close()


async def embed_and_publish(job,store,http,bundle,chunks,objects):
    durable = job.get("local_upload")
    stage_started = time.perf_counter()
    saved = await store.saved_embeddings(job) if durable else {}
    vectors = [None] * len(chunks)
    for offset in range(0, len(chunks), EMBED_BATCH):
        if durable and not await store.renew(job):
            raise ClaimLost
        batch, pending = [], []
        for index in range(offset, min(offset + EMBED_BATCH, len(chunks))):
            text = chunks[index]["content"]
            digest = hashlib.sha256(text.encode()).hexdigest()
            cached = saved.get(index)
            if cached and cached[0] == digest:
                vectors[index] = cached[1]
            else:
                pending.append((index, digest))
                batch.append(text)
        if not batch:
            continue
        response = await http.post("/internal/embed-documents", json={"texts": batch})
        response.raise_for_status()
        payload = response.json()
        embeddings = payload["embeddings"]
        if (payload["model_version"] != store.model_version or len(embeddings) != len(batch)
                or any(len(vector) != DIMENSIONS for vector in embeddings)):
            raise ValueError("Document embedding response does not match its index version or batch")
        entries = [(i, digest, vector) for (i, digest), vector in zip(pending, embeddings, strict=True)]
        if durable and not await store.save_batch(job, entries):
            raise ClaimLost
        for i, _, vector in entries:
            vectors[i] = vector
    observe("indexer_embed_seconds", time.perf_counter() - stage_started,
            {"service": "indexer", "stage": "embed"})
    publish_started = time.perf_counter()
    if not await store.publish(job, chunks, vectors, bundle=bundle, objects=objects):
        raise ClaimLost
    observe("indexer_publish_seconds", time.perf_counter() - publish_started,
            {"service": "indexer", "stage": "publish"})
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
        timeout=httpx.Timeout(float(os.getenv("RAG_DOCUMENT_REQUEST_TIMEOUT_SECONDS", "180")), connect=3), trust_env=False,
    )


async def run_job(job, store, objects, http):
    started = time.perf_counter()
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
    finally:
        observe("indexer_job_seconds", time.perf_counter() - started,
                {"service": "indexer", "stage": "job"})


async def run():
    store = KnowledgeStore.from_env()
    objects = ObjectStore()
    async with store.pool, embedding_client() as http:
        await store.pool.wait()
        while True:
            claim_started = time.perf_counter()
            job = await store.claim()
            observe("indexer_claim_seconds", time.perf_counter() - claim_started,
                    {"service": "indexer", "stage": "claim"})
            if job is None:
                await asyncio.sleep(0.5)
                continue
            await run_job(job, store, objects, http)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())
