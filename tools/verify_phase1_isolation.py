"""Check both retrieval branches in an empty, disposable local pgvector database."""
import asyncio
import json
import os
from uuid import uuid4

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rag.migrate import migrate
from rag.models import DIMENSIONS
from rag.storage import KnowledgeStore


async def verify(dsn):
    async with AsyncConnectionPool(dsn, min_size=1, max_size=2, kwargs={"row_factory": dict_row}) as pool:
        store = KnowledgeStore(pool, "phase1-fixture", 128)
        vector = [1.0] + [0.0] * (DIMENSIONS - 1)
        observations = []

        async def register(user, document, revision, replacing):
            await store.register(user, "manual.md", "reference", "md", str(revision), document, revision, replacing)

        async def publish(revision):
            job = await store.claim()
            assert job["revision_id"] == revision
            assert await store.publish(job, [("fixture", "manual " + str(revision))], [vector])

        async def check(user, expected, stage):
            for method, result in (("vector", await store.nearest(user, vector)),
                                   ("bm25", await store.lexical_candidates(user, "manual"))):
                actual = [str(r["revision_id"]) for r in result]
                assert actual == ([str(expected)] if expected else []), (stage, user, method, actual)
                observations.append(dict(stage=stage, tenant=user, method=method, revisions=actual))

        a, b = uuid4(), uuid4()
        old, other, new = uuid4(), uuid4(), uuid4()
        await register("alpha", a, old, False)
        await publish(old)
        await register("beta", b, other, False)
        await publish(other)
        await check("alpha", old, "two-tenants")
        await check("beta", other, "two-tenants")
        await check("empty", None, "two-tenants")
        await register("alpha", a, new, True)
        await check("alpha", old, "replacement-pending")
        await publish(new)
        await check("alpha", new, "replacement-published")
        await check("beta", other, "replacement-published")
        return dict(source="synthetic isolated pgvector", checks=len(observations), observations=observations)


if __name__ == "__main__":
    url = os.environ["IM_PHASE1_TEST_DATABASE_URL"]
    conf = conninfo_to_dict(url)
    if conf.get("host") not in ("127.0.0.1", "::1") or not conf.get("dbname", "").startswith("im_phase1_"):
        raise SystemExit("A disposable loopback database with an im_phase1_ name is required.")
    with psycopg.connect(url) as connection:
        if connection.execute("SELECT to_regnamespace('interviewmate_rag')").fetchone()[0] is not None:
            raise SystemExit("The fixture requires a fresh database.")
    migrate(url)
    print(json.dumps(asyncio.run(verify(url)), indent=2))
