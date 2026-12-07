"""Inspect the initialized Retrieval objects in a disposable loopback PostgreSQL database."""
import asyncio
import json
import os
from pathlib import Path
import sys

from psycopg.conninfo import conninfo_to_dict

from rag.service import app, lifespan


async def verify():
    dsn = os.environ["IM_ACCOUNTS_TEST_DATABASE_URL"]
    endpoint = conninfo_to_dict(dsn)
    if endpoint.get("host") != "127.0.0.1" or not endpoint.get("dbname", "").startswith("im_phase1_"):
        raise ValueError("Use a disposable loopback database named im_phase1_*")
    os.environ.update(RAG_DATABASE_URL=dsn, RAG_READ_ONLY="1", RAG_INTERNAL_TOKEN="local-test",
                      RAG_EMBEDDING_REVISION="fixture", RAG_EMBEDDING_URL="http://127.0.0.1",
                      RAG_RERANKER_URL="http://127.0.0.1", RAG_HYBRID="1")
    # Exercise precisely the per-role settings from the candidate formal Compose.
    import yaml
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for key, value in cfg["services"]["im-personal-rag-retrieval-cutover"]["environment"].items():
        if key.startswith("RAG_"):
            os.environ[key] = str(value)
    async with lifespan(app):
        runtime = app.state.rag
        scheduler = runtime.scheduler
        db, http = runtime.store.pool, runtime.models.http._transport._pool
        async with db.connection() as conn:
            answer = await (await conn.execute("SELECT 1 AS n")).fetchone()
        result = dict(capacity=scheduler.capacity, pipeline_slots=scheduler.pipelines._value,
                      embedding_slots=scheduler.embed_limit, reranking_slots=scheduler.reranking._value,
                      http_max=http._max_connections, http_keepalive=http._max_keepalive_connections,
                      pg_max=db.max_size, sql_passed=(answer["n"] == 1),
                      pg_available=db.get_stats()["pool_available"], boundary="loopback, no model requests")
        assert [result[k] for k in ("capacity", "pipeline_slots", "embedding_slots", "reranking_slots",
                                   "http_max", "http_keepalive", "pg_max")] == [1600, 64, 32, 32, 100, 20, 16]
        assert result["sql_passed"] and result["pg_available"] >= 1
        return result


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    print(json.dumps(asyncio.run(verify()), indent=2))
