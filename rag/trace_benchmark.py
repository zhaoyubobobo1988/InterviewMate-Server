"""Trace the normal RagRuntime against a frozen evaluation tenant. No Answer/DeepSeek calls."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from . import lexical
from .chunking import MAX_CHUNK_CHARS
from .models import (DIMENSIONS, EMBEDDING_MODEL, MAX_QUERY_CHARS,
                     PERSONAL_QUESTION, TOP_CANDIDATES, TOP_SOURCES, PoolingModels, RagQuery)
from .scheduler import RagScheduler
from .service import RagRuntime
from .storage import KnowledgeStore, LEXICAL_FROM


def encoded(value):
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True, separators=(",", ":"))


def digest(value):
    return sha256(encoded(value).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, default=str, indent=2) + "\n", encoding="utf-8")


def public_row(row):
    return {k: str(row[k]) if k.endswith("_id") else row[k] for k in lexical.SOURCE_FIELDS}


def fused_rows(vector, bm25, hybrid=True):
    rankings = [vector, bm25] if hybrid else [vector]
    all_ids = {r["chunk_id"] for rows in rankings for r in rows}
    ordered = (lexical.rrf_fuse(rankings, len(all_ids)) if hybrid else vector)
    positions = [{r["chunk_id"]: n for n, r in enumerate(rows, 1)} for rows in (vector, bm25)]
    result = []
    for n, row in enumerate(ordered, 1):
        cid = row["chunk_id"]
        v, b = [rank.get(cid) for rank in positions]
        contributions = [1 / (lexical.RRF_K + x) if x else 0 for x in (v, b)]
        result.append({"chunk_id": cid, "rank": n, "vector_rank": v, "bm25_rank": b,
                       "vector_contribution": contributions[0] if hybrid else None,
                       "bm25_contribution": contributions[1] if hybrid else None,
                       "rrf_score": sum(contributions) if hybrid else None,
                       "enters_reranker": n <= TOP_CANDIDATES,
                       "drop_reason": None if n <= TOP_CANDIDATES else "rrf_top_k"})
    return result


def rerank_rows(order, response, threshold, question):
    scores = {v["index"]: v["relevance_score"] for v in response}
    ranked = sorted(range(len(order)), key=lambda i: (-scores[i], i))
    personal = bool(PERSONAL_QUESTION.search(question))
    kept = 0
    result = []
    for rank, i in enumerate(ranked, 1):
        item = order[i]
        score = scores[i]
        causes = []
        if score < threshold:
            causes.append("below_threshold")
        if personal and item["kind"] != "experience":
            causes.append("source_kind")
        if not causes:
            kept += 1
            if kept > TOP_SOURCES:
                causes.append("final_top_k")
        result.append({"chunk_id": item["chunk_id"], "input_rank": i + 1, "rerank_rank": rank,
                       "rank_gain": (i + 1) - rank, "score": score, "drop_reasons": causes,
                       "final_rank": kept if not causes else None})
    return result


class RecordedModels(PoolingModels):
    """Capture payloads/results of the real model adapter; validation still runs in the base class."""

    async def _post(self, url, payload):
        response = await super()._post(url, payload)
        if url.endswith("/embeddings"):
            self.capture["embedding_request"] = payload
            self.capture["embedding_response_model"] = response.get("model")
        else:
            self.capture["reranker_request"] = payload
            self.capture["reranker_response"] = response["results"]
            self.capture["reranker_response_model"] = response.get("model")
        return response

    async def rerank(self, question, rows, threshold):
        self.capture["reranker_input"] = [public_row(r) for r in rows]
        return await super().rerank(question, rows, threshold)


class RecordedStore(KnowledgeStore):
    """Production methods choose candidates. Independent score reads never change their order."""

    async def snapshot(self, user):
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT c.document_id, c.revision_id, c.chunk_id, c.section_title, c.content, "
                "c.chunk_index, r.kind, r.filename, c.term_counts, c.token_length, "
                "md5(c.embedding::text) AS vector_md5 " + LEXICAL_FROM
                + " ORDER BY r.filename,c.chunk_index", (user, self.model_version))).fetchall()
        return [dict(public_row(r), term_counts=r["term_counts"], token_length=r["token_length"],
                     vector_md5=r["vector_md5"]) for r in rows]

    async def nearest(self, user, embedding):
        rows = await super().nearest(user, embedding)
        ids = [row["chunk_id"] for row in rows]
        async with self.pool.connection() as conn:
            distances = await (await conn.execute(
                "SELECT chunk_id,embedding <=> %s::vector AS distance "
                "FROM interviewmate_rag.knowledge_chunks WHERE user_id=%s AND chunk_id=ANY(%s::uuid[])",
                (encoded(embedding), user, ids))).fetchall()
        by_id = {r["chunk_id"]: r["distance"] for r in distances}
        self.capture["vector"] = [dict(public_row(r), rank=i, cosine_distance=by_id[r["chunk_id"]],
                                      cosine_similarity=1-by_id[r["chunk_id"]])
                                 for i, r in enumerate(rows, 1)]
        self.capture["normalized_query_vector_sha256"] = digest(embedding)
        return rows

    async def lexical_candidates(self, user, question, limit=lexical.LEXICAL_LIMIT):
        rows = await super().lexical_candidates(user, question, limit)
        tokens = self.capture["bm25_terms"]
        ranked = []
        for i, r in enumerate(rows, 1):
            item = self.corpus[str(r["chunk_id"])]
            value = lexical.score(tokens, item["term_counts"], item["token_length"], self.average,
                                  self.frequency, self.term_documents)
            ranked.append(dict(public_row(r), rank=i, bm25_score=value))
        if [(-r["bm25_score"], r["chunk_id"]) for r in ranked] != sorted(
                (-r["bm25_score"], r["chunk_id"]) for r in ranked):
            raise ValueError("BM25 diagnostic scores disagree with production ordering")
        self.capture["bm25"] = ranked
        return rows

    def set_corpus(self, snapshot):
        self.corpus = {r["chunk_id"]: r for r in snapshot}
        indexed = [r for r in snapshot if r["term_counts"] is not None]
        lengths = [r["token_length"] for r in indexed if r["token_length"] is not None]
        self.term_documents = len(indexed)
        self.average = sum(lengths) / len(lengths) if lengths else 0
        self.frequency = Counter(term for r in indexed for term in r["term_counts"])


async def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = [json.loads(l) for l in Path(args.queries).read_text(encoding="utf-8-sig").splitlines() if l]
    if any(set(r) != {"case_id", "question"} for r in queries) or len({r["case_id"] for r in queries}) != len(queries):
        raise ValueError("Expected unique cases containing only case_id and question")
    tenant = os.environ[args.tenant_env]
    hybrid = os.getenv("RAG_HYBRID", "0") == "1"
    threshold = float(os.getenv("RAG_MIN_SCORE", "0.6"))
    pool = AsyncConnectionPool(os.environ[args.database_env], open=False, min_size=1, max_size=1,
                               kwargs={"row_factory": dict_row, "options": "-c default_transaction_read_only=on"})
    async with pool, httpx.AsyncClient(timeout=90, trust_env=False) as client:
        store = RecordedStore.configured(pool)
        if not await store.has_ready(tenant):
            raise ValueError("Specified evaluation library is not ready")
        snapshot = await store.snapshot(tenant)
        store.set_corpus(snapshot)
        index_hash = digest(snapshot)
        models = RecordedModels(client, os.environ["RAG_EMBEDDING_URL"], os.environ["RAG_RERANKER_URL"])
        runtime = RagRuntime(store, models, RagScheduler(capacity=1, pipelines=1, embedding=1, reranking=1),
                             threshold, hybrid)
        from .models import RERANKER_MODEL, QUERY_INSTRUCTION
        files = ["service.py", "storage.py", "retrieve.sql", "models.py", "lexical.py", "documents.py",
                 "worker.py", "mineru_convert.py", Path(__file__).name]
        here = Path(__file__).parent
        write_json(out / "run-config.json", {"corpus": args.corpus, "index_sha256": index_hash,
                   "documents": len({r["document_id"] for r in snapshot}), "chunks": len(snapshot),
                   "input_sha256": sha256(Path(args.queries).read_bytes()).hexdigest(),
                   "embedding_model_version": store.model_version, "embedding_model": EMBEDDING_MODEL,
                   "reranker_model": RERANKER_MODEL, "query_instruction": QUERY_INSTRUCTION,
                   "hybrid": hybrid, "min_score": threshold, "vector_k": TOP_CANDIDATES,
                   "bm25_k": lexical.LEXICAL_LIMIT, "rrf_k": lexical.RRF_K, "rrf_output": TOP_CANDIDATES,
                   "final_k": TOP_SOURCES, "bm25_k1": lexical.BM25_K1, "bm25_b": lexical.BM25_B,
                   "lexical_scan": lexical.LEXICAL_SCAN, "lexical_max_terms": lexical.MAX_QUERY_TOKENS,
                   "query_chars": MAX_QUERY_CHARS,
                   "phase1_reference_chunking": {"chunk_chars": MAX_CHUNK_CHARS, "overlap_chars": 0},
                   "dimensions": DIMENSIONS, "primary_runtime_sha256": {f: sha256((here/f).read_bytes()).hexdigest() for f in files}})
        with (out / "index-chunks.jsonl").open("w", encoding="utf-8") as f:
            for item in snapshot:
                f.write(encoded(item) + "\n")
        with (out / "raw-traces.jsonl").open("w", encoding="utf-8") as f:
            for row in queries:
                query = RagQuery(question=row["question"], request_id=uuid4().hex)
                words = lexical.tokenize(query.question) if hybrid else []
                trace = {"case_id": row["case_id"], "corpus": args.corpus, "index_sha256": index_hash,
                         "request_id": query.request_id, "query": query.question, "bm25_tokens": words,
                         "bm25_terms": list(dict.fromkeys(words))[:lexical.MAX_QUERY_TOKENS],
                         "bm25_terms_truncated": len(set(words)) > lexical.MAX_QUERY_TOKENS,
                         "embedding_query_truncated": len(query.question) > MAX_QUERY_CHARS,
                         "personal_gate": bool(PERSONAL_QUESTION.search(query.question)),
                         "vector": [], "bm25": [], "reranker_input": [], "reranker_response": []}
                store.capture = models.capture = trace
                result = await runtime.retrieve(tenant, query)
                trace["reranker_query_truncated"] = (len(query.question) > MAX_QUERY_CHARS
                                                       if "reranker_request" in trace else None)
                trace["fusion"] = fused_rows(trace["vector"], trace["bm25"], hybrid)
                assert [r["chunk_id"] for r in trace["fusion"] if r["enters_reranker"]] == [
                    r["chunk_id"] for r in trace["reranker_input"]]
                trace["rerank"] = rerank_rows(trace["reranker_input"], trace["reranker_response"],
                                              threshold, query.question)
                trace["reason"] = result["reason"]
                trace["final"] = [s.model_dump(mode="json") for s in result["sources"]]
                assert [r["chunk_id"] for r in trace["rerank"] if r["final_rank"]] == [
                    r["chunk_id"] for r in trace["final"]]
                f.write(encoded(trace)+"\n")
                f.flush()
        if digest(await store.snapshot(tenant)) != index_hash:
            raise ValueError("Evaluation index changed during collection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", required=True, help="JSONL with only case_id and question")
    parser.add_argument("--database-env", default="RAG_DATABASE_URL")
    parser.add_argument("--tenant-env", default="RAG_TRACE_TENANT_USER_ID")
    parser.add_argument("--out", required=True)
    parser.add_argument("--corpus", required=True)
    asyncio.run(run(parser.parse_args()))
