"""Exercise campus document management against an isolated Business API and RAG instance."""

import argparse
import json
import os
import secrets
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx

ROUTE = "/v1/knowledge/documents"


def login(client):
    credentials = {"username": "rag_" + uuid4().hex, "password": secrets.token_urlsafe(12)}
    client.post("/v1/account/register", json=credentials).raise_for_status()
    response = client.post("/v1/account/login", json={
        **credentials, "device_name": "RAG 验收", "device_credential": secrets.token_urlsafe(32),
    })
    response.raise_for_status()
    session = response.json()
    return str(session["user_id"]), {"Authorization": "Bearer " + session["token"]}


def wait_document(client, auth, expected):
    deadline = monotonic() + 120
    while monotonic() < deadline:
        response = client.get(ROUTE, headers=auth)
        response.raise_for_status()
        library = response.json()
        doc, = library["documents"]
        if doc["index_status"] in {"ready", "failed"}:
            assert doc["index_status"] == expected, (doc["index_status"], doc["error_code"])
            assert library["ready"] == (expected == "ready")
            return doc
        sleep(0.2)
    raise TimeoutError("Indexing did not reach a terminal state within 120 seconds")


def verify(business_url, rag_url, path, filename, question):
    with httpx.Client(base_url=business_url, timeout=30, trust_env=False) as client, httpx.Client(
        base_url=rag_url, timeout=90, trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAG_INTERNAL_TOKEN"]},
    ) as rag:
        owner, auth = login(client)
        other, foreign = login(client)
        assert client.get(ROUTE).status_code == 401
        assert client.get(ROUTE, headers=auth).json() == {"ready": False, "documents": []}
        files = {"file": (filename, path.read_bytes(), "application/pdf")}
        start = monotonic()
        sent = client.post(ROUTE, files=files, headers=auth)
        sent.raise_for_status()
        assert sent.status_code == 202
        doc_id = sent.json()["document_id"]
        try:
            ready = wait_document(client, auth, "ready")
            elapsed = round(monotonic() - start, 2)
            assert ready["chunk_count"] > 0 and ready["active_revision_id"] == sent.json()["revision_id"]
            query = {"question": question, "request_id": uuid4().hex}
            hit = rag.post("/internal/retrieve", json=query, headers={"X-InterviewMate-User": owner})
            hit.raise_for_status()
            sources = hit.json()["sources"]
            assert all(s["document_id"] == doc_id for s in sources)
            spoofed = {**foreign, "X-InterviewMate-User": owner}
            assert client.get(ROUTE, headers=spoofed).json() == {"ready": False, "documents": []}
            assert client.delete(f"{ROUTE}/{doc_id}", headers=spoofed).status_code == 404
            assert client.post(ROUTE, files={"file": ("foreign.md", b"# Secret")}, data={"document_id": doc_id},
                               headers=spoofed).status_code == 404
            cross = rag.post("/internal/retrieve", json=query, headers={"X-InterviewMate-User": other})
            cross.raise_for_status()
            assert cross.json()["sources"] == []
            replacement = client.post(ROUTE, headers=auth, files={"file": ("empty.md", b"   ")},
                                      data={"document_id": doc_id})
            replacement.raise_for_status()
            failed = wait_document(client, auth, "failed")
            assert failed["active_revision_id"] == ready["revision_id"]
            gated = rag.post("/internal/retrieve", json=query, headers={"X-InterviewMate-User": owner})
            gated.raise_for_status()
            assert gated.json()["reason"] == "index_unavailable" and not gated.json()["sources"]
        finally:
            client.delete(f"{ROUTE}/{doc_id}", headers=auth).raise_for_status()
        assert client.get(ROUTE, headers=auth).json() == {"ready": False, "documents": []}
        return {"document_id": doc_id, "revision_id": ready["revision_id"], "seconds_to_ready": elapsed,
                "chunks": ready["chunk_count"], "source_count": len(sources),
                "sources": [{"filename": s["filename"], "section": s["section_title"], "content": s["content"]}
                            for s in sources], "foreign_sources": 0, "foreign_replace": 404, "foreign_delete": 404,
                "failed_replacement_blocks_retrieval": True, "deleted": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--business-url", required=True)
    parser.add_argument("--rag-url", required=True)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--filename")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.business_url, args.rag_url, args.pdf, args.filename or args.pdf.name,
                            args.question), ensure_ascii=False, indent=2))
