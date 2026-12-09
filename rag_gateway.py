"""Answer's narrow client for the private RAG service."""

import httpx
from pydantic import BaseModel

from rag.models import Source


class RagOverloaded(Exception):
    pass


class RagResult(BaseModel):
    request_id: str
    sources: list[Source]
    reason: str
    timings_ms: dict[str, float]


class RagGateway:
    def __init__(self, client: httpx.AsyncClient, token: str):
        self.client = client
        self.token = token

    def headers(self, user):
        return {"Authorization": f"Bearer {self.token}", "X-InterviewMate-User": user}

    async def retrieve(self, user, question, request_id, knowledge_version=None):
        try:
            response = await self.client.post(
                "/internal/retrieve", headers=self.headers(user),
                json={"question": question, "request_id": request_id, "knowledge_version": knowledge_version},
            )
            if response.status_code == 503:
                detail = response.json().get("detail")
                if isinstance(detail, dict) and detail.get("code") == "rag_queue_full":
                    raise RagOverloaded
            response.raise_for_status()
            result = RagResult.model_validate_json(response.content)
            if result.request_id != request_id:
                raise ValueError("Mismatched RAG request ID")
        except httpx.PoolTimeout as error:
            raise RagOverloaded from error
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            return [], "rag_unavailable", {}
        sources = [
            {
                "collectionId": "server-rag", "collectionName": "服务端知识库",
                "documentId": str(source.document_id), "revisionId": str(source.revision_id),
                "chunkId": str(source.chunk_id), "title": source.filename,
                "sectionTitle": source.section_title, "chunk": source.chunk_index, "text": source.content,
                "sourceKind": source.kind, "score": source.score, "citation": f"资料{index}",
            }
            for index, source in enumerate(result.sources, 1)
        ]
        return sources, result.reason, result.timings_ms

    async def documents(self, user, method, **kwargs):
        response = await self.client.request(
            method, "/internal/knowledge/documents", headers=self.headers(user), **kwargs,
        )
        return response.status_code, response.json()
