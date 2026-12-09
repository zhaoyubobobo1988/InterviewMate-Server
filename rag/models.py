"""Verify vLLM response contracts before indexing or using a source."""

import math
import re
from typing import Annotated, Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field

from api_common import TraceId
from .chunking import MAX_ATOMIC_CHARS
from .chunk_input_budget import MAX_QUERY_CHARS

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"
DIMENSIONS = 2560
EMBED_BATCH = 4
TOP_CANDIDATES = 15
TOP_SOURCES = 5
DocumentKind = Literal["reference", "experience"]
QUERY_INSTRUCTION = "Given an interview question, retrieve relevant personal knowledge base passages that help answer it."
PERSONAL_QUESTION = re.compile(
    r"(?:你|我|您).{0,10}(?:的项目|负责过|参与过|做过|曾负责|经历)|亲历|亲身|简历"
    r"|\byour (?:project|experience|resume)\b|\bhave you (?:built|worked|used|led)\b", re.I
)


class RagQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=20000)
    request_id: TraceId
    knowledge_version: str | None = Field(default=None, min_length=1, max_length=128)


class DocumentBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # One table row or code block is indivisible. Keep the ordinary 700-character
    # target in the chunker and a bounded input contract at the embedding API.
    texts: list[Annotated[str, Field(min_length=1, max_length=MAX_ATOMIC_CHARS)]] = Field(
        min_length=1, max_length=EMBED_BATCH
    )


class Source(BaseModel):
    document_id: UUID
    revision_id: UUID
    chunk_id: UUID
    filename: str
    section_title: str
    chunk_index: int
    content: str
    kind: DocumentKind
    score: float


class ModelUnavailable(Exception):
    pass


class PoolingModels:
    def __init__(self, http: httpx.AsyncClient, embedding_url: str, reranker_url: str):
        self.http = http
        self.embedding_url = embedding_url.rstrip("/")
        self.reranker_url = reranker_url.rstrip("/")

    async def _post(self, url, payload):
        try:
            response = await self.http.post(url, json=payload)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ModelUnavailable from error

    async def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        inputs = [f"Instruct: {QUERY_INSTRUCTION}\nQuery: {text[:MAX_QUERY_CHARS]}" for text in texts] if query else texts
        payload = await self._post(f"{self.embedding_url}/v1/embeddings", {
            "model": EMBEDDING_MODEL, "input": inputs, "encoding_format": "float",
        })
        try:
            rows = sorted(payload["data"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("Embedding response indices do not match inputs")
            vectors = []
            for row in rows:
                vector = row["embedding"]
                if len(vector) != DIMENSIONS:
                    raise ValueError("Embedding dimension mismatch")
                norm = math.hypot(*vector)
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError("Embedding must have a finite nonzero norm")
                vectors.append([float(value) / norm for value in vector])
            return vectors
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ModelUnavailable from error

    async def rerank(self, question, rows, threshold) -> list[Source]:
        result = await self._post(f"{self.reranker_url}/v1/rerank", {
            "model": RERANKER_MODEL, "query": question[:MAX_QUERY_CHARS],
            "documents": [row["section_title"] + "\n" + row["content"] for row in rows],
            "top_n": len(rows),
        })
        try:
            scores = {}
            for item in result["results"]:
                index, score = item["index"], float(item["relevance_score"])
                if type(index) is not int or not 0 <= index < len(rows) or index in scores or not 0 <= score <= 1:
                    raise ValueError("Invalid reranker result")
                scores[index] = score
            if len(scores) != len(rows):
                raise ValueError("Reranker did not score the complete candidate set")
            personal = bool(PERSONAL_QUESTION.search(question))
            matches = (
                Source(**rows[index], score=score)
                for index, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
                if score >= threshold and (not personal or rows[index]["kind"] == "experience")
            )
            return [source for _, source in zip(range(TOP_SOURCES), matches)]
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ModelUnavailable from error
