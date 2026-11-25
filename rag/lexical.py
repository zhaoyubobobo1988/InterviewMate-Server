"""Sparse lexical channel: CJK bigrams, BM25 scoring and RRF fusion."""

import math
import re
import unicodedata
from typing import Any, Iterable, Sequence

STOPWORDS = frozenset({
    "什么", "如何", "怎么", "为何", "一下", "请问", "请你",
    "这个", "那个", "了解", "介绍",
})

_WORD = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

BM25_K1 = 1.2
BM25_B = 0.75
BM25_TF_SATURATION = 2.2
MAX_QUERY_TOKENS = 64
LEXICAL_LIMIT = 30
LEXICAL_SCAN = 2000
RRF_K = 60

SOURCE_FIELDS = ("document_id", "revision_id", "chunk_id", "section_title",
                 "content", "chunk_index", "kind", "filename")


def tokenize(text: str) -> list[str]:
    """English-ish words plus two-character CJK shingles, order preserving."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    positioned: list[tuple[int, list[str]]] = []
    for match in _WORD.finditer(normalized):
        positioned.append((match.start(), [match.group()]))
    for match in _CJK.finditer(normalized):
        run = match.group()
        tokens = [run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)]
        positioned.append((match.start(), tokens))
    positioned.sort(key=lambda item: item[0])
    out: list[str] = []
    for _, tokens in positioned:
        for token in tokens:
            if token not in STOPWORDS:
                out.append(token)
    return out


def counts(text: str) -> tuple[dict[str, int], int]:
    tokens = tokenize(text)
    counted: dict[str, int] = {}
    for token in tokens:
        counted[token] = counted.get(token, 0) + 1
    return counted, len(tokens)


def idf(total_docs: int, document_frequency: int) -> float:
    return math.log(1.0 + (total_docs - document_frequency + 0.5) / (document_frequency + 0.5))


def score(query_tokens: Sequence[str], counts: dict[str, int], length: int,
          average_length: float, document_frequency: dict[str, int], total_docs: int) -> float:
    if not length or average_length <= 0:
        return 0.0
    total = 0.0
    for token in query_tokens:
        tf = counts.get(token, 0)
        if not tf:
            continue
        total += idf(total_docs, document_frequency.get(token, 0)) * (
            tf * BM25_TF_SATURATION
            / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * length / average_length))
        )
    return total


def rrf_fuse(rankings: Iterable[Sequence[dict[str, Any]]], limit: int, k: int = RRF_K) -> list[dict[str, Any]]:
    """Reciprocal rank fusion over ranked candidate lists keyed by chunk_id."""
    fused: dict[str, float] = {}
    rows: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            key = str(row["chunk_id"])
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
            rows.setdefault(key, row)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return [rows[key] for key, _ in ordered[:limit]]