"""Preflight the two existing pooling inputs without shortening their text."""

import gzip
from functools import lru_cache
from pathlib import Path

from .chunking import MAX_ATOMIC_CHARS

# Effective --max-model-len for both pooling services in the captured runtime.
MODEL_LIMIT = 3072
MAX_QUERY_CHARS = 512
DATA = Path(__file__).with_name("tokenizer_data")


@lru_cache(maxsize=2)
def tokenizer(name):
    from tokenizers import Tokenizer

    return Tokenizer.from_buffer(
        gzip.decompress((DATA / (name + "-4B.json.gz")).read_bytes())
    )


@lru_cache(maxsize=1)
def prompt_parts():
    from jinja2 import Environment

    template = Environment(autoescape=False).from_string(
        (DATA / "qwen3_reranker.jinja").read_text("utf-8")
    )
    prompt = template.render(
        messages=[
            {"role": "query", "content": "__QUERY__"},
            {"role": "document", "content": "__DOCUMENT__"},
        ]
    )
    left, rest = prompt.split("__QUERY__")
    middle, right = rest.split("__DOCUMENT__")
    return left, middle, right


def token_counts(section, content):
    emb = tokenizer("Embedding")
    rank = tokenizer("Reranker")
    left, middle, right = prompt_parts()
    # The UTF-8 byte-level BPE can spend at most four tokens per input code point.
    # Isolate the variable query between fixed literal delimiters. Charge their
    # boundary bytes conservatively; the document side includes the exact template.
    prefix = len(rank.encode(left.rstrip(), add_special_tokens=False).ids) + 8
    doc = middle + section + "\n" + content + right
    remaining = len(rank.encode(doc, add_special_tokens=False).ids) + 8
    return (len(emb.encode(content).ids), prefix + 4 * MAX_QUERY_CHARS + remaining)


def fits(section, content):
    if len(content) > MAX_ATOMIC_CHARS:
        return False
    # Even unmerged UTF-8 bytes, the full static prompt and the worst supported
    # query fit. Most short passages do not require loading either tokenizer.
    if (
        len((section + "\n" + content).encode("utf8")) + 4 * MAX_QUERY_CHARS + 512
        <= MODEL_LIMIT
    ):
        return True
    return max(token_counts(section, content)) <= MODEL_LIMIT
