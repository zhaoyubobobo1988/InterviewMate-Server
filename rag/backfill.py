"""Backfill lexical statistics for chunks indexed before migration 003."""

import json
import os

from psycopg import connect

from . import lexical

BATCH = 500


def backfill(database_url):
    filled = 0
    with connect(database_url, autocommit=True) as connection:
        while True:
            rows = connection.execute(
                "SELECT user_id, document_id, revision_id, chunk_index, section_title, content "
                "FROM interviewmate_rag.knowledge_chunks WHERE term_counts IS NULL LIMIT %s",
                (BATCH,),
            ).fetchall()
            if not rows:
                break
            for user, document, revision, index, section, content in rows:
                counts, length = lexical.counts(f"{section}\n{content}")
                connection.execute(
                    "UPDATE interviewmate_rag.knowledge_chunks"
                    " SET term_counts = %s::jsonb, token_length = %s"
                    " WHERE (user_id, document_id, revision_id, chunk_index) = (%s, %s, %s, %s)",
                    (json.dumps(counts, ensure_ascii=False), length, user, document, revision, index),
                )
            filled += len(rows)
            print("backfilled", filled)
    return filled


if __name__ == "__main__":
    backfill(os.environ["RAG_DATABASE_URL"])
    print("lexical backfill complete")