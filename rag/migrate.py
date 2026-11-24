"""Apply the independent InterviewMate RAG migrations in order."""

import os
from pathlib import Path

from psycopg import connect


def migrate(database_url):
    migrations = Path(__file__).with_name("migrations")
    with connect(database_url, autocommit=True) as connection:
        for migration in sorted(migrations.glob("*.sql")):
            connection.execute(migration.read_text(encoding="utf-8"), prepare=False)


if __name__ == "__main__":
    migrate(os.environ["RAG_DATABASE_URL"])
    print("InterviewMate RAG migrations applied")
