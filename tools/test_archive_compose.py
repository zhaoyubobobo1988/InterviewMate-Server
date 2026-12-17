"""Run the Linux archive integration suite with disposable Compose services."""

import os
from pathlib import Path
import secrets
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    # Do not read the operator's .env or pass deployment settings to the test stack.
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("COMPOSE_", "IM_", "RAG_", "POSTGRES_", "MINIO_"))}
    passwords = {role: secrets.token_hex(24) for role in ("postgres", "business", "reader", "writer")}
    access, secret = secrets.token_hex(10), secrets.token_hex(24)

    def dsn(role):
        return f"host=sql dbname=postgres user={role} password={passwords[role]}"

    env.update(POSTGRES_PASSWORD=passwords["postgres"], IM_ACCOUNTS_TEST_DATABASE_URL=dsn("postgres"),
               IM_ACCOUNTS_DATABASE_URL=dsn("business"), IM_AI_AUTH_DATABASE_URL=dsn("reader"),
               IM_ARCHIVE_DATABASE_URL=dsn("writer"), IM_DJANGO_SECRET_KEY=secrets.token_hex(40),
               IM_ARCHIVE_S3_ENDPOINT="http://objects:9000", IM_ARCHIVE_S3_BUCKET="archive-test",
               IM_ARCHIVE_S3_ACCESS_KEY=access, IM_ARCHIVE_S3_SECRET_KEY=secret,
               IM_ARCHIVE_S3_WRITE_ACCESS_KEY=access, IM_ARCHIVE_S3_WRITE_SECRET_KEY=secret,
               RAG_BROKER_URL="redis://broker:6379/0", IM_ARCHIVE_SPOOL_MIN_FREE_BYTES="0")

    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty.env"
        empty.touch()
        command = ["docker", "compose", "-p", "archive-test-" + secrets.token_hex(6), "--env-file", str(empty),
                   "-f", "compose.archive-test.yaml", "-f", "compose.archive.yaml"]

        def compose(*args, sql=None):
            subprocess.run([*command, *args], cwd=ROOT, env=env, check=True,
                           input=sql.encode("utf-8") if sql else None)

        run = ("run", "--rm", "-T", "--no-deps", "asr")
        try:
            compose("build")
            compose("up", "-d", "--wait", "sql", "objects", "broker")
            compose(*run, "python", "-c", """
import os
from accounts.archive_sink import audio_storage
from accounts.manage import migrate
from django.core.management import call_command
import django

url = os.environ["IM_ACCOUNTS_TEST_DATABASE_URL"]
os.environ.update(IM_ACCOUNTS_DATABASE_URL=url, DJANGO_SETTINGS_MODULE="accounts.settings")
migrate(url)
django.setup()
call_command("migrate", verbosity=0, interactive=False)
client, bucket = audio_storage()
client.create_bucket(Bucket=bucket)
""")
            roles = "".join(f"CREATE ROLE {role} LOGIN NOINHERIT PASSWORD '{passwords[role]}';\n"
                            for role in ("business", "reader", "writer"))
            compose("exec", "-T", "sql", "psql", "-q", "-U", "postgres", "-v", "ON_ERROR_STOP=1",
                    "-v", "django_role=business", "-v", "archive_role=writer",
                    "-v", "asr_role=reader", "-v", "answer_role=reader",
                    sql=roles + (ROOT / "accounts/runtime_permissions.sql").read_text(encoding="utf-8"))
            compose(*run, "python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "test_campus_archive_flow.py", "test_archive_capture.py")
            # Eight requests fit the in-flight cap. No Beat can mask a broken publisher.
            compose("up", "-d", "archive-worker")
            verify = ("python", "verify_campus_archive.py", "--storage", "s3", "--users")
            compose(*run, *verify, "2")
            # Lose every immediate notification. Only the real scanner can recover these.
            compose("up", "-d", "archive-beat")
            compose(*run, "env", "-u", "RAG_BROKER_URL", *verify, "3")
            compose(*run, "python", "-c", """
from accounts.archive_spool import from_env
spool = from_env()
assert not spool.ids(0) and not any(spool.quarantine.iterdir()), "Archive backlog or quarantine remains"
""")
        finally:
            compose("down", "--volumes", "--remove-orphans", "--rmi", "local")


if __name__ == "__main__":
    main()
