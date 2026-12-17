"""Run ASR, Answer, optional Business API, and the public Nginx router."""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Event

from answers import ContextStore


def stop(children: list[subprocess.Popen]) -> None:
    running = [child for child in children if child.poll() is None]
    for child in running:
        child.terminate()
    deadline = time.monotonic() + 8
    for child in running:
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def child_environments():
    django_env = dict(os.environ)
    for name in ("AI_API_KEY", "AI_API_BASE_URL", "AI_MODEL", "IM_AI_AUTH_DATABASE_URL", "IM_ARCHIVE_DATABASE_URL",
                 "IM_ARCHIVE_S3_WRITE_ENDPOINT", "IM_ARCHIVE_S3_WRITE_ACCESS_KEY", "IM_ARCHIVE_S3_WRITE_SECRET_KEY",
                 "RAG_DATABASE_URL", "RAG_INTERNAL_URL", "RAG_INTERNAL_TOKEN"):
        django_env.pop(name, None)
    ai_env = dict(os.environ)
    reader_url = ai_env.pop("IM_AI_AUTH_DATABASE_URL", None)
    if reader_url:
        ai_env["IM_ACCOUNTS_DATABASE_URL"] = reader_url
    elif ai_env.get("IM_ACCOUNTS_DATABASE_URL") and ai_env.get("IM_ARCHIVE_DATABASE_URL"):
        raise RuntimeError("Set IM_AI_AUTH_DATABASE_URL to a read-only account when enabling campus archives")
    ai_env.pop("IM_DJANGO_SECRET_KEY", None)
    ai_env.pop("IM_ARCHIVE_DATABASE_URL", None)
    for name in tuple(ai_env):
        if name.startswith(("RAG_", "IM_ARCHIVE_S3_")):
            ai_env.pop(name)
    if os.environ.get("IM_ARCHIVE_SPOOL_ENABLED") == "1" and os.environ.get("RAG_BROKER_URL"):
        ai_env["RAG_BROKER_URL"] = os.environ["RAG_BROKER_URL"]
    asr_env = {key: value for key, value in ai_env.items()
               if key not in ("AI_API_KEY", "AI_API_BASE_URL", "AI_MODEL")}
    for name in ("RAG_INTERNAL_URL", "RAG_INTERNAL_TOKEN", "RAG_RETRIEVAL_TIMEOUT_SECONDS"):
        if name in os.environ:
            ai_env[name] = os.environ[name]
    return asr_env, ai_env, django_env


def main() -> int:
    uvicorn = [sys.executable, "-m", "uvicorn"]
    listen = ["--host", "127.0.0.1", "--workers", "1", "--no-access-log"]
    asr_env, ai_env, django_env = child_environments()
    nginx_conf = str(Path(__file__).with_name("nginx.conf").resolve())
    shutdown = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: shutdown.set())

    children = []
    try:
        if not ai_env.get("IM_ACCOUNTS_DATABASE_URL"):
            ContextStore(Path(os.environ.get("ANSWER_CONTEXT_DB", "data/answer-context.sqlite3")))
        children.append(subprocess.Popen([*uvicorn, "app:app", "--port", "8001", "--ws-max-size", "32768", *listen], env=asr_env))
        for port in range(9100, 9104):
            children.append(subprocess.Popen([*uvicorn, "answer_worker:app", "--port", str(port), *listen], env=ai_env))
        routes = Path("/tmp/interviewmate-business.d/routes.conf")
        knowledge_routes = routes.with_name("knowledge.conf")
        if not (os.environ.get("IM_ACCOUNTS_DATABASE_URL") and os.environ.get("RAG_UPLOAD_DIR")):
            knowledge_routes.unlink(missing_ok=True)
        if os.environ.get("IM_ACCOUNTS_DATABASE_URL"):
            routes.parent.mkdir(exist_ok=True)
            shutil.copyfile(Path(__file__).with_name("nginx.business.conf"), routes)
            if os.environ.get("RAG_UPLOAD_DIR"):
                shutil.copyfile(Path(__file__).parent / "accounts/knowledge.nginx.conf", knowledge_routes)
            children.append(subprocess.Popen(
                [*uvicorn, "accounts.service:create_app", "--factory", "--port", "9200", *listen], env=django_env,
            ))
        else:
            routes.unlink(missing_ok=True)
        router_env = {key: value for key, value in os.environ.items()
                      if not key.startswith(("IM_", "ASR_", "AI_", "RAG_"))}
        children.append(subprocess.Popen(["nginx", "-c", nginx_conf], env=router_env))
        while not shutdown.wait(0.2):
            for child in children:
                status = child.poll()
                if status is not None:
                    print(f"Child {child.args[0]} exited with status {status}", file=sys.stderr)
                    return status or 1
        return 0
    finally:
        stop(children)


if __name__ == "__main__":
    raise SystemExit(main())
