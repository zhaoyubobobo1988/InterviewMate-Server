"""Run ASR, Answer, optional Business API, and the public Nginx router."""

import os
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


def main() -> int:
    uvicorn = [sys.executable, "-m", "uvicorn"]
    listen = ["--host", "127.0.0.1", "--workers", "1", "--no-access-log"]
    asr_env = dict(os.environ)
    for name in ("AI_API_KEY", "AI_API_BASE_URL", "AI_MODEL"):
        asr_env.pop(name, None)
    nginx_conf = str(Path(__file__).with_name("nginx.conf").resolve())
    shutdown = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: shutdown.set())

    children = []
    try:
        ContextStore(Path(os.environ.get("ANSWER_CONTEXT_DB", "data/answer-context.sqlite3")))
        children.append(subprocess.Popen([*uvicorn, "app:app", "--port", "8001", "--ws-max-size", "32768", *listen], env=asr_env))
        for port in range(9100, 9104):
            children.append(subprocess.Popen([*uvicorn, "answer_worker:app", "--port", str(port), *listen]))
        routes = Path("/tmp/interviewmate-business.d/routes.conf")
        if os.environ.get("IM_ACCOUNTS_DATABASE_URL"):
            routes.parent.mkdir(exist_ok=True)
            routes.write_text(
                "location ~ ^/v1/(account|interviews)/ { proxy_pass http://127.0.0.1:9200; }\n",
                encoding="utf-8",
            )
            children.append(subprocess.Popen(
                [*uvicorn, "accounts.service:create_app", "--factory", "--port", "9200", *listen], env=asr_env,
            ))
        else:
            routes.unlink(missing_ok=True)
        children.append(subprocess.Popen(["nginx", "-c", nginx_conf], env=asr_env))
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
