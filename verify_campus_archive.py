"""Exercise campus HTTP, billing, PostgreSQL analysis rows and archived WAV bytes.

Set IM_ACCOUNTS_TEST_DATABASE_URL to a disposable PostgreSQL database.
With --storage s3, set the four IM_ARCHIVE_S3_* variables used by accounts.archive_sink
to an already provisioned isolated bucket. S3 mode requires an external archive worker
and scanner. Default Moto mode processes an isolated POSIX spool in this process.
Default ASR and LLM inference are deterministic doubles behind the actual ASGI handlers.
To use running isolated workers, pass --asr-url, --answer-url and a spoken --wav.
Those workers must use the same disposable database and bucket as this process.
"""

import argparse
import atexit
import asyncio
from collections import Counter, defaultdict
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4
import wave

import httpx
from psycopg import AsyncConnection
from psycopg.rows import dict_row


ALLOWANCE = 300
ATTEMPTS = 2
VERSION = "1.0.84"
STYLE = "简短"


class VerificationError(Exception):
    pass


def check(condition, message):
    if not condition:
        raise VerificationError(message)


def percentiles(values):
    ordered = sorted(values)
    return {name: round(ordered[math.ceil(len(ordered) * q) - 1], 2) if ordered else None
            for name, q in (("p50_ms", 0.5), ("p95_ms", 0.95))}


class Metrics:
    def __init__(self):
        self.samples = defaultdict(list)
        self.failed = Counter()

    async def post(self, client, path, metric, expected=200, **kwargs):
        started = perf_counter()
        try:
            response = await client.post(path, **kwargs)
            check(response.status_code == expected, f"{metric} expected HTTP {expected}, got {response.status_code}")
        except Exception:
            self.failed[metric] += 1
            raise
        self.samples[metric].append((perf_counter() - started) * 1000)
        return response

    def summary(self):
        return {name: {"succeeded": len(self.samples[name]), "failed": self.failed[name],
                       **percentiles(self.samples[name])} for name in sorted(self.samples.keys() | self.failed.keys())}


def tagged_wav(source, tag):
    if source is None:
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 4000)
        source = stream.getvalue()
    check(source[:4] == b"RIFF" and source[8:12] == b"WAVE", "The fixture must be a RIFF PCM WAV")
    # A legal non-audio RIFF chunk gives each student's upload a distinct byte identity.
    marker = tag.encode("ascii")
    chunk = b"JUNK" + struct.pack("<I", len(marker)) + marker + b"\0" * (len(marker) % 2)
    return source[:4] + struct.pack("<I", len(source) - 8 + len(chunk)) + source[8:] + chunk


@dataclass
class Participant:
    user_id: str
    token: str = field(repr=False)
    wav: bytes = field(repr=False)
    scene: str = ""
    started: float = 0.0
    charged: int = 0
    expected: dict = field(default_factory=dict)

    @property
    def headers(self):
        return {"Authorization": f"Bearer {self.token}", "X-Interview-Session-Id": self.scene,
                "X-Client-Version": VERSION}


async def provision(business, db, metrics, name, wav):
    credentials = {"username": name, "password": "A!" + secrets.token_urlsafe(10)}
    registered = (await metrics.post(business, "/v1/account/register", "register", 201, json=credentials)).json()
    login = (await metrics.post(business, "/v1/account/login", "login", json={
        **credentials, "device_name": "隔离验收", "device_credential": secrets.token_urlsafe(32),
    })).json()
    check(login["user_id"] == registered["user_id"], "Login returned a different test account")
    # Only fund the newly registered fixture; allowance administration has independent coverage.
    await db.execute("UPDATE interviewmate.minute_balances SET gift_seconds = %s WHERE user_id = %s",
                     (ALLOWANCE, login["user_id"]))
    return Participant(login["user_id"], login["token"], wav)


async def start_scene(business, metrics, user):
    result = await metrics.post(business, "/v1/interviews/start", "start", headers=user.headers,
                                json={"start_request_id": str(uuid4())})
    scene = result.json()
    check(scene["reserved_seconds"] == ALLOWANCE, "New scene did not reserve the fixture allowance")
    user.scene = scene["interview_session_id"]
    user.started = perf_counter()


async def heartbeat(business, metrics, user, sequence):
    result = await metrics.post(business, f"/v1/interviews/{user.scene}/heartbeat", "heartbeat",
                                headers=user.headers, json={"sequence": sequence})
    status = result.json()
    check(status["ended_at"] is None and status["last_heartbeat_seq"] == sequence, "Heartbeat did not keep scene open")


async def keep_alive(business, metrics, user):
    sequence = 1
    while True:
        await asyncio.sleep(8)
        sequence += 1
        await heartbeat(business, metrics, user, sequence)


def answer_payload(question, question_id, request_id):
    return {"question": question, "question_id": question_id, "request_id": request_id,
            "settings": {"styleName": STYLE, "systemPrompt": "请用一句话回答面试问题。"}}


async def upload(asr, metrics, user, question_id, **kwargs):
    return await metrics.post(asr, "/v1/audio/transcriptions",
                              files={"file": ("interview.wav", user.wav, "audio/wav")},
                              data={"question_id": question_id, "source": "file"}, **kwargs)


async def questions(asr, answers, metrics, user, question_id):
    transcript = request_id = None
    for _ in range(ATTEMPTS):
        result = (await upload(asr, metrics, user, question_id, metric="asr", headers=user.headers)).json()
        request_id, transcript = result["request_id"], result["text"]
        check(result["question_id"] == question_id and transcript.strip(), "ASR returned an empty or unrelated transcript")
        key = ("asr", request_id)
        check(key not in user.expected, "ASR retry reused its server request ID")
        user.expected[key] = {"transcript": transcript, "source": "file"}

    text = f"{transcript} （验收编号 {user.user_id[:8]}）"
    payload = answer_payload(text, question_id, request_id)
    for _ in range(ATTEMPTS):
        response = await metrics.post(answers, "/v1/answers/stream", "answer_sse", headers=user.headers, json=payload)
        check(response.headers.get("content-type", "").startswith("text/event-stream"), "Answer did not return SSE")
        events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        check(events and events[-1]["type"] == "done" and all(e["type"] != "error" for e in events),
              "Answer stream failed or did not finish")
        answer_id = response.headers["X-Request-ID"]
        check(all(e.get("answer_request_id") == answer_id and e.get("question_id") == question_id
                  and e.get("request_id") == request_id for e in events), "SSE correlation IDs changed")
        body = "".join(e["delta"] for e in events if e["type"] == "delta")
        check(body.strip(), "Answer stream had no visible text")
        key = ("answer", answer_id)
        check(key not in user.expected, "Answer retry reused its server request ID")
        user.expected[key] = {"answer": body, "question": text, "style": STYLE, "client_request_id": request_id}


async def interview(business, asr, answers, metrics, user, question_id):
    try:
        await heartbeat(business, metrics, user, 1)
        async with asyncio.TaskGroup() as group:
            pulse = group.create_task(keep_alive(business, metrics, user))
            try:
                await questions(asr, answers, metrics, user, question_id)
                # Whole-second billing needs at least one real second to exercise a non-zero settlement.
                await asyncio.sleep(max(0, 1.1 - (perf_counter() - user.started)))
            finally:
                pulse.cancel()
    finally:
        end = (await metrics.post(business, f"/v1/interviews/{user.scene}/end", "end", headers=user.headers)).json()
    check(end["end_reason"] == "normal" and 0 < end["charged_seconds"] == end["elapsed_seconds"],
          "Scene did not settle its elapsed seconds")
    user.charged = end["charged_seconds"]


async def rejected_requests(asr, answers, metrics, user, scene, question_id, label, status):
    headers = {**user.headers, "X-Interview-Session-Id": scene}
    await upload(asr, metrics, user, question_id, metric=label + "_asr", headers=headers, expected=status)
    await metrics.post(answers, "/v1/answers/stream", label + "_answer", status, headers=headers,
                       json=answer_payload("隔离权限校验", question_id, "denied"))


def model_doubles(stack, asr_module, answer_module):
    def transcribe(*, audio, **kwargs):
        count = len(audio) if isinstance(audio, list) else 1
        return [SimpleNamespace(text="如何校验面试时长？", language="Chinese") for _ in range(count)]

    def completion(request):
        payload = json.loads(request.content)
        mark = hashlib.sha256(payload["messages"][-1]["content"].encode()).hexdigest()[:12]
        delta = {"choices": [{"delta": {"content": f"已核对本场时长 {mark}。"}}],
                 "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="data: " + json.dumps(delta) + "\n\ndata: [DONE]\n\n")

    stack.enter_context(patch.object(asr_module, "load_model", return_value=SimpleNamespace(transcribe=transcribe)))
    client = httpx.AsyncClient(transport=httpx.MockTransport(completion), base_url="http://test-upstream")
    service = answer_module.AnswerService("test", "http://test-upstream", "archive-test-double", client=client)
    stack.enter_context(patch.object(answer_module.AnswerService, "from_env", return_value=service))
    stack.push_async_callback(client.aclose)


def object_digest(storage, key):
    client, bucket = storage
    body = client.get_object(Bucket=bucket, Key=key)["Body"]
    try:
        return hashlib.sha256(body.read()).digest()
    finally:
        body.close()


async def verify_storage(db, storage, users, question_id, timeout, stats):
    sessions = [UUID(user.scene) for user in users]
    expected_count = len(users) * ATTEMPTS * 2
    started = perf_counter()
    while True:
        cursor = await db.execute("SELECT * FROM interviewmate.analysis_requests WHERE interview_session_id = ANY(%s)",
                                  (sessions,))
        rows = await cursor.fetchall()
        ready = sum(row["kind"] == "answer" or row["audio_ready"] for row in rows)
        stats.update(rows_found=len(rows), rows_ready=ready)
        if ready >= expected_count or perf_counter() - started >= timeout:
            break
        await asyncio.sleep(0.1)
    stats["wait_after_http_ms"] = round((perf_counter() - started) * 1000, 2)
    expected = {(u.user_id, u.scene, kind, request_id): (u, values)
                for u in users for (kind, request_id), values in u.expected.items()}
    check(len(expected) == expected_count and len(rows) == expected_count,
          f"Expected {expected_count} rows across test sessions, found {len(rows)}")
    objects = set()
    models = defaultdict(set)
    first_body_times = []
    for row in rows:
        key = (str(row["user_id"]), str(row["interview_session_id"]), row["kind"], row["request_id"])
        check(key in expected, "Unexpected archive row, wrong user/session or rejected request captured")
        user, values = expected.pop(key)
        check(row["status"] == "success" and row["question_id"] == question_id and row["client_version"] == VERSION,
              "Archive status, question ID or client version did not match")
        check(all(row[k] == value for k, value in values.items()), "Archive content did not match its HTTP response")
        models[row["kind"]].add(row["model"])
        if row["kind"] == "asr":
            object_key = row["object_key"]
            check(row["audio_ready"] and object_key and object_key not in objects
                  and object_key.startswith(f"interviews/{user.user_id}/{user.scene}/"),
                  "WAV object is missing, reused or under a different account/session")
            objects.add(object_key)
            check(row["audio_bytes"] == len(user.wav) and
                  await asyncio.to_thread(object_digest, storage, object_key) == hashlib.sha256(user.wav).digest(),
                  "Original WAV SHA-256 or byte count did not match the submitted file")
            stats["wav_hashes_verified"] += 1
            stats["wav_bytes_verified"] += len(user.wav)
        else:
            check(row["first_body_ms"] is not None and row["first_body_ms"] >= 0, "Missing Answer first-body timing")
            first_body_times.append(row["first_body_ms"])
        stats["rows_verified"] += 1
    stats["server_answer_first_body"] = {"samples": len(first_body_times), **percentiles(first_body_times)}
    stats["recorded_models"] = {k: sorted(values) for k, values in models.items()}
    for user in users:
        result = await db.execute("""
            SELECT s.charged_seconds, b.gift_seconds, b.paid_seconds,
                   (SELECT -sum(l.gift_delta_seconds + l.paid_delta_seconds) FROM interviewmate.minute_ledger l
                    WHERE l.interview_session_id = s.interview_session_id AND l.entry_kind = 'usage') AS ledger_charge
            FROM interviewmate.interview_sessions s JOIN interviewmate.minute_balances b USING (user_id)
            WHERE s.user_id = %s AND s.interview_session_id = %s AND s.ended_at IS NOT NULL
        """, (user.user_id, user.scene))
        row = await result.fetchone()
        check(row and row["charged_seconds"] == row["ledger_charge"] == user.charged
              and row["paid_seconds"] == 0 and row["gift_seconds"] == ALLOWANCE - user.charged,
              "HTTP settlement, stored session, usage ledger and balance disagree")
        stats["settlements_verified"] += 1


async def open_http(stack, app=None, url="http://127.0.0.1"):
    transport = None
    if app is not None:
        await stack.enter_async_context(app.router.lifespan_context(app))
        transport = httpx.ASGITransport(app=app)
    return await stack.enter_async_context(httpx.AsyncClient(base_url=url, transport=transport,
                                                            timeout=120, trust_env=False))


def safe_error(error):
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(safe_error(child) for child in error.exceptions)
    if isinstance(error, KeyError):
        return f"Missing response field or setting {error.args[0]}"
    return str(error) if isinstance(error, VerificationError) else type(error).__name__


def process_test_spool(expected):
    """Moto intercepts S3 in this process only. Run the real persistence code here."""
    phase4 = Path(__file__).resolve().parent / "deploy" / "phase4"
    sys.path[:0] = [str(phase4 / "apps" / "archive"), str(phase4 / "telemetry")]
    import archive_tasks

    spool = archive_tasks.spool()
    ids = spool.ids(0)
    check(len(ids) == expected, f"Expected {expected} local manifests, found {len(ids)}")
    try:
        for archive_id in ids:
            result = archive_tasks.process(archive_id)
            check(result["ok"], f"Archive processing failed ({result['action']})")
        check(not spool.ids(0), "Unprocessed local manifests")
    finally:
        archive_tasks.store().close()
        archive_tasks.audio_storage()[0].close()
    return len(ids)


async def execute(args, report, metrics):
    from accounts.archive_sink import audio_storage
    from accounts.manage import migrate
    from accounts.service import create_app

    url = os.environ.get("IM_ACCOUNTS_TEST_DATABASE_URL")
    check(url, "Set IM_ACCOUNTS_TEST_DATABASE_URL to the disposable candidate database")
    os.environ.update(IM_ACCOUNTS_DATABASE_URL=url, IM_ARCHIVE_DATABASE_URL=url, IM_DJANGO_ALLOWED_HOSTS="127.0.0.1",
                      IM_DJANGO_SECRET_KEY=secrets.token_urlsafe(48), DJANGO_SETTINGS_MODULE="accounts.settings")
    migrate(url)
    run_id = report["run_id"]
    async with AsyncExitStack() as stack:
        if args.storage == "moto":
            from moto import mock_aws

            check(os.name == "posix", "Run the local archive verification on Linux (POSIX file locks required)")
            # Clean up after the worker's final metrics snapshot at interpreter exit.
            temporary = TemporaryDirectory(prefix="archive-test-")
            atexit.register(temporary.cleanup)
            root = temporary.name
            for name in ("RAG_BROKER_URL", "IM_ARCHIVE_S3_WRITE_ACCESS_KEY", "IM_ARCHIVE_S3_WRITE_SECRET_KEY",
                         "IM_ARCHIVE_S3_WRITE_ENDPOINT"):
                os.environ.pop(name, None)
            os.environ.update(IM_ARCHIVE_SPOOL_DIR=root, IM_ARCHIVE_SPOOL_ENABLED="1",
                              IM_ARCHIVE_SPOOL_MIN_FREE_BYTES="0", PHASE4_METRICS_DIR=str(Path(root) / "metrics"))
            stack.enter_context(mock_aws())
            os.environ.update(IM_ARCHIVE_S3_BUCKET="archive-test-" + run_id, IM_ARCHIVE_S3_ENDPOINT="https://s3.amazonaws.com",
                              IM_ARCHIVE_S3_ACCESS_KEY="test", IM_ARCHIVE_S3_SECRET_KEY="test")
        storage = audio_storage()
        check(storage is not None, "The isolated S3 bucket is not configured")
        client, bucket = storage
        stack.callback(client.close)
        if args.storage == "moto":
            client.create_bucket(Bucket=bucket)
        else:
            client.head_bucket(Bucket=bucket)
        business = await open_http(stack, create_app(url))
        if args.asr_url:
            asr = await open_http(stack, url=args.asr_url)
            answers = await open_http(stack, url=args.answer_url)
        else:
            import app as asr_module
            import answer_worker

            os.environ.update(ASR_BACKEND="transformers", HOTWORDS_FILE=str(Path(__file__).with_name("hotwords.txt")),
                              RAG_INTERNAL_URL="")
            model_doubles(stack, asr_module, answer_worker)
            asr = await open_http(stack, asr_module.app)
            answers = await open_http(stack, answer_worker.app)

        db = await stack.enter_async_context(await AsyncConnection.connect(url, autocommit=True, row_factory=dict_row))
        fixture = args.wav.read_bytes() if args.wav else None
        names = [f"archive-{run_id}-{i}" for i in range(args.users)]
        users = await asyncio.gather(*(provision(business, db, metrics, name, tagged_wav(fixture, name)) for name in names))
        await asyncio.gather(*(start_scene(business, metrics, user) for user in users))
        # All accounts deliberately use the same question ID to expose cross-user joins.
        question_id = "q-" + run_id
        await rejected_requests(asr, answers, metrics, users[0], users[1].scene, "foreign-" + run_id, "foreign", 404)
        started = perf_counter()
        outcomes = await asyncio.gather(*(interview(business, asr, answers, metrics, user, question_id)
                                          for user in users), return_exceptions=True)
        report["concurrent_interview_wall_ms"] = round((perf_counter() - started) * 1000, 2)
        report["completed_users"] = sum(outcome is None for outcome in outcomes)
        report["failures"].extend(f"user {i}: {safe_error(result)}" for i, result in enumerate(outcomes)
                                  if isinstance(result, BaseException))
        if report["failures"]:
            return
        await rejected_requests(asr, answers, metrics, users[0], users[0].scene, "closed-" + run_id, "closed", 409)
        if args.storage == "moto":
            report["archive"]["local_manifests_processed"] = await asyncio.to_thread(
                process_test_spool, report["archive"]["rows_expected"])
        await verify_storage(db, storage, users, question_id, args.archive_timeout, report["archive"])


async def main(args):
    metrics = Metrics()
    report = {"run_id": uuid4().hex[:12], "concurrent_users": args.users, "attempts_per_endpoint_per_user": ATTEMPTS,
              "models": (f"existing isolated workers ({args.worker_models})" if args.asr_url
                         else "deterministic ASR and LLM doubles"),
              "http": "ASGI business + network ASR/Answer" if args.asr_url else "in-process ASGI",
              "storage": args.storage, "wav": "supplied speech" if args.wav else "synthetic PCM",
              "percentiles": "nearest rank; successful HTTP durations; Answer first body measured by server",
              "minimum_scene_seconds": 1.1, "completed_users": 0, "failures": [],
              "archive": {"rows_expected": args.users * ATTEMPTS * 2, "rows_verified": 0,
                          "wav_hashes_verified": 0, "wav_bytes_verified": 0, "settlements_verified": 0}}
    try:
        await execute(args, report, metrics)
    except Exception as error:
        report["failures"].append(safe_error(error))
    report["http_metrics"] = metrics.summary()
    archive = report["archive"]
    archive["ready_percent"] = (round(100 * archive["rows_ready"] / archive["rows_expected"], 2)
                                if "rows_ready" in archive else None)
    archive["verified_percent"] = (round(100 * archive["rows_verified"] / archive["rows_expected"], 2)
                                   if "rows_found" in archive else None)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=3, help="simultaneous interviews (at least two for isolation)")
    parser.add_argument("--storage", choices=("moto", "s3"), default="moto")
    parser.add_argument("--asr-url", help="existing isolated ASR worker, without /v1")
    parser.add_argument("--answer-url", help="existing isolated Answer worker, without /v1")
    parser.add_argument("--worker-models", choices=("real", "doubles", "mixed", "unverified"), default="unverified",
                        help="operator-confirmed inference type for existing isolated workers")
    parser.add_argument("--wav", type=Path, help="16 kHz mono PCM16 WAV; required with existing workers")
    parser.add_argument("--archive-timeout", type=float, default=30, help="seconds to wait for asynchronous persistence")
    options = parser.parse_args()
    if options.users < 2 or options.archive_timeout <= 0:
        parser.error("two users and a positive archive timeout are required")
    if bool(options.asr_url) != bool(options.answer_url) or (options.asr_url and (not options.wav or options.storage != "s3")):
        parser.error("existing workers require both isolated URLs, --wav and --storage s3")
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        sys.exit(runner.run(main(options)))
