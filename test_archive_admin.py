import asyncio
import os
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import boto3
import pytest
from botocore.exceptions import ClientError
from unittest.mock import patch

from asgiref.sync import sync_to_async

from accounts.archive_cleanup import erase_user_archive, remove_next_object
from accounts.archive_sink import ArchiveSink
from accounts.archive_stats import statistics
from accounts.db import fetch_all, fetch_one
from test_accounts import (
    admin_client, anyio_backend, auth, database_url, fund, hidden_field, interview_api, interview_application,
    signup, start_interview, store,
)


pytestmark = pytest.mark.anyio


@pytest.fixture
def private_audio():
    with ExitStack() as lifetime:
        endpoint = os.environ.get("IM_ARCHIVE_TEST_S3_ENDPOINT")
        if not endpoint:
            lifetime.enter_context(pytest.importorskip("moto").mock_aws())
        client = boto3.client("s3", region_name="us-east-1", endpoint_url=endpoint,
                              aws_access_key_id=os.environ["IM_ARCHIVE_TEST_S3_ACCESS_KEY"] if endpoint else "test",
                              aws_secret_access_key=os.environ["IM_ARCHIVE_TEST_S3_SECRET_KEY"] if endpoint else "test")
        lifetime.callback(client.close)
        bucket = "im-analysis-test-" + uuid4().hex
        client.create_bucket(Bucket=bucket)
        try:
            yield client, bucket
        finally:
            for page in client.get_paginator("list_object_versions").paginate(Bucket=bucket):
                for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
                    client.delete_object(Bucket=bucket, Key=item["Key"], VersionId=item["VersionId"])
            client.delete_bucket(Bucket=bucket)


async def scene(client, store, login):
    await fund(store, login, gift=100, paid=0)
    response = await start_interview(client, login)
    assert response.status_code == 200, response.text
    return response.json()["interview_session_id"]


async def test_statistics_counts_attempts_and_missing_measurements_in_the_selected_window(store, signup, interview_api):
    client, _, _ = interview_api
    _, login = await signup()
    sid = await scene(client, store, login)
    sink = ArchiveSink(store.pool, None)
    common = {"user_id": login["user_id"], "interview_session_id": sid, "question_id": "q", "kind": "asr"}
    await sink.write({**common, "request_id": "1", "status": "failed", "error_code": "queue_timeout"})
    await sink.write({**common, "request_id": "2", "status": "success", "elapsed_ms": 100})
    await sink.write({**common, "question_id": "second", "request_id": "3", "status": "success", "elapsed_ms": 300})
    await sink.write({**common, "kind": "answer", "request_id": "4", "status": "success", "first_body_ms": 80,
                      "generation_ms": 130, "tokens": 15, "metrics": {"input_tokens": 10, "output_tokens": 5}})
    await sink.write({**common, "request_id": "outside", "status": "interrupted"})
    start = datetime(2015, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate.analysis_requests SET created_at=%s WHERE interview_session_id=%s "
                         "AND request_id != 'outside'", (start, sid))
        await db.execute("UPDATE interviewmate.analysis_requests SET created_at=%s WHERE interview_session_id=%s "
                         "AND request_id = 'outside'", (end, sid))
    try:
        result = await sync_to_async(statistics)(start, end)
    finally:
        async with store.pool.connection() as db:
            await db.execute("DELETE FROM interviewmate.analysis_requests WHERE interview_session_id=%s", (sid,))
    stages = {stage["kind"]: stage for stage in result["stages"]}
    asr, answer = stages["asr"], stages["answer"]
    assert (asr["attempts"], asr["questions"], asr["retries"], asr["failures"], asr["timeouts"]) == (3, 2, 1, 1, 1)
    assert asr["success_rate"] == pytest.approx(200 / 3) and asr["latency"] == "200 / 290 / 298"
    assert asr["first_ms"] is None and asr["tokens"] is None
    assert (answer["first_ms"], answer["generation"], answer["input_tokens"], answer["output_tokens"], answer["tokens"]) == (80, 130, 10, 5, 15)


async def test_admin_permissions_audio_statistics_and_erasure(
    store, signup, interview_api, interview_application, admin_client, private_audio,
):
    from django.urls import reverse

    client, advance, _ = interview_api
    browser, operator = admin_client
    app, _ = interview_application
    app.state.archive_audio = private_audio
    s3, bucket = private_audio
    _, login = await signup()
    user_id = login["user_id"]
    sid = await scene(client, store, login)
    sink = ArchiveSink(store.pool, private_audio)
    base = {"user_id": user_id, "interview_session_id": sid, "question_id": "question1",
            "request_id": "asr1", "kind": "asr", "status": "success", "elapsed_ms": 100}
    wav = b"RIFF-test-synthetic-audio"
    await sink.write({**base, "transcript": "<b>private question</b>"}, wav)
    await sink.write(base, b"duplicate")   # Same attempt cannot overwrite the original.
    await sink.write({**base, "kind": "answer", "request_id": "a1", "answer": "private wording",
                      "metrics": {"input_tokens": 8, "output_tokens": 3}, "tokens": 11})
    await sink.write({**base, "kind": "answer", "request_id": "a2", "status": "failed", "error_code": "answer_timeout"})
    async with store.pool.connection() as db:
        row = await fetch_one(db, "SELECT * FROM interviewmate.analysis_requests WHERE interview_session_id=%s AND kind='asr'", (sid,))
    index = reverse("admin:accounts_archiverequest_changelist")
    detail = reverse("admin:analysis_detail", args=[row["archive_id"]])
    audio_url = reverse("admin:analysis_audio", args=[row["archive_id"]])
    erase_url = reverse("admin:analysis_erase")
    assert (await client.get(detail, headers=auth(login))).status_code == 302
    assert "实际消耗" in (await browser.get(index)).text
    for url in (detail, audio_url, erase_url):
        assert (await browser.get(url)).status_code == 403
    async with store.pool.connection() as db:
        await db.execute("INSERT INTO interviewmate.analysis_access VALUES (%s,true,false)", (operator,))
    report = await browser.get(index, params={"session": sid})
    assert report.status_code == 200 and sid in report.text
    assert "private wording" not in report.text
    page = await browser.get(detail)
    assert "&lt;b&gt;private question&lt;/b&gt;" in page.text and "private wording" in page.text
    playable = await browser.get(audio_url, headers={"Range": "bytes=0-3"})
    assert playable.status_code == 206 and playable.content == b"RIFF"
    assert "no-store" in playable.headers["cache-control"]
    assert (await browser.get(erase_url)).status_code == 403
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate.analysis_access SET can_erase=true WHERE user_id=%s", (operator,))
    page = await browser.get(erase_url)
    payload = {"csrfmiddlewaretoken": hidden_field(page, "csrfmiddlewaretoken"), "session": sid, "reason": "验收"}
    assert (await browser.post(erase_url, data=payload)).status_code == 200    # explicit confirmation required
    assert (await browser.get(detail)).status_code == 200
    assert (await browser.post(erase_url, data={**payload, "confirm": "on"})).status_code == 302
    assert (await browser.get(detail)).status_code == 404
    await sink.write({**base, "request_id": "late"}, wav)
    async with store.pool.connection() as db:
        assert not await fetch_one(db, "SELECT 1 FROM interviewmate.analysis_requests WHERE interview_session_id=%s", (sid,))
        audits = await fetch_all(db, "SELECT actor, action FROM interviewmate.analysis_audit WHERE interview_session_id=%s", (sid,))
    assert {a["action"] for a in audits} == {"read", "play", "erase_session"}
    assert all(a["actor"] == str(operator) for a in audits)
    assert await remove_next_object(store.pool, private_audio)
    with pytest.raises(ClientError) as missing:
        s3.head_object(Bucket=bucket, Key=row["object_key"])
    assert missing.value.response["ResponseMetadata"]["HTTPStatusCode"] == 404
    advance(6)
    settled = await client.post(f"/v1/interviews/{sid}/end", headers=auth(login))
    assert settled.json()["charged_seconds"] == 6


async def test_erasure_is_scoped_and_survives_storage_failure(store, signup, interview_api, private_audio):
    client, _, _ = interview_api
    _, first = await signup()
    _, other = await signup()
    sid, other_sid = await asyncio.gather(scene(client, store, first), scene(client, store, other))
    s3, bucket = private_audio
    s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    event = {"user_id": first["user_id"], "interview_session_id": sid, "kind": "asr",
             "question_id": "q", "request_id": "r", "status": "success"}
    sink = ArchiveSink(store.pool, private_audio)
    await sink.write(event, b"audio")
    await sink.write({**event, "user_id": other["user_id"], "interview_session_id": other_sid})
    async with store.pool.connection() as db:
        key = (await fetch_one(db, "SELECT object_key FROM interviewmate.analysis_requests WHERE interview_session_id=%s", (sid,)))["object_key"]
        await erase_user_archive(db, first["user_id"], actor="test-operator", reason="清理已有场次")
    denied = ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "DeleteObject")
    with patch.object(s3, "delete_object", side_effect=denied):
        assert await remove_next_object(store.pool, private_audio)
    async with store.pool.connection() as db:
        job = await fetch_one(db, "UPDATE interviewmate.analysis_object_deletions SET next_attempt_at=now() WHERE object_key=%s RETURNING attempts", (key,))
    assert job["attempts"] == 1
    assert await remove_next_object(store.pool, private_audio)
    assert not s3.list_object_versions(Bucket=bucket, Prefix=key).get("Versions")
    await sink.write({**event, "request_id": "after-delete"}, b"late-audio")
    assert (await client.post(f"/v1/interviews/{sid}/end", headers=auth(first))).status_code == 200
    next_sid = await scene(client, store, first)
    await sink.write({**event, "interview_session_id": next_sid})
    async with store.pool.connection() as db:
        rows = await fetch_all(db, "SELECT interview_session_id FROM interviewmate.analysis_requests WHERE user_id IN (%s,%s)", (first["user_id"], other["user_id"]))
    assert {r["interview_session_id"] for r in rows} == {UUID(next_sid), UUID(other_sid)}
