import asyncio
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import django
import pytest
from asgiref.sync import sync_to_async
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.db import connections
from httpx import ASGITransport, AsyncClient

from accounts.db import fetch_all, fetch_one
from accounts.manage import migrate
from accounts.service import create_app
from accounts.store import AccountError, digest, open_store


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio", {"loop_factory": asyncio.SelectorEventLoop}


@pytest.fixture(scope="module")
def database_url():
    url = os.environ.get("IM_ACCOUNTS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("IM_ACCOUNTS_TEST_DATABASE_URL must point to a disposable PostgreSQL database")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("IM_ACCOUNTS_DATABASE_URL", url)
        env.setenv("IM_DJANGO_SECRET_KEY", secrets.token_urlsafe(48))
        env.setenv("IM_DJANGO_ALLOWED_HOSTS", "test")
        env.setenv("IM_DJANGO_SECURE_COOKIES", "0")
        env.setenv("DJANGO_SETTINGS_MODULE", "accounts.settings")
        migrate(url)
        migrate(url)
        django.setup()
        call_command("migrate", verbosity=0, interactive=False)
        yield url
        connections.close_all()


@pytest.fixture
async def store(database_url):
    async with open_store(database_url) as store:
        yield store


@pytest.fixture
def signup(store):
    async def create(device_credential=None):
        details = {
            "open_id": f"test-{uuid4()}",
            "nickname": "内测用户",
            "device_credential": device_credential or secrets.token_urlsafe(32),
            "device_name": "内测电脑",
            "verified_phone": "+899" + f"{secrets.randbelow(10 ** 12):012d}",
        }
        return details, await store.sign_in_verified(**details)
    return create


def auth(login):
    return {"Authorization": f"Bearer {login['token']}"}


async def test_same_account_and_device_reuse_binding(store, signup):
    record, first = await signup()
    again = await store.sign_in_verified(**{**record, "nickname": "新昵称", "verified_phone": None})
    assert again["user_id"] == first["user_id"]
    assert again["device_binding_id"] == first["device_binding_id"]
    assert again["nickname"] == first["nickname"]
    assert again["token"] != first["token"]
    with pytest.raises(AccountError, match="invalid_session"):
        await store.profile(first["token"])
    assert [device["slot_no"] for device in await store.devices(again["token"])] == [1]
    async with store.pool.connection() as db:
        saved = await fetch_one(db, """
            SELECT token_hash FROM interviewmate.login_sessions WHERE login_session_id = %s
        """, (again["login_session_id"],))
    assert saved["token_hash"] == digest(again["token"])


async def test_phone_verification_and_binding_conflicts(store, signup):
    details, _ = await signup()
    with pytest.raises(AccountError, match="phone_verification_required"):
        await store.sign_in_verified(**{**details, "open_id": str(uuid4()), "verified_phone": None})
    with pytest.raises(AccountError, match="phone_already_bound"):
        await store.sign_in_verified(**{**details, "open_id": str(uuid4())})
    different_phone = "+898" + details["verified_phone"][4:]
    with pytest.raises(AccountError, match="wechat_already_bound"):
        await store.sign_in_verified(**{**details, "verified_phone": different_phone})


async def test_concurrent_login_grants_last_slot_to_one_device(store, signup):
    details, first = await signup()
    login = {**details, "verified_phone": None}
    second = await store.sign_in_verified(**{**login, "device_credential": secrets.token_urlsafe(32)})

    async def join(device_credential):
        try:
            return await store.sign_in_verified(**{**login, "device_credential": device_credential})
        except AccountError as error:
            return error.code

    outcomes = await asyncio.gather(join(secrets.token_urlsafe(32)), join(secrets.token_urlsafe(32)))
    assert outcomes.count("device_limit_reached") == 1
    winner = next(result for result in outcomes if isinstance(result, dict))
    assert [device["slot_no"] for device in await store.devices(winner["token"])] == [1, 2, 3]
    for previous in (first, second):
        with pytest.raises(AccountError, match="invalid_session"):
            await store.profile(previous["token"])

    await store.unbind_own_device(winner["token"], second["device_binding_id"])
    fresh = await store.sign_in_verified(**{**login, "device_credential": secrets.token_urlsafe(32)})
    assert [device["slot_no"] for device in await store.devices(fresh["token"])] == [1, 2, 3]


async def test_account_http_restricts_device_access_and_revokes_logout(signup, interview_api):
    _, first = await signup()
    _, other = await signup()
    client, _, _ = interview_api
    assert (await client.get("/v1/account/me")).status_code == 401
    response = await client.get("/v1/account/me", headers=auth(first))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["user_id"] == str(first["user_id"])
    assert "token" not in response.json()

    devices = (await client.get("/v1/account/devices", headers=auth(first))).json()["devices"]
    assert len(devices) == 1
    assert devices[0]["current_device"] is True
    assert devices[0]["device_binding_id"] == str(first["device_binding_id"])
    foreign_device = f"/v1/account/devices/{other['device_binding_id']}"
    assert (await client.delete(foreign_device, headers=auth(first))).status_code == 404

    own_device = f"/v1/account/devices/{first['device_binding_id']}"
    assert (await client.delete(own_device, headers=auth(first))).status_code == 204
    assert (await client.get("/v1/account/me", headers=auth(first))).status_code == 401
    assert (await client.get("/v1/account/me", headers=auth(other))).status_code == 200
    assert (await client.post("/v1/account/logout", headers=auth(other))).status_code == 204
    assert (await client.get("/v1/account/me", headers=auth(other))).status_code == 401


async def test_operator_disables_restores_and_unbinds_with_audit(store, signup):
    details, first = await signup()
    login = {**details, "verified_phone": None}
    other = await store.sign_in_verified(**{**login, "device_credential": secrets.token_urlsafe(32)})
    actor = "test-admin"
    await store.set_status(first["user_id"], "disabled", actor=actor, reason="内测停用")
    for session in (first, other):
        with pytest.raises(AccountError, match="invalid_session"):
            await store.profile(session["token"])
    with pytest.raises(AccountError, match="account_disabled"):
        await store.sign_in_verified(**login)

    disabled = await store.list_users(phone=details["verified_phone"], status="disabled")
    assert len(disabled) == 1
    assert disabled[0]["user_id"] == first["user_id"]
    assert disabled[0]["active_devices"] == 2
    assert disabled[0]["masked_phone"] == "***" + details["verified_phone"][-4:]
    await store.set_status(first["user_id"], "active", actor=actor, reason=None)
    with pytest.raises(AccountError, match="invalid_session"):
        await store.profile(first["token"])

    fresh = await store.sign_in_verified(**login)
    await store.admin_unbind_device(first["user_id"], fresh["device_binding_id"], actor=actor, reason="内测解绑")
    with pytest.raises(AccountError, match="invalid_session"):
        await store.profile(fresh["token"])
    async with store.pool.connection() as db:
        entries = await fetch_all(db, """
            SELECT action, actor_identifier, reason
            FROM interviewmate.admin_audit_log WHERE target_user_id = %s ORDER BY created_at
        """, (first["user_id"],))
    assert [row["action"] for row in entries] == ["account_disable", "account_restore", "device_unbind"]
    assert all(row["actor_identifier"] == actor for row in entries)
    assert entries[0]["reason"] == "内测停用"


async def test_expired_session_is_rejected(store, signup):
    _, login = await signup()
    async with store.pool.connection() as db:
        await db.execute("""
            UPDATE interviewmate.login_sessions
            SET issued_at = statement_timestamp() - interval '2 hours',
                expires_at = statement_timestamp() - interval '1 hour'
            WHERE login_session_id = %s
        """, (login["login_session_id"],))
    with pytest.raises(AccountError, match="invalid_session"):
        await store.profile(login["token"])


async def fund(store, login, *, gift, paid):
    async with store.pool.connection() as db:
        await db.execute("""
            UPDATE interviewmate.minute_balances SET gift_seconds = %s, paid_seconds = %s
            WHERE user_id = %s
        """, (gift, paid, login["user_id"]))


@pytest.fixture
async def interview_application(database_url):
    now = datetime.now(timezone.utc)

    def advance(seconds):
        nonlocal now
        now += timedelta(seconds=seconds)

    app = create_app(database_url, clock=lambda: now)
    async with app.router.lifespan_context(app):
        yield app, advance


@pytest.fixture
async def interview_api(interview_application):
    app, advance = interview_application
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, advance, app.state.accounts


async def start_interview(client, login, start_id=None):
    return await client.post("/v1/interviews/start", headers=auth(login),
                       json={"start_request_id": str(start_id or uuid4())})


async def test_interview_http_settles_gift_first_and_is_idempotent(store, signup, interview_api):
    client, advance, _ = interview_api
    _, login = await signup()
    _, other = await signup()
    await fund(store, login, gift=20, paid=40)
    start_id = uuid4()
    start = await start_interview(client, login, start_id)
    assert start.status_code == 200
    scene = start.json()
    assert scene["reserved_seconds"] == 60
    assert (await start_interview(client, login, start_id)).json() == scene
    assert (await start_interview(client, login)).status_code == 409
    path = f"/v1/interviews/{scene['interview_session_id']}"
    assert (await client.post(path + "/end", headers=auth(other))).status_code == 404
    advance(20)
    assert (await client.post(path + "/heartbeat", headers=auth(login), json={"sequence": 1})).status_code == 200
    advance(10)

    endings = await asyncio.gather(
        client.post(path + "/end", headers=auth(login)),
        client.post(path + "/end", headers=auth(login)),
    )
    assert [response.status_code for response in endings] == [200, 200]
    ended = endings[0].json()
    assert endings[1].json() == ended
    assert (ended["end_reason"], ended["elapsed_seconds"], ended["charged_seconds"]) == ("normal", 30, 30)
    advance(2)
    assert (await client.post(path + "/end", headers=auth(login))).json() == ended
    assert (await start_interview(client, login, start_id)).json() == ended
    assert (await client.get("/v1/account/balance", headers=auth(login))).json() == {"gift_seconds": 0, "paid_seconds": 30}
    entries = (await client.get("/v1/account/ledger", headers=auth(login))).json()["entries"]
    assert len(entries) == 1
    assert (entries[0]["gift_delta_seconds"], entries[0]["paid_delta_seconds"]) == (-20, -10)


async def test_reconnect_continues_scene_and_disconnect_unlocks_login(store, signup, interview_api):
    client, advance, app_store = interview_api
    details, login = await signup()
    next_device = {**details, "verified_phone": None, "device_credential": secrets.token_urlsafe(32)}
    await fund(store, login, gift=0, paid=90)
    scene = (await start_interview(client, login)).json()
    path = f"/v1/interviews/{scene['interview_session_id']}"
    with pytest.raises(AccountError, match="interview_in_progress"):
        await store.sign_in_verified(**next_device)
    advance(20)
    first = (await client.post(path + "/heartbeat", headers=auth(login), json={"sequence": 1})).json()
    advance(20)
    duplicate = (await client.post(path + "/heartbeat", headers=auth(login), json={"sequence": 1})).json()
    assert duplicate["last_seen_at"] == first["last_seen_at"]
    resumed = (await client.post(path + "/heartbeat", headers=auth(login), json={"sequence": 2})).json()
    assert resumed["elapsed_seconds"] == 40 and resumed["ended_at"] is None
    advance(30)
    await app_store.sweep_interviews()
    ended = (await client.get(path, headers=auth(login))).json()
    assert ended["end_reason"] == "disconnected"
    assert ended["ended_at"] == resumed["last_seen_at"]
    assert ended["charged_seconds"] == 40
    new_login = await store.sign_in_verified(**next_device)
    assert [device["slot_no"] for device in await store.devices(new_login["token"])] == [1, 2]
    assert (await client.get("/v1/account/me", headers=auth(login))).status_code == 401


async def test_concurrent_start_and_balance_deadline(store, signup, interview_api):
    client, advance, app_store = interview_api
    _, login = await signup()
    await fund(store, login, gift=5, paid=0)
    results = await asyncio.gather(start_interview(client, login), start_interview(client, login))
    assert sorted(response.status_code for response in results) == [200, 409]
    scene_id = next(response.json()["interview_session_id"] for response in results if response.status_code == 200)
    advance(5)
    with pytest.raises(AccountError, match="balance_exhausted"):
        await app_store.interview(login["token"], scene_id, require_open=True)
    result = (await client.post(f"/v1/interviews/{scene_id}/heartbeat", headers=auth(login), json={"sequence": 1})).json()
    assert result["end_reason"] == "balance_exhausted" and result["charged_seconds"] == 5
    assert result["ended_at"] == result["authorized_until"]
    assert (await start_interview(client, login)).json()["detail"]["code"] == "balance_exhausted"


async def test_blocked_account_does_not_block_other_accounts(store, signup, interview_api):
    client, _, _ = interview_api
    _, first = await signup()
    _, other = await signup()
    await fund(store, first, gift=60, paid=0)
    await fund(store, other, gift=60, paid=0)

    async with asyncio.TaskGroup() as tasks:
        async with store.pool.connection() as db:
            await db.execute("SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE", (first["user_id"],))
            blocked = tasks.create_task(start_interview(client, first))
            async with asyncio.timeout(5):
                while True:
                    waiting = await fetch_one(db, """
                        SELECT EXISTS (
                            SELECT 1 FROM pg_stat_activity
                            WHERE datname = current_database() AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
                        ) AS blocked
                    """)
                    if waiting["blocked"]:
                        break
                    await asyncio.sleep(0.01)
                assert (await start_interview(client, other)).status_code == 200
                assert not blocked.done()
    assert blocked.result().status_code == 200


async def test_campus_migration_removes_unused_membership_tables(store):
    removed = ["login_attempts", "billing_prices", "payment_orders", "refund_records", "unlimited_periods"]
    async with store.pool.connection() as db:
        existing = await fetch_all(db, """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'interviewmate' AND table_name = ANY(%s)
        """, (removed,))
        assert existing == []
        assert await fetch_one(db, """
            SELECT version FROM interviewmate.account_migrations WHERE version = '005_campus_minute_only'
        """) == {"version": "005_campus_minute_only"}


STUDENT_PASSWORD = "Local-Test-Route!5m6e"


async def register_student(client):
    registration = {"username": f"student-{uuid4().hex}", "password": STUDENT_PASSWORD}
    response = await client.post("/v1/account/register", json=registration)
    assert response.status_code == 201, response.text
    credentials = {**registration, "device_credential": secrets.token_urlsafe(32), "device_name": "校内测试机"}
    response = await client.post("/v1/account/login", json=credentials)
    assert response.status_code == 200, response.text
    return credentials, response.json()


def hidden_field(response, name):
    match = re.search(rf'\bname="{name}" value="([^"]+)"', response.text)
    assert match is not None, f"Admin form is missing {name}"
    return match[1]


@pytest.fixture
async def admin_client(interview_application):
    app, _ = interview_application
    username = f"operator-{uuid4().hex}"
    operator = await sync_to_async(get_user_model().objects.create_superuser)(username, STUDENT_PASSWORD)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as browser:
        login_url = "/admin/login/?next=/admin/"
        login_page = await browser.get(login_url)
        signed_in = await browser.post(login_url, data={
            "username": username, "password": STUDENT_PASSWORD,
            "csrfmiddlewaretoken": hidden_field(login_page, "csrfmiddlewaretoken"), "next": "/admin/",
        })
        assert signed_in.status_code == 302, signed_in.text[:500]
        yield browser, operator.pk


async def test_campus_registration_creates_zero_balance_and_ordinary_user(store, interview_api):
    client, _, _ = interview_api
    credentials, login = await register_student(client)
    assert (await client.get("/v1/account/balance", headers=auth(login))).json() == {
        "gift_seconds": 0, "paid_seconds": 0,
    }
    empty = await start_interview(client, login)
    assert empty.status_code == 409 and empty.json()["detail"]["code"] == "balance_exhausted"
    duplicate = await client.post("/v1/account/register", json={
        "username": credentials["username"], "password": STUDENT_PASSWORD,
    })
    assert duplicate.status_code == 409 and duplicate.json()["detail"]["code"] == "username_taken"
    attempted_staff = await client.post("/v1/account/register", json={
        "username": f"staff-{uuid4().hex}", "password": STUDENT_PASSWORD, "is_staff": True,
    })
    assert attempted_staff.status_code == 422
    assert (await client.post("/v1/account/login", json={**credentials, "password": "incorrect"})).status_code == 401
    async with store.pool.connection() as db:
        row = await fetch_one(db, """
            SELECT u.status, u.password, u.is_staff, u.is_superuser, u.phone_e164, u.wechat_open_id, u.last_login,
                   b.gift_seconds, b.paid_seconds
            FROM interviewmate.users u JOIN interviewmate.minute_balances b USING (user_id)
            WHERE u.user_id = %s
        """, (login["user_id"],))
    assert row["status"] == "active" and not row["is_staff"] and not row["is_superuser"]
    assert row["phone_e164"] is None and row["wechat_open_id"] is None
    assert row["last_login"] is not None
    assert row["password"].startswith("pbkdf2_sha256$") and STUDENT_PASSWORD not in row["password"]
    assert (row["gift_seconds"], row["paid_seconds"]) == (0, 0)


async def test_admin_grant_http_permissions_and_concurrent_replay(store, interview_api, admin_client):
    student, advance, _ = interview_api
    administrator, admin_id = admin_client
    credentials, login = await register_student(student)
    user_id = login["user_id"]
    gift_url = f"/admin/accounts/user/{user_id}/gift/"
    form = await administrator.get(gift_url)
    assert form.status_code == 200
    request_id = hidden_field(form, "request_id")
    reason = "校内课程内测"
    gift = {"request_id": request_id, "minutes": 30, "reason": reason}
    student_login = await student.get("/admin/login/")
    student_csrf = hidden_field(student_login, "csrfmiddlewaretoken")
    admin_denied = await student.post("/admin/login/", data={
        "username": credentials["username"], "password": STUDENT_PASSWORD, "csrfmiddlewaretoken": student_csrf,
    })
    assert admin_denied.status_code == 200 and "interviewmate_admin" not in student.cookies
    unauthorized = await student.post(gift_url, data={**gift, "csrfmiddlewaretoken": student_csrf}, headers=auth(login))
    assert unauthorized.status_code == 302 and "/admin/login/" in unauthorized.headers["location"]
    assert (await administrator.post(gift_url, data=gift)).status_code == 403
    with pytest.raises(AccountError, match="admin_required"):
        await store.grant_minutes(UUID(user_id), admin_id=UUID(user_id), request_id=uuid4(), minutes=30, reason=reason)

    grant = {**gift, "csrfmiddlewaretoken": hidden_field(form, "csrfmiddlewaretoken")}
    invalid = await administrator.post(gift_url, data={**grant, "minutes": 0})
    assert invalid.status_code == 200 and "赠送成功" not in invalid.text
    deliveries = await asyncio.gather(
        administrator.post(gift_url, data=grant),
        administrator.post(gift_url, data=grant),
    )
    assert [(delivery.status_code, "赠送成功" in delivery.text) for delivery in deliveries] == [(200, True)] * 2
    assert (await administrator.post(gift_url, data={**grant, "reason": "另一笔赠送"})).status_code == 409
    async with store.pool.connection() as db:
        audit = await fetch_all(db, """
            SELECT actor_identifier, reason, before_values, after_values FROM interviewmate.admin_audit_log
            WHERE target_user_id = %s AND action = 'gift_minutes'
        """, (user_id,))
    assert len(audit) == 1 and audit[0]["actor_identifier"] == str(admin_id)
    assert audit[0]["reason"] == reason and audit[0]["after_values"]["request_id"] == request_id
    assert all(audit[0]["after_values"]["entry_id"] in delivery.text for delivery in deliveries)
    assert (await student.get("/v1/account/balance", headers=auth(login))).json()["gift_seconds"] == 1800

    scene = (await start_interview(student, login)).json()
    assert scene["billing_mode"] == "minutes" and scene["reserved_seconds"] == 1800
    advance(12)
    url = f"/v1/interviews/{scene['interview_session_id']}/end"
    first, retry = await asyncio.gather(student.post(url, headers=auth(login)), student.post(url, headers=auth(login)))
    assert first.status_code == retry.status_code == 200
    assert first.json() == retry.json()
    assert first.json()["charged_seconds"] == 12
    assert (await student.get("/v1/account/balance", headers=auth(login))).json()["gift_seconds"] == 1788
    entries = (await student.get("/v1/account/ledger", headers=auth(login))).json()["entries"]
    by_kind = {entry["entry_kind"]: entry for entry in entries}
    assert len(entries) == 2
    assert by_kind["gift"]["gift_delta_seconds"] == 1800 and by_kind["gift"]["admin_action_id"] == request_id
    assert by_kind["usage"]["gift_delta_seconds"] == -12


async def test_open_grant_and_settlement_use_independent_connections(store, interview_api, admin_client):
    client, advance, app_store = interview_api
    store.clock = app_store.clock
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="第一笔")
    open_results = await asyncio.gather(
        app_store.start_interview(login["token"], uuid4()),
        store.start_interview(login["token"], uuid4()),
        return_exceptions=True,
    )
    (scene,) = [result for result in open_results if isinstance(result, dict)]
    (rejected,) = [result for result in open_results if isinstance(result, AccountError)]
    assert scene["reserved_seconds"] == 60 and rejected.code == "interview_in_progress"
    advance(15)

    async with asyncio.TaskGroup() as tasks:
        async with store.pool.connection() as blocker:
            await blocker.execute("SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE", (user_id,))
            gift = tasks.create_task(store.grant_minutes(
                user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="并发入账",
            ))
            end = tasks.create_task(app_store.interview(login["token"], scene["interview_session_id"], end=True))
            async with asyncio.timeout(5):
                while True:
                    await blocker.execute("SELECT pg_stat_clear_snapshot()")
                    waiting = await fetch_one(blocker, """
                        SELECT count(*) AS count FROM pg_stat_activity
                        WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0
                          AND query LIKE '%FOR UPDATE%'
                    """)
                    if waiting["count"] >= 2:
                        break
                    await asyncio.sleep(0.01)
            assert not gift.done() and not end.done()
    assert gift.result()["gift_delta_seconds"] == 60 and end.result()["charged_seconds"] == 15
    assert await store.balance(login["token"]) == {"gift_seconds": 105, "paid_seconds": 0}
    ledger = await store.ledger(login["token"], 0)
    assert len(ledger) == 3 and sum(row["gift_delta_seconds"] for row in ledger) == 105


async def test_grant_extends_active_scene_only_once(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="初始额度")
    scene = (await start_interview(client, login)).json()
    scene_url = f"/v1/interviews/{scene['interview_session_id']}"
    headers = auth(login)
    advance(20)
    assert (await client.post(scene_url + "/heartbeat", headers=headers, json={"sequence": 1})).status_code == 200

    command = {"admin_id": admin_id, "request_id": uuid4(), "minutes": 2, "reason": "面试中追加"}
    first, retry = await asyncio.gather(store.grant_minutes(user_id, **command), store.grant_minutes(user_id, **command))
    assert first == retry
    advance(25)
    assert (await client.post(scene_url + "/heartbeat", headers=headers, json={"sequence": 2})).status_code == 200
    advance(16)
    heartbeat = (await client.post(scene_url + "/heartbeat", headers=headers, json={"sequence": 3})).json()
    assert heartbeat["ended_at"] is None
    assert heartbeat["elapsed_seconds"] == 61 and heartbeat["reserved_seconds"] == 180
    old_deadline = datetime.fromisoformat(scene["authorized_until"])
    assert datetime.fromisoformat(heartbeat["authorized_until"]) == old_deadline + timedelta(minutes=2)
    authorization = await store.interview(login["token"], UUID(scene["interview_session_id"]), require_open=True)
    assert authorization["remaining_seconds"] == 119

    ended = (await client.post(scene_url + "/end", headers=headers)).json()
    assert ended["charged_seconds"] == 61
    assert await store.balance(login["token"]) == {"gift_seconds": 119, "paid_seconds": 0}
    entries = await store.ledger(login["token"], 0)
    assert [entry["gift_delta_seconds"] for entry in entries if entry["entry_kind"] == "gift"] == [120, 60]


async def test_grant_at_old_deadline_settles_scene_and_funds_next(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="初始额度")
    scene = (await start_interview(client, login)).json()
    scene_url = f"/v1/interviews/{scene['interview_session_id']}"
    headers = auth(login)
    for seq in (1, 2):
        advance(25)
        assert (await client.post(scene_url + "/heartbeat", headers=headers, json={"sequence": seq})).status_code == 200
    advance(10)

    receipt = await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="到期后追加")
    assert receipt["gift_seconds"] == 60
    ended = (await client.get(scene_url, headers=headers)).json()
    assert ended["ended_at"] == scene["authorized_until"]
    assert ended["end_reason"] == "balance_exhausted" and ended["charged_seconds"] == 60
    new_scene = await start_interview(client, login)
    assert new_scene.status_code == 200
    assert new_scene.json()["reserved_seconds"] == 60


async def test_admin_can_find_user_and_disable_active_scene(store, interview_api, admin_client):
    student, advance, _ = interview_api
    administrator, admin_id = admin_client
    credentials, login = await register_student(student)
    user_id = UUID(login["user_id"])
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="停用测试")
    scene = (await start_interview(student, login)).json()
    advance(10)
    scene_url = f"/v1/interviews/{scene['interview_session_id']}"
    assert (await student.post(scene_url + "/heartbeat", json={"sequence": 1}, headers=auth(login))).status_code == 200

    user_url = "/admin/accounts/user/"
    users = await administrator.get(user_url, params={"q": credentials["username"]})
    assert users.status_code == 200 and credentials["username"] in users.text
    for path in (f"user/{user_id}/change/", f"devicebinding/?user__user_id__exact={user_id}",
                 f"minuteledger/?user__user_id__exact={user_id}"):
        assert (await administrator.get(f"/admin/accounts/{path}")).status_code == 200
    disabled = await administrator.post(user_url, data={
        "action": "disable_accounts", "_selected_action": str(user_id), "index": 0,
        "csrfmiddlewaretoken": hidden_field(users, "csrfmiddlewaretoken"),
    })
    assert disabled.status_code == 302
    assert (await student.get("/v1/account/me", headers=auth(login))).status_code == 401
    assert (await student.get(scene_url, headers=auth(login))).status_code == 401
    assert (await student.post("/v1/account/login", json=credentials)).status_code == 401
    async with store.pool.connection() as db:
        closed = await fetch_one(db, """
            SELECT end_reason, charged_seconds FROM interviewmate.interview_sessions WHERE interview_session_id = %s
        """, (scene["interview_session_id"],))
    assert closed == {"end_reason": "revoked", "charged_seconds": 10}
