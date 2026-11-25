import asyncio
import os
import secrets
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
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
    migrate(url)
    migrate(url)
    return url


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
async def interview_api(database_url):
    now = datetime.now(timezone.utc)

    def advance(seconds):
        nonlocal now
        now += timedelta(seconds=seconds)

    app = create_app(database_url, clock=lambda: now)
    async with app.router.lifespan_context(app):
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


async def test_unlimited_expiry_applies_at_next_open(store, signup, interview_api):
    client, advance, _ = interview_api
    _, login = await signup()
    async with store.pool.connection() as db:
        action_id = uuid4()
        await db.execute("""
            INSERT INTO interviewmate.admin_audit_log (admin_action_id, actor_identifier, target_user_id, action, reason)
            VALUES (%s, 'interview-test', %s, 'grant_trial', 'isolated test')
        """, (action_id, login["user_id"]))
        await db.execute("""
            INSERT INTO interviewmate.unlimited_periods
                (period_id, user_id, period_type, admin_action_id, starts_at, expires_at)
            VALUES (%s, %s, 'trial', %s, clock_timestamp() - interval '1 hour',
                    clock_timestamp() + interval '5 seconds')
        """, (uuid4(), login["user_id"], action_id))
    scene = (await start_interview(client, login)).json()
    assert scene["billing_mode"] == "unlimited" and scene["authorized_until"] is None
    advance(10)
    path = f"/v1/interviews/{scene['interview_session_id']}"
    result = (await client.post(path + "/end", headers=auth(login))).json()
    assert result["elapsed_seconds"] == 10 and result["charged_seconds"] == 0
    assert (await start_interview(client, login)).json()["detail"]["code"] == "balance_exhausted"
