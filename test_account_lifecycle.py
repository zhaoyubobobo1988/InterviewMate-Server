import asyncio
import secrets
from uuid import UUID, uuid4

import pytest
from asgiref.sync import sync_to_async
from django.contrib.auth import get_user_model
from django.contrib.auth.hashers import PBKDF2PasswordHasher, make_password

from accounts.db import fetch_all, fetch_one
from accounts.store import AccountError
from test_accounts import (
    STUDENT_PASSWORD, admin_client, anyio_backend, auth, database_url, fund, hidden_field,
    interview_api, interview_application, register_student, start_interview,
)


pytestmark = pytest.mark.anyio
CHANGE_URL = "/v1/account/password/change"
TEMPORARY = "Temp-Entry!948"
NEW_PASSWORD = "Campus-Route!297"


async def test_inference_reads_active_or_disconnected_scene_during_account_lock(interview_api):
    client, advance, store = interview_api
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await fund(store, login, gift=90, paid=0)
    scene_id = (await store.start_interview(login["token"], uuid4()))["interview_session_id"]
    async with store.pool.connection() as locked:
        await locked.execute("SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE", (user_id,))
        async with asyncio.timeout(3):
            assert await store.authorize_login(login["token"]) == user_id
            assert (await store.authorize_interview(login["token"], scene_id))["remaining_seconds"] == 90
            advance(31)
            with pytest.raises(AccountError, match="interview_ended"):
                await store.authorize_interview(login["token"], scene_id)
            row = await fetch_one(locked, """
                SELECT ended_at FROM interviewmate.interview_sessions WHERE interview_session_id = %s
            """, (scene_id,))
            assert row["ended_at"] is None


async def test_change_checks_current_confirmation_and_policy_and_supports_legacy_password(interview_api):
    client, _, store = interview_api
    credentials, login = await register_student(client)
    assert login["must_change_password"] is False
    legacy = "A-Previously-Valid-Longer-Password!478"
    rejected = await client.post("/v1/account/register", json={"username": uuid4().hex, "password": legacy})
    assert rejected.status_code == 422 and rejected.json()["detail"]["code"] == "invalid_registration"

    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate.users SET password = %s WHERE user_id = %s",
                         (await asyncio.to_thread(make_password, legacy), login["user_id"]))
    credentials["password"] = legacy
    login = (await client.post("/v1/account/login", json=credentials)).json()
    change = {"old_password": legacy, "new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}
    assert len(NEW_PASSWORD) == 16
    for edits, code in (
        ({"old_password": "Not-The-Old-One"}, "incorrect_old_password"),
        ({"confirm_password": "Different!789"}, "password_mismatch"),
        ({"new_password": "12345678", "confirm_password": "12345678"}, "invalid_new_password"),
        ({"new_password": NEW_PASSWORD + "x", "confirm_password": NEW_PASSWORD + "x"}, "invalid_new_password"),
    ):
        failed = await client.post(CHANGE_URL, headers=auth(login), json={**change, **edits})
        assert failed.status_code == 422 and failed.json()["detail"]["code"] == code
    assert (await client.post(CHANGE_URL, headers=auth(login), json=change)).status_code == 204
    assert (await client.get("/v1/account/balance", headers=auth(login))).status_code == 200
    assert (await client.post("/v1/account/login", json=credentials)).status_code == 401
    updated = await client.post("/v1/account/login", json={**credentials, "password": NEW_PASSWORD})
    assert updated.status_code == 200 and updated.json()["must_change_password"] is False


async def test_admin_reset_revokes_scene_and_limits_all_temporary_logins(interview_api, admin_client):
    client, advance, store = interview_api
    admin, operator_id = admin_client
    credentials, old_login = await register_student(client)
    user_id = UUID(old_login["user_id"])
    await fund(store, old_login, gift=60, paid=0)
    scene = (await start_interview(client, old_login)).json()
    scene_id = UUID(scene["interview_session_id"])
    advance(12)

    # An in-flight login has already read an obsolete Django work factor.
    hasher = PBKDF2PasswordHasher()
    obsolete = hasher.encode(STUDENT_PASSWORD, hasher.salt(), iterations=1)
    async with store.pool.connection() as db:
        await db.execute("UPDATE interviewmate.users SET password = %s WHERE user_id = %s", (obsolete, user_id))
    pending_login = await get_user_model().objects.aget(pk=user_id)

    url = f"/admin/accounts/user/{user_id}/reset-password/"
    assert (await client.get(url, headers=auth(old_login))).status_code == 302
    assert (await admin.get(f"/admin/accounts/user/{operator_id}/reset-password/")).status_code == 403
    another_admin = await sync_to_async(get_user_model().objects.create_superuser)(uuid4().hex, STUDENT_PASSWORD)
    assert (await admin.get(f"/admin/accounts/user/{another_admin.pk}/reset-password/")).status_code == 403
    assert (await admin.get(f"/admin/accounts/user/{another_admin.pk}/permanent-delete/")).status_code == 403
    page = await admin.get(url)
    assert page.status_code == 200
    change = {"csrfmiddlewaretoken": hidden_field(page, "csrfmiddlewaretoken"),
              "temporary_password": TEMPORARY, "reason": "学生证已现场核验"}
    missing_verification = await admin.post(url, data=change)
    assert missing_verification.status_code == 200 and TEMPORARY not in missing_verification.text
    assert (await client.get("/v1/account/balance", headers=auth(old_login))).status_code == 200
    change["identity_verified"] = "on"
    assert (await admin.post(url, data={**change, "reason": " "})).status_code == 200
    assert (await admin.post(url, data=change)).status_code == 302

    assert not await sync_to_async(pending_login.check_password)(STUDENT_PASSWORD)
    with pytest.raises(AccountError, match="invalid_credentials"):
        await store.sign_in_user(user_id, verified_password_hash=pending_login.password,
                                 device_credential=credentials["device_credential"], device_name="延迟登录")
    assert (await client.post("/v1/account/login", json=credentials)).status_code == 401
    with pytest.raises(AccountError, match="invalid_session"):
        await store.authorize_interview(old_login["token"], scene_id)
    async with store.pool.connection() as db:
        settled = await fetch_one(db, """
            SELECT end_reason, charged_seconds FROM interviewmate.interview_sessions WHERE interview_session_id = %s
        """, (scene_id,))
        audit = await fetch_one(db, """
            SELECT actor_identifier, reason, before_values, after_values FROM interviewmate.admin_audit_log
            WHERE target_user_id = %s AND action = 'password_reset'
        """, (user_id,))
    assert settled == {"end_reason": "revoked", "charged_seconds": 12}
    assert (audit["actor_identifier"], audit["reason"]) == (str(operator_id), change["reason"])
    assert audit["after_values"]["identity_verified"] and TEMPORARY not in str(audit)

    credentials["password"] = TEMPORARY
    temporary = (await client.post("/v1/account/login", json=credentials)).json()
    assert temporary["must_change_password"] is True
    blocked = await asyncio.gather(
        client.get("/v1/account/me", headers=auth(temporary)),
        client.get("/v1/account/devices", headers=auth(temporary)),
        client.get("/v1/account/balance", headers=auth(temporary)),
        client.get("/v1/account/ledger", headers=auth(temporary)),
        client.delete(f"/v1/account/devices/{temporary['device_binding_id']}", headers=auth(temporary)),
        client.post(f"/v1/interviews/{scene_id}/heartbeat", json={"sequence": 1}, headers=auth(temporary)),
        start_interview(client, temporary),
    )
    assert all(r.status_code == 403 and r.json()["detail"]["code"] == "password_change_required" for r in blocked)
    with pytest.raises(AccountError, match="password_change_required"):
        await store.authorize_login(temporary["token"])
    with pytest.raises(AccountError, match="password_change_required"):
        await store.authorize_interview(temporary["token"], scene_id)
    assert (await client.post("/v1/account/logout", headers=auth(temporary))).status_code == 204
    temporary = (await client.post("/v1/account/login", json=credentials)).json()
    assert temporary["must_change_password"] is True
    keep_temp = await client.post(CHANGE_URL, headers=auth(temporary), json={
        "old_password": TEMPORARY, "new_password": TEMPORARY, "confirm_password": TEMPORARY,
    })
    assert keep_temp.status_code == 422 and keep_temp.json()["detail"]["code"] == "password_unchanged"
    changed = await client.post(CHANGE_URL, headers=auth(temporary), json={
        "old_password": TEMPORARY, "new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD,
    })
    assert changed.status_code == 204
    assert await store.authorize_login(temporary["token"]) == user_id
    assert (await client.post("/v1/account/login", json=credentials)).status_code == 401


async def test_permanent_deletion_requires_bound_confirmation_then_anonymizes_and_releases_username(
    interview_api, admin_client, monkeypatch,
):
    from accounts import archive_cleanup

    client, advance, store = interview_api
    admin, operator_id = admin_client
    credentials, first = await register_student(client)
    user_id = UUID(first["user_id"])
    await store.grant_minutes(user_id, admin_id=operator_id, request_id=uuid4(), minutes=2, reason="课程赠送")
    second_credentials = {**credentials, "device_name": "具名测试电脑", "device_credential": secrets.token_urlsafe(32)}
    login = (await client.post("/v1/account/login", json=second_credentials)).json()
    scene = (await start_interview(client, login)).json()
    advance(8)
    async with store.pool.connection() as db:
        await db.execute("""
            UPDATE interviewmate.users SET phone_e164 = %s, wechat_open_id = %s, nickname = '历史昵称' WHERE user_id = %s
        """, ("+871" + str(user_id.int % 10**10).zfill(10), str(uuid4()), user_id))
        await db.execute("""
            INSERT INTO interviewmate.django_admin_log
                (action_time, object_id, object_repr, action_flag, change_message, content_type_id, user_id)
            SELECT now(), %s, %s, 2, %s, id, %s FROM interviewmate.django_content_type
            WHERE app_label = 'accounts' AND model = 'user'
        """, (str(user_id), credentials["username"], "历史备注", operator_id))

    url = f"/admin/accounts/user/{user_id}/permanent-delete/"
    page = await admin.get(url)
    assert page.status_code == 200
    csrf = hidden_field(page, "csrfmiddlewaretoken")
    reason = "本人到场申请注销"
    verification = {"csrfmiddlewaretoken": csrf, "reason": reason, "identity_verified": "on"}
    assert "name=\"confirmation\"" not in (await admin.post(url, data={**verification, "identity_verified": ""})).text
    review = await admin.post(url, data=verification)
    assert review.status_code == 200 and "无法恢复" in review.text
    confirmation = hidden_field(review, "confirmation")
    final = {"csrfmiddlewaretoken": csrf, "confirmation": confirmation}
    assert (await admin.post(url, data={**final, "confirmation": confirmation + "x"})).status_code == 403
    _, other = await register_student(client)
    other_url = f"/admin/accounts/user/{other['user_id']}/permanent-delete/"
    assert (await admin.post(other_url, data=final)).status_code == 403
    assert (await admin.get(f"/admin/accounts/user/{operator_id}/permanent-delete/")).status_code == 403
    with pytest.raises(AccountError, match="admin_required"):
        await store.delete_account(user_id, admin_id=UUID(other["user_id"]), reason=reason)

    async def failed_archive(db, target, *, actor, reason):
        raise RuntimeError("isolated archive failure")

    with monkeypatch.context() as patch:
        patch.setattr(archive_cleanup, "erase_user_archive", failed_archive)
        with pytest.raises(RuntimeError, match="isolated archive failure"):
            await store.delete_account(user_id, admin_id=operator_id, reason=reason)
    assert (await store.authorize_interview(login["token"], UUID(scene["interview_session_id"])))["user_id"] == user_id
    assert await store.balance(login["token"]) == {"gift_seconds": 120, "paid_seconds": 0}
    assert (await admin.post(url, data=final)).status_code == 302
    assert (await client.get("/v1/account/me", headers=auth(login))).status_code == 401
    assert (await client.post("/v1/account/login", json=credentials)).status_code == 401
    with pytest.raises(AccountError, match="account_deleted"):
        await store.set_status(user_id, "active", actor=str(operator_id), reason="恢复停用测试")

    async with store.pool.connection() as db:
        tombstone = await fetch_one(db, """
            SELECT status, username, nickname, phone_e164, wechat_open_id, password, must_change_password, last_login
            FROM interviewmate.users WHERE user_id = %s
        """, (user_id,))
        devices = await fetch_all(db, """
            SELECT device_name, device_credential_hash, unbound_at FROM interviewmate.user_devices WHERE user_id = %s
        """, (user_id,))
        sessions = await fetch_all(db, """
            SELECT token_hash, revoked_at FROM interviewmate.login_sessions WHERE user_id = %s
        """, (user_id,))
        ended = await fetch_one(db, """
            SELECT end_reason, charged_seconds FROM interviewmate.interview_sessions WHERE interview_session_id = %s
        """, (scene["interview_session_id"],))
        balance = await fetch_one(db, "SELECT gift_seconds FROM interviewmate.minute_balances WHERE user_id = %s", (user_id,))
        ledger = await fetch_all(db, """
            SELECT entry_kind, gift_delta_seconds FROM interviewmate.minute_ledger WHERE user_id = %s ORDER BY created_at
        """, (user_id,))
        audit = await fetch_one(db, """
            SELECT actor_identifier, reason, after_values, created_at FROM interviewmate.admin_audit_log
            WHERE target_user_id = %s AND action = 'account_delete'
        """, (user_id,))
        django_log = await fetch_one(db, """
            SELECT object_repr, change_message FROM interviewmate.django_admin_log WHERE object_id = %s
        """, (str(user_id),))
    assert tombstone == dict(status="deleted", username=None, nickname="已注销用户", phone_e164=None, wechat_open_id=None,
                             password="!", must_change_password=False, last_login=None)
    assert len(devices) == 1 and not devices[0]["device_name"] and devices[0]["unbound_at"]
    assert devices[0]["device_credential_hash"] is None
    assert len(sessions) == 1 and sessions[0]["token_hash"] is None and sessions[0]["revoked_at"]
    assert ended == {"end_reason": "revoked", "charged_seconds": 8} and balance["gift_seconds"] == 112
    assert [(r["entry_kind"], r["gift_delta_seconds"]) for r in ledger] == [("gift", 120), ("usage", -8)]
    assert (audit["actor_identifier"], audit["reason"]) == (str(operator_id), reason)
    assert audit["after_values"]["confirmed"] and audit["created_at"]
    assert django_log == {"object_repr": "已注销用户", "change_message": ""}
    registered = await client.post("/v1/account/register", json={
        "username": credentials["username"], "password": credentials["password"],
    })
    assert registered.status_code == 201 and registered.json()["user_id"] != str(user_id)
    assert registered.json()["gift_seconds"] == registered.json()["paid_seconds"] == 0
