import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from psycopg.errors import CheckViolation

from accounts.db import fetch_all, fetch_one
from accounts.store import AccountError
from test_accounts import (
    admin_client, anyio_backend, database_url, fund, hidden_field, interview_api,
    interview_application, register_student, store,
)


pytestmark = pytest.mark.anyio


async def wait_for_two_commands_locked_by(db):
    async with asyncio.timeout(5):
        while True:
            await db.execute("SELECT pg_stat_clear_snapshot()")
            waiting = await fetch_one(db, """
                WITH RECURSIVE blocked(pid) AS (
                    SELECT pg_backend_pid()
                    UNION
                    SELECT a.pid FROM pg_stat_activity a JOIN blocked b ON b.pid = ANY(pg_blocking_pids(a.pid))
                    WHERE a.datname = current_database()
                )
                SELECT count(*) - 1 AS waiters FROM blocked
            """)
            if waiting["waiters"] >= 2:
                return
            await asyncio.sleep(0.01)


async def test_deduction_protects_unsettled_seconds_and_shortens_authorization(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await fund(store, login, gift=40, paid=140)
    scene = await store.start_interview(login["token"], uuid4())
    advance(20.5)
    args = {"operation": "deduct", "admin_id": admin_id, "reason": "调整测试配额"}
    with pytest.raises(AccountError, match="insufficient_available_seconds"):
        await store.adjust_minutes(user_id, **args, request_id=uuid4(), minutes=3)
    assert await store.ledger(login["token"], 0) == []

    receipt = await store.adjust_minutes(user_id, **args, request_id=uuid4(), minutes=1)
    assert (receipt["gift_delta_seconds"], receipt["paid_delta_seconds"]) == (-20, -40)
    scene_id = scene["interview_session_id"]
    status = await store.interview(login["token"], scene_id)
    assert status["authorized_until"] == scene["authorized_until"] - timedelta(minutes=1)
    assert status["reserved_seconds"] == 120 and status["ended_at"] is None
    authorization = await store.interview(login["token"], scene_id, require_open=True)
    assert authorization["remaining_seconds"] == 99.5
    closed = await store.interview(login["token"], scene_id, end=True)
    assert closed["charged_seconds"] == 20
    assert await store.balance(login["token"]) == {"gift_seconds": 0, "paid_seconds": 100}
    entries = await store.ledger(login["token"], 0)
    assert {(e["entry_kind"], e["gift_delta_seconds"], e["paid_delta_seconds"]) for e in entries} == {
        ("deduction", -20, -40), ("usage", -20, 0),
    }


async def test_full_deduction_immediately_settles_and_replays_once(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await fund(store, login, gift=5, paid=75)
    scene = await store.start_interview(login["token"], uuid4())
    advance(20.75)
    request_id = uuid4()
    args = {"operation": "deduct", "admin_id": admin_id, "request_id": request_id, "minutes": 1, "reason": "收回余量"}
    first, retry = await asyncio.gather(store.adjust_minutes(user_id, **args), store.adjust_minutes(user_id, **args))
    assert first == retry
    assert (first["gift_seconds"], first["paid_seconds"], first["gift_delta_seconds"], first["paid_delta_seconds"]) == (
        0, 0, 0, -60,
    )
    async with store.pool.connection() as db:
        saved = await fetch_one(db, """
            SELECT ended_at, authorized_until, end_reason, reserved_seconds, elapsed_seconds, charged_seconds
            FROM interviewmate.interview_sessions WHERE interview_session_id = %s
        """, (scene["interview_session_id"],))
        audit = await fetch_all(db, """
            SELECT actor_identifier, action, reason, before_values, after_values
            FROM interviewmate.admin_audit_log WHERE target_user_id = %s
        """, (user_id,))
    end = scene["started_at"] + timedelta(seconds=20.75)
    assert saved == {"ended_at": end, "authorized_until": end, "end_reason": "balance_exhausted",
                     "reserved_seconds": 20, "elapsed_seconds": 20, "charged_seconds": 20}
    assert audit == [{"actor_identifier": str(admin_id), "action": "deduct_minutes", "reason": "收回余量",
                      "before_values": {"gift_seconds": 0, "paid_seconds": 60}, "after_values": first}]
    entries = await store.ledger(login["token"], 0)
    assert sorted((e["entry_kind"], e["gift_delta_seconds"], e["paid_delta_seconds"]) for e in entries) == [
        ("deduction", 0, -60), ("usage", -5, -15),
    ]
    with pytest.raises(AccountError, match="balance_exhausted"):
        await store.interview(login["token"], scene["interview_session_id"], require_open=True)
    with pytest.raises(AccountError, match="gift_request_conflict"):
        await store.grant_minutes(user_id, **{k: v for k, v in args.items() if k != "operation"})


async def test_concurrent_deductions_cannot_both_withdraw_same_seconds(store, interview_api, admin_client):
    client, advance, other_store = interview_api
    store.clock = other_store.clock
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await fund(store, login, gift=90, paid=0)
    scene = await store.start_interview(login["token"], uuid4())
    advance(10)

    async def withdraw(account_store):
        try:
            return await account_store.adjust_minutes(user_id, operation="deduct", admin_id=admin_id,
                                                      request_id=uuid4(), minutes=1, reason="收回一分钟")
        except AccountError as error:
            return error.code

    async with asyncio.TaskGroup() as tasks:
        async with store.pool.connection() as blocker:
            await blocker.execute("SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE", (user_id,))
            first = tasks.create_task(withdraw(store))
            second = tasks.create_task(withdraw(other_store))
            await wait_for_two_commands_locked_by(blocker)
    outcomes = (first.result(), second.result())
    assert outcomes.count("insufficient_available_seconds") == 1
    assert len([item for item in outcomes if isinstance(item, dict)]) == 1
    assert await store.balance(login["token"]) == {"gift_seconds": 30, "paid_seconds": 0}
    assert len(await store.ledger(login["token"], 0)) == 1
    assert (await store.interview(login["token"], scene["interview_session_id"]))["reserved_seconds"] == 30
    advance(19)
    await store.interview(login["token"], scene["interview_session_id"], heartbeat_seq=1)
    advance(5)
    closed = await store.interview(login["token"], scene["interview_session_id"], heartbeat_seq=2)
    assert closed["ended_at"] == scene["started_at"] + timedelta(seconds=30)
    assert closed["end_reason"] == "balance_exhausted" and closed["charged_seconds"] == 30


async def test_cross_user_request_conflict_rolls_back_deduction_and_settlement(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    accounts = []
    for _ in range(2):
        _, login = await register_student(client)
        await fund(store, login, gift=80, paid=0)
        scene = await store.start_interview(login["token"], uuid4())
        accounts.append((login, scene))
    advance(20)
    args = {"operation": "deduct", "admin_id": admin_id, "request_id": uuid4(), "minutes": 1, "reason": "收回余量"}

    async def adjust(login):
        try:
            return await store.adjust_minutes(UUID(login["user_id"]), **args)
        except AccountError as error:
            return error.code

    async with asyncio.TaskGroup() as tasks:
        async with store.pool.connection() as db:
            # Both users reach the audit insert after their tentative balance and session updates.
            await db.execute("LOCK TABLE interviewmate.admin_audit_log IN SHARE MODE")
            commands = [tasks.create_task(adjust(login)) for login, _ in accounts]
            await wait_for_two_commands_locked_by(db)
    assert sum(cmd.result() == "gift_request_conflict" for cmd in commands) == 1
    for (login, scene), cmd in zip(accounts, commands):
        committed = isinstance(cmd.result(), dict)
        saved = await store.interview(login["token"], scene["interview_session_id"])
        assert (saved["ended_at"] is not None) == committed
        assert saved["reserved_seconds"] == (20 if committed else 80)
        assert len(await store.ledger(login["token"], 0)) == (2 if committed else 0)
        assert (await store.balance(login["token"]))["gift_seconds"] == (0 if committed else 80)


async def test_deduction_after_disconnect_uses_last_heartbeat_and_keeps_old_scene_closed(interview_api, admin_client):
    client, advance, store = interview_api
    _, admin_id = admin_client
    _, login = await register_student(client)
    user_id = UUID(login["user_id"])
    await fund(store, login, gift=70, paid=0)
    scene = await store.start_interview(login["token"], uuid4())
    advance(10)
    last = await store.interview(login["token"], scene["interview_session_id"], heartbeat_seq=1)
    advance(35)
    args = {"admin_id": admin_id, "request_id": uuid4(), "reason": "收回面试余量", "operation": "deduct"}
    with pytest.raises(AccountError, match="insufficient_available_seconds"):
        await store.adjust_minutes(user_id, **args, minutes=2)
    async with store.pool.connection() as db:
        persisted = await fetch_one(db, """
            SELECT ended_at, end_reason, charged_seconds FROM interviewmate.interview_sessions
            WHERE interview_session_id = %s
        """, (scene["interview_session_id"],))
    assert persisted == {"ended_at": last["last_seen_at"], "end_reason": "disconnected", "charged_seconds": 10}
    await store.adjust_minutes(user_id, **args, minutes=1)
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=1, reason="下一场")
    closed = await store.interview(login["token"], scene["interview_session_id"])
    assert closed["ended_at"] == last["last_seen_at"] and closed["authorized_until"] == scene["authorized_until"]
    new = await store.start_interview(login["token"], uuid4())
    assert new["interview_session_id"] != scene["interview_session_id"] and new["reserved_seconds"] == 60


async def test_admin_deduction_permissions_request_conflicts_and_db_constraints(interview_api, admin_client):
    student, _, store = interview_api
    browser, admin_id = admin_client
    _, login = await register_student(student)
    user_id = UUID(login["user_id"])
    await store.grant_minutes(user_id, admin_id=admin_id, request_id=uuid4(), minutes=2, reason="已授课程额度")
    url = f"/admin/accounts/user/{user_id}/gift/"
    page = await browser.get(url)
    assert page.status_code == 200 and "扣减分钟" in page.text
    request_id = hidden_field(page, "request_id")
    form = {"request_id": request_id, "operation": "deduct", "minutes": 1, "reason": "退课",
            "csrfmiddlewaretoken": hidden_field(page, "csrfmiddlewaretoken")}
    with pytest.raises(AccountError, match="admin_required"):
        await store.adjust_minutes(user_id, operation="deduct", admin_id=user_id,
                                   request_id=uuid4(), minutes=1, reason="退课")
    assert (await student.post(url, data=form)).status_code in (302, 403)
    assert (await browser.post(url, data={**form, "csrfmiddlewaretoken": ""})).status_code == 403
    for invalid in ({"reason": " "}, {"operation": "unknown"}, {"minutes": 0}):
        rejected = await browser.post(url, data={**form, **invalid})
        assert rejected.status_code == 200 and "扣减成功" not in rejected.text
    assert (await browser.post(url, data={**form, "minutes": 3})).status_code == 409

    first = await browser.post(url, data=form)
    second = await browser.post(url, data=form)
    assert first.status_code == second.status_code == 200 and "扣减成功" in first.text and "扣减成功" in second.text
    for conflicting in ({"operation": "gift"}, {"reason": "改用其他原因"}, {"minutes": 2}):
        assert (await browser.post(url, data={**form, **conflicting})).status_code == 409
    assert await store.balance(login["token"]) == {"gift_seconds": 60, "paid_seconds": 0}
    async with store.pool.connection() as db:
        receipt = await fetch_one(db, """
            SELECT entry_id FROM interviewmate.minute_ledger WHERE admin_action_id = %s AND entry_kind = 'deduction'
        """, (request_id,))
        assert str(receipt["entry_id"]) in first.text and str(receipt["entry_id"]) in second.text
        with pytest.raises(CheckViolation) as invalid_ledger:
            async with db.transaction():
                await db.execute("""
                    UPDATE interviewmate.minute_ledger SET paid_delta_seconds = 1 WHERE admin_action_id = %s
                """, (request_id,))
        assert invalid_ledger.value.diag.constraint_name == "minute_ledger_changes"
        with pytest.raises(CheckViolation) as missing_reason:
            async with db.transaction():
                await db.execute("""
                    UPDATE interviewmate.admin_audit_log SET reason = ' ' WHERE admin_action_id = %s
                """, (request_id,))
        assert missing_reason.value.diag.constraint_name == "admin_audit_log_deduction_reason_check"
