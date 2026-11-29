"""Transactional account, device and session operations."""

import hashlib
import re
import secrets
from contextlib import asynccontextmanager
from datetime import timedelta
from time import monotonic
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from .db import fetch_all, fetch_one
from .interviews import OFFLINE_GRACE, active_interview, expire_interview, interview_view, settle_interview


PHONE = re.compile(r"\+[1-9][0-9]{1,14}")
DEVICE_CREDENTIAL = re.compile(r"[A-Za-z0-9_-]{43}")
SESSION_TOKEN = re.compile(r"ims_[A-Za-z0-9_-]{43}")
SESSION_LIFETIME = timedelta(hours=12)


class AccountError(Exception):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.code = code
        self.status = status


def digest(credential: str) -> bytes:
    return hashlib.sha256(credential.encode("utf-8")).digest()


def validated_device_name(credential, name):
    if not DEVICE_CREDENTIAL.fullmatch(credential):
        raise AccountError("invalid_device_credential", 422)
    name = name.strip()
    if not 1 <= len(name) <= 128 or "\x00" in name:
        raise AccountError("invalid_device_name", 422)
    return name


async def session_for(db, token: str, *, lock_user=False):
    if not SESSION_TOKEN.fullmatch(token):
        raise AccountError("invalid_session", 401)
    token_hash = digest(token)
    if lock_user:
        # Serialize writes with login, device unlink and admin commands, then
        # read session validity in a fresh statement after acquiring the lock.
        await fetch_one(db, """
            SELECT u.user_id FROM interviewmate.users u
            JOIN interviewmate.login_sessions s USING (user_id)
            WHERE s.token_hash = %s
            FOR UPDATE OF u
        """, (token_hash,))
    session = await fetch_one(db, """
        SELECT s.login_session_id, s.user_id, s.device_binding_id, s.expires_at,
               u.username, u.nickname, u.created_at
        FROM interviewmate.login_sessions s
        JOIN interviewmate.users u USING (user_id)
        JOIN interviewmate.user_devices d USING (user_id, device_binding_id)
        WHERE s.token_hash = %s AND s.revoked_at IS NULL
          AND s.expires_at > statement_timestamp()
          AND u.status = 'active' AND d.unbound_at IS NULL
    """, (token_hash,))
    if session is None:
        raise AccountError("invalid_session", 401)
    return session


async def revoke_sessions(db, user_id, device_binding_id=None):
    if device_binding_id is None:
        await db.execute("""
            UPDATE interviewmate.login_sessions SET revoked_at = statement_timestamp()
            WHERE user_id = %s AND revoked_at IS NULL
        """, (user_id,))
    else:
        await db.execute("""
            UPDATE interviewmate.login_sessions SET revoked_at = statement_timestamp()
            WHERE user_id = %s AND device_binding_id = %s AND revoked_at IS NULL
        """, (user_id, device_binding_id))


async def unbind_device(db, user_id, device_binding_id):
    binding = await fetch_one(db, """
        UPDATE interviewmate.user_devices SET unbound_at = statement_timestamp()
        WHERE user_id = %s AND device_binding_id = %s AND unbound_at IS NULL
        RETURNING slot_no
    """, (user_id, device_binding_id))
    if binding is None:
        raise AccountError("device_not_found", 404)
    await revoke_sessions(db, user_id, device_binding_id)
    return binding["slot_no"]


class AccountStore:
    def __init__(self, pool, clock=None):
        self.pool = pool
        self.clock = clock

    async def now(self, db):
        if self.clock is not None:
            return self.clock()
        return (await fetch_one(db, "SELECT clock_timestamp() AS now"))["now"]

    async def sign_in_verified(self, *, open_id, nickname, device_credential, device_name, verified_phone=None):
        """Issue a login after the caller has verified WeChat and, for signup, SMS."""
        device_name = validated_device_name(device_credential, device_name)
        if verified_phone is not None and not PHONE.fullmatch(verified_phone):
            raise AccountError("invalid_phone", 422)

        async with self.pool.connection() as db:
            if verified_phone is not None:
                await db.execute("""
                    INSERT INTO interviewmate.users (user_id, phone_e164, wechat_open_id, nickname)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (uuid4(), verified_phone, open_id, nickname))

            account = await fetch_one(db, """
                SELECT user_id, nickname, phone_e164, status
                FROM interviewmate.users WHERE wechat_open_id = %s FOR UPDATE
            """, (open_id,))
            if account is None:
                if verified_phone is None:
                    raise AccountError("phone_verification_required", 409)
                raise AccountError("phone_already_bound", 409)
            if account["status"] != "active":
                raise AccountError("account_disabled", 403)
            if verified_phone is not None and verified_phone != account["phone_e164"]:
                raise AccountError("wechat_already_bound", 409)

            return await self._issue_session(db, account, digest(device_credential), device_name)

    async def sign_in_user(self, user_id, *, device_credential, device_name):
        """Issue a desktop session after Django has authenticated the password."""
        device_name = validated_device_name(device_credential, device_name)
        async with self.pool.connection() as db:
            account = await fetch_one(db, """
                SELECT user_id, nickname, status
                FROM interviewmate.users WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            if account is None or account["status"] != "active":
                raise AccountError("invalid_credentials", 401)
            return await self._issue_session(db, account, digest(device_credential), device_name)

    async def _issue_session(self, db, account, device_hash, device_name):
        user_id = account["user_id"]
        now = await self.now(db)
        interview = await active_interview(db, user_id)
        interview = await expire_interview(db, interview, now)
        if interview is not None and interview["ended_at"] is None:
            raise AccountError("interview_in_progress", 409)
        devices = await fetch_all(db, """
            SELECT device_credential_hash, slot_no
            FROM interviewmate.user_devices WHERE user_id = %s AND unbound_at IS NULL
        """, (user_id,))
        slots = {row["device_credential_hash"]: row["slot_no"] for row in devices}
        slot = slots.get(device_hash)
        if slot is None:
            slot = next((number for number in (1, 2, 3) if number not in slots.values()), None)
            if slot is None:
                raise AccountError("device_limit_reached", 409)

        binding = await fetch_one(db, """
            INSERT INTO interviewmate.user_devices AS d
                (device_binding_id, user_id, device_credential_hash, device_name, slot_no)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (user_id, device_credential_hash) DO UPDATE SET
                device_name = EXCLUDED.device_name,
                slot_no = EXCLUDED.slot_no,
                bound_at = CASE WHEN d.unbound_at IS NULL THEN d.bound_at ELSE statement_timestamp() END,
                last_login_at = statement_timestamp(),
                unbound_at = NULL
            RETURNING device_binding_id
        """, (uuid4(), user_id, device_hash, device_name, slot))
        binding_id = binding["device_binding_id"]
        await revoke_sessions(db, user_id)
        await db.execute("""
            INSERT INTO interviewmate.minute_balances (user_id) VALUES (%s)
            ON CONFLICT (user_id) DO NOTHING
        """, (user_id,))
        token = "ims_" + secrets.token_urlsafe(32)
        issued = await fetch_one(db, """
            INSERT INTO interviewmate.login_sessions
                (login_session_id, user_id, device_binding_id, token_hash, expires_at)
            VALUES (%s, %s, %s, %s, statement_timestamp() + %s)
            RETURNING login_session_id, issued_at, expires_at
        """, (uuid4(), user_id, binding_id, digest(token), SESSION_LIFETIME))
        await db.execute("UPDATE interviewmate.users SET last_login = %s WHERE user_id = %s", (
            issued.pop("issued_at"), user_id,
        ))
        return {
            **issued, "token": token, "user_id": user_id,
            "nickname": account["nickname"], "device_binding_id": binding_id,
        }

    async def profile(self, token):
        async with self.pool.connection() as db:
            return await session_for(db, token)

    async def devices(self, token):
        async with self.pool.connection() as db:
            session = await session_for(db, token)
            return await fetch_all(db, """
                SELECT device_binding_id, device_name, slot_no, bound_at, last_login_at,
                       device_binding_id = %s AS current_device
                FROM interviewmate.user_devices
                WHERE user_id = %s AND unbound_at IS NULL ORDER BY slot_no
            """, (session["device_binding_id"], session["user_id"]))

    async def unbind_own_device(self, token, device_binding_id):
        async with self.pool.connection() as db:
            session = await session_for(db, token, lock_user=True)
            interview = await active_interview(db, session["user_id"])
            if interview is not None and interview["device_binding_id"] == device_binding_id:
                await settle_interview(db, interview, interview["last_seen_at"], "revoked")
            await unbind_device(db, session["user_id"], device_binding_id)

    async def logout(self, token):
        async with self.pool.connection() as db:
            session = await session_for(db, token, lock_user=True)
            now = await self.now(db)
            interview = await active_interview(db, session["user_id"])
            interview = await expire_interview(db, interview, now)
            if interview is not None and interview["ended_at"] is None:
                await settle_interview(db, interview, now, "revoked")
            await db.execute("""
                UPDATE interviewmate.login_sessions SET revoked_at = statement_timestamp()
                WHERE login_session_id = %s
            """, (session["login_session_id"],))

    async def start_interview(self, token, start_request_id):
        async with self.pool.connection() as db:
            login = await session_for(db, token, lock_user=True)
            now = await self.now(db)
            existing = await fetch_one(db, """
                SELECT * FROM interviewmate.interview_sessions
                WHERE login_session_id = %s AND start_request_id = %s
            """, (login["login_session_id"], start_request_id))
            if existing is not None:
                return interview_view(await expire_interview(db, existing, now), now)

            user_id = login["user_id"]
            active = await active_interview(db, user_id)
            active = await expire_interview(db, active, now)
            if active is not None and active["ended_at"] is None:
                raise AccountError("interview_in_progress", 409)
            balance = await fetch_one(db, """
                SELECT paid_seconds + gift_seconds AS seconds
                FROM interviewmate.minute_balances WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            budget = balance["seconds"] if balance is not None else 0
            if budget == 0:
                # Preserve any expired scene's settlement when the new one cannot start.
                await db.commit()
                raise AccountError("balance_exhausted", 409)
            deadline = now + timedelta(seconds=budget)
            interview = await fetch_one(db, """
                INSERT INTO interviewmate.interview_sessions
                    (interview_session_id, user_id, device_binding_id, login_session_id,
                     start_request_id, billing_mode, started_at, last_seen_at,
                     authorized_until, reserved_seconds)
                VALUES (%s, %s, %s, %s, %s, 'minutes', %s, %s, %s, %s)
                RETURNING *
            """, (uuid4(), user_id, login["device_binding_id"], login["login_session_id"],
                  start_request_id, now, now, deadline, budget))
            return interview_view(interview, now)

    async def interview(self, token, interview_id, *, heartbeat_seq=None, end=False, require_open=False):
        async with self.pool.connection() as db:
            login = await session_for(db, token, lock_user=True)
            now = await self.now(db)
            measured_at = monotonic()
            interview = await fetch_one(db, """
                SELECT * FROM interviewmate.interview_sessions
                WHERE interview_session_id = %s AND login_session_id = %s
            """, (interview_id, login["login_session_id"]))
            if interview is None:
                raise AccountError("interview_not_found", 404)
            interview = await expire_interview(db, interview, now)
            if interview["ended_at"] is None:
                if end:
                    interview = await settle_interview(db, interview, now, "normal")
                elif heartbeat_seq is not None and heartbeat_seq > interview["last_heartbeat_seq"]:
                    deadline = interview["authorized_until"]
                    if deadline is not None and now >= deadline:
                        interview = await settle_interview(db, interview, deadline, "balance_exhausted")
                    else:
                        interview = await fetch_one(db, """
                            UPDATE interviewmate.interview_sessions
                            SET last_heartbeat_seq = %s, last_seen_at = GREATEST(last_seen_at, %s)
                            WHERE interview_session_id = %s RETURNING *
                        """, (heartbeat_seq, now, interview_id))
            view = interview_view(interview, now)
        if require_open:
            deadline = interview["authorized_until"]
            if interview["end_reason"] == "balance_exhausted" or (
                interview["ended_at"] is None and deadline is not None and now >= deadline
            ):
                raise AccountError("balance_exhausted", 409)
            if interview["ended_at"] is not None:
                raise AccountError("interview_ended", 409)
            return {"user_id": login["user_id"], "measured_at": measured_at,
                    "remaining_seconds": (deadline - now).total_seconds() if deadline is not None else None}
        return view

    async def sweep_interviews(self):
        async with self.pool.connection() as db:
            now = await self.now(db)
            due = await fetch_all(db, """
                SELECT s.user_id FROM interviewmate.interview_sessions s
                JOIN interviewmate.users u USING (user_id)
                WHERE s.ended_at IS NULL AND s.last_seen_at <= %s
                ORDER BY s.last_seen_at LIMIT 100 FOR UPDATE OF u SKIP LOCKED
            """, (now - OFFLINE_GRACE,))
            for row in due:
                interview = await active_interview(db, row["user_id"])
                await expire_interview(db, interview, now)

    async def balance(self, token):
        async with self.pool.connection() as db:
            login = await session_for(db, token)
            return await fetch_one(db, """
                SELECT coalesce(b.gift_seconds, 0) AS gift_seconds, coalesce(b.paid_seconds, 0) AS paid_seconds
                FROM interviewmate.users u LEFT JOIN interviewmate.minute_balances b USING (user_id)
                WHERE u.user_id = %s
            """, (login["user_id"],))

    async def ledger(self, token, offset):
        async with self.pool.connection() as db:
            login = await session_for(db, token)
            return await fetch_all(db, """
                SELECT entry_id, entry_kind, gift_delta_seconds, paid_delta_seconds,
                       admin_action_id, interview_session_id, charged_through_seconds, created_at
                FROM interviewmate.minute_ledger WHERE user_id = %s
                ORDER BY created_at DESC, entry_id DESC LIMIT 50 OFFSET %s
            """, (login["user_id"], offset))

    async def list_users(self, *, user_id=None, phone=None, status=None, offset=0):
        async with self.pool.connection() as db:
            return await fetch_all(db, """
                SELECT u.user_id, u.nickname, '***' || right(u.phone_e164, 4) AS masked_phone,
                       u.status, u.created_at,
                       count(d.device_binding_id) FILTER (WHERE d.unbound_at IS NULL) AS active_devices,
                       max(d.last_login_at) AS last_login_at
                FROM interviewmate.users u
                LEFT JOIN interviewmate.user_devices d USING (user_id)
                WHERE (%(user_id)s::uuid IS NULL OR u.user_id = %(user_id)s)
                  AND (%(phone)s::text IS NULL OR u.phone_e164 = %(phone)s)
                  AND (%(status)s::text IS NULL OR u.status = %(status)s)
                GROUP BY u.user_id
                ORDER BY u.created_at DESC, u.user_id
                LIMIT 50 OFFSET %(offset)s
            """, {"user_id": user_id, "phone": phone, "status": status, "offset": offset})

    async def grant_minutes(self, user_id, *, admin_id, request_id, minutes, reason):
        seconds = minutes * 60
        actor = str(admin_id)
        async with self.pool.connection() as db:
            operator = await fetch_one(db, """
                SELECT user_id FROM interviewmate.users
                WHERE user_id = %s AND status = 'active' AND is_staff AND is_superuser
            """, (admin_id,))
            if operator is None:
                raise AccountError("admin_required", 403)
            account = await fetch_one(db, """
                SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            if account is None:
                raise AccountError("user_not_found", 404)
            previous = await fetch_one(db, """
                SELECT actor_identifier, target_user_id, action, reason, after_values
                FROM interviewmate.admin_audit_log WHERE admin_action_id = %s
            """, (request_id,))
            if previous is not None:
                receipt = previous["after_values"] or {}
                if (previous["action"], previous["actor_identifier"], previous["target_user_id"], previous["reason"]) != (
                    "gift_minutes", actor, user_id, reason,
                ) or receipt.get("gift_delta_seconds") != seconds:
                    raise AccountError("gift_request_conflict", 409)
                return receipt

            now = await self.now(db)
            interview = await expire_interview(db, await active_interview(db, user_id), now)
            deadline = interview["authorized_until"] if interview and interview["ended_at"] is None else None
            if deadline is not None and now >= deadline:
                await settle_interview(db, interview, deadline, "balance_exhausted")
                deadline = None

            await db.execute("""
                INSERT INTO interviewmate.minute_balances (user_id) VALUES (%s) ON CONFLICT DO NOTHING
            """, (user_id,))
            balance = await fetch_one(db, """
                SELECT gift_seconds, paid_seconds FROM interviewmate.minute_balances
                WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            entry_id = uuid4()
            receipt = {
                **balance, "gift_seconds": balance["gift_seconds"] + seconds,
                "gift_delta_seconds": seconds, "request_id": str(request_id), "entry_id": str(entry_id),
            }
            try:
                # A future open must be able to represent the full authorization deadline.
                now + timedelta(seconds=receipt["gift_seconds"] + receipt["paid_seconds"])
                extended_until = deadline + timedelta(seconds=seconds) if deadline is not None else None
            except OverflowError as error:
                raise AccountError("minute_balance_too_large", 422) from error
            audit = await fetch_one(db, """
                INSERT INTO interviewmate.admin_audit_log
                    (admin_action_id, actor_identifier, target_user_id, action, reason, before_values, after_values)
                VALUES (%s, %s, %s, 'gift_minutes', %s, %s, %s)
                ON CONFLICT (admin_action_id) DO NOTHING RETURNING admin_action_id
            """, (request_id, actor, user_id, reason, Jsonb(balance), Jsonb(receipt)))
            if audit is None:
                raise AccountError("gift_request_conflict", 409)
            await db.execute("""
                UPDATE interviewmate.minute_balances SET gift_seconds = %s, updated_at = clock_timestamp()
                WHERE user_id = %s
            """, (receipt["gift_seconds"], user_id))
            await db.execute("""
                INSERT INTO interviewmate.minute_ledger (entry_id, user_id, entry_kind, gift_delta_seconds, admin_action_id)
                VALUES (%s, %s, 'gift', %s, %s)
            """, (entry_id, user_id, seconds, request_id))
            if extended_until is not None:
                await db.execute("""
                    UPDATE interviewmate.interview_sessions
                    SET authorized_until = %s, reserved_seconds = reserved_seconds + %s
                    WHERE interview_session_id = %s
                """, (extended_until, seconds, interview["interview_session_id"]))
            return receipt

    async def set_status(self, user_id, status, *, actor, reason):
        async with self.pool.connection() as db:
            account = await fetch_one(db, """
                SELECT status FROM interviewmate.users WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            if account is None:
                raise AccountError("user_not_found", 404)
            if account["status"] == status:
                return
            await db.execute("UPDATE interviewmate.users SET status = %s WHERE user_id = %s", (status, user_id))
            if status == "disabled":
                interview = await active_interview(db, user_id)
                if interview is not None:
                    await settle_interview(db, interview, interview["last_seen_at"], "revoked")
                await revoke_sessions(db, user_id)
            action = "account_disable" if status == "disabled" else "account_restore"
            await db.execute("""
                INSERT INTO interviewmate.admin_audit_log
                    (admin_action_id, actor_identifier, target_user_id, action, reason, before_values, after_values)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (uuid4(), actor, user_id, action, reason, Jsonb(account), Jsonb({"status": status})))

    async def admin_unbind_device(self, user_id, device_binding_id, *, actor, reason):
        async with self.pool.connection() as db:
            await fetch_one(db, """
                SELECT user_id FROM interviewmate.users WHERE user_id = %s FOR UPDATE
            """, (user_id,))
            interview = await active_interview(db, user_id)
            if interview is not None and interview["device_binding_id"] == device_binding_id:
                await settle_interview(db, interview, interview["last_seen_at"], "revoked")
            slot = await unbind_device(db, user_id, device_binding_id)
            await db.execute("""
                INSERT INTO interviewmate.admin_audit_log
                    (admin_action_id, actor_identifier, target_user_id, device_binding_id,
                     action, reason, before_values, after_values)
                VALUES (%s, %s, %s, %s, 'device_unbind', %s, %s, %s)
            """, (uuid4(), actor, user_id, device_binding_id, reason,
                  Jsonb({"slot_no": slot, "bound": True}), Jsonb({"bound": False})))


@asynccontextmanager
async def open_store(database_url, *, clock=None):
    async with AsyncConnectionPool(
        database_url, min_size=1, max_size=4, open=False,
        kwargs={"row_factory": dict_row, "connect_timeout": 5},
    ) as pool:
        await pool.wait(timeout=5)
        yield AccountStore(pool, clock)
