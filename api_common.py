"""Authentication and correlation IDs shared by the two API processes."""

import asyncio
import hashlib
import hmac
import logging
import os
from time import monotonic
from typing import Annotated
from uuid import UUID

import anyio
from fastapi import HTTPException
from pydantic import Field
from starlette.requests import HTTPConnection

from users import UserRegistry

TraceId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]
logger = logging.getLogger(__name__)
MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
INTERVIEW_RECHECK_SECONDS = 5.0


class ClientGone(Exception):
    """The caller disconnected before the transcription finished."""


class InterviewAuthorization:
    """Refresh active grants periodically and at the last known quota deadline."""

    def __init__(self, request, authorize):
        self.request = request
        self.authorize = authorize
        self.body_started = False
        self.next_check = self._next_check()

    def _next_check(self):
        periodic = asyncio.get_running_loop().time() + INTERVIEW_RECHECK_SECONDS
        deadline = self.request.state.interview_deadline
        if deadline is not None and not self.body_started:
            return min(periodic, deadline)
        return periodic

    async def refresh(self, *, first_body=False):
        try:
            await self.authorize(self.request)
        except HTTPException as error:
            # A delivered answer may finish after quota exhaustion. A revoked
            # login, disabled account, or manually ended interview still stops it.
            if not (self.body_started and isinstance(error.detail, dict)
                    and error.detail.get("code") == "balance_exhausted"):
                raise
        if first_body:
            self.body_started = True
        self.next_check = self._next_check()

    async def wait(self, operation):
        # Keep the same queued job/upstream read alive across deadline extensions.
        pending = asyncio.ensure_future(operation)
        loop = asyncio.get_running_loop()
        try:
            while True:
                ready, _ = await asyncio.wait((pending,), timeout=max(0, self.next_check - loop.time()))
                if loop.time() >= self.next_check:
                    await self.refresh()
                if ready:
                    return pending.result()
        finally:
            if not pending.done():
                pending.cancel()
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(pending, return_exceptions=True)
            elif not pending.cancelled():
                pending.exception()  # A simultaneous authorization denial takes precedence.


async def while_connected(operation, receive, disconnect_type):
    async def wait_for_disconnect():
        while (await receive())["type"] != disconnect_type:
            pass

    submitted = asyncio.create_task(operation)
    disconnected = asyncio.create_task(wait_for_disconnect())
    try:
        finished, _ = await asyncio.wait((submitted, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if submitted in finished:
            return submitted.result()
        raise ClientGone()
    finally:
        submitted.cancel()
        disconnected.cancel()
        await asyncio.gather(submitted, disconnected, return_exceptions=True)


def configure_auth(application):
    application.state.token = os.environ.get("ASR_API_KEY", "")
    if not application.state.token and not os.environ.get("IM_ACCOUNTS_DATABASE_URL"):
        raise RuntimeError("ASR_API_KEY must not be empty")
    application.state.registry = UserRegistry(os.environ.get("ASR_USERS_FILE"))


async def configure_account_auth(application, resources):
    database_url = os.environ.get("IM_ACCOUNTS_DATABASE_URL")
    if database_url:
        from accounts.archive_capture import configure_archive_capture
        from accounts.store import open_store

        application.state.accounts = await resources.enter_async_context(open_store(database_url))
        resources.callback(delattr, application.state, "accounts")
        await configure_archive_capture(application, resources)


async def account_identity(connection, token, require_interview):
    if not hasattr(connection.app.state, "accounts") or connection.scope["type"] != "http":
        raise HTTPException(401, "Invalid API key")

    from accounts.store import AccountError

    store = connection.app.state.accounts
    try:
        if not require_interview:
            return str(await store.authorize_login(token))
        raw_id = connection.headers.get("X-Interview-Session-Id", "")
        try:
            interview_id = UUID(raw_id)
        except ValueError as error:
            raise HTTPException(422, {"code": "interview_session_required", "message": "请提供本场面试 ID"}) from error
        grant = await store.authorize_interview(token, interview_id)
        connection.state.interview_session_id = str(interview_id)
        remaining = grant["remaining_seconds"]
        connection.state.interview_deadline = (
            asyncio.get_running_loop().time() + remaining - (monotonic() - grant["measured_at"])
            if remaining is not None else None
        )
        return str(grant["user_id"])
    except AccountError as error:
        raise HTTPException(error.status, {"code": error.code}) from error


async def authenticate_interview(connection: HTTPConnection) -> str:
    authorization = connection.headers.get("authorization", "")
    if authorization.startswith("Bearer ims_"):
        return await account_identity(connection, authorization[7:], require_interview=True)
    return await authenticate(connection)


async def authenticate(connection: HTTPConnection) -> str:
    authorization = connection.headers.get("authorization")
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Invalid API key")
    if authorization.startswith("Bearer ims_"):
        return await account_identity(connection, authorization[7:], require_interview=False)

    state = connection.app.state
    if hasattr(state, "accounts"):
        raise HTTPException(401, {"code": "invalid_session"})
    digest = hashlib.sha256(authorization[7:].encode()).hexdigest()
    if hmac.compare_digest(digest, hashlib.sha256(state.token.encode()).hexdigest()):
        return "legacy"
    try:
        state.registry.refresh()
    except (OSError, ValueError):
        logger.exception("User registry cannot be loaded")
        raise HTTPException(503, {"code": "user_registry_unavailable", "message": "用户凭据配置暂不可用"})
    user_id = state.registry.keys.get(digest)
    if user_id is None:
        raise HTTPException(401, "Invalid API key")
    return user_id
