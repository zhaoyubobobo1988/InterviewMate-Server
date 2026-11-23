"""Authentication and correlation IDs shared by the two API processes."""

import asyncio
import hashlib
import hmac
import logging
import os
from typing import Annotated

from fastapi import HTTPException
from pydantic import Field
from starlette.requests import HTTPConnection

from users import UserRegistry

TraceId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]
logger = logging.getLogger(__name__)
MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class ClientGone(Exception):
    """The caller disconnected before the transcription finished."""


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
    application.state.token = os.environ["ASR_API_KEY"]
    if not application.state.token:
        raise RuntimeError("ASR_API_KEY must not be empty")
    application.state.registry = UserRegistry(os.environ.get("ASR_USERS_FILE"))


async def authenticate(connection: HTTPConnection) -> str:
    authorization = connection.headers.get("authorization")
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Invalid API key")

    state = connection.app.state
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
