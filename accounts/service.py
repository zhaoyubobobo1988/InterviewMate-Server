"""Account self-service API. Session issuance is internal until OAuth/SMS is wired."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

import anyio
from fastapi import Depends, FastAPI, Request, Response, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from .store import AccountError, AccountStore, open_store


bearer = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)


class StartInterview(BaseModel):
    start_request_id: UUID


class Heartbeat(BaseModel):
    sequence: Annotated[int, Field(ge=1, le=2**63 - 1)]


async def sweep_disconnected(store):
    while True:
        await asyncio.sleep(1)
        try:
            await store.sweep_interviews()
        except (OperationalError, PoolTimeout):
            logger.exception("Could not settle disconnected interviews")


async def require_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)]):
    if credentials is None:
        raise AccountError("invalid_session", 401)
    return credentials.credentials


async def account_store(request: Request):
    return request.app.state.accounts


SessionToken = Annotated[str, Depends(require_token)]
Store = Annotated[AccountStore, Depends(account_store)]


def create_app(database_url=None, *, clock=None):
    @asynccontextmanager
    async def lifespan(application):
        async with open_store(database_url or os.environ["IM_ACCOUNTS_DATABASE_URL"], clock=clock) as store:
            application.state.accounts = store
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(sweep_disconnected, store)
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()

    application = FastAPI(title="InterviewMate Accounts", lifespan=lifespan)

    @application.exception_handler(AccountError)
    async def handle_account_error(_request, error):
        headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
        return JSONResponse({"detail": {"code": error.code}}, status_code=error.status, headers=headers)

    @application.get("/v1/account/me")
    async def profile(token: SessionToken, store: Store, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return await store.profile(token)

    @application.get("/v1/account/devices")
    async def devices(token: SessionToken, store: Store, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"devices": await store.devices(token)}

    @application.delete("/v1/account/devices/{device_binding_id}", status_code=204)
    async def unbind_device(device_binding_id: UUID, token: SessionToken, store: Store):
        await store.unbind_own_device(token, device_binding_id)

    @application.post("/v1/account/logout", status_code=204)
    async def logout(token: SessionToken, store: Store):
        await store.logout(token)

    @application.get("/v1/account/balance")
    async def balance(token: SessionToken, store: Store, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return await store.balance(token)

    @application.get("/v1/account/ledger")
    async def ledger(token: SessionToken, store: Store, response: Response, offset: int = 0):
        if offset < 0:
            raise AccountError("invalid_offset", 422)
        response.headers["Cache-Control"] = "no-store"
        return {"entries": await store.ledger(token, offset)}

    @application.post("/v1/interviews/start")
    async def start_interview(payload: StartInterview, token: SessionToken, store: Store):
        return await store.start_interview(token, payload.start_request_id)

    @application.get("/v1/interviews/{interview_id}")
    async def interview(interview_id: UUID, token: SessionToken, store: Store, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return await store.interview(token, interview_id)

    @application.post("/v1/interviews/{interview_id}/heartbeat")
    async def heartbeat(interview_id: UUID, payload: Heartbeat, token: SessionToken, store: Store):
        return await store.interview(token, interview_id, heartbeat_seq=payload.sequence)

    @application.post("/v1/interviews/{interview_id}/end")
    async def end_interview(interview_id: UUID, token: SessionToken, store: Store):
        return await store.interview(token, interview_id, end=True)

    return application
