"""Desktop JSON endpoints using the existing bearer sessions and transactions."""

import logging
import os
from functools import wraps
from typing import Annotated
from uuid import UUID

from asgiref.sync import sync_to_async
from django.contrib.auth import authenticate
from django.core.exceptions import ValidationError as DjangoValidationError
from django.db import IntegrityError
from django.http import HttpResponse, HttpResponseNotAllowed, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import User
from .store import AccountError
from phase4_metrics import inc


logger = logging.getLogger(__name__)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Registration(Payload):
    username: Annotated[str, Field(min_length=1, max_length=150)]
    password: Annotated[str, Field(min_length=1, max_length=1024)]


class Login(Registration):
    device_credential: Annotated[str, Field(min_length=43, max_length=43)]
    device_name: Annotated[str, Field(min_length=1, max_length=128)]


class PasswordChange(Payload):
    old_password: Annotated[str, Field(min_length=1, max_length=1024)]
    new_password: str
    confirm_password: str


class StartInterview(Payload):
    start_request_id: UUID


class Heartbeat(Payload):
    sequence: Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]


def payload(request, schema):
    if request.content_type != "application/json":
        raise AccountError("json_required", 415)
    try:
        return schema.model_validate_json(request.body)
    except ValidationError as error:
        raise AccountError("invalid_payload", 422) from error


def token(request):
    scheme, _, credential = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not credential:
        raise AccountError("invalid_session", 401)
    return credential


def api(*methods):
    def decorate(view):
        # These endpoints authenticate with an explicit bearer header. Admin
        # uses its separate session cookie and Django's CSRF middleware.
        @csrf_exempt
        @wraps(view)
        async def endpoint(request, *args, **kwargs):
            if request.method not in methods:
                return HttpResponseNotAllowed(methods)
            store = request.scope["app"].state.accounts
            try:
                response = await view(request, store, *args, **kwargs)
            except AccountError as error:
                if error.code in {"balance_exhausted", "insufficient_available_seconds", "interview_ended"}:
                    inc("business_settlement_rejected_total",
                        {"operation": view.__name__, "reason": error.code})
                detail = {"code": error.code}
                if error.message:
                    detail["message"] = error.message
                detail.update(error.extra)
                response = JsonResponse({"detail": detail}, status=error.status)
                if error.status == 401:
                    response.headers["WWW-Authenticate"] = "Bearer"
            except Exception:
                inc("business_system_failure_total", {"operation": view.__name__})
                logger.exception("Unhandled API error on %s %s", request.method, request.path)
                raise
            response.headers["Cache-Control"] = "no-store"
            # Helps operators prove which of the four API workers served a
            # request without caching any business state.
            response.headers["X-Worker-Pid"] = str(os.getpid())
            return response

        return endpoint
    return decorate


@api("POST")
async def register(request, store):
    details = payload(request, Registration)
    try:
        user = await sync_to_async(User.objects.create_user)(details.username, details.password)
    except DjangoValidationError as error:
        return JsonResponse(
            {"detail": {"code": "invalid_registration", "messages": error.messages}}, status=422,
        )
    except IntegrityError as error:
        if getattr(getattr(error.__cause__, "diag", None), "constraint_name", None) == "users_username_key":
            raise AccountError("username_taken", 409) from error
        raise
    return JsonResponse({
        "user_id": user.pk, "username": user.username, "status": user.status, "gift_seconds": 0, "paid_seconds": 0,
    }, status=201)


@api("POST")
async def login(request, store):
    details = payload(request, Login)
    username = User.normalize_username(details.username.strip())
    user = await sync_to_async(authenticate)(request, username=username, password=details.password)
    if user is None:
        raise AccountError("invalid_credentials", 401)
    return JsonResponse(await store.sign_in_user(
        user.pk, verified_password_hash=user.password,
        device_credential=details.device_credential, device_name=details.device_name,
    ))


@api("POST")
async def change_password(request, store):
    details = payload(request, PasswordChange)
    try:
        await store.change_password(token(request), **details.model_dump())
    except DjangoValidationError as error:
        return JsonResponse({"detail": {"code": "invalid_new_password", "messages": error.messages}}, status=422)
    return HttpResponse(status=204)


@api("GET")
async def profile(request, store):
    return JsonResponse(await store.profile(token(request)))


@api("GET")
async def devices(request, store):
    return JsonResponse({"devices": await store.devices(token(request))})


@api("DELETE")
async def unbind_device(request, store, device_binding_id):
    await store.unbind_own_device(token(request), device_binding_id)
    return HttpResponse(status=204)


@api("POST")
async def logout(request, store):
    await store.logout(token(request))
    return HttpResponse(status=204)


@api("GET")
async def balance(request, store):
    return JsonResponse(await store.balance(token(request)))


@api("GET")
async def ledger(request, store):
    try:
        offset = int(request.GET.get("offset", "0"))
    except ValueError as error:
        raise AccountError("invalid_offset", 422) from error
    if not 0 <= offset <= 2**63 - 1:
        raise AccountError("invalid_offset", 422)
    return JsonResponse({"entries": await store.ledger(token(request), offset)})


@api("POST")
async def start_interview(request, store):
    start = payload(request, StartInterview)
    return JsonResponse(await store.start_interview(token(request), start.start_request_id))


@api("GET")
async def interview(request, store, interview_id):
    return JsonResponse(await store.interview(token(request), interview_id))


@api("POST")
async def heartbeat(request, store, interview_id):
    body = payload(request, Heartbeat)
    return JsonResponse(await store.interview(token(request), interview_id, heartbeat_seq=body.sequence))


@api("POST")
async def end_interview(request, store, interview_id):
    return JsonResponse(await store.interview(token(request), interview_id, end=True))
