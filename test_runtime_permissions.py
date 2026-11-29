"""Run the shipped GRANT script against four disposable PostgreSQL login roles."""

import os
import secrets
import shutil
import subprocess
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from asgiref.sync import sync_to_async
from django.contrib.auth import get_user_model
from django.db import connection, connections
from httpx import ASGITransport, AsyncClient
from psycopg import connect, sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.errors import InsufficientPrivilege

from accounts.archive_cleanup import remove_next_object
from accounts.archive_sink import open_archive_sink
from accounts.db import fetch_one
from accounts.service import create_app
from accounts.store import open_store
from test_accounts import STUDENT_PASSWORD, anyio_backend, auth, database_url, hidden_field, register_student


pytestmark = pytest.mark.anyio


@dataclass(frozen=True)
class Role:
    name: str
    password: str = field(repr=False)

    def dsn(self, database_url):
        return make_conninfo(database_url, user=self.name, password=self.password)


@pytest.fixture(scope="module")
def runtime_roles(database_url):
    psql = shutil.which("psql")
    if not psql:
        pytest.skip("Place psql on PATH to test accounts/runtime_permissions.sql")
    roles = {}
    with connect(database_url, autocommit=True) as owner:
        can_create = owner.execute("SELECT rolsuper OR rolcreaterole FROM pg_roles WHERE rolname = current_user").fetchone()[0]
        if not can_create:
            pytest.skip("Runtime role acceptance needs CREATEROLE on the disposable PostgreSQL cluster")
        try:
            suffix = uuid4().hex[:12]
            for service in ("django", "asr", "answer", "archive"):
                role = Role(f"im_test_{service}_{suffix}", secrets.token_urlsafe(30))
                owner.execute(sql.SQL("CREATE ROLE {} LOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}")
                              .format(sql.Identifier(role.name), sql.Literal(role.password)))
                roles[service] = role
            config = conninfo_to_dict(database_url)
            env = os.environ.copy()
            if "password" in config:
                env["PGPASSWORD"] = config.pop("password")
            command = [psql, "--no-psqlrc", "--no-password", "--dbname", make_conninfo(**config)]
            for service, role in roles.items():
                command.extend(["--set", f"{service}_role={role.name}"])
            subprocess.run([*command, "--file", str(Path(__file__).parent / "accounts/runtime_permissions.sql")],
                           env=env, check=True, stdout=subprocess.DEVNULL)
            yield roles
        finally:
            for role in roles.values():
                # These newly generated roles own no objects. Release their test grants.
                owner.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role.name)))
                owner.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role.name)))


def orm_identity():
    with connection.cursor() as cursor:
        cursor.execute("SELECT current_user")
        return cursor.fetchone()[0]


@pytest.fixture
async def django_runtime(database_url, runtime_roles, monkeypatch):
    role = runtime_roles["django"]
    await sync_to_async(connections.close_all)()
    config = connections.settings["default"]
    monkeypatch.setitem(config, "USER", role.name)
    monkeypatch.setitem(config, "PASSWORD", role.password)
    monkeypatch.delenv("IM_ARCHIVE_S3_BUCKET", raising=False)
    assert await sync_to_async(orm_identity)() == role.name
    application = create_app(role.dsn(database_url))
    try:
        async with application.router.lifespan_context(application):
            yield application
    finally:
        await sync_to_async(connections.close_all)()


async def denied(pool, statement, params):
    with pytest.raises(InsufficientPrivilege):
        async with pool.connection() as db:
            await db.execute(statement, params)


@pytest.fixture
async def operator_admin(django_runtime):
    operator = await sync_to_async(get_user_model().objects.create_superuser)(uuid4().hex, STUDENT_PASSWORD)
    async with AsyncClient(transport=ASGITransport(app=django_runtime), base_url="http://test") as admin:
        login_url = "/admin/login/"
        csrf = hidden_field(await admin.get(login_url), "csrfmiddlewaretoken")
        login = await admin.post(login_url, data={"username": operator.username, "password": STUDENT_PASSWORD,
                                                 "csrfmiddlewaretoken": csrf, "next": "/admin/"})
        assert login.status_code == 302
        yield operator, admin


async def test_django_admin_can_grant_analysis_access(django_runtime, operator_admin):
    operator, admin = operator_admin
    access_url = "/admin/accounts/archiveaccess/add/"
    page = await admin.get(access_url)
    assert page.status_code == 200
    access = await admin.post(access_url, data={
        "csrfmiddlewaretoken": hidden_field(page, "csrfmiddlewaretoken"), "user": str(operator.pk),
        "can_review": "on", "can_erase": "on", "_save": "保存",
    })
    assert access.status_code == 302
    async with django_runtime.state.accounts.pool.connection() as db:
        row = await fetch_one(db, """
            SELECT a.can_review, a.can_erase, l.action_flag FROM interviewmate.analysis_access a
            JOIN interviewmate.django_admin_log l ON l.object_id = a.user_id::text
            JOIN interviewmate.django_content_type t ON t.id = l.content_type_id
            WHERE a.user_id=%s AND t.app_label='accounts' AND t.model='archiveaccess'
        """, (operator.pk,))
        assert row == {"can_review": True, "can_erase": True, "action_flag": 1}


async def test_runtime_roles_authorize_archive_review_and_erase(django_runtime, operator_admin, runtime_roles, database_url, monkeypatch):
    from accounts.archive_models import ArchiveAccess

    store = django_runtime.state.accounts
    operator, admin = operator_admin
    await ArchiveAccess.objects.acreate(user=operator, can_review=True, can_erase=True)
    async with AsyncClient(transport=ASGITransport(app=django_runtime), base_url="http://test") as desktop:
        credentials, login = await register_student(desktop)
        user_id = UUID(login["user_id"])
        change = {"old_password": credentials["password"], "new_password": "A-New-Campus!7",
                  "confirm_password": "A-New-Campus!7"}
        assert (await desktop.post("/v1/account/password/change", headers=auth(login), json=change)).status_code == 204
        assert (await desktop.post("/v1/account/login", json=credentials)).status_code == 401
        await store.grant_minutes(user_id, admin_id=operator.pk, request_id=uuid4(), minutes=1, reason="权限验收")
        session = (await store.start_interview(login["token"], uuid4()))["interview_session_id"]

        for service in ("asr", "answer"):
            async with open_store(runtime_roles[service].dsn(database_url)) as reader:
                assert await reader.authorize_login(login["token"]) == user_id
                assert (await reader.authorize_interview(login["token"], session))["user_id"] == user_id
                await denied(reader.pool, "SELECT password FROM interviewmate.users WHERE user_id = %s", (user_id,))
                await denied(reader.pool, "UPDATE interviewmate.minute_balances SET gift_seconds=0 WHERE user_id=%s", (user_id,))

        monkeypatch.setenv("IM_ARCHIVE_DATABASE_URL", runtime_roles["archive"].dsn(database_url))
        audio = Mock()
        audio.delete_object.return_value = {}
        monkeypatch.setattr("accounts.archive_sink.audio_storage", lambda: (audio, "private-test"))
        event = {"user_id": user_id, "interview_session_id": session, "kind": "asr", "question_id": "q1",
                 "request_id": uuid4().hex, "status": "success", "transcript": "仅限授权人员查看的测试原文"}
        async with open_archive_sink() as writer:
            await writer.write(event, wav=b"isolated wav")
            await writer.write(event, wav=b"duplicate")
            audio.put_object.assert_called_once()
            key = audio.put_object.call_args.kwargs["Key"]
            async with writer.pool.connection() as db:
                row = await fetch_one(db, "SELECT archive_id FROM interviewmate.analysis_requests WHERE request_id=%s",
                                      (event["request_id"],))
            archive_id = row["archive_id"]
            for column in ("question", "transcript", "answer", "object_key"):
                await denied(writer.pool, sql.SQL("SELECT {} FROM interviewmate.analysis_requests WHERE archive_id=%s")
                             .format(sql.Identifier(column)), (archive_id,))
            await denied(writer.pool, "UPDATE interviewmate.minute_balances SET gift_seconds=0 WHERE user_id=%s", (user_id,))

        analysis_url = "/admin/accounts/archiverequest/"
        overview = await admin.get(analysis_url)
        assert overview.status_code == 200 and str(archive_id) in overview.text
        detail = await admin.get(f"{analysis_url}{archive_id}/")
        assert detail.status_code == 200 and event["transcript"] in detail.text
        django_runtime.state.archive_audio = (audio, "private-test")
        audio.get_object.return_value = {"Body": BytesIO(b"isolated wav"), "ContentLength": 12}
        play = await admin.get(f"{analysis_url}{archive_id}/audio/")
        assert play.status_code == 200 and play.content == b"isolated wav"
        erase_page = await admin.get(analysis_url + "erase/")
        erased = await admin.post(analysis_url + "erase/", data={
            "csrfmiddlewaretoken": hidden_field(erase_page, "csrfmiddlewaretoken"), "session": str(session),
            "reason": "权限验收清理", "confirm": "on",
        })
        assert erased.status_code == 302 and (await admin.get(f"{analysis_url}{archive_id}/")).status_code == 404
        async with store.pool.connection() as other_jobs:
            # The worker uses SKIP LOCKED. Leave earlier fixtures' objects alone.
            await other_jobs.execute("SELECT object_key FROM interviewmate.analysis_object_deletions WHERE object_key<>%s FOR UPDATE",
                                     (key,))
            assert await remove_next_object(store.pool, (audio, "private-test"))
        audio.delete_object.assert_called_once_with(Bucket="private-test", Key=key)

        delete_url = f"/admin/accounts/user/{user_id}/permanent-delete/"
        csrf = hidden_field(await admin.get(delete_url), "csrfmiddlewaretoken")
        review = await admin.post(delete_url, data={"csrfmiddlewaretoken": csrf, "identity_verified": "on", "reason": "本人申请"})
        erased_account = await admin.post(delete_url, data={
            "csrfmiddlewaretoken": csrf, "confirmation": hidden_field(review, "confirmation"),
        })
        assert erased_account.status_code == 302
        assert (await desktop.get("/v1/account/me", headers=auth(login))).status_code == 401
        async with store.pool.connection() as db:
            audit = await fetch_one(db, """
                SELECT count(*) AS entries FROM interviewmate.analysis_audit
                WHERE user_id=%s AND actor=%s AND action IN ('read','play','erase_session','erase_user')
            """, (user_id, str(operator.pk)))
            tombstone = await fetch_one(db, "SELECT status, username FROM interviewmate.users WHERE user_id=%s", (user_id,))
        assert audit["entries"] == 4
        assert tombstone == {"status": "deleted", "username": None}
