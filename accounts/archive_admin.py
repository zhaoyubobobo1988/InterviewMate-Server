from datetime import datetime, time, timedelta
from uuid import UUID

from asgiref.sync import async_to_sync
from botocore.exceptions import BotoCoreError, ClientError
from django import forms
from django.contrib import admin, messages
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db import connection
from django.http import Http404, HttpResponse, HttpResponseNotAllowed, HttpResponseRedirect
from django.shortcuts import get_object_or_404
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils import timezone

from .archive_cleanup import erase_user_archive
from .archive_models import ArchiveAccess, ArchiveRequest
from .archive_stats import statistics
from .db import fetch_one


class AnalysisFilters(forms.Form):
    since = forms.DateField(label="开始日期", widget=forms.DateInput(attrs={"type": "date"}))
    until = forms.DateField(label="结束日期", widget=forms.DateInput(attrs={"type": "date"}))
    user = forms.CharField(label="用户名或用户 ID", required=False, max_length=150)
    session = forms.UUIDField(label="场次 ID", required=False)

    def clean(self):
        data = super().clean()
        if data.get("since") and data.get("until") and data["since"] > data["until"]:
            raise forms.ValidationError("开始日期应早于或等于结束日期。")
        if data.get("until") and data["until"].year == 9999:
            self.add_error("until", "请选择有效的结束日期。")
        return data


class ErasureForm(forms.Form):
    user = forms.UUIDField(label="用户 ID", required=False)
    session = forms.UUIDField(label="场次 ID", required=False)
    reason = forms.CharField(label="清理原因", max_length=500)
    confirm = forms.BooleanField(label="确认清理此范围的分析原文和录音")

    def clean(self):
        data = super().clean()
        if not self.errors and bool(data.get("user")) == bool(data.get("session")):
            raise forms.ValidationError("请填写用户 ID 或场次 ID，二选一。")
        return data


@admin.register(ArchiveAccess)
class ArchiveAccessAdmin(admin.ModelAdmin):
    list_display = ("user", "can_review", "can_erase")
    search_fields = ("user__username",)


def record_access(actor, record, action):
    with connection.cursor() as cursor:
        cursor.execute("""
            INSERT INTO interviewmate.analysis_audit (actor,action,user_id,interview_session_id,archive_id)
            VALUES (%s,%s,%s,%s,%s)
        """, (str(actor.pk), action, record.user_id, record.interview_session_id, record.pk))


async def erase_scope(pool, scope, actor):
    async with pool.connection() as db:
        user_id, session = scope["user"], scope["session"]
        if session:
            owner = await fetch_one(db, "SELECT user_id FROM interviewmate.interview_sessions WHERE interview_session_id=%s", (session,))
        else:
            owner = await fetch_one(db, "SELECT user_id FROM interviewmate.users WHERE user_id=%s", (user_id,))
        if owner is None:
            return False
        await erase_user_archive(db, owner["user_id"], actor=actor, reason=scope["reason"], interview_session_id=session)
    return True


@admin.register(ArchiveRequest)
class AnalysisAdmin(admin.ModelAdmin):
    def has_module_permission(self, request):
        return request.user.is_active and request.user.is_staff

    def has_view_permission(self, request, obj=None):
        return self.has_module_permission(request)

    def get_model_perms(self, request):
        return {"view": self.has_view_permission(request)}

    def get_urls(self):
        view = self.admin_site.admin_view
        return [
            path("", view(self.overview), name="accounts_archiverequest_changelist"),
            path("erase/", view(self.erase), name="analysis_erase"),
            path("<uuid:archive_id>/", view(self.detail), name="analysis_detail"),
            path("<uuid:archive_id>/audio/", view(self.audio), name="analysis_audio"),
        ]

    def page(self, request, template, title, **context):
        return TemplateResponse(request, "admin/accounts/" + template, {
            **self.admin_site.each_context(request), "title": title, **context,
        })

    def overview(self, request):
        if request.method != "GET":
            return HttpResponseNotAllowed(["GET"])
        today = timezone.localdate()
        data = request.GET.copy()
        data.setdefault("since", (today - timedelta(days=6)).isoformat())
        data.setdefault("until", today.isoformat())
        form = AnalysisFilters(data)
        access = ArchiveAccess.objects.filter(user=request.user).first()
        context = {"form": form, "access": access}
        if form.is_valid():
            query = form.cleaned_data
            start = timezone.make_aware(datetime.combine(query["since"], time.min))
            end = timezone.make_aware(datetime.combine(query["until"] + timedelta(days=1), time.min))
            context.update(statistics(start, end))
            if access and access.can_review:
                records = ArchiveRequest.objects.filter(created_at__gte=start, created_at__lt=end).select_related("user")
                if query["user"]:
                    try:
                        user_id = UUID(query["user"])
                    except ValueError:
                        records = records.filter(user__username=query["user"])
                    else:
                        records = records.filter(user_id=user_id)
                if query["session"]:
                    records = records.filter(interview_session_id=query["session"])
                # List identifiers only. Opening a question separately records access to the original text.
                records = records.only("archive_id", "user__username", "interview_session_id", "kind",
                                       "question_id", "created_at", "status").order_by("-created_at", "-archive_id")
                context["records"] = Paginator(records, 50).get_page(request.GET.get("page"))
        return self.page(request, "analysis.html", "面试分析与运营统计", **context)

    def require_grant(self, request, field):
        if not ArchiveAccess.objects.filter(user=request.user, **{field: True}).exists():
            raise PermissionDenied

    def detail(self, request, archive_id):
        if request.method != "GET":
            return HttpResponseNotAllowed(["GET"])
        self.require_grant(request, "can_review")
        record = get_object_or_404(ArchiveRequest, pk=archive_id)
        record_access(request.user, record, "read")
        attempts = ArchiveRequest.objects.filter(user_id=record.user_id, interview_session_id=record.interview_session_id,
                                                 question_id=record.question_id).order_by("created_at", "archive_id")
        return self.page(request, "analysis_question.html", "逐题分析记录", record=record, attempts=attempts)

    def audio(self, request, archive_id):
        if request.method != "GET":
            return HttpResponseNotAllowed(["GET"])
        self.require_grant(request, "can_review")
        record = get_object_or_404(ArchiveRequest, pk=archive_id, audio_ready=True)
        storage = request.scope["app"].state.archive_audio
        if not storage:
            return HttpResponse("音频存储暂不可用", status=503)
        record_access(request.user, record, "play")
        client, bucket = storage
        options = {"Range": request.headers["Range"]} if "Range" in request.headers else {}
        try:
            obj = client.get_object(Bucket=bucket, Key=record.object_key, **options)
            body = obj["Body"]
            try:
                response = HttpResponse(body.read(), content_type="audio/wav", status=206 if "ContentRange" in obj else 200)
            finally:
                body.close()
        except ClientError as error:
            code = error.response["ResponseMetadata"]["HTTPStatusCode"]
            if code == 404:
                raise Http404("没有可播放的归档音频") from error
            return HttpResponse(status=416 if code == 416 else 503)
        except BotoCoreError:
            return HttpResponse("音频存储暂不可用", status=503)
        response["Content-Length"] = obj["ContentLength"]
        response["Accept-Ranges"] = "bytes"
        if "ContentRange" in obj:
            response["Content-Range"] = obj["ContentRange"]
        response["Cache-Control"] = "private, no-store"
        return response

    def erase(self, request):
        if request.method not in ("GET", "POST"):
            return HttpResponseNotAllowed(["GET", "POST"])
        self.require_grant(request, "can_erase")
        form = ErasureForm(request.POST if request.method == "POST" else None, initial=request.GET.dict())
        if request.method == "POST" and form.is_valid():
            if async_to_sync(erase_scope)(request.scope["app"].state.accounts.pool, form.cleaned_data, str(request.user.pk)):
                messages.success(request, "已清除分析记录，对应录音已加入清理队列。")
                return HttpResponseRedirect(reverse("admin:accounts_archiverequest_changelist"))
            form.add_error(None, "该用户或场次不存在。")
        return self.page(request, "analysis_erase.html", "清理面试分析副本", form=form)
