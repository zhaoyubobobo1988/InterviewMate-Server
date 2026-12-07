"""Campus administration. Balances and receipts are display-only."""

from uuid import uuid4

from asgiref.sync import async_to_sync
from django import forms
from django.contrib import admin, messages
from django.conf import settings
from django.core import signing
from django.core.exceptions import PermissionDenied, ValidationError
from django.http import Http404, HttpResponseNotAllowed, HttpResponseRedirect
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils.decorators import method_decorator
from django.utils.html import format_html
from django.views.decorators.debug import sensitive_post_parameters

from .lifecycle_forms import TemporaryPasswordForm, VerifiedActionForm
from .models import DeviceBinding, KnowledgeProcessingError, KnowledgeRevision, MinuteLedger, User
from .store import AccountError


class ReadOnlyAdmin(admin.ModelAdmin):
    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


class KnowledgeAdmin(ReadOnlyAdmin):
    search_fields = ("=user_id", "=document_id", "=revision_id")
    ordering = ("-created_at",)

    def get_queryset(self, request):
        queryset = super().get_queryset(request)
        return queryset.using("knowledge") if "knowledge" in settings.DATABASES else queryset

    def has_view_permission(self, request, obj=None):
        app = getattr(request, "scope", {}).get("app")
        return bool(app and getattr(app.state, "knowledge", None)) and super().has_view_permission(request, obj)


@admin.register(KnowledgeRevision)
class KnowledgeRevisionAdmin(KnowledgeAdmin):
    list_display = ("filename", "user_id", "index_status", "chunk_count", "size_bytes", "attempt", "error_code")
    list_filter = ("index_status", "kind")
    search_fields = (*KnowledgeAdmin.search_fields, "filename")
    actions = ("retry_failed",)

    @admin.action(permissions=["retry"], description="重新处理所选失败版本")
    def retry_failed(self, request, queryset):
        from rag.scheduler import QueueFull
        from rag.storage import DocumentConflict, DocumentMissing

        knowledge = request.scope["app"].state.knowledge
        count = 0
        for row in queryset.filter(index_status="failed"):
            try:
                async_to_sync(knowledge.store.retry_document)(row.user_id, row.document_id, row.revision_id)
            except (DocumentConflict, DocumentMissing):
                continue
            except QueueFull:
                self.message_user(request, "处理队列已满", level=messages.WARNING)
                break
            count += 1
        self.message_user(request, f"已重新排队 {count} 个版本")

    def has_retry_permission(self, request):
        return request.user.has_perm("accounts.change_knowledgerevision")


@admin.register(KnowledgeProcessingError)
class KnowledgeErrorAdmin(KnowledgeAdmin):
    list_display = ("created_at", "user_id", "document_id", "error_code", "attempt", "will_retry")
    list_filter = ("error_code", "will_retry")


class GrantMinutesForm(forms.Form):
    request_id = forms.UUIDField(widget=forms.HiddenInput)
    operation = forms.ChoiceField(label="操作", choices=(("gift", "赠送分钟"), ("deduct", "扣减分钟")))
    minutes = forms.IntegerField(label="分钟数", min_value=1, max_value=(2**63 - 1) // 60)
    reason = forms.CharField(label="原因", max_length=500, widget=forms.Textarea(attrs={"rows": 3}))


@admin.register(User)
class AccountAdmin(ReadOnlyAdmin):
    list_display = ("username", "nickname", "status", "remaining", "gift_link")
    list_filter = ("status",)
    search_fields = ("username", "nickname", "phone_e164", "user_id")
    fields = (
        "user_id", "username", "nickname", "status", "phone_e164", "is_staff",
        "must_change_password", "created_at", "last_login", "remaining", "activity_links", "gift_link", "identity_links",
    )
    readonly_fields = fields
    actions = ("disable_accounts", "restore_accounts")

    def get_queryset(self, request):
        return super().get_queryset(request).select_related("minutebalance")

    @admin.display(description="剩余额度")
    def remaining(self, user):
        balance = getattr(user, "minutebalance", None)
        gift = balance.gift_seconds if balance else 0
        paid = balance.paid_seconds if balance else 0
        minutes, seconds = divmod(gift + paid, 60)
        return f"{minutes} 分 {seconds} 秒（赠送 {gift} 秒，付费 {paid} 秒）"

    @admin.display(description="操作")
    def gift_link(self, user):
        return format_html(
            '<a href="{}">赠送或扣减分钟</a>',
            reverse("admin:accounts_user_gift", args=[user.pk]),
        )

    @admin.display(description="关联记录")
    def activity_links(self, user):
        return format_html(
            '<a href="{}?user__user_id__exact={}">设备</a> · <a href="{}?user__user_id__exact={}">额度流水</a>',
            reverse("admin:accounts_devicebinding_changelist"), user.pk,
            reverse("admin:accounts_minuteledger_changelist"), user.pk,
        )

    @admin.display(description="账号管理")
    def identity_links(self, user):
        if user.is_staff or user.is_superuser or user.status == "deleted":
            return "—"
        return format_html(
            '<a href="{}">设置临时密码</a> · <a href="{}">永久注销</a>',
            reverse("admin:accounts_user_reset_password", args=[user.pk]),
            reverse("admin:accounts_user_permanent_delete", args=[user.pk]),
        )

    def get_urls(self):
        return [
            path("<uuid:user_id>/reset-password/", self.admin_site.admin_view(self.reset_password),
                 name="accounts_user_reset_password"),
            path("<uuid:user_id>/permanent-delete/", self.admin_site.admin_view(self.permanent_delete),
                 name="accounts_user_permanent_delete"),
            path("<uuid:user_id>/gift/", self.admin_site.admin_view(self.grant_minutes), name="accounts_user_gift"),
        ] + super().get_urls()

    def grant_minutes(self, request, user_id):
        if request.method not in ("GET", "POST"):
            return HttpResponseNotAllowed(["GET", "POST"])
        user = self.get_object(request, str(user_id))
        if user is None:
            raise Http404
        if not request.user.has_perm("accounts.change_user"):
            raise PermissionDenied

        data = request.POST.copy() if request.method == "POST" else None
        if data is not None:
            # Grant forms opened before deductions were introduced have no operation field.
            data.setdefault("operation", "gift")
        form = GrantMinutesForm(data, initial={"request_id": uuid4(), "operation": "gift"})
        receipt = None
        status = 200
        if request.method == "POST" and form.is_valid():
            store = request.scope["app"].state.accounts
            try:
                receipt = async_to_sync(store.adjust_minutes)(user.pk, admin_id=request.user.pk, **form.cleaned_data)
            except AccountError as error:
                if error.status == 403:
                    raise PermissionDenied from error
                form.add_error(None, {
                    "gift_request_conflict": "该请求编号已用于其他操作，请返回用户列表重新发起。",
                    "insufficient_available_seconds": "扣减分钟数超过剩余可用时长。进行中的面试须留足已使用的秒数。",
                    "minute_balance_too_large": "赠送后的余额超过可支持的计时范围。",
                    "user_not_found": "用户已不存在。",
                }[error.code])
                status = error.status
        return TemplateResponse(request, "admin/accounts/grant_minutes.html", {
            **self.admin_site.each_context(request), "title": "调整分钟额度", "target": user,
            "form": form, "receipt": receipt,
        }, status=status)

    def lifecycle_target(self, request, user_id):
        if not request.user.has_perm("accounts.change_user"):
            raise PermissionDenied
        user = self.get_object(request, str(user_id))
        if user is None or user.status == "deleted":
            raise Http404
        if user.is_staff or user.is_superuser or user.pk == request.user.pk:
            raise PermissionDenied
        return user

    def lifecycle_page(self, request, target, title, **context):
        return TemplateResponse(request, "admin/accounts/lifecycle.html", {
            **self.admin_site.each_context(request), "title": title, "target": target, **context,
        })

    @method_decorator(sensitive_post_parameters("temporary_password"))
    def reset_password(self, request, user_id):
        if request.method not in ("GET", "POST"):
            return HttpResponseNotAllowed(["GET", "POST"])
        user = self.lifecycle_target(request, user_id)
        form = TemporaryPasswordForm(request.POST if request.method == "POST" else None)
        if form.is_valid():
            store = request.scope["app"].state.accounts
            try:
                async_to_sync(store.set_temporary_password)(
                    user_id, admin_id=request.user.pk, temporary_password=form.cleaned_data["temporary_password"],
                    reason=form.cleaned_data["reason"],
                )
            except ValidationError as error:
                form.add_error("temporary_password", error)
            except AccountError as error:
                if error.code == "password_unchanged":
                    form.add_error("temporary_password", "临时密码必须与当前密码不同。")
                elif error.status == 403:
                    raise PermissionDenied from error
                elif error.code in ("account_deleted", "user_not_found"):
                    raise Http404 from error
                else:
                    raise
            else:
                self.message_user(request, "已设置临时密码。用户下次登录后须先改密。", messages.SUCCESS)
                return HttpResponseRedirect(reverse("admin:accounts_user_change", args=[user_id]))
        return self.lifecycle_page(request, user, "设置临时密码", form=form, submit="设置临时密码",
                                   notice="提交后将结算当前面试并撤销现有登录。用户须用临时密码登录，再设置自己的密码。")

    def permanent_delete(self, request, user_id):
        if request.method not in ("GET", "POST"):
            return HttpResponseNotAllowed(["GET", "POST"])
        user = self.lifecycle_target(request, user_id)
        salt = "accounts.admin.permanent-delete"
        target, actor = str(user_id), str(request.user.pk)
        if request.method == "POST" and "confirmation" in request.POST:
            try:
                confirmation = signing.loads(request.POST["confirmation"], salt=salt, max_age=600)
            except signing.BadSignature as error:
                raise PermissionDenied("核实信息已失效，请重新核实后提交。") from error
            if confirmation["target"] != target or confirmation["actor"] != actor:
                raise PermissionDenied
            try:
                async_to_sync(request.scope["app"].state.accounts.delete_account)(
                    user_id, admin_id=request.user.pk, reason=confirmation["reason"],
                )
            except AccountError as error:
                if error.status == 403:
                    raise PermissionDenied from error
                if error.code in ("account_deleted", "user_not_found"):
                    raise Http404 from error
                raise
            self.message_user(request, "账号已永久注销。", messages.SUCCESS)
            return HttpResponseRedirect(reverse("admin:accounts_user_changelist"))

        form = VerifiedActionForm(request.POST if request.method == "POST" else None)
        if form.is_valid():
            reason = form.cleaned_data["reason"]
            signed = signing.dumps({"target": target, "actor": actor, "reason": reason}, salt=salt)
            return self.lifecycle_page(request, user, "确认永久注销", confirmation=signed, reason=reason,
                                       submit="确认永久注销此用户")
        return self.lifecycle_page(request, user, "永久注销", form=form, submit="继续核对注销信息")

    def has_manage_accounts_permission(self, request):
        return request.user.has_perm("accounts.change_user")

    def change_status(self, request, queryset, status):
        store = request.scope["app"].state.accounts
        user_ids = queryset.filter(is_staff=False, is_superuser=False).exclude(status="deleted").values_list("pk", flat=True)
        update = async_to_sync(store.set_status)
        for user_id in user_ids:
            try:
                update(user_id, status, actor=str(request.user.pk), reason="Django Admin")
            except AccountError as error:
                if error.code not in ("account_deleted", "user_not_found"):
                    raise
                self.message_user(request, f"账号 {user_id} 已不可操作。", messages.WARNING)
        self.message_user(request, "已处理选中的普通账号。", messages.SUCCESS)

    @admin.action(description="停用选中的普通账号", permissions=["manage_accounts"])
    def disable_accounts(self, request, queryset):
        self.change_status(request, queryset, "disabled")

    @admin.action(description="恢复选中的普通账号", permissions=["manage_accounts"])
    def restore_accounts(self, request, queryset):
        self.change_status(request, queryset, "active")


@admin.register(DeviceBinding)
class DeviceAdmin(ReadOnlyAdmin):
    list_display = ("device_name", "user", "slot_no", "last_login_at", "unbound_at")
    fields = readonly_fields = ("device_binding_id", "user", "device_name", "slot_no", "bound_at", "last_login_at", "unbound_at")
    search_fields = ("device_name", "user__username", "user__user_id")
    list_select_related = ("user",)


@admin.register(MinuteLedger)
class LedgerAdmin(ReadOnlyAdmin):
    list_display = ("created_at", "user", "entry_kind", "gift_delta_seconds", "paid_delta_seconds")
    fields = readonly_fields = (
        "entry_id", "created_at", "user", "entry_kind", "gift_delta_seconds", "paid_delta_seconds",
        "admin_action_id", "interview_session_id",
    )
    list_filter = ("entry_kind",)
    search_fields = ("user__username", "user__user_id", "entry_id", "admin_action_id")
    list_select_related = ("user",)
    ordering = ("-created_at",)


admin.site.site_header = "InterviewMate 校内版"

# Register the independently authorized analysis views with this Admin site.
from . import archive_admin  # noqa: E402,F401
