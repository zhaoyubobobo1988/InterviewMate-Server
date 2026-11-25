"""Campus administration. Balances and receipts are display-only."""

from uuid import uuid4

from asgiref.sync import async_to_sync
from django import forms
from django.contrib import admin, messages
from django.core.exceptions import PermissionDenied
from django.http import Http404, HttpResponseNotAllowed
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils.html import format_html

from .models import DeviceBinding, MinuteLedger, User
from .store import AccountError


class ReadOnlyAdmin(admin.ModelAdmin):
    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


class GrantMinutesForm(forms.Form):
    request_id = forms.UUIDField(widget=forms.HiddenInput)
    minutes = forms.IntegerField(label="赠送分钟", min_value=1, max_value=(2**63 - 1) // 60)
    reason = forms.CharField(label="原因", max_length=500, widget=forms.Textarea(attrs={"rows": 3}))


@admin.register(User)
class AccountAdmin(ReadOnlyAdmin):
    list_display = ("username", "nickname", "status", "remaining", "gift_link")
    list_filter = ("status",)
    search_fields = ("username", "nickname", "phone_e164", "user_id")
    fields = (
        "user_id", "username", "nickname", "status", "phone_e164", "is_staff",
        "created_at", "last_login", "remaining", "activity_links", "gift_link",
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
            '<a href="{}">赠送分钟</a>',
            reverse("admin:accounts_user_gift", args=[user.pk]),
        )

    @admin.display(description="关联记录")
    def activity_links(self, user):
        return format_html(
            '<a href="{}?user__user_id__exact={}">设备</a> · <a href="{}?user__user_id__exact={}">额度流水</a>',
            reverse("admin:accounts_devicebinding_changelist"), user.pk,
            reverse("admin:accounts_minuteledger_changelist"), user.pk,
        )

    def get_urls(self):
        return [
            path("<uuid:user_id>/gift/", self.admin_site.admin_view(self.grant_minutes), name="accounts_user_gift"),
        ] + super().get_urls()

    def grant_minutes(self, request, user_id):
        if request.method not in ("GET", "POST"):
            return HttpResponseNotAllowed(["GET", "POST"])
        user = self.get_object(request, str(user_id))
        if user is None:
            raise Http404
        if not self.has_view_permission(request, user):
            raise PermissionDenied

        form = GrantMinutesForm(request.POST if request.method == "POST" else None, initial={"request_id": uuid4()})
        receipt = None
        status = 200
        if request.method == "POST" and form.is_valid():
            store = request.scope["app"].state.accounts
            try:
                receipt = async_to_sync(store.grant_minutes)(user.pk, admin_id=request.user.pk, **form.cleaned_data)
            except AccountError as error:
                if error.status == 403:
                    raise PermissionDenied from error
                form.add_error(None, {
                    "gift_request_conflict": "该请求编号已用于另一笔赠送，请返回用户列表重新发起。",
                    "minute_balance_too_large": "赠送后的余额超过可支持的计时范围。",
                    "user_not_found": "用户已不存在。",
                }[error.code])
                status = error.status
        return TemplateResponse(request, "admin/accounts/grant_minutes.html", {
            **self.admin_site.each_context(request), "title": "赠送分钟", "target": user,
            "form": form, "receipt": receipt,
        }, status=status)

    def change_status(self, request, queryset, status):
        store = request.scope["app"].state.accounts
        user_ids = queryset.filter(is_staff=False).values_list("pk", flat=True)
        update = async_to_sync(store.set_status)
        for user_id in user_ids:
            update(user_id, status, actor=str(request.user.pk), reason="Django Admin")
        self.message_user(request, "已处理选中的普通账号。", messages.SUCCESS)

    @admin.action(description="停用选中的普通账号", permissions=["view"])
    def disable_accounts(self, request, queryset):
        self.change_status(request, queryset, "disabled")

    @admin.action(description="恢复选中的普通账号", permissions=["view"])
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
