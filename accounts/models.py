"""Django mappings of the UUID-based tables owned by accounts SQL migrations."""

from uuid import uuid4

from asgiref.sync import sync_to_async
from django.contrib.auth.base_user import AbstractBaseUser, BaseUserManager
from django.contrib.auth.hashers import make_password, verify_password
from django.contrib.auth.validators import UnicodeUsernameValidator
from django.db import models, transaction
from django.utils import timezone

from .passwords import validate_account_password


class UserManager(BaseUserManager):
    def _create(self, username, password, *, admin):
        username = self.model.normalize_username(username.strip())
        user = self.model(
            username=username, nickname=username,
            is_staff=admin, is_superuser=admin,
        )
        validate_account_password(password, user)
        user.set_password(password)
        user.full_clean(validate_unique=False)
        with transaction.atomic(using=self.db):
            user.save(using=self.db, force_insert=True)
            MinuteBalance.objects.using(self.db).create(user=user)
        return user

    def create_user(self, username, password):
        return self._create(username, password, admin=False)

    def create_superuser(self, username, password):
        return self._create(username, password, admin=True)


class User(AbstractBaseUser):
    user_id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    username = models.CharField(max_length=150, unique=True, null=True, validators=[UnicodeUsernameValidator()])
    nickname = models.TextField()
    phone_e164 = models.TextField(null=True, blank=True)
    status = models.TextField(choices=[("active", "正常"), ("disabled", "停用"), ("deleted", "已注销")], default="active")
    must_change_password = models.BooleanField("下次登录须修改密码", default=False)
    created_at = models.DateTimeField(default=timezone.now)
    is_staff = models.BooleanField(default=False)
    is_superuser = models.BooleanField(default=False)

    objects = UserManager()
    USERNAME_FIELD = "username"

    @property
    def is_active(self):
        return self.status == "active"

    def check_password(self, raw_password):
        # A transparent Django hash upgrade must not overwrite a concurrent reset.
        encoded = self.password
        correct, needs_upgrade = verify_password(raw_password, encoded)
        if correct and needs_upgrade:
            upgraded = make_password(raw_password)
            if not type(self).objects.filter(pk=self.pk, password=encoded).update(password=upgraded):
                return False
            self.password = upgraded
        return correct

    async def acheck_password(self, raw_password):
        return await sync_to_async(self.check_password)(raw_password)

    def has_perm(self, perm, obj=None):
        return self.is_active and self.is_staff and self.is_superuser

    def has_module_perms(self, app_label):
        return self.has_perm(app_label)

    def __str__(self):
        return self.username or self.nickname

    class Meta:
        managed = False
        db_table = '"interviewmate"."users"'
        verbose_name = "用户"
        verbose_name_plural = "用户"


class MinuteBalance(models.Model):
    user = models.OneToOneField(User, primary_key=True, db_column="user_id", on_delete=models.DO_NOTHING)
    gift_seconds = models.BigIntegerField(default=0)
    paid_seconds = models.BigIntegerField(default=0)
    updated_at = models.DateTimeField(default=timezone.now)

    class Meta:
        managed = False
        db_table = '"interviewmate"."minute_balances"'


class DeviceBinding(models.Model):
    device_binding_id = models.UUIDField(primary_key=True)
    user = models.ForeignKey(User, db_column="user_id", on_delete=models.DO_NOTHING)
    device_name = models.TextField()
    slot_no = models.SmallIntegerField()
    bound_at = models.DateTimeField()
    last_login_at = models.DateTimeField()
    unbound_at = models.DateTimeField(null=True)

    class Meta:
        managed = False
        db_table = '"interviewmate"."user_devices"'
        verbose_name = "设备"
        verbose_name_plural = "设备"


class MinuteLedger(models.Model):
    entry_id = models.UUIDField(primary_key=True)
    user = models.ForeignKey(User, db_column="user_id", on_delete=models.DO_NOTHING)
    entry_kind = models.TextField()
    gift_delta_seconds = models.BigIntegerField()
    paid_delta_seconds = models.BigIntegerField()
    admin_action_id = models.UUIDField(null=True)
    interview_session_id = models.UUIDField(null=True)
    created_at = models.DateTimeField()

    class Meta:
        managed = False
        db_table = '"interviewmate"."minute_ledger"'
        verbose_name = "额度流水"
        verbose_name_plural = "额度流水"


class KnowledgeRevision(models.Model):
    revision_id = models.UUIDField(primary_key=True)
    user_id = models.TextField()
    document_id = models.UUIDField()
    filename = models.TextField()
    index_status = models.TextField()
    kind = models.TextField()
    chunk_count = models.IntegerField()
    size_bytes = models.BigIntegerField(null=True)
    attempt = models.SmallIntegerField()
    error_code = models.TextField(null=True)
    created_at = models.DateTimeField()

    class Meta:
        managed = False
        db_table = '"interviewmate_rag"."knowledge_revisions"'
        verbose_name_plural = "知识库文档版本"


class KnowledgeProcessingError(models.Model):
    id = models.BigAutoField(primary_key=True)
    user_id = models.TextField()
    document_id = models.UUIDField()
    revision_id = models.UUIDField()
    attempt = models.SmallIntegerField()
    error_code = models.TextField()
    will_retry = models.BooleanField()
    created_at = models.DateTimeField()

    class Meta:
        managed = False
        db_table = '"interviewmate_rag"."processing_errors"'
        verbose_name_plural = "知识库处理异常"
