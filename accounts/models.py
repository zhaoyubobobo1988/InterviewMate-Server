"""Django mappings of the UUID-based tables owned by accounts SQL migrations."""

from uuid import uuid4

from django.contrib.auth.base_user import AbstractBaseUser, BaseUserManager
from django.contrib.auth.password_validation import validate_password
from django.contrib.auth.validators import UnicodeUsernameValidator
from django.db import models, transaction
from django.utils import timezone


class UserManager(BaseUserManager):
    def _create(self, username, password, *, admin):
        username = self.model.normalize_username(username.strip())
        user = self.model(
            username=username, nickname=username,
            is_staff=admin, is_superuser=admin,
        )
        validate_password(password, user)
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
    status = models.TextField(choices=[("active", "正常"), ("disabled", "停用")], default="active")
    created_at = models.DateTimeField(default=timezone.now)
    is_staff = models.BooleanField(default=False)
    is_superuser = models.BooleanField(default=False)

    objects = UserManager()
    USERNAME_FIELD = "username"

    @property
    def is_active(self):
        return self.status == "active"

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
