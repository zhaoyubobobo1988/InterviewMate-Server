"""Django password policy and credential changes for campus users."""

from django.contrib.auth.hashers import check_password, make_password
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError

from .store import AccountError


def validate_account_password(password, user):
    if not user.is_staff and len(password) > 16:
        raise ValidationError("密码最多允许 16 个字符。", code="password_too_long")
    validate_password(password, user)


def hash_replacement(account, *, new_password, old_password=None, confirm_password=None):
    from .models import User

    if old_password is not None:
        if not check_password(old_password, account["password"]):
            raise AccountError("incorrect_old_password", 422)
        if new_password != confirm_password:
            raise AccountError("password_mismatch", 422)
        same_password = new_password == old_password
    else:
        same_password = check_password(new_password, account["password"])
    if same_password:
        raise AccountError("password_unchanged", 422)
    validate_account_password(new_password, User(username=account["username"], is_staff=account["is_staff"]))
    return make_password(new_password)
