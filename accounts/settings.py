"""Django settings for the campus Business API and administration."""

import os
from pathlib import Path

from psycopg.conninfo import conninfo_to_dict


SECRET_KEY = os.environ["IM_DJANGO_SECRET_KEY"]
ALLOWED_HOSTS = [
    host.strip() for host in os.environ.get("IM_DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    if host.strip()
]
DEBUG = False
ROOT_URLCONF = "accounts.urls"

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "accounts",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.request",
        "django.contrib.auth.context_processors.auth",
        "django.contrib.messages.context_processors.messages",
    ]},
}]

connection = conninfo_to_dict(os.environ.get("IM_ACCOUNTS_DATABASE_URL", ""))
connection["options"] = (connection.get("options", "") + " -c search_path=interviewmate").strip()
DATABASES = {"default": {
    "ENGINE": "django.db.backends.postgresql",
    "NAME": connection.pop("dbname", ""),
    "USER": connection.pop("user", ""),
    "PASSWORD": connection.pop("password", ""),
    "HOST": connection.pop("host", ""),
    "PORT": connection.pop("port", ""),
    "OPTIONS": connection,
    "CONN_MAX_AGE": 0,
    "CONN_HEALTH_CHECKS": True,
}}

if management_url := os.environ.get("RAG_MANAGEMENT_DATABASE_URL"):
    params = conninfo_to_dict(management_url)
    DATABASES["knowledge"] = {
        "ENGINE": "django.db.backends.postgresql", "NAME": params.pop("dbname"),
        "USER": params.pop("user", ""), "PASSWORD": params.pop("password", ""),
        "HOST": params.pop("host", ""), "PORT": params.pop("port", ""), "OPTIONS": params,
    }

AUTH_USER_MODEL = "accounts.User"
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
LANGUAGE_CODE = "zh-hans"
USE_TZ = True
TIME_ZONE = "Asia/Shanghai"
DATA_UPLOAD_MAX_MEMORY_SIZE = 32 * 1024

STATIC_URL = "/static/"
STATIC_ROOT = Path(__file__).resolve().parents[1] / "static"
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SESSION_COOKIE_NAME = "interviewmate_admin"
SESSION_COOKIE_PATH = "/admin/"
CSRF_COOKIE_PATH = "/admin/"
SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = os.environ.get("IM_DJANGO_SECURE_COOKIES") == "1"
