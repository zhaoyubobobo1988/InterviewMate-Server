from django.contrib import admin
from django.urls import path

from . import knowledge, views


urlpatterns = [
    path("admin/", admin.site.urls),
    path("v1/account/register", views.register),
    path("v1/account/login", views.login),
    path("v1/account/password/change", views.change_password),
    path("v1/account/me", views.profile),
    path("v1/account/devices", views.devices),
    path("v1/account/devices/<uuid:device_binding_id>", views.unbind_device),
    path("v1/account/logout", views.logout),
    path("v1/account/balance", views.balance),
    path("v1/account/ledger", views.ledger),
    path("v1/knowledge/documents", knowledge.documents),
    path("v1/knowledge/documents/<uuid:document_id>/download", knowledge.download),
    path("v1/knowledge/documents/<uuid:document_id>/retry", knowledge.retry),
    path("v1/knowledge/documents/<uuid:document_id>/cancel", knowledge.cancel),
    path("v1/knowledge/activate", knowledge.activate),
    path("v1/knowledge/staged-files", knowledge.staged),
    path("v1/knowledge/staged-files/<uuid:stage_id>", knowledge.discard),
    path("v1/knowledge/drafts/<uuid:draft_id>/discard", knowledge.draft_discard),
    path("v1/knowledge/batches", knowledge.batch_collection),
    path("v1/knowledge/batches/by-key/<uuid:idempotency_key>", knowledge.batch_by_key),
    path("v1/knowledge/batches/<uuid:batch_id>", knowledge.batch_status),
    path("v1/interviews/start", views.start_interview),
    path("v1/interviews/<uuid:interview_id>", views.interview),
    path("v1/interviews/<uuid:interview_id>/heartbeat", views.heartbeat),
    path("v1/interviews/<uuid:interview_id>/end", views.end_interview),
]
