"""Admin mappings for the SQL-owned analytics schema."""

from django.db import models

from .models import User


class ArchiveAccess(models.Model):
    user = models.OneToOneField(User, primary_key=True, db_column="user_id", on_delete=models.DO_NOTHING,
                                limit_choices_to={"is_staff": True, "status": "active"}, verbose_name="后台人员")
    can_review = models.BooleanField("查看原文及播放音频", default=False)
    can_erase = models.BooleanField("清理分析副本", default=False)

    def __str__(self):
        return str(self.user)

    class Meta:
        managed = False
        db_table = '"interviewmate"."analysis_access"'
        verbose_name = verbose_name_plural = "面试分析授权"


class ArchiveRequest(models.Model):
    archive_id = models.UUIDField(primary_key=True)
    user = models.ForeignKey(User, db_column="user_id", on_delete=models.DO_NOTHING)
    interview_session_id = models.UUIDField()
    question_id = models.TextField()
    kind = models.TextField()
    request_id = models.TextField()
    status = models.TextField()
    created_at = models.DateTimeField()
    source = models.TextField(null=True)
    client_version = models.TextField(null=True)
    model = models.TextField(null=True)
    style = models.TextField(null=True)
    client_request_id = models.TextField(null=True)
    question = models.TextField(null=True)
    transcript = models.TextField(null=True)
    answer = models.TextField(null=True)
    error_code = models.TextField(null=True)
    audio_bytes = models.BigIntegerField(null=True)
    duration_ms = models.BigIntegerField(null=True)
    elapsed_ms = models.BigIntegerField(null=True)
    first_body_ms = models.BigIntegerField(null=True)
    generation_ms = models.BigIntegerField(null=True)
    tokens = models.BigIntegerField(null=True)
    metrics = models.JSONField()
    object_key = models.TextField(null=True)
    audio_ready = models.BooleanField()

    class Meta:
        managed = False
        db_table = '"interviewmate"."analysis_requests"'
        verbose_name = verbose_name_plural = "面试分析与运营统计"
