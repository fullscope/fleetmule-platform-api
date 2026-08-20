"""Unit tests for overlay AI detection job store and progress merging."""

from __future__ import annotations

import json

import pytest

from src.services.overlay_ai_jobs import (
    JOB_KEY,
    OverlayAiJobError,
    apply_progress,
    pending_pages,
    public_job,
    validate_s3_key,
)
from tests.fakes import FakeRedis


class TestValidateS3Key:
    def test_rejects_path_traversal(self) -> None:
        with pytest.raises(OverlayAiJobError) as exc:
            validate_s3_key("esign/../secret.pdf")
        assert exc.value.status_code == 400

    def test_rejects_wrong_prefix(self) -> None:
        with pytest.raises(OverlayAiJobError) as exc:
            validate_s3_key("other-tenant/private.pdf")
        assert exc.value.status_code == 400

    def test_rejects_cross_tenant_key(self) -> None:
        with pytest.raises(OverlayAiJobError) as exc:
            validate_s3_key(
                "esign/99/templates/form.pdf",
                tenant_prefixes=("esign/1/", "clients/1/", "esign/attachments/1/"),
            )
        assert exc.value.status_code == 403

    def test_accepts_own_tenant_key(self) -> None:
        validate_s3_key(
            "esign/1/templates/form.pdf",
            tenant_prefixes=("esign/1/", "clients/1/", "esign/attachments/1/"),
        )


class TestPublicJob:
    def test_strips_internal_fields(self) -> None:
        public = public_job(
            {
                "job_id": "abc",
                "status": "queued",
                "page_count": 2,
                "pages": pending_pages(2),
                "s3_key": "esign/1/secret.pdf",
                "fields_definition": {"fields": []},
                "user_id": 9,
                "message": "Starting field detection…",
            }
        )
        assert public["job_id"] == "abc"
        assert "s3_key" not in public
        assert "fields_definition" not in public
        assert "user_id" not in public
        assert len(public["pages"]) == 2


class TestApplyProgress:
    @pytest.mark.asyncio
    async def test_marks_batch_pages_done_with_field_counts(self) -> None:
        redis = FakeRedis()
        job = {
            "job_id": "job1",
            "status": "running",
            "page_count": 4,
            "pages": pending_pages(4),
            "stage": "queued",
            "message": "Starting",
        }
        redis.kv[JOB_KEY.format(job_id="job1")] = json.dumps(job)

        await apply_progress(
            redis,  # type: ignore[arg-type]
            "job1",
            {
                "stage": "detecting",
                "message": "Finding fields on pages 1–2…",
                "page_indexes": [0, 1],
                "page_status": "detecting",
                "current_page_index": 0,
            },
        )
        await apply_progress(
            redis,  # type: ignore[arg-type]
            "job1",
            {
                "stage": "detecting",
                "message": "Finished pages 1–2",
                "page_indexes": [0, 1],
                "page_status": "done",
                "field_counts": {0: 5, 1: 3},
                "current_page_index": 1,
            },
        )

        updated = json.loads(redis.kv[JOB_KEY.format(job_id="job1")])
        assert updated["pages"][0] == {
            "page_index": 0,
            "status": "done",
            "field_count": 5,
        }
        assert updated["pages"][1]["field_count"] == 3
        assert updated["pages"][2]["status"] == "pending"
        assert updated["current_page_index"] == 1
        assert updated["message"] == "Finished pages 1–2"
