"""Unit tests for overlay AI detection job store and progress merging."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src.services.overlay_ai_jobs import (
    CARRIER_JOBS_KEY,
    JOB_KEY,
    OverlayAiJobError,
    apply_progress,
    count_active_carrier_jobs,
    enqueue_overlay_ai_detect,
    pending_pages,
    public_job,
    save_job,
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


class TestJobIndexes:
    @pytest.mark.asyncio
    async def test_counts_active_jobs_per_carrier(self) -> None:
        redis = FakeRedis()
        for i in range(3):
            job_id = f"job{i}"
            await save_job(
                redis,  # type: ignore[arg-type]
                {
                    "job_id": job_id,
                    "status": "running" if i < 2 else "succeeded",
                    "client_id": 5,
                },
            )
            redis.sets.setdefault(CARRIER_JOBS_KEY.format(client_id=5), set()).add(
                job_id
            )

        assert await count_active_carrier_jobs(redis, 5) == 2  # type: ignore[arg-type]
        assert await count_active_carrier_jobs(redis, 9) == 0  # type: ignore[arg-type]


class TestEnqueueOverlayAiDetect:
    @pytest.mark.asyncio
    async def test_prod_broker_failure_raises_503(self, monkeypatch) -> None:
        from src.services import overlay_ai_jobs as jobs

        monkeypatch.setattr(jobs, "run_overlay_ai_detect_inline", lambda: False)

        with pytest.raises(OverlayAiJobError) as exc:
            with patch(
                "src.workers.tasks.overlay_ai_detect.run_overlay_ai_detect.delay",
                side_effect=RuntimeError("broker down"),
            ):
                await enqueue_overlay_ai_detect("job1")
        assert exc.value.status_code == 503


class TestRunOverlayAiDetectJobUsage:
    @pytest.mark.asyncio
    async def test_records_usage_under_the_model_that_served(self, monkeypatch) -> None:
        from unittest.mock import AsyncMock, MagicMock, call

        from src.services import overlay_ai_jobs as jobs
        from src.services.overlay_ai_service import (
            OVERLAY_AI_FALLBACK_MODEL_SPEC,
            OVERLAY_AI_MODEL_SPEC,
        )

        redis = FakeRedis()
        await save_job(
            redis,  # type: ignore[arg-type]
            {
                "job_id": "job1",
                "status": "queued",
                "client_id": 5,
                "user_id": 7,
                "s3_key": "esign/5/template.pdf",
            },
        )
        monkeypatch.setattr(jobs, "make_redis", lambda: redis)

        async def _detect(*, pdf_bytes, fields_definition, on_progress, usage):
            usage.update(
                input_tokens=170,
                output_tokens=60,
                by_model={
                    OVERLAY_AI_MODEL_SPEC: {"input_tokens": 100, "output_tokens": 40},
                    OVERLAY_AI_FALLBACK_MODEL_SPEC: {
                        "input_tokens": 70,
                        "output_tokens": 20,
                    },
                },
            )
            return {"page_count": 1}, 170, 60, {}

        s3 = MagicMock()
        s3.download_file.return_value = b"%PDF-1.4"
        record_usage = AsyncMock()
        monkeypatch.setattr(jobs, "_record_usage", record_usage)
        with (
            patch("fleetmule_core.integrations.s3.get_s3_service", return_value=s3),
            patch(
                "src.services.overlay_ai_service.detect_overlay_fields",
                side_effect=_detect,
            ),
        ):
            await jobs.run_overlay_ai_detect_job("job1")

        assert record_usage.await_args_list == [
            call(
                client_id=5,
                user_id=7,
                input_tokens=100,
                output_tokens=40,
                model_spec=OVERLAY_AI_MODEL_SPEC,
            ),
            call(
                client_id=5,
                user_id=7,
                input_tokens=70,
                output_tokens=20,
                model_spec=OVERLAY_AI_FALLBACK_MODEL_SPEC,
            ),
        ]

    def test_usage_without_finished_batches_uses_totals(self) -> None:
        from src.services.overlay_ai_jobs import _usage_by_model

        assert _usage_by_model({"input_tokens": 3, "output_tokens": 0}) == [
            (None, 3, 0)
        ]
