"""Unit tests for overlay AI detection job store and progress merging."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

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


@asynccontextmanager
async def _fake_async_db():
    """Stand-in for src.workers.async_bridge.get_async_db."""
    yield AsyncMock()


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


class TestOverlayResult:
    def test_carries_partial_run_diagnostics(self) -> None:
        from src.services.overlay_ai_jobs import _overlay_result

        result = _overlay_result(
            {"page_count": 3, "fields": {"a": {}}, "checkboxes": {}, "signatures": {}},
            {
                "field_summary": {"0": 1},
                "timed_out_pages": [1],
                "skipped_pages": [2],
                "engine": "extend_hybrid",
            },
        )

        assert result["detected_fields_count"] == 1
        assert result["pages_analyzed"] == 3
        assert result["timed_out_pages"] == [1]
        assert result["skipped_pages"] == [2]
        assert result["engine"] == "extend_hybrid"

    def test_defaults_partial_diagnostics_to_empty_lists(self) -> None:
        from src.services.overlay_ai_jobs import _overlay_result

        result = _overlay_result({"page_count": 1}, {})

        assert result["timed_out_pages"] == []
        assert result["skipped_pages"] == []
        assert result["engine"] is None


class TestRecordExtendUsage:
    """Extend bills per page, so it is recorded as its own usage event."""

    @pytest.mark.asyncio
    async def test_records_cost_priced_from_credits(self) -> None:
        from decimal import Decimal

        from src.services.overlay_ai_jobs import _record_extend_usage

        recorded: dict = {}

        async def fake_record_usage(**kwargs):
            recorded.update(kwargs)

        settings = MagicMock()
        settings.EXTENDAI_CREDIT_USD = 0.0125

        with (
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=fake_record_usage,
            ),
            patch("src.services.overlay_ai_jobs.get_settings", return_value=settings),
            patch("src.workers.async_bridge.get_async_db", _fake_async_db),
        ):
            await _record_extend_usage(client_id=7, user_id=3, page_count=4)

        assert recorded["carrier_id"] == 7
        assert recorded["user_id"] == 3
        assert recorded["model_spec"] == "extend:detect_form"
        # 4 pages x 2 credits x $0.0125
        assert recorded["cost_usd"] == Decimal("0.1")
        assert recorded["metadata"]["pages"] == 4
        assert recorded["metadata"]["credits"] == 8
        # No token unit exists for a per-page provider.
        assert recorded["input_tokens"] == 0
        assert recorded["output_tokens"] == 0

    @pytest.mark.asyncio
    async def test_no_record_without_extend_pages(self) -> None:
        from src.services.overlay_ai_jobs import _record_extend_usage

        called = False

        async def fake_record_usage(**kwargs):
            nonlocal called
            called = True

        with (
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=fake_record_usage,
            ),
            patch("src.workers.async_bridge.get_async_db", _fake_async_db),
        ):
            await _record_extend_usage(client_id=7, user_id=3, page_count=0)
            await _record_extend_usage(client_id=0, user_id=3, page_count=4)

        assert called is False
