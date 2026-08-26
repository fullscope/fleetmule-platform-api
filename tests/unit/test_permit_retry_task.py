"""``run_permit_retry`` / ``_run_permit_retry`` — the retry executor itself.

This is the Celery task the beat sweep hands a due ``PermitRetryJob`` to. It
had no test coverage at all; these tests pin its shape: it loads the job,
re-runs the same document-fetch coroutine a manual "Get Permit" uses (marked
``auto_retry=True``), and converts both a clean result and an unhandled
exception into the same structured payload the web client already
understands from the original attempt.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitType


async def _carrier_and_vehicle(db) -> tuple[Client, Vehicle]:
    carrier = Client(name="Retry Task Test Carrier LLC", usdot_number="7780001")
    await carrier.save(db)
    vehicle = Vehicle(client_id=carrier.id, unit_number="RT-01")
    await vehicle.save(db)
    return carrier, vehicle


async def _pending_job(db, carrier: Client, vehicle: Vehicle, *, requested_by=None):
    from src.services.permit_retry_service import schedule_retry

    job = await schedule_retry(
        db,
        carrier_id=carrier.id,
        vehicle_id=vehicle.id,
        permit_type=PermitType.oregon,
        user_id=requested_by,
    )
    job.scheduled_for = datetime.now(UTC) - timedelta(minutes=1)
    await job.save(db)
    return job


@asynccontextmanager
async def _db_context(db):
    yield db


async def _noop_notify(**kwargs):
    return None


class TestRunPermitRetryJobLookup:
    async def test_a_missing_job_returns_a_safe_result_without_raising(self, db):
        from src.workers.tasks.permit_retry import _run_permit_retry

        with patch(
            "src.workers.tasks.permit_retry.get_async_db", lambda: _db_context(db)
        ):
            result = await _run_permit_retry(999999, task_id="task-missing-1")

        assert result == {
            "success": False,
            "error": "retry_job_missing",
            "message": "",
        }


class TestRunPermitRetrySuccess:
    async def test_re_runs_the_document_fetch_as_an_auto_retry(self, db):
        """The retry must reuse _get_document_browser (the same coroutine a
        manual Get Permit click uses) with auto_retry=True, the job's own
        carrier/vehicle/permit_type, and the Celery task_id threaded through
        for correlation."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _pending_job(db, carrier, vehicle, requested_by=None)

        captured: dict = {}

        async def fake_get_document_browser(
            carrier_id, permit_type, vehicle_id, user_id, **kwargs
        ):
            captured.update(
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                user_id=user_id,
                **kwargs,
            )
            return {"success": True, "message": "Permit fetched.", "error": None}

        async def fake_finalize(result, **kwargs):
            # _finalize_permit_result is exercised on its own elsewhere
            # (test_permit_linear_isolation.py); here it's a pass-through so
            # this test stays about _run_permit_retry's own wiring.
            return result

        with (
            patch(
                "src.workers.tasks.permit_retry.get_async_db", lambda: _db_context(db)
            ),
            patch(
                "src.workers.tasks.permit_automation._get_document_browser",
                fake_get_document_browser,
            ),
            patch(
                "src.workers.tasks.permit_automation._finalize_permit_result",
                fake_finalize,
            ),
            patch(
                "src.workers.tasks.permit_retry._notify_retry_outcome",
                _noop_notify,
            ),
        ):
            from src.workers.tasks.permit_retry import _run_permit_retry

            result = await _run_permit_retry(job.id, task_id="task-success-1")

        assert result == {"success": True, "message": "Permit fetched.", "error": None}
        assert captured["carrier_id"] == carrier.id
        assert captured["vehicle_id"] == vehicle.id
        assert captured["permit_type"] == "oregon"
        # requested_by was None on the job — falls back to 0, not a crash.
        assert captured["user_id"] == 0
        assert captured["auto_retry"] is True
        assert captured["task_id"] == "task-success-1"

    async def test_falls_back_to_zero_only_when_no_requester_was_recorded(self, db):
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _pending_job(db, carrier, vehicle, requested_by=None)
        job.requested_by = 42
        await job.save(db)

        captured: dict = {}

        async def fake_get_document_browser(
            carrier_id, permit_type, vehicle_id, user_id, **kwargs
        ):
            captured["user_id"] = user_id
            return {"success": True, "message": "ok"}

        async def fake_finalize(result, **kwargs):
            return result

        with (
            patch(
                "src.workers.tasks.permit_retry.get_async_db", lambda: _db_context(db)
            ),
            patch(
                "src.workers.tasks.permit_automation._get_document_browser",
                fake_get_document_browser,
            ),
            patch(
                "src.workers.tasks.permit_automation._finalize_permit_result",
                fake_finalize,
            ),
            patch(
                "src.workers.tasks.permit_retry._notify_retry_outcome",
                _noop_notify,
            ),
        ):
            from src.workers.tasks.permit_retry import _run_permit_retry

            await _run_permit_retry(job.id, task_id="task-requester-1")

        assert captured["user_id"] == 42


class TestRunPermitRetryFailure:
    async def test_an_unhandled_exception_is_converted_to_a_structured_result(self, db):
        """A crash inside the document fetch must not escape the task — the
        beat sweep and the notification path both expect a dict back, never
        a raised exception."""
        carrier, vehicle = await _carrier_and_vehicle(db)
        job = await _pending_job(db, carrier, vehicle)

        async def boom(*args, **kwargs):
            raise RuntimeError("browser session crashed")

        async def fake_unexpected_failure_result(exc, **kwargs):
            return {
                "success": False,
                "error": "automation_error",
                "message": str(exc),
            }

        with (
            patch(
                "src.workers.tasks.permit_retry.get_async_db", lambda: _db_context(db)
            ),
            patch(
                "src.workers.tasks.permit_automation._get_document_browser",
                boom,
            ),
            patch(
                "src.workers.tasks.permit_automation._unexpected_failure_result",
                fake_unexpected_failure_result,
            ),
            patch(
                "src.workers.tasks.permit_retry._notify_retry_outcome",
                _noop_notify,
            ),
        ):
            from src.workers.tasks.permit_retry import _run_permit_retry

            result = await _run_permit_retry(job.id, task_id="task-crash-1")

        assert result["success"] is False
        assert result["error"] == "automation_error"
        assert "browser session crashed" in result["message"]


class TestNotifyRetryOutcomePersistence:
    """Review follow-up: notify_permit_retry_result only db.add()s +
    flush()es the notification row — it relies on the caller to commit.
    get_async_db() never commits on exit, so without an explicit commit in
    _notify_retry_outcome the row would be flushed then discarded when the
    session closes and the operator would never actually see it."""

    async def test_the_outcome_notification_is_actually_persisted(self, db):
        from fleetmule_core.models.notification import UserNotification
        from sqlmodel import select

        from src.workers.tasks.permit_retry import _notify_retry_outcome

        carrier, vehicle = await _carrier_and_vehicle(db)

        with patch(
            "src.workers.tasks.permit_retry.get_async_db", lambda: _db_context(db)
        ):
            await _notify_retry_outcome(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type="oregon",
                user_id=99,
                result={"success": False, "failure": {"title": "Retry failed"}},
            )

        rows = (
            (
                await db.execute(
                    select(UserNotification).where(
                        UserNotification.user_id == 99,
                        UserNotification.entity_type == "vehicle",
                        UserNotification.entity_id == vehicle.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1
        assert rows[0].client_id == carrier.id
