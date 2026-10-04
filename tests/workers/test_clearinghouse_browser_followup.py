"""Browser-path Clearinghouse outcomes reach the same follow-up as the other
result paths (P4R-25): review/notification, urgent prohibited handling, task for
queries that end without a result, and no duplicates on a re-run."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

FOLLOWUP = "src.services.clearinghouse_result_followup"


def _driver():
    d = MagicMock()
    d.license_number = "CDL123"
    d.license_state = "CA"
    d.date_of_birth = MagicMock(month=1, day=15, year=1985)
    d.first_name = "John"
    d.last_name = "Doe"
    d.id = 1
    d.client_id = 10
    d.save = AsyncMock()
    return d


def _result(*, success=True, result="not_prohibited", query_id="q-1", error=None):
    r = MagicMock()
    r.success = success
    r.cancelled = False
    r.message = "done"
    r.error = error
    r.submission_status = "completed" if success else None
    r.result = result if success else None
    r.query_id = query_id
    r.screenshot_bytes = None
    r.pdf_bytes = None
    return r


class _Harness:
    """Patches everything _run_check touches and records the follow-ups."""

    def __init__(self, result, *, claim=True):
        self.driver = _driver()
        self.claim = claim
        service = MagicMock()
        service.is_configured.return_value = True
        service.run_check = AsyncMock(return_value=result)
        self.service = service
        self.db = MagicMock()
        self.db.rollback = AsyncMock()
        self.db.commit = AsyncMock()
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=self.db)
        ctx.__aexit__ = AsyncMock(return_value=False)
        self.ctx = ctx
        activity = MagicMock()
        activity.save = AsyncMock()
        self.activity = activity
        self.prohibited = AsyncMock(return_value=True)
        self.not_completed = AsyncMock(return_value=True)
        self.review = MagicMock()
        self.release = MagicMock()
        self.notify = AsyncMock()

    def __enter__(self):
        self.stack = ExitStack()
        p = self.stack.enter_context
        p(
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=self.driver),
            )
        )
        p(
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=self.service,
            )
        )
        p(
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            )
        )
        p(patch("src.workers.async_bridge.get_async_db", return_value=self.ctx))
        p(
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=self.activity,
            )
        )
        p(
            patch(
                "fleetmule_core.services.hiring_service.maybe_auto_advance",
                new=AsyncMock(),
            )
        )
        p(patch(f"{FOLLOWUP}.claim_result_once", return_value=self.claim))
        p(patch(f"{FOLLOWUP}.release_result_claim", new=self.release))
        p(patch(f"{FOLLOWUP}.handle_prohibited_result", new=self.prohibited))
        p(patch(f"{FOLLOWUP}.handle_not_completed", new=self.not_completed))
        p(
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review.delay",
                new=self.review,
            )
        )
        p(
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new=self.notify,
            )
        )
        return self

    def __exit__(self, *exc):
        self.stack.close()


async def _run(query_type="full"):
    from src.workers.tasks.clearinghouse_browser import _run_check

    return await _run_check(
        driver_id=1, query_type=query_type, user_id="42", task_id="task-1"
    )


class TestCompletedResults:
    async def test_full_not_prohibited_runs_review_with_notification(self):
        with _Harness(_result(result="not_prohibited")) as h:
            out = await _run()

        assert out["success"] is True
        h.review.assert_called_once_with(
            driver_id=1, screening_type="clearinghouse", send_notification=True
        )
        h.prohibited.assert_not_awaited()

    async def test_full_prohibited_is_urgent_and_review_sends_no_second_notice(self):
        with _Harness(_result(result="prohibited")) as h:
            await _run()

        h.prohibited.assert_awaited_once()
        assert h.prohibited.await_args.kwargs["query_type"] == "full"
        h.review.assert_called_once_with(
            driver_id=1, screening_type="clearinghouse", send_notification=False
        )

    async def test_limited_not_prohibited_notifies_directly_as_passed(self):
        with _Harness(_result(result="not_prohibited")) as h:
            await _run("limited")

        h.notify.assert_awaited_once()
        assert h.notify.await_args.kwargs["passed"] is True
        assert h.notify.await_args.kwargs["screening_type"] == "Clearinghouse"
        h.review.assert_not_called()  # the review reads the full result only

    async def test_limited_prohibited_is_urgent_without_a_passed_notice(self):
        with _Harness(_result(result="prohibited")) as h:
            await _run("limited")

        h.prohibited.assert_awaited_once()
        h.notify.assert_not_awaited()
        h.review.assert_not_called()

    async def test_redelivered_run_does_not_notify_twice(self):
        with _Harness(_result(result="prohibited"), claim=False) as h:
            out = await _run()

        assert out["success"] is True
        h.prohibited.assert_not_awaited()
        h.notify.assert_not_awaited()
        h.review.assert_not_called()

    async def test_followup_failure_never_fails_the_recorded_result(self):
        with _Harness(_result(result="prohibited")) as h:
            h.prohibited.side_effect = RuntimeError("boom")
            out = await _run()

        assert out["success"] is True
        h.db.rollback.assert_awaited()

    async def test_followup_failure_releases_the_claim(self):
        from src.services import clearinghouse_result_followup as f

        with _Harness(_result(result="prohibited")) as h:
            h.prohibited.side_effect = RuntimeError("boom")
            await _run()

        h.release.assert_called_once()
        assert h.release.call_args.args[1] == f.result_claim_key(1, "full", "q-1")

    async def test_successful_followup_keeps_the_claim(self):
        with _Harness(_result(result="prohibited")) as h:
            await _run()

        h.release.assert_not_called()

    async def test_deduped_run_does_not_release_the_other_runs_claim(self):
        with _Harness(_result(result="prohibited"), claim=False) as h:
            await _run()

        h.release.assert_not_called()

    async def test_claim_key_falls_back_to_task_id_without_a_query_id(self):
        from src.services import clearinghouse_result_followup as f

        with _Harness(_result(result="not_prohibited", query_id=None)) as h:
            with patch.object(f, "claim_result_once", return_value=True) as claim:
                await _run()

        assert claim.call_args.args[1] == f.result_claim_key(1, "full", "task-1")
        h.review.assert_called_once()

    async def test_pending_submission_is_not_a_result(self):
        r = _result(result=None)
        r.submission_status = "consent_requested"
        with _Harness(r) as h:
            await _run()

        h.review.assert_not_called()
        h.prohibited.assert_not_awaited()
        h.notify.assert_not_awaited()

    @pytest.mark.parametrize("result_value", ["not_prohibited", "not_found"])
    async def test_non_prohibited_results_never_take_the_urgent_path(
        self, result_value
    ):
        with _Harness(_result(result=result_value)) as h:
            await _run()

        h.prohibited.assert_not_awaited()


class TestQueriesWithoutAResult:
    async def test_portal_failure_opens_task_and_notice(self):
        r = _result(success=False, error="Driver information does not match")
        with _Harness(r) as h:
            out = await _run()

        assert out["success"] is False
        h.not_completed.assert_awaited_once()
        kwargs = h.not_completed.await_args.kwargs
        assert kwargs["reason"] == "query_failed"
        assert kwargs["query_type"] == "full"
        h.review.assert_not_called()

    async def test_permanent_task_failure_opens_task_and_notice(self):
        from src.workers.tasks.clearinghouse_browser import _mark_driver_error

        with _Harness(_result()) as h:
            await _mark_driver_error(1, "full", "Playwright timeout on #selector")

        h.not_completed.assert_awaited_once()
        # Sanitised: raw automation text never reaches the task or notice.
        assert "selector" not in h.not_completed.await_args.kwargs["detail"]

    async def test_not_completed_failure_is_swallowed(self):
        from src.workers.tasks.clearinghouse_browser import _mark_driver_error

        with _Harness(_result()) as h:
            h.not_completed.side_effect = RuntimeError("boom")
            await _mark_driver_error(1, "full", "x")  # must not raise

        h.db.rollback.assert_awaited()
