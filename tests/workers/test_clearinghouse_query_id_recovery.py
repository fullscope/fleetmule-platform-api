"""Regression tests: a submitted Clearinghouse query must never be untrackable.

Production incident (driver 6581): the full query WAS submitted to FMCSA but
extracting its query id timed out. The task returned plain ``success: True``
with ``query_id=None``, the driver was stored ``consent_requested`` with a NULL
query id, and the consent poll — which filtered on a non-null id — never saw
that driver again. The user, seeing nothing useful, resubmitted and burned a
second query token.

Covered here:
  (a) a submit with ``query_id=None`` does NOT report plain success, keeps the
      driver in ``consent_requested``, and surfaces the distinct do-not-resubmit
      message + ``clearinghouse_query_id_missing_after_submit`` error log;
  (b) the poll now selects ``consent_requested`` drivers with a NULL query id
      and backfills the id by driver identity;
  (c) a normally-tracked resolved consent still notifies.

``DriverQueryLookup`` is patched with ``create=True`` because the pinned
fleetmule-core in this venv predates it (see the release note in the PR).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# (a) _run_check — submitted but no tracking id
# ---------------------------------------------------------------------------


class TestRunCheckQueryIdMissing:
    def _make_driver(self):
        driver = MagicMock()
        driver.id = 6581
        driver.client_id = 6
        driver.first_name = "Lorenzo"
        driver.last_name = "Gastelum"
        driver.license_number = "B1234567"
        driver.license_state = "CA"
        driver.date_of_birth = MagicMock(month=5, day=9, year=1979)
        driver.clearinghouse_query_id = None
        driver.save = AsyncMock()
        return driver

    def _make_mocks(self, *, query_id, query_id_missing):
        result = MagicMock()
        result.success = True
        result.cancelled = False
        result.message = "Full query consent request sent."
        result.submission_status = "consent_requested"
        result.result = "pending"
        result.query_id = query_id
        result.query_id_missing = query_id_missing
        result.screenshot_bytes = None
        result.pdf_bytes = None

        service = MagicMock()
        service.is_configured.return_value = True
        service.run_check = AsyncMock(return_value=result)

        db_ctx = MagicMock()
        db_ctx.__aenter__ = AsyncMock(return_value=MagicMock())
        db_ctx.__aexit__ = AsyncMock(return_value=False)

        activity = MagicMock()
        activity.save = AsyncMock()
        return service, db_ctx, activity

    async def _run(self, *, query_id, query_id_missing, driver, logger):
        from src.workers.tasks.clearinghouse_browser import _run_check

        service, db_ctx, activity = self._make_mocks(
            query_id=query_id, query_id_missing=query_id_missing
        )

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch("src.workers.async_bridge.get_async_db", return_value=db_ctx),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=activity,
            ),
            patch("src.workers.tasks.clearinghouse_browser.logger", new=logger),
        ):
            return await _run_check(driver_id=6581, query_type="full", user_id="42")

    async def test_missing_query_id_is_not_reported_as_plain_success(self):
        driver = self._make_driver()
        logger = MagicMock()

        result = await self._run(
            query_id=None, query_id_missing=True, driver=driver, logger=logger
        )

        assert result["success"] is False
        assert result["submitted"] is True
        assert result["do_not_resubmit"] is True
        assert result["query_id_missing"] is True
        assert result["query_id"] is None
        assert "do not resubmit" in result["message"].lower()

    async def test_missing_query_id_keeps_driver_consent_requested(self):
        from src.workers.tasks.clearinghouse_browser import QUERY_ID_MISSING_MESSAGE

        driver = self._make_driver()

        await self._run(
            query_id=None, query_id_missing=True, driver=driver, logger=MagicMock()
        )

        # The query EXISTS at FMCSA — it must not be downgraded to error/failed
        # (which would invite a duplicate submission).
        assert driver.clearinghouse_submission_status == "consent_requested"
        assert driver.clearinghouse_query_id is None
        assert driver.clearinghouse_error_message == QUERY_ID_MISSING_MESSAGE
        driver.save.assert_awaited()

    async def test_missing_query_id_logs_error_event_with_driver_id(self):
        driver = self._make_driver()
        logger = MagicMock()

        await self._run(
            query_id=None, query_id_missing=True, driver=driver, logger=logger
        )

        events = [
            call
            for call in logger.error.call_args_list
            if call.args
            and call.args[0] == "clearinghouse_query_id_missing_after_submit"
        ]
        assert len(events) == 1
        assert events[0].kwargs["driver_id"] == 6581

    async def test_captured_query_id_still_reports_normal_success(self):
        driver = self._make_driver()
        logger = MagicMock()

        result = await self._run(
            query_id="lorenzo-uuid",
            query_id_missing=False,
            driver=driver,
            logger=logger,
        )

        assert result["success"] is True
        assert result["query_id"] == "lorenzo-uuid"
        assert "query_id_missing" not in result
        assert driver.clearinghouse_query_id == "lorenzo-uuid"
        assert driver.clearinghouse_error_message is None
        assert not [
            call
            for call in logger.error.call_args_list
            if call.args
            and call.args[0] == "clearinghouse_query_id_missing_after_submit"
        ]


# ---------------------------------------------------------------------------
# (b)/(c) consent poll — reconciliation of drivers with a NULL query id
# ---------------------------------------------------------------------------


class TestConsentPollBackfillsMissingQueryId:
    def _make_driver(self, *, query_id):
        driver = MagicMock()
        driver.id = 6581
        driver.client_id = 6
        driver.first_name = "Lorenzo"
        driver.last_name = "Gastelum"
        driver.license_number = "B-1234567"
        driver.clearinghouse_query_id = query_id
        driver.lifecycle_stage = None
        driver.save = AsyncMock()
        return driver

    def _make_db(self, pending_drivers):
        """DB whose two exec() calls yield pending drivers then no stale ones."""

        def _exec_result(items):
            r = MagicMock()
            r.all.return_value = items
            return r

        db = MagicMock()
        db.exec = AsyncMock(
            side_effect=[_exec_result(pending_drivers), _exec_result([])]
        )
        db_ctx = MagicMock()
        db_ctx.__aenter__ = AsyncMock(return_value=db)
        db_ctx.__aexit__ = AsyncMock(return_value=False)
        return db, db_ctx

    def _make_service(self, *, found, pending_results):
        service = MagicMock()
        service.is_configured.return_value = True
        service.find_query_ids = AsyncMock(return_value=found)
        service.check_pending_queries = AsyncMock(return_value=pending_results)
        return service

    def _pending_result(self, query_id, *, resolved, result=None):
        return SimpleNamespace(
            query_id=query_id,
            resolved=resolved,
            result=result,
            screenshot_bytes=None,
            pdf_bytes=None,
            indeterminate=False,
        )

    async def _poll(self, *, db_ctx, service, review):
        activity = MagicMock()
        activity.save = AsyncMock()

        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverQueryLookup",
                new=SimpleNamespace,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=AsyncMock(return_value="s3://ch/card.png"),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
                new=review,
            ),
            patch(
                "fleetmule_core.services.hiring_service.maybe_auto_advance",
                new=AsyncMock(),
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=activity,
            ),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            await _poll_clearinghouse_consents()

    async def test_selection_no_longer_filters_out_null_query_ids(self):
        driver = self._make_driver(query_id=None)
        db, db_ctx = self._make_db([driver])
        service = self._make_service(found={"6581": None}, pending_results=[])

        await self._poll(db_ctx=db_ctx, service=service, review=MagicMock())

        pending_stmt = str(db.exec.await_args_list[0].args[0])
        assert "clearinghouse_query_id IS NOT NULL" not in pending_stmt

    async def test_backfills_query_id_and_resolves_completed_query(self):
        from fleetmule_core.models.driver import (
            ClearinghouseResult,
            ClearinghouseSubmissionStatus,
        )

        driver = self._make_driver(query_id=None)
        _, db_ctx = self._make_db([driver])
        service = self._make_service(
            found={"6581": "recovered-uuid"},
            pending_results=[
                self._pending_result(
                    "recovered-uuid",
                    resolved=True,
                    result=ClearinghouseResult.not_prohibited.value,
                )
            ],
        )
        review = MagicMock()

        await self._poll(db_ctx=db_ctx, service=service, review=review)

        # Identity lookup used the driver's name + CDL.
        lookup = service.find_query_ids.await_args.args[0][0]
        assert lookup.key == "6581"
        assert lookup.last_name == "Gastelum"
        assert lookup.cdl_number == "B-1234567"

        # Backfilled, then tracked and resolved in the same cycle.
        assert driver.clearinghouse_query_id == "recovered-uuid"
        assert service.check_pending_queries.await_args.args[0] == ["recovered-uuid"]
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.completed
        )
        assert driver.clearinghouse_result == ClearinghouseResult.not_prohibited
        review.delay.assert_called_once()
        assert review.delay.call_args.kwargs["send_notification"] is True

    async def test_unreconciled_driver_stays_consent_requested(self):
        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        driver = self._make_driver(query_id=None)
        _, db_ctx = self._make_db([driver])
        service = self._make_service(found={"6581": None}, pending_results=[])
        review = MagicMock()

        await self._poll(db_ctx=db_ctx, service=service, review=review)

        # Nothing found this cycle — the query still exists at FMCSA, so the
        # driver must stay pending (and retry) rather than flip to error.
        assert driver.clearinghouse_query_id is None
        assert (
            driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.completed
        )
        review.delay.assert_not_called()

    async def test_tracked_driver_skips_reconciliation_and_still_notifies(self):
        from fleetmule_core.models.driver import (
            ClearinghouseResult,
            ClearinghouseSubmissionStatus,
        )

        driver = self._make_driver(query_id="known-uuid")
        _, db_ctx = self._make_db([driver])
        service = self._make_service(
            found={},
            pending_results=[
                self._pending_result(
                    "known-uuid",
                    resolved=True,
                    result=ClearinghouseResult.not_prohibited.value,
                )
            ],
        )
        review = MagicMock()

        await self._poll(db_ctx=db_ctx, service=service, review=review)

        service.find_query_ids.assert_not_awaited()
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.completed
        )
        review.delay.assert_called_once()
        assert review.delay.call_args.kwargs["send_notification"] is True
