"""Unit tests for Clearinghouse Celery tasks.

Tests Celery task metadata (retry config, time limits, queue routing)
and constants for the two Clearinghouse worker tasks:
- clearinghouse_browser.run_clearinghouse_check
- clearinghouse_consent_poll.poll_clearinghouse_consents
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _no_result_followup():
    """P4R-25 follow-ups (task, notification, review enqueue, Redis claim) are
    covered in test_clearinghouse_browser_followup.py; here the DB is a mock."""
    base = "src.services.clearinghouse_result_followup"
    with (
        patch(
            "src.workers.tasks.clearinghouse_browser._follow_up_completed",
            new=AsyncMock(),
        ),
        patch(
            "src.workers.tasks.clearinghouse_browser._notify_not_completed",
            new=AsyncMock(),
        ),
        patch(f"{base}.claim_result_once", return_value=True),
        patch(f"{base}.handle_prohibited_result", new=AsyncMock()),
        patch(f"{base}.handle_not_completed", new=AsyncMock()),
        patch("src.workers.tasks.screening_ai_review.run_screening_ai_review.delay"),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new=AsyncMock(),
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# clearinghouse_browser — run_clearinghouse_check
# ---------------------------------------------------------------------------


class TestRunClearinghouseCheckMetadata:
    def test_has_max_retries(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert getattr(run_clearinghouse_check, "max_retries", None) == 3

    def test_soft_time_limit(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert getattr(run_clearinghouse_check, "soft_time_limit", None) == 540

    def test_time_limit(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert getattr(run_clearinghouse_check, "time_limit", None) == 600

    def test_runs_on_clearinghouse_queue(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert run_clearinghouse_check.queue == "clearinghouse"

    def test_has_retry_backoff(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert getattr(run_clearinghouse_check, "retry_backoff", False) is True

    def test_does_not_retry_system_exit(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        dont_retry = getattr(run_clearinghouse_check, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_task_name(self):
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert (
            run_clearinghouse_check.name
            == "src.workers.tasks.clearinghouse_browser.run_clearinghouse_check"
        )

    def test_entry_point_delegates_to_run_async(self):
        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.clearinghouse_browser.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.clearinghouse_browser import (
                run_clearinghouse_check,
            )

            try:
                run_clearinghouse_check(driver_id=1)
            except Exception:
                pass  # May raise if run_async returns None

        mock_run_async.assert_called_once()


# ---------------------------------------------------------------------------
# clearinghouse_consent_poll — poll_clearinghouse_consents
# ---------------------------------------------------------------------------


class TestPollClearinghouseConsentsMetadata:
    def test_has_autoretry(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert Exception in getattr(poll_clearinghouse_consents, "autoretry_for", ())

    def test_max_retries(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert getattr(poll_clearinghouse_consents, "max_retries", None) == 2

    def test_soft_time_limit(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert getattr(poll_clearinghouse_consents, "soft_time_limit", None) == 540

    def test_time_limit(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert getattr(poll_clearinghouse_consents, "time_limit", None) == 600

    def test_runs_on_clearinghouse_queue(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert poll_clearinghouse_consents.queue == "clearinghouse"

    def test_has_retry_backoff(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        assert getattr(poll_clearinghouse_consents, "retry_backoff", False) is True

    def test_does_not_retry_system_exit(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            poll_clearinghouse_consents,
        )

        dont_retry = getattr(poll_clearinghouse_consents, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry


class TestConsentPollConstants:
    def test_lock_key(self):
        from src.workers.tasks.clearinghouse_consent_poll import LOCK_KEY

        assert LOCK_KEY == "clearinghouse:consent_poll:lock"

    def test_lock_ttl_exceeds_time_limit(self):
        """Lock TTL must be > time_limit (600s) to avoid premature release."""
        from src.workers.tasks.clearinghouse_consent_poll import LOCK_TTL_SECONDS

        assert LOCK_TTL_SECONDS > 600

    def test_lock_ttl_is_800s(self):
        from src.workers.tasks.clearinghouse_consent_poll import LOCK_TTL_SECONDS

        assert LOCK_TTL_SECONDS == 800

    def test_stale_threshold_days(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            STALE_THRESHOLD_DAYS,
        )

        assert STALE_THRESHOLD_DAYS == 7


class TestConsentPollEarlyReturns:
    def test_skips_when_no_redis_url(self):
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = None

        with (
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.run_async"
            ) as mock_run_async,
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                poll_clearinghouse_consents,
            )

            poll_clearinghouse_consents()

        mock_run_async.assert_not_called()

    def test_skips_when_lock_held(self):
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = None  # Lock NOT acquired

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.run_async"
            ) as mock_run_async,
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                poll_clearinghouse_consents,
            )

            poll_clearinghouse_consents()

        mock_run_async.assert_not_called()

    def test_runs_when_lock_acquired(self):
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = "OK"  # Lock acquired

        def _close_coro(coro):
            coro.close()

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.run_async",
                side_effect=_close_coro,
            ) as mock_run_async,
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                poll_clearinghouse_consents,
            )

            poll_clearinghouse_consents()

        mock_run_async.assert_called_once()
        mock_redis_conn.delete.assert_called_once_with(
            "clearinghouse:consent_poll:lock"
        )


# ---------------------------------------------------------------------------
# _run_check — result.success=False guard (non-retryable failure path)
# ---------------------------------------------------------------------------


class TestRunCheckNonRetryableFailure:
    """Tests for the result.success=False guard in _run_check().

    These verify that a non-retryable Clearinghouse failure (e.g. driver info
    mismatch) returns gracefully without raising, stamps the driver with error
    status, and does not trigger a Celery retry.
    """

    def _make_driver_mock(self):
        mock_driver = MagicMock()
        mock_driver.license_number = "CDL123"
        mock_driver.license_state = "CA"
        mock_driver.date_of_birth = MagicMock(month=1, day=15, year=1985)
        mock_driver.first_name = "John"
        mock_driver.last_name = "Doe"
        mock_driver.id = 1
        mock_driver.save = AsyncMock()
        return mock_driver

    def _make_mocks(
        self,
        error_text=(
            "Driver information does not match any entries in the "
            "Clearinghouse database. Please verify the driver's name, date "
            "of birth, and CDL number/state, then try again."
        ),
    ):
        """Build all mocks needed to exercise the result.success=False path."""
        mock_result = MagicMock()
        mock_result.success = False
        mock_result.cancelled = False
        mock_result.error = error_text
        mock_result.submission_status = None
        mock_result.result = None
        mock_result.screenshot_bytes = None
        mock_result.pdf_bytes = None

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.run_check = AsyncMock(return_value=mock_result)

        mock_db = MagicMock()
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_activity = MagicMock()
        mock_activity.save = AsyncMock()

        return mock_service, mock_db_ctx, mock_activity

    async def test_success_false_returns_dict_not_raises(self):
        """result.success=False must return a failure dict, never raise."""
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = self._make_driver_mock()
        mock_service, mock_db_ctx, mock_activity = self._make_mocks()

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            # DriverInfo is imported locally inside _run_check; patch it at its
            # source so the local `from ... import DriverInfo` picks up the mock.
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
        ):
            result = await _run_check(driver_id=1, query_type="full", user_id="42")

        # Whitelisted business-outcome message — passed through unchanged.
        assert result == {
            "success": False,
            "error": (
                "Driver information does not match any entries in the "
                "Clearinghouse database. Please verify the driver's name, "
                "date of birth, and CDL number/state, then try again."
            ),
        }

    async def test_success_false_stamps_driver_error_status(self):
        """result.success=False must stamp the driver with error status fields."""
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = self._make_driver_mock()
        mock_service, mock_db_ctx, mock_activity = self._make_mocks()

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
        ):
            await _run_check(driver_id=1, query_type="full", user_id="42")

        # Verify error status fields were written before save()
        assert mock_driver.clearinghouse_status is not None
        assert mock_driver.clearinghouse_submission_status is not None
        assert mock_driver.clearinghouse_queried_at is not None
        assert mock_driver.clearinghouse_error_message == (
            "Driver information does not match any entries in the "
            "Clearinghouse database. Please verify the driver's name, "
            "date of birth, and CDL number/state, then try again."
        )
        mock_driver.save.assert_called()

    def test_success_false_does_not_call_self_retry(self):
        """run_clearinghouse_check must NOT call self.retry() on a graceful failure."""
        failure_dict = {"success": False, "error": "mismatch"}

        with patch(
            "src.workers.tasks.clearinghouse_browser.run_async",
            return_value=failure_dict,
        ):
            from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

            mock_self = MagicMock()
            # __wrapped__ lives on the Celery task class. Accessing it through
            # the instance triggers the descriptor protocol and binds the task
            # itself as `self`, so we'd pass mock_self into `driver_id`. Pull
            # it off the class to get the raw function and bind mock_self
            # ourselves.
            raw_fn = run_clearinghouse_check.__class__.__wrapped__  # type: ignore[attr-defined]
            result = raw_fn(
                mock_self,
                driver_id=1,
                query_type="full",
                user_id=None,
                employer_usdot=None,
            )

        assert result == failure_dict
        mock_self.retry.assert_not_called()


# ---------------------------------------------------------------------------
# _run_check — PDF upload on success path
# ---------------------------------------------------------------------------


class TestRunCheckPdfUpload:
    """Tests for the PDF upload path in _run_check() when result.success=True."""

    def _make_driver_mock(self):
        mock_driver = MagicMock()
        mock_driver.license_number = "CDL123"
        mock_driver.license_state = "CA"
        mock_driver.date_of_birth = MagicMock(month=1, day=15, year=1985)
        mock_driver.first_name = "John"
        mock_driver.last_name = "Doe"
        mock_driver.id = 1
        mock_driver.client_id = 10
        mock_driver.save = AsyncMock()
        return mock_driver

    def _make_success_mocks(self, *, pdf_bytes=None, screenshot_bytes=None):
        """Build mocks for a successful Clearinghouse check with optional PDF."""
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.cancelled = False
        mock_result.message = "Limited query completed."
        mock_result.submission_status = "completed"
        mock_result.result = "not_prohibited"
        mock_result.query_id = "abc-123"
        mock_result.screenshot_bytes = screenshot_bytes
        mock_result.pdf_bytes = pdf_bytes

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.run_check = AsyncMock(return_value=mock_result)

        mock_db = MagicMock()
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_activity = MagicMock()
        mock_activity.save = AsyncMock()

        return mock_service, mock_db, mock_db_ctx, mock_activity

    async def test_uploads_pdf_when_pdf_bytes_present(self):
        """When result.pdf_bytes is set, upload_clearinghouse_pdf must be called."""
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = self._make_driver_mock()
        pdf_data = b"%PDF-1.4 test"
        mock_service, _, mock_db_ctx, mock_activity = self._make_success_mocks(
            pdf_bytes=pdf_data,
        )
        mock_upload_pdf = AsyncMock(return_value="s3://fake-key.pdf")

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_pdf",
                new=mock_upload_pdf,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=AsyncMock(return_value="s3://fake-key.png"),
            ),
        ):
            result = await _run_check(driver_id=1, query_type="limited", user_id="42")

        assert result["success"] is True
        mock_upload_pdf.assert_awaited_once()
        call_kwargs = mock_upload_pdf.call_args
        assert call_kwargs.kwargs["pdf_bytes"] == pdf_data
        assert call_kwargs.kwargs["uploaded_by_id"] == "42"

    async def test_skips_pdf_upload_when_no_pdf_bytes(self):
        """When result.pdf_bytes is None, upload_clearinghouse_pdf must NOT be called."""
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = self._make_driver_mock()
        mock_service, _, mock_db_ctx, mock_activity = self._make_success_mocks(
            pdf_bytes=None,
        )
        mock_upload_pdf = AsyncMock()

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_pdf",
                new=mock_upload_pdf,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=AsyncMock(return_value="s3://fake-key.png"),
            ),
        ):
            result = await _run_check(driver_id=1, query_type="limited", user_id="42")

        assert result["success"] is True
        mock_upload_pdf.assert_not_awaited()

    async def test_pdf_upload_failure_does_not_block_task(self):
        """If upload_clearinghouse_pdf raises, the task must still succeed."""
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = self._make_driver_mock()
        mock_service, _, mock_db_ctx, mock_activity = self._make_success_mocks(
            pdf_bytes=b"%PDF-1.4 test",
        )
        mock_upload_pdf = AsyncMock(side_effect=RuntimeError("S3 upload failed"))

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_pdf",
                new=mock_upload_pdf,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=AsyncMock(return_value="s3://fake-key.png"),
            ),
        ):
            result = await _run_check(driver_id=1, query_type="limited", user_id="42")

        # Task succeeds despite PDF upload failure
        assert result["success"] is True
        mock_upload_pdf.assert_awaited_once()


# ---------------------------------------------------------------------------
# Login.gov security-check (device-recognition) — NON-retryable handling
# ---------------------------------------------------------------------------


class TestRunClearinghouseCheckSecurityCheck:
    """run_clearinghouse_check must treat a security-check failure as terminal.

    When Login.gov no longer recognises the browser/device it raises
    ClearinghouseSecurityCheckError. The task must NOT self.retry(), must stamp
    the driver as error, and must return a distinct security_check_failed dict.
    """

    def test_security_check_does_not_retry_and_marks_error(self):
        from fleetmule_core.integrations.clearinghouse import (
            ClearinghouseSecurityCheckError,
        )

        exc = ClearinghouseSecurityCheckError()
        calls: list[int] = []

        def _run_async_side_effect(coro):
            # Close the coroutine to avoid "never awaited" warnings.
            coro.close()
            calls.append(1)
            if len(calls) == 1:
                # First call is _run_check → raises the security-check error.
                raise exc
            # Second call is _mark_driver_error → succeeds.
            return None

        with patch(
            "src.workers.tasks.clearinghouse_browser.run_async",
            side_effect=_run_async_side_effect,
        ):
            from src.workers.tasks.clearinghouse_browser import (
                run_clearinghouse_check,
            )

            mock_self = MagicMock()
            raw_fn = run_clearinghouse_check.__class__.__wrapped__  # type: ignore[attr-defined]
            result = raw_fn(
                mock_self,
                driver_id=1,
                query_type="full",
                user_id=None,
                employer_usdot=None,
            )

        assert result["success"] is False
        assert result["security_check_failed"] is True
        # Must NOT retry (device trust is a shared, operator-fixed condition).
        mock_self.retry.assert_not_called()
        # _run_check raised, _mark_driver_error ran → two run_async calls.
        assert len(calls) == 2


class TestCancelClearinghouseQuerySecurityCheck:
    """cancel_clearinghouse_query must not retry on a security-check failure."""

    def test_security_check_does_not_retry(self):
        from fleetmule_core.integrations.clearinghouse import (
            ClearinghouseSecurityCheckError,
        )

        exc = ClearinghouseSecurityCheckError()

        def _raise(coro):
            coro.close()
            raise exc

        with patch(
            "src.workers.tasks.clearinghouse_browser.run_async",
            side_effect=_raise,
        ):
            from src.workers.tasks.clearinghouse_browser import (
                cancel_clearinghouse_query,
            )

            mock_self = MagicMock()
            raw_fn = cancel_clearinghouse_query.__class__.__wrapped__  # type: ignore[attr-defined]
            result = raw_fn(
                mock_self,
                driver_id=1,
                query_type="full",
                query_id="q-1",
                user_id=None,
            )

        assert result["success"] is False
        assert result["security_check_failed"] is True
        assert result["query_id"] == "q-1"
        mock_self.retry.assert_not_called()


class TestConsentPollSecurityCheck:
    """_poll_clearinghouse_consents must skip (not raise, not mark error) when a
    security-check failure occurs during the shared login."""

    async def test_skips_cycle_without_marking_drivers_error(self):
        from fleetmule_core.integrations.clearinghouse import (
            ClearinghouseSecurityCheckError,
        )

        exc = ClearinghouseSecurityCheckError()

        mock_driver = MagicMock()
        mock_driver.id = 1
        mock_driver.clearinghouse_query_id = "q-1"
        mock_driver.save = AsyncMock()

        mock_exec_result = MagicMock()
        mock_exec_result.all.return_value = [mock_driver]
        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_exec_result)
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.check_pending_queries = AsyncMock(side_effect=exc)

        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            # Must return normally (no re-raise → no Celery autoretry).
            await _poll_clearinghouse_consents()

        mock_service.check_pending_queries.assert_awaited_once()
        # Pending drivers' consent state must be left untouched.
        mock_driver.save.assert_not_called()


# ---------------------------------------------------------------------------
# _poll_clearinghouse_consents — indeterminate vs. resolved result handling
# ---------------------------------------------------------------------------


class ConsentPollFakes:
    """Fake db / service / driver builders shared by the consent-poll suites.

    Deliberately NOT named ``Test*``: pytest collects only ``Test*`` classes, so
    a mixin keeps the reuse without a second suite re-running the first one's
    cases.
    """

    def _pending_result(
        self,
        query_id,
        *,
        resolved,
        result=None,
        screenshot_bytes=None,
        indeterminate=False,
    ):
        from types import SimpleNamespace

        return SimpleNamespace(
            query_id=query_id,
            resolved=resolved,
            result=result,
            screenshot_bytes=screenshot_bytes,
            pdf_bytes=None,
            indeterminate=indeterminate,
        )

    def _make_driver(self, query_id):
        mock_driver = MagicMock()
        mock_driver.id = 4386
        mock_driver.client_id = 6
        mock_driver.clearinghouse_query_id = query_id
        mock_driver.status = None
        mock_driver.save = AsyncMock()
        return mock_driver

    def _make_db(self, pending_drivers):
        """DB whose two exec() calls yield pending drivers then no stale ones."""

        def _exec_result(items):
            r = MagicMock()
            r.all.return_value = items
            return r

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(
            side_effect=[_exec_result(pending_drivers), _exec_result([])]
        )
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)
        return mock_db_ctx

    def _make_service(self, pending_results):
        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.check_pending_queries = AsyncMock(return_value=pending_results)
        return mock_service


class TestConsentPollIndeterminate(ConsentPollFakes):
    """The poll must only advance/notify drivers whose consent truly resolved.

    An indeterminate card (non-warning but no scrapeable result) must NOT mark
    the driver resolved and must NOT enqueue run_screening_ai_review — but it
    MUST persist the screenshot artifact. A genuinely mapped result must do the
    opposite: advance the driver and enqueue the AI review + notification.
    """

    async def test_indeterminate_does_not_resolve_or_notify(self):
        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        driver = self._make_driver("q-indeterminate")
        pending = self._pending_result(
            "q-indeterminate",
            resolved=False,
            result=None,
            screenshot_bytes=b"png-bytes",
            indeterminate=True,
        )
        mock_db_ctx = self._make_db([driver])
        mock_service = self._make_service([pending])
        mock_upload = AsyncMock(return_value="s3://ch/indeterminate.png")
        mock_review = MagicMock()

        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=mock_upload,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
                new=mock_review,
            ),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            await _poll_clearinghouse_consents()

        # Screenshot artifact persisted exactly when parsing failed.
        mock_upload.assert_awaited_once()
        assert mock_upload.call_args.kwargs["screenshot_bytes"] == b"png-bytes"
        # Driver NOT advanced and AI review / notification NOT enqueued.
        mock_review.delay.assert_not_called()
        assert (
            driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.completed
        )

    async def test_resolved_result_advances_and_notifies(self):
        from fleetmule_core.models.driver import (
            ClearinghouseResult,
            ClearinghouseSubmissionStatus,
        )

        driver = self._make_driver("q-resolved")
        pending = self._pending_result(
            "q-resolved",
            resolved=True,
            result=ClearinghouseResult.not_prohibited.value,
            screenshot_bytes=None,
        )
        mock_db_ctx = self._make_db([driver])
        mock_service = self._make_service([pending])
        mock_upload = AsyncMock()
        mock_review = MagicMock()
        mock_auto_advance = AsyncMock()
        mock_activity = MagicMock()
        mock_activity.save = AsyncMock()

        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=mock_upload,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
                new=mock_review,
            ),
            patch(
                "fleetmule_core.services.hiring_service.maybe_auto_advance",
                new=mock_auto_advance,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            await _poll_clearinghouse_consents()

        # Driver advanced to completed and AI review + notification enqueued.
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.completed
        )
        assert driver.clearinghouse_result == ClearinghouseResult.not_prohibited
        mock_review.delay.assert_called_once()
        assert mock_review.delay.call_args.kwargs["send_notification"] is True
        assert mock_review.delay.call_args.kwargs["screening_type"] == "clearinghouse"


# ---------------------------------------------------------------------------
# _poll_clearinghouse_consents — terminal FMCSA outcomes with NO result
#
# Regression for the 2026-09-01/02 alarm storm: driver 8941 refused consent on
# the FMCSA portal, the poller had no branch for it, and the driver stayed in
# consent_requested — retried 129 times over ~18h, logging an ERROR (and thus
# re-firing the clearinghouse-consent-stuck alarm) every ~8 minutes.
#
# The same stranding happens when a consent request is cancelled from inside the
# Clearinghouse portal rather than through our own cancel flow.
# ---------------------------------------------------------------------------


class TestConsentPollTerminalNoResult(ConsentPollFakes):
    """Reuses the fake db/service/driver builders from the indeterminate suite."""

    async def _run(self, driver, pending, mock_review, mock_upload=None):
        mock_db_ctx = self._make_db([driver])
        mock_service = self._make_service([pending])
        mock_upload = mock_upload or AsyncMock(return_value="s3://ch/terminal.png")
        mock_auto_advance = AsyncMock()
        mock_activity = MagicMock()
        mock_activity.save = AsyncMock()

        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.screenshot.upload_clearinghouse_screenshot",
                new=mock_upload,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
                new=mock_review,
            ),
            patch(
                "fleetmule_core.services.hiring_service.maybe_auto_advance",
                new=mock_auto_advance,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=mock_activity,
            ),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            await _poll_clearinghouse_consents()

        return mock_auto_advance, mock_activity

    @pytest.mark.parametrize(
        ("portal_result", "reason"),
        [("consent_refused", "consent_refused"), ("cancelled", "query_cancelled")],
    )
    async def test_refused_or_cancelled_consent_opens_task_and_notice(
        self, portal_result, reason
    ):
        """H-035: a query that ends without a result needs a human decision."""
        driver = self._make_driver("q-h035")
        pending = self._pending_result(
            "q-h035", resolved=True, result=portal_result, screenshot_bytes=None
        )
        handler = AsyncMock()

        with patch(
            "src.services.clearinghouse_result_followup.handle_not_completed",
            new=handler,
        ):
            await self._run(driver, pending, MagicMock())

        handler.assert_awaited_once()
        assert handler.await_args.kwargs["reason"] == reason
        assert handler.await_args.kwargs["driver"] is driver

    async def test_consent_refused_resolves_driver_out_of_consent_requested(self):
        from fleetmule_core.models.driver import (
            ClearinghouseResult,
            ClearinghouseStatus,
            ClearinghouseSubmissionStatus,
        )

        driver = self._make_driver("8cf9079f-f719-4588-b861-fbed96e0ee61")
        pending = self._pending_result(
            "8cf9079f-f719-4588-b861-fbed96e0ee61",
            resolved=True,
            result=ClearinghouseResult.consent_refused.value,
            screenshot_bytes=b"png-bytes",
        )
        mock_review = MagicMock()

        mock_auto_advance, mock_activity = await self._run(driver, pending, mock_review)

        # The whole point: the driver must NOT stay in consent_requested.
        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.consent_refused
        )
        assert (
            driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.consent_requested
        )
        assert driver.clearinghouse_result == ClearinghouseResult.consent_refused
        assert driver.clearinghouse_status == ClearinghouseStatus.consent_refused
        # Never recorded as a pass — this is not a compliance determination.
        assert driver.clearinghouse_result != ClearinghouseResult.not_prohibited
        assert (
            driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.completed
        )
        # A recruiter-visible reason is stored.
        assert "refused" in (driver.clearinghouse_error_message or "").lower()
        # No report exists, so no AI review and no stage auto-advance.
        mock_review.delay.assert_not_called()
        mock_auto_advance.assert_not_awaited()
        # Audit trail written.
        mock_activity.save.assert_awaited()

    async def test_portal_cancellation_resolves_driver(self):
        from fleetmule_core.models.driver import (
            ClearinghouseResult,
            ClearinghouseStatus,
            ClearinghouseSubmissionStatus,
        )

        driver = self._make_driver("q-portal-cancelled")
        pending = self._pending_result(
            "q-portal-cancelled",
            resolved=True,
            result=ClearinghouseResult.cancelled.value,
            screenshot_bytes=None,
        )
        mock_review = MagicMock()

        mock_auto_advance, _ = await self._run(driver, pending, mock_review)

        assert (
            driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.cancelled
        )
        assert driver.clearinghouse_result == ClearinghouseResult.cancelled
        assert driver.clearinghouse_status == ClearinghouseStatus.cancelled
        assert "cancelled" in (driver.clearinghouse_error_message or "").lower()
        mock_review.delay.assert_not_called()
        mock_auto_advance.assert_not_awaited()

    async def test_refusal_screenshot_is_persisted_as_evidence(self):
        from fleetmule_core.models.driver import ClearinghouseResult

        driver = self._make_driver("q-refused-shot")
        pending = self._pending_result(
            "q-refused-shot",
            resolved=True,
            result=ClearinghouseResult.consent_refused.value,
            screenshot_bytes=b"png-bytes",
        )
        mock_upload = AsyncMock(return_value="s3://ch/refused.png")

        await self._run(driver, pending, MagicMock(), mock_upload=mock_upload)

        mock_upload.assert_awaited_once()
        assert mock_upload.call_args.kwargs["screenshot_bytes"] == b"png-bytes"
        assert driver.clearinghouse_screenshot_s3_key == "s3://ch/refused.png"

    async def test_terminal_state_logs_no_error_event(self):
        """A refusal is a normal FMCSA outcome — it must not feed the alarm.

        The clearinghouse-consent-stuck CloudWatch alarm is driven by ERROR-level
        poll events. Emitting one per cycle for a permanently refused query is
        exactly what produced the 129-cycle alarm storm.
        """
        from fleetmule_core.models.driver import ClearinghouseResult

        driver = self._make_driver("q-refused-log")
        pending = self._pending_result(
            "q-refused-log",
            resolved=True,
            result=ClearinghouseResult.consent_refused.value,
            screenshot_bytes=None,
        )

        with patch(
            "src.workers.tasks.clearinghouse_consent_poll.logger"
        ) as mock_logger:
            await self._run(driver, pending, MagicMock())

        error_events = [c.args[0] for c in mock_logger.error.call_args_list if c.args]
        assert error_events == [], f"terminal state logged ERROR events: {error_events}"

        info_events = [c.args[0] for c in mock_logger.info.call_args_list if c.args]
        assert "clearinghouse_consent_terminal_no_result" in info_events

    async def test_repeat_indeterminate_cycle_does_not_re_fire_the_alarm(self):
        """An unparseable state must alarm ONCE, not every ~8-minute cycle.

        This is the residual path for a state FMCSA invents in future: the
        driver still stays pending (and the 7-day stale sweep is the backstop),
        but the ERROR event that drives the consent-stuck CloudWatch alarm is
        emitted only on the first sighting.
        """
        from src.workers.tasks.clearinghouse_consent_poll import (
            indeterminate_notice,
        )

        driver = self._make_driver("q-indeterminate-repeat")
        # Simulates a driver already flagged on an earlier cycle of the SAME
        # query — the same incident, so it must stay quiet.
        driver.clearinghouse_error_message = indeterminate_notice(
            "q-indeterminate-repeat"
        )
        pending = self._pending_result(
            "q-indeterminate-repeat",
            resolved=False,
            result=None,
            screenshot_bytes=b"png-bytes",
            indeterminate=True,
        )
        mock_upload = AsyncMock(return_value="s3://ch/indeterminate.png")

        with patch(
            "src.workers.tasks.clearinghouse_consent_poll.logger"
        ) as mock_logger:
            await self._run(driver, pending, MagicMock(), mock_upload=mock_upload)

        error_events = [c.args[0] for c in mock_logger.error.call_args_list if c.args]
        assert "clearinghouse_consent_poll_indeterminate_state" not in error_events
        # And the identical screenshot is not re-uploaded every cycle either.
        mock_upload.assert_not_awaited()

    async def test_first_indeterminate_cycle_still_fires_the_alarm(self):
        from src.workers.tasks.clearinghouse_consent_poll import (
            indeterminate_notice,
        )

        driver = self._make_driver("q-indeterminate-first")
        driver.clearinghouse_error_message = None
        pending = self._pending_result(
            "q-indeterminate-first",
            resolved=False,
            result=None,
            screenshot_bytes=b"png-bytes",
            indeterminate=True,
        )

        with patch(
            "src.workers.tasks.clearinghouse_consent_poll.logger"
        ) as mock_logger:
            await self._run(driver, pending, MagicMock())

        error_events = [c.args[0] for c in mock_logger.error.call_args_list if c.args]
        assert "clearinghouse_consent_poll_indeterminate_state" in error_events
        # Marker persisted so the next cycle stays quiet.
        assert driver.clearinghouse_error_message == indeterminate_notice(
            "q-indeterminate-first"
        )

    async def test_indeterminate_after_re_dispatch_fires_the_alarm_again(self):
        """A new query is a new incident, even on a driver flagged before.

        Nothing clears ``clearinghouse_error_message`` when a recruiter re-runs
        the check, so a driver-scoped marker would silence every future
        incident: flagged once → swept to error at 7 days → re-dispatched →
        unparseable again → deduped away, no ERROR, no alarm, no screenshot.
        """
        from src.workers.tasks.clearinghouse_consent_poll import (
            indeterminate_notice,
        )

        driver = self._make_driver("q-second-dispatch")
        # Marker left over from the query BEFORE the re-dispatch.
        driver.clearinghouse_error_message = indeterminate_notice("q-first-dispatch")
        pending = self._pending_result(
            "q-second-dispatch",
            resolved=False,
            result=None,
            screenshot_bytes=b"png-bytes",
            indeterminate=True,
        )
        mock_upload = AsyncMock(return_value="s3://ch/indeterminate-2.png")

        with patch(
            "src.workers.tasks.clearinghouse_consent_poll.logger"
        ) as mock_logger:
            await self._run(driver, pending, MagicMock(), mock_upload=mock_upload)

        error_events = [c.args[0] for c in mock_logger.error.call_args_list if c.args]
        assert "clearinghouse_consent_poll_indeterminate_state" in error_events
        mock_upload.assert_awaited_once()
        assert driver.clearinghouse_error_message == indeterminate_notice(
            "q-second-dispatch"
        )

    async def test_unknown_result_string_still_leaves_driver_pending(self):
        """The new branches must not swallow a genuinely unparseable result."""
        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        driver = self._make_driver("q-unknown-result")
        pending = self._pending_result(
            "q-unknown-result",
            resolved=True,
            result="some_state_fmcsa_invented_last_week",
            screenshot_bytes=None,
        )
        mock_review = MagicMock()

        await self._run(driver, pending, mock_review)

        assert (
            driver.clearinghouse_submission_status
            != ClearinghouseSubmissionStatus.completed
        )
        mock_review.delay.assert_not_called()


# ---------------------------------------------------------------------------
# _sanitize_clearinghouse_error — raw automation errors must never leak into
# user-visible fields (CandidateActivity, driver.clearinghouse_error_message,
# the task-status API response).
# ---------------------------------------------------------------------------


class TestSanitizeClearinghouseError:
    def _sanitize(self, raw):
        from src.workers.tasks.clearinghouse_browser import (
            _sanitize_clearinghouse_error,
        )

        return _sanitize_clearinghouse_error(raw)

    def test_playwright_locator_timeout_is_genericized(self):
        raw = (
            "Locator.wait_for: Timeout 30000ms exceeded.\n"
            'Call log:\n  - waiting for locator("#EmployerId") to be visible'
        )
        result = self._sanitize(raw)

        assert result == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )
        assert "Locator" not in result
        assert "Call log" not in result
        assert "#EmployerId" not in result

    def test_playwright_select_option_timeout_is_genericized(self):
        raw = "Locator.select_option: Timeout 30000ms exceeded."
        result = self._sanitize(raw)

        assert result == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )

    def test_employer_dropdown_selector_leak_is_genericized(self):
        raw = (
            "Employer dropdown (#EmployerId) not found on page. "
            "Current URL: https://clearinghouse.fmcsa.dot.gov/somewhere"
        )
        result = self._sanitize(raw)

        assert result == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )
        assert "https://" not in result
        assert "#EmployerId" not in result

    def test_employer_not_found_in_dropdown_hides_other_employers(self):
        raw = (
            "Employer with USDOT# 3404421 not found in dropdown. "
            "Available employers: ['59 NORTH LOGISTICS LLC (USDOT# 3953108); "
            "Query Balance: 11 remaining']"
        )
        result = self._sanitize(raw)

        assert result == (
            "The carrier's employer account (USDOT# 3404421) was not found "
            "in the Clearinghouse portal for this login."
        )
        assert "59 NORTH LOGISTICS" in raw  # sanity: fixture actually leaky
        assert "59 NORTH LOGISTICS" not in result
        assert "Query Balance" not in result

    def test_zero_query_tokens_hides_employer_name_and_url(self):
        raw = (
            'Employer "LOADMODE LLC" (USDOT# 3628396) has 0 Clearinghouse '
            "query tokens remaining. Please purchase additional query "
            "plans at https://clearinghouse.fmcsa.dot.gov before retrying."
        )
        result = self._sanitize(raw)

        assert result == (
            "The Clearinghouse account has no remaining query tokens. "
            "Purchase more queries in the FMCSA portal."
        )
        assert "LOADMODE" not in result
        assert "https://" not in result

    def test_unable_to_select_license_state_is_genericized(self):
        raw = (
            "Unable to select Clearinghouse license state for input "
            "'MICHI'. Available options: [{'value': 'US-MI', "
            "'label': 'Michigan'}]"
        )
        result = self._sanitize(raw)

        assert result == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )
        assert "MICHI" not in result

    def test_login_2fa_failure_hides_url(self):
        raw = "No 2FA screen appeared and login did not progress (url=https://secure.login.gov/abc)"
        result = self._sanitize(raw)

        assert result == "Automated login to the Clearinghouse portal failed."
        assert "https://" not in result
        assert "url=" not in result

    def test_unknown_error_defaults_to_generic_fail_closed(self):
        raw = "Something totally unexpected happened in the automation script xyz"
        result = self._sanitize(raw)

        assert result == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )

    def test_empty_or_none_error_defaults_to_generic(self):
        assert self._sanitize(None) == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )
        assert self._sanitize("") == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )

    def test_whitelist_driver_mismatch_passes_through_unchanged(self):
        raw = (
            "Driver information does not match any entries in the "
            "Clearinghouse database. Please verify the driver's name, date "
            "of birth, and CDL number/state, then try again."
        )
        assert self._sanitize(raw) == raw

    def test_portal_warning_is_shown_verbatim_without_marker(self):
        portal_text = (
            "This driver information does not match any entries in the "
            "Clearinghouse database. Please verify you have entered the "
            "information correctly and re-submit. If the CDL number has special "
            "characters (such as spaces or hyphens), try entering the number "
            "with or without those characters, as requirements vary by State."
        )
        raw = "FMCSA Clearinghouse portal warning: " + portal_text
        assert self._sanitize(raw) == portal_text

    def test_portal_warning_other_than_mismatch_is_shown_verbatim(self):
        raw = "FMCSA Clearinghouse portal warning: The CDL number format is invalid."
        assert self._sanitize(raw) == "The CDL number format is invalid."

    def test_empty_portal_warning_is_genericized(self):
        assert self._sanitize("FMCSA Clearinghouse portal warning:   ") == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )

    def test_whitelist_cancelled_passes_through_unchanged(self):
        raw = "FMCSA Clearinghouse full query cancelled on the portal"
        assert self._sanitize(raw) == raw


# ---------------------------------------------------------------------------
# _run_check — failure path sanitizes CandidateActivity + driver fields
# ---------------------------------------------------------------------------


class TestRunCheckSanitizesLeakyErrors:
    """Playwright/portal internals must never reach CandidateActivity or
    driver.clearinghouse_error_message — only the sanitized message may."""

    def _make_driver_mock(self):
        mock_driver = MagicMock()
        mock_driver.license_number = "CDL123"
        mock_driver.license_state = "CA"
        mock_driver.date_of_birth = MagicMock(month=1, day=15, year=1985)
        mock_driver.first_name = "John"
        mock_driver.last_name = "Doe"
        mock_driver.id = 1
        mock_driver.save = AsyncMock()
        return mock_driver

    def _make_mocks(self, error_text):
        mock_result = MagicMock()
        mock_result.success = False
        mock_result.cancelled = False
        mock_result.error = error_text
        mock_result.submission_status = None
        mock_result.result = None
        mock_result.screenshot_bytes = None
        mock_result.pdf_bytes = None

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.run_check = AsyncMock(return_value=mock_result)

        mock_db = MagicMock()
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_activity_instances = []

        def _record_activity(**kwargs):
            activity = MagicMock()
            activity.save = AsyncMock()
            activity.description = kwargs.get("description")
            activity.metadata_ = kwargs.get("metadata_")
            mock_activity_instances.append(activity)
            return activity

        return mock_service, mock_db_ctx, mock_activity_instances, _record_activity

    async def test_raw_playwright_error_never_reaches_activity_or_driver(self):
        from src.workers.tasks.clearinghouse_browser import _run_check

        raw_error = (
            "Locator.select_option: Timeout 30000ms exceeded.\nCall log:\n"
            '  - waiting for locator("#EmployerId")'
        )
        mock_driver = self._make_driver_mock()
        (
            mock_service,
            mock_db_ctx,
            mock_activity_instances,
            record_activity,
        ) = self._make_mocks(raw_error)

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                side_effect=record_activity,
            ),
        ):
            result = await _run_check(driver_id=1, query_type="full", user_id="42")

        assert "Locator" not in result["error"]
        assert "Call log" not in result["error"]
        assert "#EmployerId" not in mock_driver.clearinghouse_error_message
        assert "Locator" not in mock_driver.clearinghouse_error_message

        assert len(mock_activity_instances) == 1
        activity = mock_activity_instances[0]
        assert "Locator" not in activity.description
        assert "#EmployerId" not in activity.description
        assert "Locator" not in activity.metadata_["error"]

    async def test_raw_employer_leak_never_reaches_activity_or_driver(self):
        from src.workers.tasks.clearinghouse_browser import _run_check

        raw_error = (
            "Employer with USDOT# 3404421 not found in dropdown. "
            "Available employers: ['59 NORTH LOGISTICS LLC "
            "(USDOT# 3953108); Query Balance: 11 remaining']"
        )
        mock_driver = self._make_driver_mock()
        (
            mock_service,
            mock_db_ctx,
            mock_activity_instances,
            record_activity,
        ) = self._make_mocks(raw_error)

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                side_effect=record_activity,
            ),
        ):
            result = await _run_check(driver_id=1, query_type="full", user_id="42")

        assert "59 NORTH LOGISTICS" not in result["error"]
        assert "59 NORTH LOGISTICS" not in mock_driver.clearinghouse_error_message
        assert "3404421" in mock_driver.clearinghouse_error_message

        activity = mock_activity_instances[0]
        assert "59 NORTH LOGISTICS" not in activity.description
        assert "59 NORTH LOGISTICS" not in activity.metadata_["error"]


class TestRunCheckEmployerNamePassthrough:
    """_run_check must resolve the employer's name by USDOT and forward it to
    service.run_check so the browser can fall back to name matching when the
    portal renders the dropdown option without a "(USDOT# ...)" suffix."""

    async def test_employer_name_resolved_and_forwarded(self):
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = MagicMock()
        mock_driver.license_number = "CDL123"
        mock_driver.license_state = "CA"
        mock_driver.date_of_birth = MagicMock(month=1, day=15, year=1985)
        mock_driver.first_name = "John"
        mock_driver.last_name = "Doe"
        mock_driver.id = 1
        mock_driver.save = AsyncMock()

        mock_result = MagicMock()
        mock_result.success = False
        mock_result.cancelled = True  # short-circuit after run_check
        mock_result.message = "cancelled"

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.run_check = AsyncMock(return_value=mock_result)

        mock_employer = MagicMock()
        mock_employer.name = "  ARTEL LOGISTICS INC  "
        exec_result = MagicMock()
        exec_result.first.return_value = mock_employer

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=exec_result)
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
        ):
            await _run_check(
                driver_id=1,
                query_type="full",
                user_id="42",
                employer_usdot="3404421",
            )

        kwargs = mock_service.run_check.call_args.kwargs
        assert kwargs["employer_usdot"] == "3404421"
        assert kwargs["employer_name"] == "ARTEL LOGISTICS INC"

    async def test_no_usdot_skips_lookup_and_passes_none(self):
        from src.workers.tasks.clearinghouse_browser import _run_check

        mock_driver = MagicMock()
        mock_driver.license_number = "CDL123"
        mock_driver.license_state = "CA"
        mock_driver.date_of_birth = MagicMock(month=1, day=15, year=1985)
        mock_driver.first_name = "John"
        mock_driver.last_name = "Doe"
        mock_driver.id = 1
        mock_driver.save = AsyncMock()

        mock_result = MagicMock()
        mock_result.success = False
        mock_result.cancelled = True
        mock_result.message = "cancelled"

        mock_service = MagicMock()
        mock_service.is_configured.return_value = True
        mock_service.run_check = AsyncMock(return_value=mock_result)

        mock_db = MagicMock()
        mock_db.exec = AsyncMock()
        mock_db_ctx = MagicMock()
        mock_db_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_db_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=mock_driver),
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverInfo",
                return_value=MagicMock(),
            ),
            patch(
                "src.workers.async_bridge.get_async_db",
                return_value=mock_db_ctx,
            ),
        ):
            await _run_check(driver_id=1, query_type="full", user_id="42")

        mock_db.exec.assert_not_awaited()
        assert mock_service.run_check.call_args.kwargs["employer_name"] is None
