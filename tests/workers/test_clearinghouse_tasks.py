"""Unit tests for Clearinghouse Celery tasks.

Tests Celery task metadata (retry config, time limits, queue routing)
and constants for the three Clearinghouse worker tasks:
- clearinghouse_browser.run_clearinghouse_check
- clearinghouse_consent_poll.poll_clearinghouse_consents
- clearinghouse_screenshot.take_clearinghouse_result_screenshot
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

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
# clearinghouse_screenshot — take_clearinghouse_result_screenshot
# ---------------------------------------------------------------------------


class TestTakeClearinghouseScreenshotMetadata:
    def test_has_max_retries(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert getattr(take_clearinghouse_result_screenshot, "max_retries", None) == 3

    def test_soft_time_limit(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert (
            getattr(take_clearinghouse_result_screenshot, "soft_time_limit", None)
            == 540
        )

    def test_time_limit(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert getattr(take_clearinghouse_result_screenshot, "time_limit", None) == 600

    def test_runs_on_clearinghouse_queue(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert take_clearinghouse_result_screenshot.queue == "clearinghouse"

    def test_has_retry_backoff(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert (
            getattr(take_clearinghouse_result_screenshot, "retry_backoff", False)
            is True
        )

    def test_does_not_retry_system_exit(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        dont_retry = getattr(
            take_clearinghouse_result_screenshot, "dont_autoretry_for", ()
        )
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_task_name(self):
        from src.workers.tasks.clearinghouse_screenshot import (
            take_clearinghouse_result_screenshot,
        )

        assert (
            take_clearinghouse_result_screenshot.name
            == "src.workers.tasks.clearinghouse_screenshot.take_clearinghouse_result_screenshot"
        )

    def test_entry_point_delegates_to_run_async(self):
        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.clearinghouse_screenshot.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.clearinghouse_screenshot import (
                take_clearinghouse_result_screenshot,
            )

            try:
                take_clearinghouse_result_screenshot(driver_id=1)
            except Exception:
                pass

        mock_run_async.assert_called_once()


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

    def _make_mocks(self, error_text="Driver info mismatch"):
        """Build all mocks needed to exercise the result.success=False path."""
        mock_result = MagicMock()
        mock_result.success = False
        mock_result.error = error_text
        mock_result.submission_status = None
        mock_result.result = None
        mock_result.screenshot_bytes = None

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

        assert result == {"success": False, "error": "Driver info mismatch"}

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
        assert mock_driver.clearinghouse_error_message == "Driver info mismatch"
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
