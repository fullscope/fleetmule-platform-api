"""Unit tests for Clearinghouse Celery tasks.

Tests Celery task metadata (retry config, time limits, queue routing)
and constants for the three Clearinghouse worker tasks:
- clearinghouse_browser.run_clearinghouse_check
- clearinghouse_consent_poll.poll_clearinghouse_consents
- clearinghouse_screenshot.take_clearinghouse_result_screenshot
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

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
