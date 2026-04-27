"""Unit tests for src/workers/tasks/uc_sms.py.

Tests Celery task metadata and the early-return path when
the From number is missing.
"""

from __future__ import annotations

from unittest.mock import patch


# ---------------------------------------------------------------------------
# TestCeleryTaskMetadata
# ---------------------------------------------------------------------------


class TestSmsCeleryTaskMetadata:
    def test_process_sms_event_has_autoretry(self):
        from src.workers.tasks.uc_sms import process_sms_event

        assert Exception in getattr(process_sms_event, "autoretry_for", ())

    def test_process_sms_event_max_retries(self):
        from src.workers.tasks.uc_sms import process_sms_event

        assert getattr(process_sms_event, "max_retries", None) == 3

    def test_process_sms_event_soft_time_limit(self):
        from src.workers.tasks.uc_sms import process_sms_event

        assert getattr(process_sms_event, "soft_time_limit", None) == 120

    def test_process_sms_event_time_limit(self):
        from src.workers.tasks.uc_sms import process_sms_event

        assert getattr(process_sms_event, "time_limit", None) == 180

    def test_process_sms_event_does_not_retry_system_exit(self):
        from src.workers.tasks.uc_sms import process_sms_event

        dont_retry = getattr(process_sms_event, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_process_sms_event_does_not_retry_terminal_error(self):
        from fleetmule_core.integrations.sms.base import SmsTerminalError

        from src.workers.tasks.uc_sms import process_sms_event

        dont_retry = getattr(process_sms_event, "dont_autoretry_for", ())
        assert SmsTerminalError in dont_retry

    def test_process_sms_event_has_retry_backoff(self):
        from src.workers.tasks.uc_sms import process_sms_event

        assert getattr(process_sms_event, "retry_backoff", False) is True


# ---------------------------------------------------------------------------
# TestProcessSmsEventAsync — early-return paths
# ---------------------------------------------------------------------------


class TestProcessSmsEventAsync:
    async def test_returns_early_when_from_number_missing(self):
        """When From is absent, should return early without DB access."""
        payload = {"To": "+15551234567", "MessageSid": "SM123"}

        from src.workers.tasks.uc_sms import _process_sms_event_async

        # Should not raise — just return early (no DB needed)
        await _process_sms_event_async(payload)

    async def test_entry_point_delegates_to_run_async(self):
        """process_sms_event() calls run_async with the coroutine."""

        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.uc_sms.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.uc_sms import process_sms_event

            process_sms_event({"From": "+1555", "MessageSid": "SM1"})

        mock_run_async.assert_called_once()
