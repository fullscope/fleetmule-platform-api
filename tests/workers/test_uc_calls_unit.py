"""Unit tests for src/workers/tasks/uc_calls.py.

Tests Celery task metadata for all three call tasks (incoming, status,
recording) and the early-return path for incoming calls without a From
number.
"""

from __future__ import annotations

from unittest.mock import patch


# ---------------------------------------------------------------------------
# TestIncomingCallCeleryMetadata
# ---------------------------------------------------------------------------


class TestIncomingCallCeleryMetadata:
    def test_process_incoming_call_has_autoretry(self):
        from src.workers.tasks.uc_calls import process_incoming_call

        assert Exception in getattr(process_incoming_call, "autoretry_for", ())

    def test_process_incoming_call_max_retries(self):
        from src.workers.tasks.uc_calls import process_incoming_call

        assert getattr(process_incoming_call, "max_retries", None) == 3

    def test_process_incoming_call_soft_time_limit(self):
        from src.workers.tasks.uc_calls import process_incoming_call

        assert getattr(process_incoming_call, "soft_time_limit", None) == 120

    def test_process_incoming_call_time_limit(self):
        from src.workers.tasks.uc_calls import process_incoming_call

        assert getattr(process_incoming_call, "time_limit", None) == 180

    def test_process_incoming_call_does_not_retry_system_exit(self):
        from src.workers.tasks.uc_calls import process_incoming_call

        dont_retry = getattr(process_incoming_call, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry


# ---------------------------------------------------------------------------
# TestCallStatusCeleryMetadata
# ---------------------------------------------------------------------------


class TestCallStatusCeleryMetadata:
    def test_process_call_status_has_autoretry(self):
        from src.workers.tasks.uc_calls import process_call_status

        assert Exception in getattr(process_call_status, "autoretry_for", ())

    def test_process_call_status_max_retries(self):
        from src.workers.tasks.uc_calls import process_call_status

        assert getattr(process_call_status, "max_retries", None) == 3

    def test_process_call_status_soft_time_limit(self):
        from src.workers.tasks.uc_calls import process_call_status

        assert getattr(process_call_status, "soft_time_limit", None) == 120


# ---------------------------------------------------------------------------
# TestCallRecordingCeleryMetadata
# ---------------------------------------------------------------------------


class TestCallRecordingCeleryMetadata:
    def test_process_call_recording_has_autoretry(self):
        from src.workers.tasks.uc_calls import process_call_recording

        assert Exception in getattr(process_call_recording, "autoretry_for", ())

    def test_process_call_recording_max_retries(self):
        from src.workers.tasks.uc_calls import process_call_recording

        assert getattr(process_call_recording, "max_retries", None) == 3

    def test_process_call_recording_soft_time_limit(self):
        from src.workers.tasks.uc_calls import process_call_recording

        assert getattr(process_call_recording, "soft_time_limit", None) == 120


# ---------------------------------------------------------------------------
# TestProcessIncomingCallAsync — early-return paths
# ---------------------------------------------------------------------------


class TestProcessIncomingCallAsync:
    async def test_returns_early_when_from_number_missing(self):
        """When From is absent, should return early without DB access."""
        payload = {"To": "+15551234567", "CallSid": "CA123"}

        from src.workers.tasks.uc_calls import _process_incoming_call_async

        await _process_incoming_call_async(payload)

    async def test_entry_point_delegates_to_run_async(self):
        """process_incoming_call() calls run_async with the coroutine."""

        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.uc_calls.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.uc_calls import process_incoming_call

            process_incoming_call({"From": "+1555", "CallSid": "CA1"})

        mock_run_async.assert_called_once()


# ---------------------------------------------------------------------------
# TestProcessCallRecordingAsync — early-return paths
# ---------------------------------------------------------------------------


class TestProcessCallRecordingAsync:
    async def test_returns_early_when_no_call_sid(self):
        """When CallSid is missing, should return early."""
        payload = {"RecordingUrl": "https://api.twilio.com/recording/1"}

        from src.workers.tasks.uc_calls import _process_call_recording_async

        await _process_call_recording_async(payload)

    async def test_returns_early_when_no_recording_url(self):
        """When RecordingUrl is missing, should return early."""
        payload = {"CallSid": "CA123"}

        from src.workers.tasks.uc_calls import _process_call_recording_async

        await _process_call_recording_async(payload)
