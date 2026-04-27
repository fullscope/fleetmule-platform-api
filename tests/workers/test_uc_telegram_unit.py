"""Unit tests for src/workers/tasks/uc_telegram.py.

Tests Celery task metadata and the early-return path when
chat_id is missing from the payload.
"""

from __future__ import annotations

from unittest.mock import patch


# ---------------------------------------------------------------------------
# TestCeleryTaskMetadata
# ---------------------------------------------------------------------------


class TestTelegramCeleryTaskMetadata:
    def test_process_telegram_event_has_autoretry(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        assert Exception in getattr(process_telegram_event, "autoretry_for", ())

    def test_process_telegram_event_max_retries(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        assert getattr(process_telegram_event, "max_retries", None) == 3

    def test_process_telegram_event_soft_time_limit(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        assert getattr(process_telegram_event, "soft_time_limit", None) == 120

    def test_process_telegram_event_time_limit(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        assert getattr(process_telegram_event, "time_limit", None) == 180

    def test_process_telegram_event_does_not_retry_system_exit(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        dont_retry = getattr(process_telegram_event, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_process_telegram_event_has_retry_backoff(self):
        from src.workers.tasks.uc_telegram import process_telegram_event

        assert getattr(process_telegram_event, "retry_backoff", False) is True

    def test_entry_point_delegates_to_run_async(self):
        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.uc_telegram.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.uc_telegram import process_telegram_event

            process_telegram_event(
                {"message": {"chat": {"id": 123, "type": "private"}}}
            )

        mock_run_async.assert_called_once()


# ---------------------------------------------------------------------------
# TestProcessTelegramEventAsync — early-return paths
# ---------------------------------------------------------------------------


class TestProcessTelegramEventAsync:
    async def test_returns_early_when_chat_id_missing(self):
        """When there's no chat.id in the payload, should return early."""
        payload = {"message": {"chat": {}}}

        from src.workers.tasks.uc_telegram import _process_telegram_event_async

        await _process_telegram_event_async(payload)

    async def test_returns_early_on_empty_payload(self):
        """Completely empty payload should not crash."""
        payload = {}

        from src.workers.tasks.uc_telegram import _process_telegram_event_async

        await _process_telegram_event_async(payload)

    async def test_extracts_chat_from_edited_message(self):
        """When 'message' is absent but 'edited_message' is present, use that."""
        # This should extract chat_id from edited_message but still
        # return early (no DB) because we're not patching get_async_db_with_factory
        payload = {"edited_message": {"chat": {}}}

        from src.workers.tasks.uc_telegram import _process_telegram_event_async

        # Should not raise — just return early (no chat.id)
        await _process_telegram_event_async(payload)
