"""Unit tests for Telegram notification dispatch — delivery failure → retry path."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.services.telegram_share_service import TelegramRateLimitError

from tests.conftest import requires_approval_surfaces_core


def _make_mock_user(*, telegram_chat_id: str = "chat_123") -> MagicMock:
    """Return a minimal mock User with a telegram_chat_id."""
    user = MagicMock()
    user.telegram_chat_id = telegram_chat_id
    return user


def _make_valid_payload(*, client_id: int = 1) -> dict:
    return {
        "event_type": "document_uploaded",
        "client_id": client_id,
        "title": "New Document",
        "message": "A document was uploaded.",
    }


def _make_proposal_payload() -> dict:
    return {
        **_make_valid_payload(client_id=12),
        "event_type": "agent_action_proposed",
        "title": "Molly Needs Approval",
        "entity_type": "agent_action",
        "entity_id": 345,
    }


def _patch_dependencies(
    *,
    mock_user: MagicMock,
    user_has_role: bool = True,
    should_notify: bool = True,
    bot_token: str = "fake-bot-token",
):
    """Return a context manager that patches all dependencies of
    ``_send_notification_telegram_async`` up to (but not including) the
    ``TelegramShareService.send_message`` call.

    Usage::

        with _patch_dependencies(...) as patches:
            patches["send_message"].return_value = True
            await _send_notification_telegram_async(user_id, payload)
    """
    # Async context manager for get_async_db()
    mock_db = AsyncMock()
    mock_db.get = AsyncMock(return_value=mock_user)

    @asynccontextmanager
    async def _fake_get_async_db():
        yield mock_db

    # Settings mock
    mock_settings = MagicMock()
    mock_secret = MagicMock()
    mock_secret.get_secret_value.return_value = bot_token
    mock_settings.TELEGRAM_BOT_TOKEN = mock_secret
    mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"

    # send_message AsyncMock — tests set return_value / side_effect on this.
    #
    # Patched through the class *as notification_dispatch imported it*, not as
    # `TelegramShareService.send_message` on the fleetmule-core module. That
    # module attribute is itself patched by
    # `tests/workers/test_safety_event_video_dispatch.py`, and this module's
    # `from ... import TelegramShareService` runs at first import — which, in a
    # run where those tests come first, happens inside their patch window and
    # binds the mock for the rest of the session. Patching where the name is
    # used makes that ordering irrelevant.
    send_message_mock = AsyncMock()
    telegram_service = MagicMock()
    telegram_service.send_message = send_message_mock

    import contextlib

    @contextlib.contextmanager
    def _all_patches():
        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                side_effect=_fake_get_async_db,
            ),
            patch(
                "src.workers.tasks.notification_dispatch.settings",
                mock_settings,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=user_has_role),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=should_notify),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                MagicMock(return_value=telegram_service),
            ),
        ):
            yield {"send_message": send_message_mock, "db": mock_db}

    return _all_patches()


class TestSendNotificationTelegramAsync:
    """Tests for _send_notification_telegram_async delivery outcome handling."""

    @pytest.mark.asyncio
    async def test_send_message_false_raises_runtime_error(self):
        """When send_message() returns False, RuntimeError is raised.

        This propagates out of run_async() and is caught by Celery's
        autoretry_for=(Exception,) mechanism — triggering up to 3 retries.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_999")
        payload = _make_valid_payload()

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = False

            with pytest.raises(RuntimeError, match="Telegram delivery failed"):
                await _send_notification_telegram_async(1, payload)

    @pytest.mark.asyncio
    async def test_send_message_true_logs_sent(self):
        """When send_message() returns True, no exception is raised."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_456")
        payload = _make_valid_payload()

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = True

            # Must not raise
            await _send_notification_telegram_async(1, payload)

        patches["send_message"].assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rate_limit_error_propagates(self):
        """When send_message() raises TelegramRateLimitError, it propagates out.

        The Celery task catches it explicitly and calls self.retry(countdown=…),
        so the error must NOT be swallowed inside _send_notification_telegram_async.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_789")
        payload = _make_valid_payload()

        rate_limit_exc = TelegramRateLimitError(chat_id="chat_789", retry_after=30)

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].side_effect = rate_limit_exc

            with pytest.raises(TelegramRateLimitError) as exc_info:
                await _send_notification_telegram_async(1, payload)

        assert exc_info.value.retry_after == 30
        assert exc_info.value.chat_id == "chat_789"


class TestAgentActionKeyboard:
    """A proposal reaches Telegram with the buttons the bot decides it from."""

    @pytest.mark.asyncio
    async def test_any_other_notification_carries_no_buttons(self):
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        with _patch_dependencies(mock_user=_make_mock_user()) as patches:
            patches["send_message"].return_value = True
            await _send_notification_telegram_async(1, _make_valid_payload())

        assert patches["send_message"].await_args.kwargs["reply_markup"] is None

    def test_a_core_without_the_buttons_offers_none_even_for_a_proposal(
        self, monkeypatch
    ):
        """Nor reaches for the module they come from, which that core lacks."""
        from src.workers.tasks import notification_dispatch

        monkeypatch.setattr(notification_dispatch, "APPROVAL_SURFACES_IN_CORE", False)
        monkeypatch.setitem(
            sys.modules, "fleetmule_core.services.agent_actions.telegram", None
        )

        keyboard = notification_dispatch._agent_action_keyboard(
            _make_proposal_payload()
        )

        assert keyboard is None

    @requires_approval_surfaces_core
    @pytest.mark.asyncio
    async def test_a_proposal_carries_approve_and_reject_for_that_action(self):
        from fleetmule_core.services.agent_actions.telegram import (
            DecisionCallback,
            parse_decision_callback,
        )

        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        with _patch_dependencies(mock_user=_make_mock_user()) as patches:
            patches["send_message"].return_value = True
            await _send_notification_telegram_async(1, _make_proposal_payload())

        markup = patches["send_message"].await_args.kwargs["reply_markup"]
        [[approve, reject]] = markup["inline_keyboard"]
        assert (approve["text"], reject["text"]) == ("Approve", "Reject")
        assert parse_decision_callback(approve["callback_data"]) == DecisionCallback(
            carrier_id=12, action_id=345, approve=True
        )
        assert parse_decision_callback(reject["callback_data"]) == DecisionCallback(
            carrier_id=12, action_id=345, approve=False
        )
