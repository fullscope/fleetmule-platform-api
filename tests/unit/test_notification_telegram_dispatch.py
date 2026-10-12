"""Unit tests for ``notifications.send_telegram``: what each failure ends in."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.services.telegram_share_service import TelegramRateLimitError

from tests.conftest import (
    requires_approval_surfaces_core,
    telegram_dead_chat,
    telegram_delivered,
    telegram_message_refused,
    telegram_transient_failure,
)


def _make_mock_user(
    *,
    telegram_chat_id: str = "chat_123",
    telegram_disconnected_at=None,
    user_id: int = 1,
) -> MagicMock:
    """Return a minimal mock User with a Telegram link.

    ``telegram_disconnected_at`` is set explicitly rather than left to
    ``MagicMock``: a bare attribute answers truthily, which would make every
    user read as disconnected and every test below skip its send silently.
    """
    user = MagicMock()
    user.id = user_id
    user.telegram_chat_id = telegram_chat_id
    user.telegram_disconnected_at = telegram_disconnected_at
    user.telegram_disconnected_reason = None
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
            patches["send_message"].return_value = telegram_delivered()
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
    async def test_user_and_model_text_is_sent_as_text(self):
        """A digest or report carries names and model prose: a ``[label](url)``
        or stray ``_`` in it must not become a link or break the entities."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_555")
        payload = {
            **_make_valid_payload(),
            "title": "Hello [x](http://evil.test)",
            "message": "Unit A_17 *urgent* [pay here](http://evil.test)",
            "ai_summary": "see [this](http://evil.test)",
        }

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = telegram_delivered()
            await _send_notification_telegram_async(1, payload)

        kwargs = patches["send_message"].call_args.kwargs
        assert "\\[pay here](http://evil.test)" in kwargs["text"]
        assert "\\[x](http://evil.test)" in kwargs["text"]
        assert "\\[this](http://evil.test)" in kwargs["text"]
        assert "A\\_17 \\*urgent\\*" in kwargs["text"]
        # The plain-text retry must not show the backslashes.
        assert kwargs["fallback_text"] == (
            "Hello [x](http://evil.test)\n\n"
            "Unit A_17 *urgent* [pay here](http://evil.test)"
            "\n\n\U0001f916 Molly Summary:\nsee [this](http://evil.test)"
        )

    @pytest.mark.asyncio
    async def test_a_transient_failure_raises_so_celery_retries(self):
        """A 5xx is the one failure worth sending again.

        The RuntimeError propagates out of run_async() and is caught by
        Celery's autoretry_for=(Exception,) — up to 3 retries.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_999")
        payload = _make_valid_payload()

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = telegram_transient_failure()

            with pytest.raises(RuntimeError, match="Telegram delivery failed"):
                await _send_notification_telegram_async(1, payload)

    @pytest.mark.asyncio
    async def test_a_dead_chat_unlinks_and_does_not_raise(self):
        """ENG-850: the 403 that used to buy three retries, every notification.

        Telegram answers a deactivated account the same way for ever, so the
        task records the link as dead and returns. Raising is what turned each
        notification into four Telegram calls and left the next one to start
        over — the two together are why one dead chat could be tried dozens of
        times and never reported.
        """
        from fleetmule_core.constants.telegram import TelegramDisconnectReason

        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="8194506808")

        with (
            _patch_dependencies(mock_user=user) as patches,
            patch(
                "fleetmule_core.services.user_service.mark_telegram_unreachable",
                new=AsyncMock(return_value=True),
            ) as mark,
        ):
            patches["send_message"].return_value = telegram_dead_chat()

            # Must not raise: raising is the retry.
            await _send_notification_telegram_async(1, _make_valid_payload())

        mark.assert_awaited_once()
        db_arg, user_arg, reason_arg = mark.await_args.args
        # Whose link, and why — a mark against the wrong row disconnects
        # somebody whose Telegram is fine.
        assert user_arg is user
        assert db_arg is patches["db"]
        assert reason_arg == TelegramDisconnectReason.user_deactivated

    @pytest.mark.asyncio
    async def test_a_dead_link_is_skipped_before_anything_is_sent(self):
        """Once marked, the next notification never reaches Telegram at all.

        ``telegram_chat_id`` is still set — the check that reads it alone is
        exactly the one this replaces.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(
            telegram_chat_id="8194506808",
            telegram_disconnected_at=datetime(2026, 9, 21, tzinfo=UTC),
        )

        with _patch_dependencies(mock_user=user) as patches:
            await _send_notification_telegram_async(1, _make_valid_payload())

        patches["send_message"].assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_non_retryable_failure_does_not_raise(self):
        """A 400 about our own markup cannot succeed on a retry either.

        The same bytes go to the same chat, so spending the three retries on it
        buys nothing.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_999")

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = telegram_message_refused()

            await _send_notification_telegram_async(1, _make_valid_payload())

        patches["send_message"].assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_rejected_message_leaves_the_link_alone(self):
        """Refusing one message must not disconnect the person who got it."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_999")

        with (
            _patch_dependencies(mock_user=user) as patches,
            patch(
                "fleetmule_core.services.user_service.mark_telegram_unreachable",
                new=AsyncMock(return_value=True),
            ) as mark,
        ):
            patches["send_message"].return_value = telegram_message_refused()

            await _send_notification_telegram_async(1, _make_valid_payload())

        mark.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_delivered_send_raises_nothing(self):
        """The happy path: one call to Telegram, no exception, no unlinking."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        user = _make_mock_user(telegram_chat_id="chat_456")
        payload = _make_valid_payload()

        with _patch_dependencies(mock_user=user) as patches:
            patches["send_message"].return_value = telegram_delivered()

            # Must not raise
            await _send_notification_telegram_async(1, payload)

        patches["send_message"].assert_awaited_once()
        assert patches["send_message"].await_args.kwargs["chat_id"] == "chat_456"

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
            patches["send_message"].return_value = telegram_delivered()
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
            patches["send_message"].return_value = telegram_delivered()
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
