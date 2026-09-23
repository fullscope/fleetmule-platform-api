"""What ``has_telegram`` means after ENG-850, pinned at the read.

``telegram_link_fields`` is the one place eight read sites now get their
Telegram state from, and the field that changed meaning is ``has_telegram``:
it was *linked* (``telegram_chat_id is not None``) and is now *reachable*.
fleetmule-web#475 renders "disconnected" from the pair, so a silent revert
here shows a dead link as Connected on every carrier-admin screen — the
symptom ENG-850 was reported for.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fleetmule_core.constants.telegram import TelegramDisconnectReason
from fleetmule_core.models.user import User

from src.utils.telegram_link import telegram_link_fields


def _user(**kwargs) -> User:
    """A real ``User`` row, unsaved — the producer of every field read here."""
    return User(
        email="link@example.com",
        hashed_password="x",
        first_name="Link",
        last_name="Test",
        **kwargs,
    )


class TestTelegramLinkFields:
    def test_never_linked(self) -> None:
        fields = telegram_link_fields(_user(telegram_chat_id=None))
        assert fields == {
            "has_telegram": False,
            "telegram_disconnected": False,
            "telegram_disconnected_reason": None,
        }

    def test_linked_and_live(self) -> None:
        fields = telegram_link_fields(_user(telegram_chat_id="tg_live"))
        assert fields == {
            "has_telegram": True,
            "telegram_disconnected": False,
            "telegram_disconnected_reason": None,
        }

    def test_linked_and_dead_is_not_reachable(self) -> None:
        """The state the chat id cannot express on its own.

        ``telegram_chat_id`` is still set — that is the whole point — so a
        read that had gone on answering from the column would say True here
        and the screen would say Connected.
        """
        user = _user(telegram_chat_id="tg_dead")
        user.telegram_disconnected_at = datetime.now(UTC)
        user.telegram_disconnected_reason = TelegramDisconnectReason.bot_blocked

        fields = telegram_link_fields(user)

        assert fields["has_telegram"] is False
        assert fields["telegram_disconnected"] is True
        assert fields["telegram_disconnected_reason"] == (
            TelegramDisconnectReason.bot_blocked
        )
        assert user.telegram_chat_id == "tg_dead"

    def test_reconnecting_makes_it_reachable_again(self) -> None:
        """Clearing the marker is all a reconnect has to do — without this the
        three above pass equally for a helper that never reports reachable."""
        user = _user(telegram_chat_id="tg_back")
        user.telegram_disconnected_at = datetime.now(UTC)
        user.telegram_disconnected_reason = TelegramDisconnectReason.bot_removed
        assert telegram_link_fields(user)["has_telegram"] is False

        user.telegram_disconnected_at = None
        user.telegram_disconnected_reason = None

        assert telegram_link_fields(user) == {
            "has_telegram": True,
            "telegram_disconnected": False,
            "telegram_disconnected_reason": None,
        }
