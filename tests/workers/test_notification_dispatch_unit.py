"""Unit tests for src/workers/tasks/notification_dispatch.py.

Tests the async inner functions directly, mocking all external I/O
(database, email service, Telegram service, settings) with unittest.mock.
No real DB session or network calls are made — this is pure unit coverage.

Strategy:
- ``get_async_db`` is patched to yield a mock AsyncSession.
- ``db.get(User, ...)`` and ``db.get(Client, ...)`` are mocked per-test.
- ``db.execute(...)`` is mocked for the automation dispatch tests.
- ``should_notify_user`` and ``user_has_role_for_event`` from
  ``fleetmule_core.services.notification_preferences_service`` are mocked.
- ``get_default_email_service`` and ``TelegramShareService`` are mocked.
- ``settings.TELEGRAM_BOT_TOKEN`` and ``settings.FRONTEND_BASE_URL`` are
  replaced with a lightweight MagicMock.

asyncio_mode = "auto" — bare async def test_* functions work without decorator.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.conftest import telegram_send_outcome

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_payload(
    event_type: str = "candidate_application_submitted",
    client_id: int = 1,
    title: str = "Test Title",
    message: str = "Test message.",
    entity_id: int = 42,
    entity_name: str | None = None,
    action_url: str | None = "/carriers/1/hiring/42",
) -> dict:
    return {
        "event_type": event_type,
        "client_id": client_id,
        "title": title,
        "message": message,
        "entity_id": entity_id,
        "entity_name": entity_name,
        "action_url": action_url,
    }


def _make_mock_user(
    user_id: int = 1,
    email: str | None = "user@example.com",
    telegram_chat_id: str | None = None,
    telegram_disconnected_at=None,
) -> MagicMock:
    """A stand-in ``User``.

    ``telegram_disconnected_at`` is set explicitly: a bare ``MagicMock`` has
    every attribute, so it would answer truthily and
    ``user_service.telegram_delivery_target`` would read every user here as a
    dead Telegram link — skipping the send the test is about, silently, and
    only at a fleetmule-core pin that carries the column.
    """
    user = MagicMock()
    user.id = user_id
    user.email = email
    user.telegram_chat_id = telegram_chat_id
    user.telegram_disconnected_at = telegram_disconnected_at
    user.telegram_disconnected_reason = None
    return user


def _make_mock_carrier(carrier_id: int = 1, name: str = "Test Carrier") -> MagicMock:
    carrier = MagicMock()
    carrier.id = carrier_id
    carrier.name = name
    return carrier


def _db_ctx(mock_db: MagicMock):
    """Return an async context manager that yields the given mock DB session."""

    @asynccontextmanager
    async def _ctx():
        yield mock_db

    return _ctx()


def _make_mock_settings(
    bot_token: str = "fake-bot-token",
    frontend_base_url: str = "https://app.fleetmule.com",
) -> MagicMock:
    mock_settings = MagicMock()
    mock_settings.FRONTEND_BASE_URL = frontend_base_url
    mock_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = bot_token
    return mock_settings


# ---------------------------------------------------------------------------
# _send_notification_email_async tests
# ---------------------------------------------------------------------------


class TestSendNotificationEmailAsync:
    async def test_email_skip_no_user(self):
        """Returns early when db.get(User, user_id) returns None."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=None)

        mock_email_service = MagicMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
        ):
            await _send_notification_email_async(999, _make_payload())

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_skip_no_email(self):
        """Returns early when user.email is falsy (None or empty string)."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        mock_user = _make_mock_user(email=None)
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_email_service = MagicMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
        ):
            await _send_notification_email_async(1, _make_payload())

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_skip_invalid_event_type(self):
        """Returns early with a warning when event_type is invalid."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        mock_user = _make_mock_user()
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_email_service = MagicMock()
        payload = _make_payload(event_type="not_a_real_event_type")

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
        ):
            await _send_notification_email_async(1, payload)

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_skip_role_revoked(self):
        """Returns early when user_has_role_for_event returns False."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        mock_user = _make_mock_user()
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_email_service = MagicMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=False),
            ),
        ):
            await _send_notification_email_async(1, _make_payload())

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_skip_preference_off(self):
        """Returns early when should_notify_user returns False."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        mock_user = _make_mock_user()
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_email_service = MagicMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=False),
            ),
        ):
            await _send_notification_email_async(1, _make_payload())

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_sends_successfully(self):
        """Happy path: email service is called with correct to/idempotency_key."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        user_id = 7
        entity_id = 99
        event_type = "candidate_application_submitted"
        mock_user = _make_mock_user(user_id=user_id, email="happy@example.com")
        mock_carrier = _make_mock_carrier(carrier_id=1, name="Happy Carrier")

        mock_db = MagicMock()
        # db.get is called twice per send (User, then Client); this test
        # sends twice to compare the keys of two different notifications.
        mock_db.get = AsyncMock(
            side_effect=[mock_user, mock_carrier, mock_user, mock_carrier]
        )

        mock_email_service = MagicMock()
        mock_email_service.send_notification_email = MagicMock()
        mock_settings = _make_mock_settings()

        payload = _make_payload(
            event_type=event_type,
            client_id=1,
            entity_id=entity_id,
        )
        # A second, materially different notification on the same
        # (event_type, user_id, entity_id) triple — the shape the old coarse
        # key scheme collided on.
        other_payload = _make_payload(
            event_type=event_type,
            client_id=1,
            entity_id=entity_id,
            title="Different title",
            message="Different message body.",
        )

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                # A fresh context manager per call — the async-generator-backed
                # one `_db_ctx` returns is single-use, and this test sends
                # twice.
                side_effect=lambda: _db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_email_builder"
                ".build_notification_email_html",
                return_value=("subject", "<html></html>"),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.settings",
                mock_settings,
            ),
        ):
            await _send_notification_email_async(user_id, payload)
            await _send_notification_email_async(user_id, other_payload)

        assert mock_email_service.send_notification_email.call_count == 2
        call1, call2 = mock_email_service.send_notification_email.call_args_list
        assert call1.kwargs["to"] == "happy@example.com"
        assert call2.kwargs["to"] == "happy@example.com"

        # Assert the documented prefix rather than recomputing the hash with
        # the function under test (that would be tautological).
        prefix = f"notif:{event_type}:{user_id}:"
        assert call1.kwargs["idempotency_key"].startswith(prefix)
        assert call2.kwargs["idempotency_key"].startswith(prefix)
        # Two different notifications on the same (event_type, user_id,
        # entity_id) triple must never share a key.
        assert call1.kwargs["idempotency_key"] != call2.kwargs["idempotency_key"]

    async def test_email_forwards_entity_name_to_subject_builder(self):
        """ENG-530: entity_name must reach the subject builder so notices for
        different carriers/drivers don't collide on a generic event title."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        user_id = 7
        mock_user = _make_mock_user(user_id=user_id, email="happy@example.com")
        mock_carrier = _make_mock_carrier(carrier_id=1, name="Taylor Transportation")

        mock_db = MagicMock()
        mock_db.get = AsyncMock(side_effect=[mock_user, mock_carrier])

        mock_email_service = MagicMock()
        mock_email_service.send_notification_email = MagicMock()
        mock_settings = _make_mock_settings()

        payload = _make_payload(
            event_type="mvr_completed",
            client_id=1,
            entity_id=99,
            entity_name="Jane Driver",
        )

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_email_builder"
                ".build_notification_email_html",
                return_value=("subject", "<html></html>"),
            ) as mock_builder,
            patch(
                "src.workers.tasks.notification_dispatch.settings",
                mock_settings,
            ),
        ):
            await _send_notification_email_async(user_id, payload)

        mock_builder.assert_called_once()
        assert mock_builder.call_args.kwargs["entity_name"] == "Jane Driver"


# ---------------------------------------------------------------------------
# _notification_email_idempotency_key tests (EMAIL-DELIV-B, root cause 2)
#
# Old scheme: f"notif:{event_type}:{user_id}:{entity_id}" — omitted
# title/message/ai_summary (everything the email body is actually built
# from) and defaulted a missing entity_id to the literal "na", collapsing
# every entity-less notification of that type/user onto one key. Two
# different notifications sharing that triple got the same Resend
# idempotency key with different bodies -> 400, and the second was never
# delivered.
# ---------------------------------------------------------------------------


class TestNotificationEmailIdempotencyKey:
    def _key(self, **overrides) -> str:
        from src.workers.tasks.notification_dispatch import (
            _notification_email_idempotency_key,
        )

        payload = {
            "title": "Title",
            "message": "Message",
            "entity_id": 42,
            "entity_type": "driver",
        }
        payload.update(overrides.pop("payload", {}))
        return _notification_email_idempotency_key(
            event_type=overrides.pop("event_type", "candidate_application_submitted"),
            user_id=overrides.pop("user_id", 7),
            payload=payload,
        )

    def test_identical_content_produces_identical_key(self):
        """A genuine retry (Celery redelivers the same payload dict) must
        reuse the same key so Resend sees a matching body."""
        k1 = self._key()
        k2 = self._key()
        assert k1 == k2

    def test_different_title_produces_different_key(self):
        k1 = self._key(payload={"title": "First notice"})
        k2 = self._key(payload={"title": "Second notice"})
        assert k1 != k2

    def test_different_message_produces_different_key(self):
        k1 = self._key(payload={"message": "Body one"})
        k2 = self._key(payload={"message": "Body two"})
        assert k1 != k2

    def test_different_ai_summary_produces_different_key(self):
        k1 = self._key(payload={"ai_summary": "Summary one"})
        k2 = self._key(payload={"ai_summary": "Summary two"})
        assert k1 != k2

    def test_two_distinct_notifications_same_triple_do_not_collide(self):
        """Two DIFFERENT notifications sharing (event_type, user_id,
        entity_id) — the exact shape that collided under the old scheme —
        must never share a key."""
        k1 = self._key(
            payload={"title": "Screening ordered", "message": "MVR ordered."}
        )
        k2 = self._key(
            payload={"title": "Screening completed", "message": "MVR came back."}
        )
        assert k1 != k2

    def test_entity_less_notifications_no_longer_share_the_na_sentinel(self):
        """Missing entity_id must not fall back to a shared ``"na"`` key —
        two different entity-less notifications for the same user/event get
        different keys, and neither embeds the old sentinel."""
        k1 = self._key(
            payload={
                "entity_id": None,
                "entity_type": None,
                "title": "Digest ready",
                "message": "Your daily digest is ready.",
            }
        )
        k2 = self._key(
            payload={
                "entity_id": None,
                "entity_type": None,
                "title": "Balance low",
                "message": "Your balance has gone negative.",
            }
        )
        assert k1 != k2
        assert ":na" not in k1
        assert ":na" not in k2

    def test_dedup_key_is_preferred_when_present(self):
        """A sender-supplied ``dedup_key`` (already carrier-scoped and unique
        to the occurrence per fleetmule-core's notification service) wins
        over the content hash."""
        key = self._key(
            payload={"dedup_key": "brief:7:2026-09-19"},
            event_type="daily_brief_ready",
            user_id=3,
        )
        assert key == "notif:daily_brief_ready:3:dedup:brief:7:2026-09-19"

    def test_key_is_bounded_at_256_chars(self):
        key = self._key(
            payload={"title": "T" * 500, "message": "M" * 500, "ai_summary": "A" * 500}
        )
        assert len(key) <= 256

    def test_different_action_url_produces_different_key(self):
        """``action_url`` is the email's CTA href — rendered content, and
        must be covered by the hash like title/message/ai_summary."""
        k1 = self._key(payload={"action_url": "/carriers/1/hiring/42"})
        k2 = self._key(payload={"action_url": "/carriers/1/hiring/99"})
        assert k1 != k2

    def test_different_entity_name_produces_different_key(self):
        """``entity_name`` appears in the rendered subject."""
        k1 = self._key(payload={"entity_name": "Jane Driver"})
        k2 = self._key(payload={"entity_name": "John Driver"})
        assert k1 != k2

    def test_different_client_id_produces_different_key(self):
        """``client_id`` resolves to ``carrier_name``, which prefixes the
        subject and appears in "on behalf of" copy — two notifications that
        are otherwise textually identical but for different carriers must
        not collide."""
        k1 = self._key(payload={"client_id": 1})
        k2 = self._key(payload={"client_id": 2})
        assert k1 != k2

    def test_dedup_key_over_256_chars_is_hashed_not_truncated(self):
        """A long sender-supplied ``dedup_key`` must not be silently
        truncated by the trailing ``basis[:256]`` — two different long keys
        sharing the same prefix (differing only past the truncation point)
        would otherwise collide on one Resend idempotency key."""
        long_prefix = "x" * 250
        dedup_key_a = f"{long_prefix}-AAAA-tail-one"
        dedup_key_b = f"{long_prefix}-BBBB-tail-two"

        naive_basis_a = f"notif:evt:1:dedup:{dedup_key_a}"
        assert len(naive_basis_a) > 256, "fixture must exceed the 256-char bound"
        assert naive_basis_a[:256] == (f"notif:evt:1:dedup:{dedup_key_b}"[:256]), (
            "fixture must share every character up to the 256-char truncation point"
        )

        key_a = self._key(
            payload={"dedup_key": dedup_key_a}, event_type="evt", user_id=1
        )
        key_b = self._key(
            payload={"dedup_key": dedup_key_b}, event_type="evt", user_id=1
        )

        assert key_a != key_b
        assert len(key_a) <= 256
        assert len(key_b) <= 256
        assert key_a.startswith("notif:evt:1:dk:")


# ---------------------------------------------------------------------------
# _send_notification_telegram_async tests
# ---------------------------------------------------------------------------


class TestSendNotificationTelegramAsync:
    async def test_telegram_skip_no_user(self):
        """Returns early when db.get(User, user_id) returns None."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=None)

        mock_tg = MagicMock()
        mock_tg.send_message = AsyncMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg,
            ),
        ):
            await _send_notification_telegram_async(999, _make_payload())

        mock_tg.send_message.assert_not_called()

    async def test_telegram_skip_no_chat_id(self):
        """Returns early when user.telegram_chat_id is None."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_user = _make_mock_user(telegram_chat_id=None)
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg = MagicMock()
        mock_tg.send_message = AsyncMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg,
            ),
        ):
            await _send_notification_telegram_async(1, _make_payload())

        mock_tg.send_message.assert_not_called()

    async def test_telegram_skip_invalid_event_type(self):
        """Returns early with a warning when event_type is invalid."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_user = _make_mock_user(telegram_chat_id="111222333")
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg = MagicMock()
        mock_tg.send_message = AsyncMock()
        payload = _make_payload(event_type="totally_invalid_event")

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg,
            ),
        ):
            await _send_notification_telegram_async(1, payload)

        mock_tg.send_message.assert_not_called()

    async def test_telegram_skip_role_revoked(self):
        """Returns early when user_has_role_for_event returns False."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_user = _make_mock_user(telegram_chat_id="111222333")
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg = MagicMock()
        mock_tg.send_message = AsyncMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=False),
            ),
        ):
            await _send_notification_telegram_async(1, _make_payload())

        mock_tg.send_message.assert_not_called()

    async def test_telegram_skip_preference_off(self):
        """Returns early when should_notify_user returns False."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_user = _make_mock_user(telegram_chat_id="111222333")
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg = MagicMock()
        mock_tg.send_message = AsyncMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=False),
            ),
        ):
            await _send_notification_telegram_async(1, _make_payload())

        mock_tg.send_message.assert_not_called()

    async def test_telegram_skip_no_bot_token(self):
        """Returns early with a warning when TELEGRAM_BOT_TOKEN is empty."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        mock_user = _make_mock_user(telegram_chat_id="111222333")
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg_cls = MagicMock()
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock()
        mock_tg_cls.return_value = mock_tg_instance

        # Empty bot token
        mock_settings = _make_mock_settings(bot_token="")

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                mock_tg_cls,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.settings",
                mock_settings,
            ),
        ):
            await _send_notification_telegram_async(1, _make_payload())

        mock_tg_instance.send_message.assert_not_called()

    async def test_telegram_sends_successfully(self):
        """Happy path: TelegramShareService.send_message is called with correct args."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        chat_id = "999888777"
        user_id = 5
        mock_user = _make_mock_user(user_id=user_id, telegram_chat_id=chat_id)
        mock_db = MagicMock()
        mock_db.get = AsyncMock(return_value=mock_user)

        mock_tg_cls = MagicMock()
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls.return_value = mock_tg_instance

        mock_settings = _make_mock_settings(
            bot_token="real-bot-token",
            frontend_base_url="https://app.fleetmule.com",
        )

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=1,
            title="A Title",
            message="A body message.",
            action_url="/carriers/1/hiring/5",
        )

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                mock_tg_cls,
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".user_has_role_for_event",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "fleetmule_core.services.notification_preferences_service"
                ".should_notify_user",
                new=AsyncMock(return_value=True),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.settings",
                mock_settings,
            ),
        ):
            await _send_notification_telegram_async(user_id, payload)

        mock_tg_instance.send_message.assert_called_once()
        call_kwargs = mock_tg_instance.send_message.call_args.kwargs
        assert call_kwargs["chat_id"] == chat_id
        assert "A Title" in call_kwargs["text"]
        assert "A body message." in call_kwargs["text"]
        # action_url should be appended with the base URL
        assert "https://app.fleetmule.com" in call_kwargs["text"]


# ---------------------------------------------------------------------------
# _dispatch_notification_automations_async tests
# ---------------------------------------------------------------------------


class TestDispatchNotificationAutomationsAsync:
    async def test_automations_skip_missing_fields(self):
        """Returns early when event_type or client_id is missing from payload."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        mock_db = MagicMock()
        mock_db.execute = AsyncMock()

        with patch(
            "src.workers.tasks.notification_dispatch.get_async_db",
            return_value=_db_ctx(mock_db),
        ):
            # Missing event_type
            await _dispatch_notification_automations_async({"client_id": 1})

        # db.execute should never be called since we return early
        mock_db.execute.assert_not_called()

    async def test_automations_skip_missing_client_id(self):
        """Returns early when client_id is None in payload."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        mock_db = MagicMock()
        mock_db.execute = AsyncMock()

        with patch(
            "src.workers.tasks.notification_dispatch.get_async_db",
            return_value=_db_ctx(mock_db),
        ):
            # Missing client_id (only event_type present)
            await _dispatch_notification_automations_async(
                {"event_type": "candidate_application_submitted"}
            )

        mock_db.execute.assert_not_called()

    async def test_automations_no_matching_rules(self):
        """Returns early without calling _execute_automation_rule when no rules match."""
        from src.workers.tasks import notification_dispatch as nd_mod
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        # Mock db.exec to return an empty result
        mock_result = MagicMock()
        mock_result.all.return_value = []

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)

        mock_execute_rule = AsyncMock()
        payload = _make_payload()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", mock_execute_rule),
        ):
            await _dispatch_notification_automations_async(payload)

        mock_execute_rule.assert_not_called()

    async def test_automations_dispatches_matching_rules(self):
        """_execute_automation_rule is called once for each matching rule."""
        from src.workers.tasks import notification_dispatch as nd_mod
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        # Build two fake rule objects, one matching via legacy single
        # event_name and one via the new event_names list.
        rule_a = MagicMock()
        rule_a.id = 10
        rule_a.name = "Rule A"
        rule_a.event_name = "candidate_application_submitted"
        rule_a.event_names = None

        rule_b = MagicMock()
        rule_b.id = 11
        rule_b.name = "Rule B"
        rule_b.event_name = "candidate_application_submitted"
        rule_b.event_names = ["candidate_application_submitted", "task_assigned"]

        mock_result = MagicMock()
        mock_result.all.return_value = [rule_a, rule_b]

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)

        mock_execute_rule = AsyncMock()
        payload = _make_payload()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", mock_execute_rule),
        ):
            await _dispatch_notification_automations_async(payload)

        assert mock_execute_rule.call_count == 2
        called_rule_ids = {call.args[0].id for call in mock_execute_rule.call_args_list}
        assert called_rule_ids == {10, 11}

    async def test_automations_fires_for_second_of_three_events_in_list(self):
        """A rule with ``event_names`` matches when the incoming event is not
        the first configured event (multi-event matching, not just index 0)."""
        from src.workers.tasks import notification_dispatch as nd_mod
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = MagicMock()
        rule.id = 20
        rule.name = "Multi-Event Rule"
        rule.event_name = "document_expiring_soon"
        rule.event_names = [
            "document_expiring_soon",
            "vehicle_pm_due",
            "work_order_created",
        ]

        mock_result = MagicMock()
        mock_result.all.return_value = [rule]

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)

        mock_execute_rule = AsyncMock()
        payload = _make_payload(event_type="vehicle_pm_due")

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", mock_execute_rule),
        ):
            await _dispatch_notification_automations_async(payload)

        mock_execute_rule.assert_awaited_once()
        assert mock_execute_rule.call_args.args[0].id == 20

    async def test_automations_does_not_fire_for_non_listed_event(self):
        """A rule with ``event_names`` does NOT match when the incoming event
        is absent from its configured list."""
        from src.workers.tasks import notification_dispatch as nd_mod
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = MagicMock()
        rule.id = 21
        rule.name = "Multi-Event Rule"
        rule.event_name = "document_expiring_soon"
        rule.event_names = ["document_expiring_soon", "vehicle_pm_due"]

        mock_result = MagicMock()
        mock_result.all.return_value = [rule]

        mock_db = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)

        mock_execute_rule = AsyncMock()
        payload = _make_payload(event_type="task_assigned")

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(mock_db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", mock_execute_rule),
        ):
            await _dispatch_notification_automations_async(payload)

        mock_execute_rule.assert_not_called()


# ---------------------------------------------------------------------------
# _execute_automation_rule tests
# ---------------------------------------------------------------------------


class TestExecuteAutomationRule:
    def _make_rule(
        self,
        rule_id: int = 1,
        name: str = "Test Rule",
        conditions: dict | None = None,
        actions: dict | None = None,
    ) -> MagicMock:
        rule = MagicMock()
        rule.id = rule_id
        rule.name = name
        rule.conditions = conditions if conditions is not None else {}
        rule.actions = actions if actions is not None else {}
        return rule

    async def test_rule_condition_not_met(self):
        """Rule does not fire when a condition key value does not match payload."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions={"status": "approved"},  # payload will have status=pending
            actions={"type": "log", "message": "should not fire"},
        )
        payload = _make_payload()
        payload["status"] = "pending"

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        # Only the debug "condition_not_met" log should fire — info log should NOT
        debug_calls = [
            str(call)
            for call in mock_logger.debug.call_args_list
            if "condition_not_met" in str(call)
        ]
        assert debug_calls, "Expected 'condition_not_met' debug log"
        mock_logger.info.assert_not_called()

    async def test_rule_log_action(self):
        """Action type 'log' emits an info log with the configured message."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions={},
            actions={"type": "log", "message": "hello from log action"},
        )
        payload = _make_payload()

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        mock_logger.info.assert_called_once()
        info_event = mock_logger.info.call_args.args[0]
        assert info_event == "notification_automations_rule_log_action"

    async def test_rule_unknown_action_type(self):
        """Unknown action type logs a stub info message and does not raise."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions={},
            actions={"type": "send_sms"},
        )
        payload = _make_payload()

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        mock_logger.info.assert_called_once()
        info_event = mock_logger.info.call_args.args[0]
        assert info_event == "notification_automations_rule_action_stub"

    async def test_rule_no_action_type(self):
        """Missing 'type' key in actions dict emits a debug log and does not raise."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions={},
            actions={"message": "no type key here"},
        )
        payload = _make_payload()

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        mock_logger.debug.assert_called_once()
        debug_event = mock_logger.debug.call_args.args[0]
        assert debug_event == "notification_automations_rule_no_action_type"
        mock_logger.info.assert_not_called()

    async def test_rule_empty_conditions_fires(self):
        """Empty conditions dict means all payloads match and the action executes."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions={},
            actions={"type": "log", "message": "fired"},
        )
        payload = _make_payload()

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        # Action must have executed — info log proves it
        mock_logger.info.assert_called_once()
        info_event = mock_logger.info.call_args.args[0]
        assert info_event == "notification_automations_rule_log_action"

    @pytest.mark.parametrize(
        "conditions,payload_extra,should_fire",
        [
            # All conditions match → rule fires
            (
                {"status": "new", "priority": "high"},
                {"status": "new", "priority": "high"},
                True,
            ),
            # One condition mismatches → rule does NOT fire
            ({"status": "new"}, {"status": "old"}, False),
            # Key absent from payload → actual=None, expected="x" → no fire
            ({"missing_key": "x"}, {}, False),
        ],
    )
    async def test_rule_condition_matching_parametrized(
        self, conditions, payload_extra, should_fire
    ):
        """Parametrized check of condition match-all semantics."""
        from src.workers.tasks.notification_dispatch import _execute_automation_rule

        rule = self._make_rule(
            conditions=conditions,
            actions={"type": "log", "message": "parametrized"},
        )
        payload = _make_payload()
        payload.update(payload_extra)

        mock_logger = MagicMock()

        with patch("src.workers.tasks.notification_dispatch.logger", mock_logger):
            await _execute_automation_rule(rule, payload)

        if should_fire:
            mock_logger.info.assert_called_once()
        else:
            mock_logger.info.assert_not_called()
