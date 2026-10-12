"""Tests for src/workers/tasks/notification_dispatch.py.

Tests cover:
- Email send calls the email service with the correct idempotency_key.
- Email is skipped when preference is disabled at delivery time.
- Telegram send calls the Telegram service with formatted text.
- Telegram is skipped when the user has no telegram_chat_id.
- Automation rule is triggered for a matching active rule.
- Inactive automation rules are skipped.

asyncio_mode = "auto" — bare async def test_* functions work without decorator.

Strategy: test the ``_*_async`` inner functions directly, injecting the test
DB session via a patched ``get_async_db`` context manager.  Carrier roles are
looked up from the seeded RBAC data rather than created fresh to avoid unique
constraint violations.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.notification_preferences import (
    NotificationChannel,
    NotificationEventType,
    UserNotificationPreference,
)
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import telegram_send_outcome

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_payload(
    event_type: str = "candidate_application_submitted",
    client_id: int = 1,
    title: str = "App Submitted",
    message: str = "A candidate applied.",
    entity_id: int = 42,
    action_url: str | None = "/carriers/1/hiring/42",
) -> dict:
    return {
        "event_type": event_type,
        "client_id": client_id,
        "title": title,
        "message": message,
        "entity_id": entity_id,
        "action_url": action_url,
    }


def _db_ctx(db: AsyncSession):
    """Return an async context manager that yields the given DB session.

    Used to patch ``get_async_db`` so task functions use the test DB.
    """

    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    c = Client(name="Notif Test Carrier", usdot_number="7771111")
    await c.save(db)
    return c


@pytest_asyncio.fixture
async def recruiter_role(db: AsyncSession) -> CarrierRole:
    """Re-use the seeded 'recruiter' role rather than creating a new one."""
    result = await db.exec(select(CarrierRole).where(CarrierRole.name == "recruiter"))
    role = result.one_or_none()
    if role is None:
        role = CarrierRole(name="recruiter_dispatch_test", description="Recruiter")
        await role.save(db)
    return role


@pytest_asyncio.fixture
async def fleet_manager_role(db: AsyncSession) -> CarrierRole:
    """Return (or create) a 'fleet_manager' role — NOT in hiring relevant_roles."""
    result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == "fleet_manager")
    )
    role = result.one_or_none()
    if role is None:
        role = CarrierRole(name="fleet_manager", description="Fleet Manager")
        await role.save(db)
    return role


@pytest_asyncio.fixture
async def user_with_email(
    db: AsyncSession, carrier: Client, recruiter_role: CarrierRole
) -> User:
    u = User(
        email="notif_email_user@example.com",
        first_name="Email",
        last_name="User",
        role=SystemRoleEnum.manager,
        is_active=True,
    )
    await u.save(db)
    ucr = UserCarrierRole(
        user_id=u.id,
        carrier_id=carrier.id,
        carrier_role_id=recruiter_role.id,
    )
    await ucr.save(db)
    return u


@pytest_asyncio.fixture
async def user_with_telegram(
    db: AsyncSession, carrier: Client, recruiter_role: CarrierRole
) -> User:
    u = User(
        email="notif_telegram_user@example.com",
        first_name="Telegram",
        last_name="User",
        role=SystemRoleEnum.manager,
        is_active=True,
        telegram_chat_id="12345678",
    )
    await u.save(db)
    ucr = UserCarrierRole(
        user_id=u.id,
        carrier_id=carrier.id,
        carrier_role_id=recruiter_role.id,
    )
    await ucr.save(db)
    return u


@pytest_asyncio.fixture
async def user_no_telegram(
    db: AsyncSession, carrier: Client, recruiter_role: CarrierRole
) -> User:
    u = User(
        email="notif_notelegram_user@example.com",
        first_name="NoTelegram",
        last_name="User",
        role=SystemRoleEnum.manager,
        is_active=True,
        telegram_chat_id=None,
    )
    await u.save(db)
    ucr = UserCarrierRole(
        user_id=u.id,
        carrier_id=carrier.id,
        carrier_role_id=recruiter_role.id,
    )
    await ucr.save(db)
    return u


# ---------------------------------------------------------------------------
# Email dispatch tests
# ---------------------------------------------------------------------------


class TestEmailSend:
    async def test_email_send_calls_email_service(
        self,
        db: AsyncSession,
        carrier: Client,
        user_with_email: User,
    ):
        """Email task calls _send_email_raw with the correct idempotency_key."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        # Enable email preference explicitly
        pref = UserNotificationPreference(
            user_id=user_with_email.id,
            event_type=NotificationEventType.candidate_application_submitted,
            channel=NotificationChannel.email,
            enabled=True,
        )
        db.add(pref)
        await db.flush()

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
            entity_id=42,
        )
        # A second, materially different notification sharing the same
        # (event_type, user_id, entity_id) triple — the exact shape the old
        # ``notif:{event_type}:{user_id}:{entity_id}`` scheme collided on.
        other_payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
            entity_id=42,
            title="A completely different notice",
            message="With completely different content.",
        )

        mock_email_service = MagicMock()
        mock_email_service.send_notification_email = MagicMock()

        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                # A fresh context manager per call — the async-generator-backed
                # one `_db_ctx` returns is single-use, and this test sends
                # twice.
                side_effect=lambda: _db_ctx(db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch(
                "fleetmule_core.services.notification_email_builder"
                ".build_notification_email_html",
                return_value=("subject", "<html></html>"),
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_email_async(user_with_email.id, payload)
            await _send_notification_email_async(user_with_email.id, other_payload)

        assert mock_email_service.send_notification_email.call_count == 2
        call1, call2 = mock_email_service.send_notification_email.call_args_list

        # No dedup_key on either payload, so the key is a content hash of the
        # body-affecting fields (EMAIL-DELIV-B) rather than the coarse
        # ``notif:{event_type}:{user_id}:{entity_id}`` scheme — assert the
        # documented prefix rather than recomputing the hash with the
        # function under test (that would be tautological).
        prefix = f"notif:candidate_application_submitted:{user_with_email.id}:"
        assert call1.kwargs["idempotency_key"].startswith(prefix)
        assert call2.kwargs["idempotency_key"].startswith(prefix)
        # Two different notifications on the same (event_type, user_id,
        # entity_id) triple must never share a key.
        assert call1.kwargs["idempotency_key"] != call2.kwargs["idempotency_key"]
        assert call1.kwargs["to"] == user_with_email.email
        assert call2.kwargs["to"] == user_with_email.email

    async def test_email_skips_when_preference_disabled_at_delivery_time(
        self,
        db: AsyncSession,
        carrier: Client,
        user_with_email: User,
    ):
        """Even if enqueued, email is skipped when preference is disabled at delivery."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        # Disable email preference at delivery time
        pref = UserNotificationPreference(
            user_id=user_with_email.id,
            event_type=NotificationEventType.candidate_application_submitted,
            channel=NotificationChannel.email,
            enabled=False,
        )
        db.add(pref)
        await db.flush()

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
        )

        mock_email_service = MagicMock()
        mock_email_service.send_notification_email = MagicMock()

        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_email_async(user_with_email.id, payload)

        mock_email_service.send_notification_email.assert_not_called()

    async def test_email_skips_when_role_revoked_between_enqueue_and_delivery(
        self,
        db: AsyncSession,
        carrier: Client,
        fleet_manager_role: CarrierRole,
    ):
        """Email is NOT sent when the user's role no longer satisfies relevant_roles at delivery.

        Seeds a user with 'fleet_manager' role only.
        candidate_application_submitted requires _HIRING_ROLES
        (carrier_owner, carrier_admin, recruiter) — fleet_manager is excluded.
        """
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        # Create a user with fleet_manager (not a hiring role)
        user = User(
            email="fleet_role_revoked@example.com",
            first_name="Fleet",
            last_name="RoleCheck",
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await user.save(db)
        ucr = UserCarrierRole(
            user_id=user.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        )
        await ucr.save(db)

        # Enable email preference so the only skip reason is the role check
        pref = UserNotificationPreference(
            user_id=user.id,
            event_type=NotificationEventType.candidate_application_submitted,
            channel=NotificationChannel.email,
            enabled=True,
        )
        db.add(pref)
        await db.flush()

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
            entity_id=99,
        )

        mock_email_service = MagicMock()
        mock_email_service.send_notification_email = MagicMock()

        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=mock_email_service,
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_email_async(user.id, payload)

        (
            mock_email_service.send_notification_email.assert_not_called(),
            (
                "Email must NOT be sent when user's role is not in relevant_roles "
                "for candidate_application_submitted"
            ),
        )


# ---------------------------------------------------------------------------
# Telegram dispatch tests
# ---------------------------------------------------------------------------


class TestTelegramSend:
    async def test_telegram_send_calls_telegram_service(
        self,
        db: AsyncSession,
        carrier: Client,
        user_with_telegram: User,
    ):
        """Telegram task calls TelegramShareService.send_message with correct args."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        # Enable telegram preference
        pref = UserNotificationPreference(
            user_id=user_with_telegram.id,
            event_type=NotificationEventType.candidate_application_submitted,
            channel=NotificationChannel.telegram,
            enabled=True,
        )
        db.add(pref)
        await db.flush()

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
            title="App Submitted",
            message="A candidate applied.",
            action_url="/carriers/1/hiring/42",
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())

        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"
        mock_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = "test-token"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg_instance,
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_telegram_async(user_with_telegram.id, payload)

        mock_tg_instance.send_message.assert_called_once()
        call_args = mock_tg_instance.send_message.call_args
        assert call_args.kwargs["chat_id"] == user_with_telegram.telegram_chat_id
        assert "App Submitted" in call_args.kwargs["text"]

    async def test_telegram_skips_user_without_chat_id(
        self,
        db: AsyncSession,
        carrier: Client,
        user_no_telegram: User,
    ):
        """Telegram task logs debug and skips when telegram_chat_id is None."""
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())

        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"
        mock_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = "test-token"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=mock_tg_instance,
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_telegram_async(user_no_telegram.id, payload)

        # No send_message call when chat_id is None
        mock_tg_instance.send_message.assert_not_called()


# ---------------------------------------------------------------------------
# Automation dispatch tests
# ---------------------------------------------------------------------------


class TestAutomationDispatch:
    async def test_automation_rule_triggered_for_matching_event(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """A matching active UcAutomationRule is executed when the event fires."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = UcAutomationRule(
            carrier_id=carrier.id,
            name="Test Rule Active",
            event_name="candidate_application_submitted",
            conditions={},
            actions={"type": "log", "message": "candidate applied"},
            active=True,
        )
        await rule.save(db)

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
        )

        executed_rule_ids: list[int] = []

        from src.workers.tasks import notification_dispatch as nd_mod

        original_execute = nd_mod._execute_automation_rule

        # ``**kwargs`` rather than a mirrored signature: this stub wraps the
        # real function, so anything the dispatcher passes it should reach
        # the real one. Naming the parameters instead turns a new keyword
        # into a TypeError the dispatch loop swallows as a rule error, which
        # reads as "the rule did not fire" rather than "the stub is stale".
        async def tracking_execute(
            rule_obj: UcAutomationRule, payload_obj: dict, **kwargs
        ):
            executed_rule_ids.append(rule_obj.id)
            return await original_execute(rule_obj, payload_obj, **kwargs)

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", tracking_execute),
        ):
            await _dispatch_notification_automations_async(payload)

        assert rule.id in executed_rule_ids, (
            f"Expected rule {rule.id} to be executed, got: {executed_rule_ids}"
        )

    async def test_connected_chats_are_read_once_for_all_rules(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """One event matching several rules reads the connected set once.

        The set is a property of the carrier, not of the rule, so resolving it
        inside the loop is two SELECTs per matching rule against the same two
        tables — and this is the one destination-filtering call site that used
        to do that, while the video path and the audit script already resolved
        once per carrier.
        """
        from src.workers.tasks import notification_dispatch as nd_mod
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        for n in range(3):
            rule = UcAutomationRule(
                carrier_id=carrier.id,
                name=f"Notify Rule {n}",
                event_name="candidate_application_submitted",
                conditions={},
                actions={
                    "type": "notify_channels",
                    "emails": [],
                    "telegram_chat_ids": [f"-100chat{n}"],
                },
                active=True,
            )
            await rule.save(db)

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
        )

        original = nd_mod.get_connected_chat_ids
        calls: list[int] = []

        async def counting_get_connected(db_arg, carrier_id):
            calls.append(carrier_id)
            return await original(db_arg, carrier_id)

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.object(nd_mod, "get_connected_chat_ids", counting_get_connected),
            patch(
                "src.workers.tasks.notification_dispatch.deliver_to_custom_channels",
                new=AsyncMock(return_value={}),
            ),
        ):
            await _dispatch_notification_automations_async(payload)

        assert calls == [carrier.id], (
            f"expected one lookup for carrier {carrier.id}, got {calls}"
        )

    async def test_automation_inactive_rule_skipped(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """An inactive UcAutomationRule is NOT executed."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = UcAutomationRule(
            carrier_id=carrier.id,
            name="Inactive Rule Test",
            event_name="candidate_application_submitted",
            conditions={},
            actions={"type": "log", "message": "should not run"},
            active=False,
        )
        await rule.save(db)

        payload = _make_payload(
            event_type="candidate_application_submitted",
            client_id=carrier.id,
        )

        executed_rule_ids: list[int] = []

        from src.workers.tasks import notification_dispatch as nd_mod

        original_execute = nd_mod._execute_automation_rule

        # ``**kwargs`` rather than a mirrored signature: this stub wraps the
        # real function, so anything the dispatcher passes it should reach
        # the real one. Naming the parameters instead turns a new keyword
        # into a TypeError the dispatch loop swallows as a rule error, which
        # reads as "the rule did not fire" rather than "the stub is stale".
        async def tracking_execute(
            rule_obj: UcAutomationRule, payload_obj: dict, **kwargs
        ):
            executed_rule_ids.append(rule_obj.id)
            return await original_execute(rule_obj, payload_obj, **kwargs)

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", tracking_execute),
        ):
            await _dispatch_notification_automations_async(payload)

        assert rule.id not in executed_rule_ids, (
            f"Inactive rule {rule.id} should not have been executed"
        )

    async def test_automation_rule_triggered_for_second_of_three_events(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """A multi-event rule fires when the incoming event is not the first
        entry in its ``event_names`` list."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = UcAutomationRule(
            carrier_id=carrier.id,
            name="Multi-Event Rule",
            event_name="candidate_application_submitted",
            event_names=[
                "candidate_application_submitted",
                "vehicle_pm_due",
                "work_order_created",
            ],
            conditions={},
            actions={"type": "log", "message": "multi-event rule fired"},
            active=True,
        )
        await rule.save(db)

        payload = _make_payload(
            event_type="vehicle_pm_due",
            client_id=carrier.id,
        )

        executed_rule_ids: list[int] = []

        from src.workers.tasks import notification_dispatch as nd_mod

        original_execute = nd_mod._execute_automation_rule

        # ``**kwargs`` rather than a mirrored signature: this stub wraps the
        # real function, so anything the dispatcher passes it should reach
        # the real one. Naming the parameters instead turns a new keyword
        # into a TypeError the dispatch loop swallows as a rule error, which
        # reads as "the rule did not fire" rather than "the stub is stale".
        async def tracking_execute(
            rule_obj: UcAutomationRule, payload_obj: dict, **kwargs
        ):
            executed_rule_ids.append(rule_obj.id)
            return await original_execute(rule_obj, payload_obj, **kwargs)

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", tracking_execute),
        ):
            await _dispatch_notification_automations_async(payload)

        assert rule.id in executed_rule_ids, (
            f"Expected multi-event rule {rule.id} to be executed, "
            f"got: {executed_rule_ids}"
        )

    async def test_automation_rule_not_triggered_for_non_listed_event(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """A multi-event rule does NOT fire for an event absent from its
        ``event_names`` list."""
        from src.workers.tasks.notification_dispatch import (
            _dispatch_notification_automations_async,
        )

        rule = UcAutomationRule(
            carrier_id=carrier.id,
            name="Multi-Event Rule Not Matching",
            event_name="candidate_application_submitted",
            event_names=["candidate_application_submitted", "vehicle_pm_due"],
            conditions={},
            actions={"type": "log", "message": "should not fire"},
            active=True,
        )
        await rule.save(db)

        payload = _make_payload(
            event_type="task_assigned",
            client_id=carrier.id,
        )

        executed_rule_ids: list[int] = []

        from src.workers.tasks import notification_dispatch as nd_mod

        original_execute = nd_mod._execute_automation_rule

        # ``**kwargs`` rather than a mirrored signature: this stub wraps the
        # real function, so anything the dispatcher passes it should reach
        # the real one. Naming the parameters instead turns a new keyword
        # into a TypeError the dispatch loop swallows as a rule error, which
        # reads as "the rule did not fire" rather than "the stub is stale".
        async def tracking_execute(
            rule_obj: UcAutomationRule, payload_obj: dict, **kwargs
        ):
            executed_rule_ids.append(rule_obj.id)
            return await original_execute(rule_obj, payload_obj, **kwargs)

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.object(nd_mod, "_execute_automation_rule", tracking_execute),
        ):
            await _dispatch_notification_automations_async(payload)

        assert rule.id not in executed_rule_ids, (
            f"Rule {rule.id} should not have been executed for a non-listed event"
        )


# ---------------------------------------------------------------------------
# Deactivated users
# ---------------------------------------------------------------------------


class TestDeactivatedUserIsNotSent:
    """Deactivation keeps a user's carrier roles, so the role re-check alone
    would still pass; ``is_active`` is what stops the send."""

    async def _deactivate_with_pref(
        self, db: AsyncSession, user: User, channel: NotificationChannel
    ) -> None:
        db.add(
            UserNotificationPreference(
                user_id=user.id,
                event_type=NotificationEventType.candidate_application_submitted,
                channel=channel,
                enabled=True,
            )
        )
        user.is_active = False
        db.add(user)
        await db.flush()

    async def test_email_is_not_sent(
        self, db: AsyncSession, carrier: Client, user_with_email: User
    ):
        from src.workers.tasks.notification_dispatch import (
            _send_notification_email_async,
        )

        await self._deactivate_with_pref(db, user_with_email, NotificationChannel.email)
        email_service = MagicMock()

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "fleetmule_core.integrations.email.get_default_email_service",
                return_value=email_service,
            ),
        ):
            await _send_notification_email_async(
                user_with_email.id, _make_payload(client_id=carrier.id)
            )

        email_service.send_notification_email.assert_not_called()

    async def test_telegram_is_not_sent(
        self, db: AsyncSession, carrier: Client, user_with_telegram: User
    ):
        from src.workers.tasks.notification_dispatch import (
            _send_notification_telegram_async,
        )

        await self._deactivate_with_pref(
            db, user_with_telegram, NotificationChannel.telegram
        )
        tg = MagicMock()
        tg.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_settings = MagicMock()
        mock_settings.FRONTEND_BASE_URL = "https://app.fleetmule.com"
        mock_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = "test-token"

        with (
            patch(
                "src.workers.tasks.notification_dispatch.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "src.workers.tasks.notification_dispatch.TelegramShareService",
                return_value=tg,
            ),
            patch("src.workers.tasks.notification_dispatch.settings", mock_settings),
        ):
            await _send_notification_telegram_async(
                user_with_telegram.id, _make_payload(client_id=carrier.id)
            )

        tg.send_message.assert_not_called()
