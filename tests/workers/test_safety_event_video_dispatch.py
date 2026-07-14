"""Tests for src/workers/tasks/safety_event_video_dispatch.py.

Covers automation-rule group delivery of safety-event videos to Telegram
group chats, layered on top of the existing per-user DM delivery:

- A matching active ``notify_channels`` automation rule causes videos to be
  sent to its configured Telegram group chat id(s), with the same caption
  used for DM delivery.
- Telegram ``file_id`` caching is shared between DM and group delivery — the
  first send (DM or group) uploads bytes and caches the ``file_id``;
  subsequent sends (DM or group) reuse it via ``send_video_by_file_id``.
- No matching rule / an inactive rule / a rule with empty
  ``telegram_chat_ids`` results in no group sends; DM delivery is unaffected.
- A failure delivering to one group chat does not block delivery to other
  chats or to DM recipients (isolated per chat).
- Duplicate chat ids configured across multiple matching rules are
  de-duplicated — each unique chat id receives the video once.

Strategy: mirrors ``tests/workers/test_notification_dispatch.py`` — use the
real (in-memory SQLite) ``db`` fixture and real models so that the RBAC/role
and automation-rule queries exercise actual SQL, while ``_download_event_videos``
and ``TelegramShareService`` (both external I/O) are mocked.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _db_ctx(db: AsyncSession):
    """Return an async context manager that yields the given DB session."""

    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


def _make_mock_settings(bot_token: str = "test-bot-token") -> MagicMock:
    mock_settings = MagicMock()
    mock_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = bot_token
    return mock_settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    c = Client(name="Safety Video Test Carrier", usdot_number="8881111")
    await c.save(db)
    return c


@pytest_asyncio.fixture
async def integration(db: AsyncSession, carrier: Client) -> CarrierIntegration:
    i = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="encrypted-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
    )
    await i.save(db)
    return i


@pytest_asyncio.fixture
async def fleet_manager_role(db: AsyncSession) -> CarrierRole:
    """Return (or create) the 'fleet_manager' role — in _SAFETY_ROLES."""
    result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == "fleet_manager")
    )
    role = result.one_or_none()
    if role is None:
        role = CarrierRole(name="fleet_manager", description="Fleet Manager")
        await role.save(db)
    return role


@pytest_asyncio.fixture
async def user_with_telegram(
    db: AsyncSession, carrier: Client, fleet_manager_role: CarrierRole
) -> User:
    u = User(
        email="safety_video_dm_user@example.com",
        first_name="Video",
        last_name="User",
        role=SystemRoleEnum.manager,
        is_active=True,
        telegram_chat_id="111222333",
    )
    await u.save(db)
    ucr = UserCarrierRole(
        user_id=u.id,
        carrier_id=carrier.id,
        carrier_role_id=fleet_manager_role.id,
    )
    await ucr.save(db)
    return u


@pytest_asyncio.fixture
async def safety_event(
    db: AsyncSession, carrier: Client, integration: CarrierIntegration
) -> SafetyEvent:
    now = datetime.now(UTC)
    evt = SafetyEvent(
        client_id=carrier.id,
        integration_id=integration.id,
        external_event_id="evt-video-001",
        event_state=SafetyEventState.needs_review,
        behavior_labels=["mobileUsage"],
        event_time=now,
        created_at_source=now,
        asset_name="Truck 42",
        media_urls=["https://samsara.example.com/video1.mp4"],
    )
    await evt.save(db)
    return evt


async def _make_rule(
    db: AsyncSession,
    carrier: Client,
    *,
    telegram_chat_ids: list[str],
    active: bool = True,
    name: str = "Safety Video Group Rule",
) -> UcAutomationRule:
    rule = UcAutomationRule(
        carrier_id=carrier.id,
        name=name,
        event_name="safety_event_created",
        event_names=["safety_event_created"],
        conditions={},
        actions={
            "type": "notify_channels",
            "emails": [],
            "telegram_chat_ids": telegram_chat_ids,
        },
        active=active,
    )
    await rule.save(db)
    return rule


VIDEO_FILES = [("safety_event_camera_1.mp4", b"fake-video-bytes")]


def _dispatch_kwargs(db, mock_settings, mock_tg_cls):
    return (
        patch(
            "src.workers.tasks.safety_event_video_dispatch.get_async_db",
            return_value=_db_ctx(db),
        ),
        patch("src.settings.settings", mock_settings),
        patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ),
        patch(
            "src.workers.tasks.safety_event_video_dispatch._download_event_videos",
            new=AsyncMock(return_value=list(VIDEO_FILES)),
        ),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSafetyEventVideoAutomationGroupDelivery:
    async def test_matching_rule_sends_video_to_group_chat_with_caption(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
    ):
        """A matching active notify_channels rule delivers the event's videos
        to its configured Telegram group chat id, with a non-empty caption
        that identifies the event."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-5327293672"])

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="tg-file-id-1")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="tg-file-id-1")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_tg_instance.send_video.assert_awaited_once()
        call_kwargs = mock_tg_instance.send_video.call_args.kwargs
        assert call_kwargs["chat_id"] == "-5327293672"
        assert call_kwargs["file_bytes"] == b"fake-video-bytes"
        assert f"#{safety_event.id}" in call_kwargs["caption"]
        assert "Truck 42" in call_kwargs["caption"]
        # First (only) send for this chat id — no cached file_id to reuse yet.
        mock_tg_instance.send_video_by_file_id.assert_not_awaited()

    async def test_dm_then_group_reuses_cached_file_id(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """After a DM send caches a file_id, the group send for the same
        video reuses it via send_video_by_file_id instead of re-uploading,
        and uses the identical caption as the DM."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-999888777"])

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="cached-file-xyz")
        mock_tg_instance.send_video_by_file_id = AsyncMock(
            return_value="cached-file-xyz"
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        # DM upload happens once (bytes upload) for the user's chat id.
        mock_tg_instance.send_video.assert_awaited_once()
        dm_call = mock_tg_instance.send_video.call_args.kwargs
        assert dm_call["chat_id"] == user_with_telegram.telegram_chat_id

        # Group send reuses the cached file_id — no second upload.
        mock_tg_instance.send_video_by_file_id.assert_awaited_once()
        group_call = mock_tg_instance.send_video_by_file_id.call_args.kwargs
        assert group_call["chat_id"] == "-999888777"
        assert group_call["file_id"] == "cached-file-xyz"

        # Caption must be identical between DM and group delivery.
        assert dm_call["caption"] == group_call["caption"]

    async def test_no_rule_no_group_send_dm_unaffected(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """With no automation rule configured, no group sends happen but DM
        delivery to the eligible user proceeds unchanged."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_tg_instance.send_video.assert_awaited_once()
        assert (
            mock_tg_instance.send_video.call_args.kwargs["chat_id"]
            == user_with_telegram.telegram_chat_id
        )
        mock_tg_instance.send_video_by_file_id.assert_not_awaited()

    async def test_inactive_rule_no_group_send(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """An inactive rule's telegram_chat_ids are never used for group
        delivery; DM delivery is unaffected."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-123"], active=False)

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_tg_instance.send_video.assert_awaited_once()
        assert (
            mock_tg_instance.send_video.call_args.kwargs["chat_id"]
            == user_with_telegram.telegram_chat_id
        )
        mock_tg_instance.send_video_by_file_id.assert_not_awaited()

    async def test_empty_telegram_chat_ids_no_group_send(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """An active, matching rule with an empty telegram_chat_ids list
        contributes no group chat ids; DM delivery is unaffected."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=[])

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_tg_instance.send_video.assert_awaited_once()
        mock_tg_instance.send_video_by_file_id.assert_not_awaited()

    async def test_group_send_failure_does_not_block_other_deliveries(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """When TelegramShareService raises while constructing the client for
        one group chat, delivery to the other group chat and to the DM
        recipient still succeeds (per-chat failure isolation)."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-111", "-222"])

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid-shared")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="fid-shared")

        # Call order: DM (1st) -> group "-111" (2nd) -> group "-222" (3rd).
        # Simulate a hard failure constructing the Telegram client for the
        # first group chat only, to exercise the outer per-chat try/except.
        mock_tg_cls = MagicMock(
            side_effect=[
                mock_tg_instance,
                RuntimeError("telegram client init failed"),
                mock_tg_instance,
            ]
        )
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        # DM still delivered.
        mock_tg_instance.send_video.assert_awaited_once()
        assert (
            mock_tg_instance.send_video.call_args.kwargs["chat_id"]
            == user_with_telegram.telegram_chat_id
        )
        # Despite the first group chat's client construction failing, the
        # second group chat still received the (cached-file-id) send.
        mock_tg_instance.send_video_by_file_id.assert_awaited_once()
        assert (
            mock_tg_instance.send_video_by_file_id.call_args.kwargs["chat_id"] == "-222"
        )

    async def test_duplicate_chat_id_across_two_rules_sent_once(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
    ):
        """A chat id configured on more than one matching rule is
        de-duplicated — the video is delivered to it exactly once."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(
            db,
            carrier,
            telegram_chat_ids=["-555"],
            name="Rule A",
        )
        await _make_rule(
            db,
            carrier,
            telegram_chat_ids=["-555", "-666"],
            name="Rule B",
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid")
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with p1, p2, p3, p4:
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        # "-555" appears on both rules but must be delivered to exactly once
        # (not twice) — the first send uploads bytes (send_video), the
        # second unique chat id ("-666") reuses the cached file_id via
        # send_video_by_file_id since file_id_cache is keyed by filename.
        assert mock_tg_instance.send_video.await_count == 1
        assert mock_tg_instance.send_video.call_args.kwargs["chat_id"] == "-555"
        assert mock_tg_instance.send_video_by_file_id.await_count == 1
        assert (
            mock_tg_instance.send_video_by_file_id.call_args.kwargs["chat_id"] == "-666"
        )


class TestResolveAutomationTelegramChatIds:
    async def test_resolves_and_dedupes_chat_ids_reusing_rule_matching(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """_resolve_automation_telegram_chat_ids reuses
        _find_matching_automation_rules and de-dupes chat ids across rules,
        ignoring rules that aren't notify_channels or don't match the event."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _resolve_automation_telegram_chat_ids,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-1", "-2"], name="R1")
        await _make_rule(db, carrier, telegram_chat_ids=["-2", "-3"], name="R2")
        # Non-matching event — must not contribute chat ids.
        other = UcAutomationRule(
            carrier_id=carrier.id,
            name="Other Event Rule",
            event_name="document_expiring_soon",
            conditions={},
            actions={
                "type": "notify_channels",
                "telegram_chat_ids": ["-999"],
            },
            active=True,
        )
        await other.save(db)
        # Inactive — must not contribute chat ids.
        await _make_rule(
            db, carrier, telegram_chat_ids=["-inactive"], active=False, name="R3"
        )
        # Non notify_channels action — must not contribute chat ids.
        log_rule = UcAutomationRule(
            carrier_id=carrier.id,
            name="Log Rule",
            event_name="safety_event_created",
            conditions={},
            actions={"type": "log", "message": "hi"},
            active=True,
        )
        await log_rule.save(db)

        chat_ids = await _resolve_automation_telegram_chat_ids(
            db, carrier.id, "safety_event_created"
        )

        assert chat_ids == ["-1", "-2", "-3"]
