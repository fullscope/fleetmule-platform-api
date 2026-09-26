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

import asyncio
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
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
from structlog.testing import capture_logs

from tests.conftest import requires_agent_policy_core, telegram_send_outcome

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


async def _connect_group(
    db: AsyncSession, carrier: Client, telegram_group_id: str
) -> BotAllowedGroup:
    """Connect a Telegram group to *carrier*.

    Delivery filters a rule's chat ids against the carrier's connected chats
    (``services/telegram_destination_service``), so a rule alone sends
    nowhere — the group has to exist as well.

    Idempotent on ``(telegram_group_id, client_id)``, matching both the
    unique constraint and ``admin_service.register_group``: two rules may
    legitimately name the same chat.
    """
    existing = (
        await db.exec(
            select(BotAllowedGroup).where(
                BotAllowedGroup.client_id == carrier.id,
                BotAllowedGroup.telegram_group_id == telegram_group_id,
            )
        )
    ).first()
    if existing is not None:
        return existing

    group = BotAllowedGroup(
        telegram_group_id=telegram_group_id,
        telegram_group_title="Safety Group",
        client_id=carrier.id,
        is_active=True,
    )
    await group.save(db)
    return group


async def _make_rule(
    db: AsyncSession,
    carrier: Client,
    *,
    telegram_chat_ids: list[str],
    active: bool = True,
    name: str = "Safety Video Group Rule",
    connect_groups: bool = True,
) -> UcAutomationRule:
    """Create a notify_channels rule and, by default, connect its chats.

    Pass ``connect_groups=False`` to build the shape of a rule written before
    the destination check existed — one naming a chat the carrier is not
    connected to.
    """
    if connect_groups:
        for chat_id in telegram_chat_ids:
            await _connect_group(db, carrier, chat_id)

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


def _dispatch_kwargs(db, mock_settings, mock_tg_cls, video_files=None):
    files = list(video_files) if video_files is not None else list(VIDEO_FILES)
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
            new=AsyncMock(return_value=files),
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

    @requires_agent_policy_core
    async def test_a_service_account_holding_a_safety_role_gets_no_video(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
        fleet_manager_role: CarrierRole,
    ):
        """The recipient query is a hand-written copy of
        ``notify_client_users_rbac``, so it needs that function's
        service-account filter as well. Molly with a safety role and a chat id
        — neither true today — would otherwise start receiving these videos;
        the person beside her still does."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        molly = User(
            email="molly@agents.fleetmule.internal",
            first_name="Molly",
            role=SystemRoleEnum.user,
            is_active=True,
            is_service=True,
            telegram_chat_id="999000111",
        )
        await molly.save(db)
        await UserCarrierRole(
            user_id=molly.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        ).save(db)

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

        sent_to = {
            call.kwargs["chat_id"]
            for sender in (
                mock_tg_instance.send_video,
                mock_tg_instance.send_video_by_file_id,
            )
            for call in sender.await_args_list
        }
        assert user_with_telegram.telegram_chat_id in sent_to
        assert molly.telegram_chat_id not in sent_to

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

    async def test_drops_chat_ids_the_carrier_is_not_connected_to(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """This path ships dashcam footage, so a stored id naming a chat
        outside the carrier is dropped rather than sent."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _resolve_automation_telegram_chat_ids,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-100connected"], name="R1")
        await _make_rule(
            db,
            carrier,
            telegram_chat_ids=["-100stranger"],
            name="R2",
            connect_groups=False,
        )

        chat_ids = await _resolve_automation_telegram_chat_ids(
            db, carrier.id, "safety_event_created"
        )

        assert chat_ids == ["-100connected"]

    async def test_drop_is_logged_naming_the_dropped_ids(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """A silently vanishing destination is the failure mode this fix must
        not introduce — the drop names the ids in one line.

        Asserted against the service's own logger rather than
        ``capture_logs()``: structlog caches a bound logger on first use, so
        once any earlier test in the session has logged through this module
        the capture no longer intercepts it and the assertion passes or fails
        on test order rather than on behaviour.
        """
        from src.workers.tasks.safety_event_video_dispatch import (
            _resolve_automation_telegram_chat_ids,
        )

        await _make_rule(
            db,
            carrier,
            telegram_chat_ids=["-100stranger", "-100other"],
            connect_groups=False,
        )

        with patch("src.services.telegram_destination_service.logger") as mock_logger:
            chat_ids = await _resolve_automation_telegram_chat_ids(
                db, carrier.id, "safety_event_created"
            )

        assert chat_ids == []
        # One line per delivery, not one per id.
        assert mock_logger.error.call_count == 1
        event, kwargs = (
            mock_logger.error.call_args.args[0],
            mock_logger.error.call_args.kwargs,
        )
        assert event == "notification_automation_telegram_destination_dropped"
        assert kwargs["dropped_chat_ids"] == ["-100stranger", "-100other"]
        assert kwargs["carrier_id"] == carrier.id

    async def test_group_disconnected_after_the_rule_was_written_is_dropped(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """Create-time validation cannot cover this: the group was connected
        when the rule was written and was disconnected afterwards."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _resolve_automation_telegram_chat_ids,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-100was_connected"])
        group = (
            await db.exec(
                select(BotAllowedGroup).where(
                    BotAllowedGroup.telegram_group_id == "-100was_connected"
                )
            )
        ).one()
        group.is_active = False
        await group.save(db)

        chat_ids = await _resolve_automation_telegram_chat_ids(
            db, carrier.id, "safety_event_created"
        )

        assert chat_ids == []


# ---------------------------------------------------------------------------
# Parallel download behavior (_download_event_videos)
# ---------------------------------------------------------------------------


class TestDownloadEventVideosConcurrency:
    async def test_downloads_run_concurrently_not_sequentially(
        self,
        db,
        carrier,
        integration,
    ):
        """The forward/inward/trackedInward URLs are downloaded concurrently
        via asyncio.gather rather than one-after-another — total wall time
        should be close to the single slowest download, not the sum of all
        three."""
        from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState

        from src.workers.tasks.safety_event_video_dispatch import (
            _download_event_videos,
        )

        now = datetime.now(UTC)
        evt = SafetyEvent(
            client_id=carrier.id,
            integration_id=integration.id,
            external_event_id="evt-concurrency-001",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["mobileUsage"],
            event_time=now,
            created_at_source=now,
            asset_name="Truck 9",
            media_urls=[
                "https://samsara.example.com/video-0.mp4",
                "https://samsara.example.com/video-1.mp4",
                "https://samsara.example.com/video-2.mp4",
            ],
        )
        await evt.save(db)

        delay_by_index = {0: 0.2, 1: 0.2, 2: 0.2}

        class FakeResponse:
            def __init__(self, content: bytes):
                self.status_code = 200
                self.content = content

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url: str):
                idx = int(url.rsplit("-", 1)[-1].split(".")[0])
                await asyncio.sleep(delay_by_index[idx])
                return FakeResponse(f"bytes-{idx}".encode())

        with patch("httpx.AsyncClient", FakeAsyncClient):
            start = time.monotonic()
            results = await _download_event_videos(evt, integration.id, db)
            elapsed = time.monotonic() - start

        # Sequential would take ~0.6s; concurrent should take ~0.2s. Use a
        # generous threshold to avoid flakiness while still clearly
        # distinguishing concurrent from sequential execution.
        assert elapsed < 0.45
        assert len(results) == 3
        # Order must match evt.media_urls (forward, inward, trackedInward)
        # regardless of which download happened to finish first.
        assert [content for _, content in results] == [
            b"bytes-0",
            b"bytes-1",
            b"bytes-2",
        ]

    async def test_one_failed_download_does_not_block_or_drop_the_others(
        self,
        db,
        carrier,
        integration,
    ):
        """A failure downloading one camera's clip (e.g. the inward camera)
        must not prevent the other clips from being returned."""
        from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState

        from src.workers.tasks.safety_event_video_dispatch import (
            _download_event_videos,
        )

        now = datetime.now(UTC)
        evt = SafetyEvent(
            client_id=carrier.id,
            integration_id=integration.id,
            external_event_id="evt-concurrency-002",
            event_state=SafetyEventState.needs_review,
            behavior_labels=["mobileUsage"],
            event_time=now,
            created_at_source=now,
            asset_name="Truck 9",
            media_urls=[
                "https://samsara.example.com/video-0.mp4",
                "https://samsara.example.com/video-1.mp4",
                "https://samsara.example.com/video-2.mp4",
            ],
        )
        await evt.save(db)

        class FakeResponse:
            def __init__(self, content: bytes):
                self.status_code = 200
                self.content = content

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url: str):
                idx = int(url.rsplit("-", 1)[-1].split(".")[0])
                if idx == 1:
                    raise RuntimeError("network error downloading inward camera")
                return FakeResponse(f"bytes-{idx}".encode())

        with patch("httpx.AsyncClient", FakeAsyncClient):
            results = await _download_event_videos(evt, integration.id, db)

        # The two successful downloads (forward, trackedInward) are still
        # returned, in order, despite the inward-camera download failing.
        assert len(results) == 2
        filenames = [f for f, _ in results]
        assert filenames[0] == f"safety_event_{evt.id}_camera_1.mp4"
        assert filenames[1] == f"safety_event_{evt.id}_camera_3.mp4"
        assert [content for _, content in results] == [b"bytes-0", b"bytes-2"]


# ---------------------------------------------------------------------------
# Parallel first-upload fan-out (_send_videos_to_chat)
# ---------------------------------------------------------------------------


class TestSendVideosToChatParallelUploadFanOut:
    async def test_uncached_videos_uploaded_concurrently_and_cache_populated(self):
        """When nothing is cached yet (first recipient), all not-yet-cached
        videos are uploaded concurrently and file_id_cache ends up correctly
        populated for every one of them."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [
            ("safety_event_1_camera_1.mp4", b"forward-bytes"),
            ("safety_event_1_camera_2.mp4", b"inward-bytes"),
            ("safety_event_1_camera_3.mp4", b"tracked-bytes"),
        ]
        file_id_cache: dict[str, str] = {}

        delay_by_filename = {
            "safety_event_1_camera_1.mp4": 0.2,
            "safety_event_1_camera_2.mp4": 0.2,
            "safety_event_1_camera_3.mp4": 0.2,
        }

        async def fake_send_video(chat_id, file_bytes, filename, caption=None):
            await asyncio.sleep(delay_by_filename[filename])
            return f"fid-{filename}"

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(side_effect=fake_send_video)
        mock_tg_instance.send_video_by_file_id = AsyncMock()
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            start = time.monotonic()
            await _send_videos_to_chat(
                "123456", video_files, "caption", "token", file_id_cache
            )
            elapsed = time.monotonic() - start

        # ~0.6s if serial, ~0.2s if concurrent.
        assert elapsed < 0.45
        assert mock_tg_instance.send_video.await_count == 3
        assert file_id_cache == {
            "safety_event_1_camera_1.mp4": "fid-safety_event_1_camera_1.mp4",
            "safety_event_1_camera_2.mp4": "fid-safety_event_1_camera_2.mp4",
            "safety_event_1_camera_3.mp4": "fid-safety_event_1_camera_3.mp4",
        }
        mock_tg_instance.send_video_by_file_id.assert_not_awaited()

    async def test_one_upload_failure_does_not_block_the_others(self):
        """One video's upload raising must not prevent the other videos from
        uploading and being cached — matches the previous serial try/except
        isolation, now under concurrent execution."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [
            ("safety_event_1_camera_1.mp4", b"forward-bytes"),
            ("safety_event_1_camera_2.mp4", b"inward-bytes"),
            ("safety_event_1_camera_3.mp4", b"tracked-bytes"),
        ]
        file_id_cache: dict[str, str] = {}

        async def fake_send_video(chat_id, file_bytes, filename, caption=None):
            if filename == "safety_event_1_camera_2.mp4":
                raise RuntimeError("telegram upload failed")
            return f"fid-{filename}"

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(side_effect=fake_send_video)
        mock_tg_instance.send_video_by_file_id = AsyncMock()
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            # Must not raise despite one upload failing.
            await _send_videos_to_chat(
                "123456", video_files, "caption", "token", file_id_cache
            )

        assert mock_tg_instance.send_video.await_count == 3
        assert file_id_cache == {
            "safety_event_1_camera_1.mp4": "fid-safety_event_1_camera_1.mp4",
            "safety_event_1_camera_3.mp4": "fid-safety_event_1_camera_3.mp4",
        }
        assert "safety_event_1_camera_2.mp4" not in file_id_cache

    async def test_cached_videos_use_fast_path_uncached_use_upload(self):
        """A mix of cached and uncached videos: cached ones go through
        send_video_by_file_id, uncached ones go through the concurrent
        upload path, and the cache ends up complete for all videos."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [
            ("safety_event_1_camera_1.mp4", b"forward-bytes"),
            ("safety_event_1_camera_2.mp4", b"inward-bytes"),
        ]
        file_id_cache: dict[str, str] = {
            "safety_event_1_camera_1.mp4": "already-cached"
        }

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid-camera-2")
        mock_tg_instance.send_video_by_file_id = AsyncMock(
            return_value="already-cached"
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            await _send_videos_to_chat(
                "123456", video_files, "caption", "token", file_id_cache
            )

        mock_tg_instance.send_video_by_file_id.assert_awaited_once()
        assert (
            mock_tg_instance.send_video_by_file_id.call_args.kwargs["file_id"]
            == "already-cached"
        )
        mock_tg_instance.send_video.assert_awaited_once()
        assert (
            mock_tg_instance.send_video.call_args.kwargs["filename"]
            == "safety_event_1_camera_2.mp4"
        )
        assert file_id_cache["safety_event_1_camera_2.mp4"] == "fid-camera-2"


# ---------------------------------------------------------------------------
# Renamed video_filename log field (secondary bug 1)
# ---------------------------------------------------------------------------


class TestVideoFilenameLogField:
    async def test_cached_file_id_log_has_video_filename_not_source_file(self):
        """safety_video_telegram_cached_file_id must carry the actual video
        filename under the ``video_filename`` key — previously the manual
        ``filename=`` kwarg collided with structlog's auto-injected callsite
        ``filename`` (the .py source path) and was silently shadowed."""
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [("safety_event_9_camera_1.mp4", b"data")]
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="new-fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with capture_logs() as logs:
            with patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ):
                await _send_videos_to_chat(
                    "123456", video_files, "caption", "token", file_id_cache
                )

        cached_log = next(
            log
            for log in logs
            if log["event"] == "safety_video_telegram_cached_file_id"
        )
        assert cached_log["video_filename"] == "safety_event_9_camera_1.mp4"
        # The kwarg key must be "video_filename", not "filename" — the
        # latter collides with structlog's auto-injected callsite filename
        # (the .py source module) in the real app logging configuration.
        assert cached_log.get("filename") != "safety_event_9_camera_1.mp4"

    async def test_reused_file_id_log_has_video_filename(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [("safety_event_9_camera_1.mp4", b"data")]
        file_id_cache: dict[str, str] = {"safety_event_9_camera_1.mp4": "cached-fid"}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video_by_file_id = AsyncMock(return_value="cached-fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with capture_logs() as logs:
            with patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ):
                await _send_videos_to_chat(
                    "123456", video_files, "caption", "token", file_id_cache
                )

        reused_log = next(
            log
            for log in logs
            if log["event"] == "safety_video_telegram_reused_file_id"
        )
        assert reused_log["video_filename"] == "safety_event_9_camera_1.mp4"
        assert reused_log.get("filename") != "safety_event_9_camera_1.mp4"

    async def test_too_large_log_has_video_filename(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_videos_to_chat,
        )

        oversized = (
            "safety_event_9_camera_2.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with capture_logs() as logs:
            with patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ):
                await _send_videos_to_chat(
                    "123456",
                    [oversized],
                    "caption",
                    "token",
                    file_id_cache,
                    oversized_links=[
                        ("safety_event_9_camera_2.mp4", "https://s3.example.com/x")
                    ],
                    caption_plain="caption",
                )

        too_large_log = next(
            log for log in logs if log["event"] == "safety_video_telegram_too_large"
        )
        assert too_large_log["video_filename"] == "safety_event_9_camera_2.mp4"
        assert too_large_log.get("filename") != "safety_event_9_camera_2.mp4"

    async def test_failed_upload_log_has_video_filename(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [("safety_event_9_camera_3.mp4", b"data")]
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(side_effect=RuntimeError("boom"))
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with capture_logs() as logs:
            with patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ):
                await _send_videos_to_chat(
                    "123456", video_files, "caption", "token", file_id_cache
                )

        failed_log = next(
            log for log in logs if log["event"] == "safety_video_telegram_failed"
        )
        assert failed_log["video_filename"] == "safety_event_9_camera_3.mp4"
        assert failed_log.get("filename") != "safety_event_9_camera_3.mp4"


# ---------------------------------------------------------------------------
# Oversized / rate-limit → S3 upload + Telegram download link
# ---------------------------------------------------------------------------


class TestOversizedVideoS3LinkFallback:
    async def test_oversized_video_sends_precomputed_link_other_video_delivered(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_videos_to_chat,
        )

        small = ("safety_event_9_camera_1.mp4", b"small-bytes")
        big = (
            "safety_event_9_camera_2.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid-small")
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            await _send_videos_to_chat(
                "123456",
                [small, big],
                "*Original caption*",
                "token",
                file_id_cache,
                oversized_links=[
                    (big[0], "https://s3.example.com/big.mp4?sig=1"),
                ],
                caption_plain="Original caption",
            )

        mock_tg_instance.send_video.assert_awaited_once()
        call_kwargs = mock_tg_instance.send_video.call_args.kwargs
        assert call_kwargs["filename"] == "safety_event_9_camera_1.mp4"
        assert call_kwargs["caption"] == "*Original caption*"
        assert file_id_cache == {"safety_event_9_camera_1.mp4": "fid-small"}

        mock_tg_instance.send_message.assert_awaited_once()
        link_kwargs = mock_tg_instance.send_message.call_args.kwargs
        assert link_kwargs.get("parse_mode") is None
        link_text = link_kwargs["text"]
        assert "Original caption" in link_text
        assert "*Original caption*" not in link_text
        assert "too large for Telegram" in link_text
        assert "https://s3.example.com/big.mp4?sig=1" in link_text

    async def test_oversized_without_links_raises(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_videos_to_chat,
        )

        big = (
            "safety_event_9_camera_2.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_cls = MagicMock()
        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            with pytest.raises(RuntimeError, match="oversized video S3 links missing"):
                await _send_videos_to_chat("123456", [big], "caption", "token", {})

    async def test_oversized_link_send_failure_raises(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_videos_to_chat,
        )

        big = (
            "safety_event_9_camera_2.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(
            return_value=telegram_send_outcome(delivered=False)
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            with pytest.raises(RuntimeError, match="link delivery failed"):
                await _send_videos_to_chat(
                    "123456",
                    [big],
                    "caption",
                    "token",
                    {},
                    oversized_links=[(big[0], "https://s3.example.com/x")],
                    caption_plain="caption",
                )

    async def test_no_oversized_video_caption_unchanged(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [("safety_event_9_camera_1.mp4", b"small-bytes")]
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(return_value="fid-small")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            await _send_videos_to_chat(
                "123456", video_files, "Original caption", "token", file_id_cache
            )

        call_kwargs = mock_tg_instance.send_video.call_args.kwargs
        assert call_kwargs["caption"] == "Original caption"
        mock_tg_instance.send_message.assert_not_called()

    async def test_dispatch_uploads_oversized_once_for_multiple_recipients(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
        fleet_manager_role: CarrierRole,
    ):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_safety_event_videos,
        )

        user2 = User(
            email="safety_video_dm_user2@example.com",
            first_name="Video",
            last_name="Two",
            role=SystemRoleEnum.manager,
            is_active=True,
            telegram_chat_id="444555666",
        )
        await user2.save(db)
        await UserCarrierRole(
            user_id=user2.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        ).save(db)
        await _make_rule(db, carrier, telegram_chat_ids=["-1001"])

        big = (
            "safety_event_camera_1.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/big.mp4?sig=1"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(
            db, mock_settings, mock_tg_cls, video_files=[big]
        )
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_s3.upload_file.assert_called_once()
        key = mock_s3.upload_file.call_args.args[1]
        assert key.startswith(
            f"temp/safety-event-videos/{carrier.id}/{safety_event.id}/"
        )
        # 2 DMs + 1 group
        assert mock_tg_instance.send_message.await_count == 3

    async def test_dispatch_oversized_s3_failure_raises(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_safety_event_videos,
        )

        big = (
            "safety_event_camera_1.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_cls = MagicMock()
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = False
        p1, p2, p3, p4 = _dispatch_kwargs(
            db, mock_settings, mock_tg_cls, video_files=[big]
        )
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            with pytest.raises(RuntimeError, match="oversized S3 upload"):
                await _send_safety_event_videos(
                    carrier.id, [safety_event.id], integration.id
                )

    def test_presign_omits_inline_disposition(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            _PRESIGNED_LINK_EXPIRATION_SECONDS,
            _upload_videos_and_presign_links,
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = "https://s3.example.com/x"

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            links = _upload_videos_and_presign_links(
                client_id=1,
                event_id=2,
                video_files=[("clip.mp4", b"bytes")],
            )

        assert links == [("clip.mp4", "https://s3.example.com/x")]
        kwargs = mock_s3.get_presigned_download_url.call_args.kwargs
        assert kwargs["expiration"] == _PRESIGNED_LINK_EXPIRATION_SECONDS
        assert kwargs["filename"] == "clip.mp4"
        assert "disposition" not in kwargs
        assert "content_type" not in kwargs

    async def test_quiet_carrier_skips_oversized_s3_upload(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """Opted-out DMs and no group must not persist dashcam clips."""
        from fleetmule_core.models.notification_preferences import (
            NotificationChannel,
            NotificationEventType,
            UserNotificationPreference,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_safety_event_videos,
        )

        pref = UserNotificationPreference(
            user_id=user_with_telegram.id,
            event_type=NotificationEventType.safety_event_created,
            channel=NotificationChannel.telegram,
            enabled=False,
        )
        db.add(pref)
        await db.flush()

        big = (
            "safety_event_camera_1.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_instance.send_video = AsyncMock(return_value="fid")
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/big.mp4?sig=1"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(
            db, mock_settings, mock_tg_cls, video_files=[big]
        )
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_s3.upload_file.assert_not_called()
        mock_s3.get_presigned_download_url.assert_not_called()
        mock_tg_instance.send_message.assert_not_awaited()
        mock_tg_instance.send_video.assert_not_awaited()

    async def test_group_only_still_uploads_oversized(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
    ):
        """A group recipient is enough to upload even with zero eligible DMs."""
        from src.workers.tasks.safety_event_video_dispatch import (
            MAX_TELEGRAM_VIDEO_BYTES,
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-1001"])
        big = (
            "safety_event_camera_1.mp4",
            b"x" * (MAX_TELEGRAM_VIDEO_BYTES + 1),
        )
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/big.mp4?sig=1"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(
            db, mock_settings, mock_tg_cls, video_files=[big]
        )
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_s3.upload_file.assert_called_once()
        mock_tg_instance.send_message.assert_awaited_once()
        assert mock_tg_instance.send_message.call_args.kwargs["chat_id"] == "-1001"


class TestSafetyVideoRateLimitS3LinkFallback:
    async def test_rate_limit_during_dispatch_sends_s3_links_to_pending(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-1001"])

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(
                chat_id=user_with_telegram.telegram_chat_id, retry_after=9
            )
        )
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/clip.mp4?sig=abc"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            capture_logs() as logs,
        ):
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        mock_s3.upload_file.assert_called_once()
        key = mock_s3.upload_file.call_args.args[1]
        assert key.startswith(
            f"temp/safety-event-videos/{carrier.id}/{safety_event.id}/"
        )
        assert key.endswith("safety_event_camera_1.mp4")

        # DM user + automation group both still pending → both get the link.
        assert mock_tg_instance.send_message.await_count == 2
        for call in mock_tg_instance.send_message.await_args_list:
            assert call.kwargs.get("parse_mode") is None
        chat_ids = {
            c.kwargs["chat_id"] for c in mock_tg_instance.send_message.await_args_list
        }
        assert chat_ids == {user_with_telegram.telegram_chat_id, "-1001"}
        link_text = mock_tg_instance.send_message.await_args_list[0].kwargs["text"]
        assert "https://s3.example.com/clip.mp4?sig=abc" in link_text
        assert "rate limit" in link_text.lower()
        assert "*" not in link_text

        delivered = next(
            log for log in logs if log["event"] == "safety_video_s3_links_delivered"
        )
        assert delivered["event_id"] == safety_event.id
        assert delivered["link_count"] == 1

    async def test_rate_limit_send_message_failure_raises_for_celery_retry(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        """S3 links produced but Telegram delivery fails must not look like success."""
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(
                chat_id=user_with_telegram.telegram_chat_id, retry_after=9
            )
        )
        mock_tg_instance.send_message = AsyncMock(
            return_value=telegram_send_outcome(delivered=False)
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/clip.mp4?sig=abc"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            capture_logs() as logs,
        ):
            with pytest.raises(RuntimeError, match="S3 link fallback failed"):
                await _send_safety_event_videos(
                    carrier.id, [safety_event.id], integration.id
                )

        assert mock_tg_instance.send_message.await_count >= 1
        assert all(
            c.kwargs.get("parse_mode") is None
            for c in mock_tg_instance.send_message.await_args_list
        )
        assert not any(
            log["event"] == "safety_video_s3_links_delivered" for log in logs
        )
        assert any(
            log["event"] == "safety_video_s3_links_delivery_failed" for log in logs
        )

    async def test_rate_limit_s3_failure_raises_for_celery_retry(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(
                chat_id=user_with_telegram.telegram_chat_id, retry_after=9
            )
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = False

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            with pytest.raises(RuntimeError, match="S3 link fallback failed"):
                await _send_safety_event_videos(
                    carrier.id, [safety_event.id], integration.id
                )

    async def test_send_videos_propagates_rate_limit_for_caller_fallback(self):
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_videos_to_chat,
        )

        video_files = [("safety_event_1_camera_1.mp4", b"clip-bytes")]
        file_id_cache: dict[str, str] = {}

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(chat_id="123", retry_after=9)
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            with pytest.raises(TelegramRateLimitError):
                await _send_videos_to_chat(
                    "123", video_files, "caption", "token", file_id_cache
                )

    async def test_opted_out_user_does_not_receive_rate_limit_link(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
        fleet_manager_role: CarrierRole,
    ):
        from fleetmule_core.models.notification_preferences import (
            NotificationChannel,
            NotificationEventType,
            UserNotificationPreference,
        )
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        opted_out = User(
            email="opted_out_video@example.com",
            first_name="Opted",
            last_name="Out",
            role=SystemRoleEnum.manager,
            is_active=True,
            telegram_chat_id="999888777",
        )
        await opted_out.save(db)
        await UserCarrierRole(
            user_id=opted_out.id,
            carrier_id=carrier.id,
            carrier_role_id=fleet_manager_role.id,
        ).save(db)
        pref = UserNotificationPreference(
            user_id=opted_out.id,
            event_type=NotificationEventType.safety_event_created,
            channel=NotificationChannel.telegram,
            enabled=False,
        )
        db.add(pref)
        await db.flush()

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(
                chat_id=user_with_telegram.telegram_chat_id, retry_after=9
            )
        )
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/clip.mp4?sig=abc"
        )

        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            await _send_safety_event_videos(
                carrier.id, [safety_event.id], integration.id
            )

        chat_ids = {
            c.kwargs["chat_id"] for c in mock_tg_instance.send_message.await_args_list
        }
        assert opted_out.telegram_chat_id not in chat_ids
        assert user_with_telegram.telegram_chat_id in chat_ids

    async def test_partial_link_delivery_raises(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
        safety_event: SafetyEvent,
        user_with_telegram: User,
    ):
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _send_safety_event_videos,
        )

        await _make_rule(db, carrier, telegram_chat_ids=["-1001"])
        mock_tg_instance = MagicMock()
        mock_tg_instance.send_video = AsyncMock(
            side_effect=TelegramRateLimitError(
                chat_id=user_with_telegram.telegram_chat_id, retry_after=9
            )
        )
        mock_tg_instance.send_message = AsyncMock(
            side_effect=[
                telegram_send_outcome(),
                telegram_send_outcome(delivered=False),
            ]
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        mock_settings = _make_mock_settings()
        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/clip.mp4?sig=abc"
        )
        p1, p2, p3, p4 = _dispatch_kwargs(db, mock_settings, mock_tg_cls)
        with (
            p1,
            p2,
            p3,
            p4,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            with pytest.raises(RuntimeError, match="S3 link fallback failed"):
                await _send_safety_event_videos(
                    carrier.id, [safety_event.id], integration.id
                )


class TestSendTextToChat:
    async def test_rate_limit_returns_false_without_sleep(self):
        from fleetmule_core.services.telegram_share_service import (
            TelegramRateLimitError,
        )

        from src.workers.tasks.safety_event_video_dispatch import _send_text_to_chat

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(
            side_effect=TelegramRateLimitError(chat_id="123", retry_after=30)
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            with patch("asyncio.sleep", new=AsyncMock()) as sleep:
                ok = await _send_text_to_chat("123", "hello", "token")
        assert ok is False
        sleep.assert_not_awaited()

    async def test_send_message_true_returns_true(self):
        from src.workers.tasks.safety_event_video_dispatch import _send_text_to_chat

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            ok = await _send_text_to_chat("123", "hello", "token")
        assert ok is True
        assert mock_tg_instance.send_message.call_args.kwargs["parse_mode"] is None

    async def test_a_dead_personal_link_is_marked_when_the_caller_owns_the_user(self):
        """ENG-850: the S3-link path unlinks the chat it just got refused by."""
        from fleetmule_core.services.telegram_share_service import (
            TelegramDisconnectReason,
            TelegramFailureKind,
        )

        from src.workers.tasks.safety_event_video_dispatch import _send_text_to_chat

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(
            return_value=telegram_send_outcome(
                delivered=False,
                status_code=403,
                kind=TelegramFailureKind.chat_unreachable,
                reason=TelegramDisconnectReason.bot_blocked,
            )
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        user = MagicMock()
        fake_db = MagicMock()
        with (
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ),
            patch(
                "fleetmule_core.services.user_service.mark_telegram_unreachable",
                new=AsyncMock(return_value=True),
            ) as mark,
        ):
            ok = await _send_text_to_chat(
                "8984165036",
                "hello",
                "token",
                user_id=7,
                unlink_on_dead_chat=(fake_db, user),
            )

        assert ok is False
        mark.assert_awaited_once()
        assert mark.await_args.args[2] == TelegramDisconnectReason.bot_blocked

    async def test_a_dead_group_chat_is_logged_but_marks_nobody(self):
        """An automation group chat is nobody's personal link.

        The caller passes no user, so there is no row to unlink — and nothing
        may be marked off the back of a group the bot was removed from.
        """
        from fleetmule_core.services.telegram_share_service import (
            TelegramDisconnectReason,
            TelegramFailureKind,
        )

        from src.workers.tasks.safety_event_video_dispatch import _send_text_to_chat

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(
            return_value=telegram_send_outcome(
                delivered=False,
                status_code=403,
                kind=TelegramFailureKind.chat_unreachable,
                reason=TelegramDisconnectReason.bot_removed,
            )
        )
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)
        with (
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService",
                mock_tg_cls,
            ),
            patch(
                "fleetmule_core.services.user_service.mark_telegram_unreachable",
                new=AsyncMock(return_value=True),
            ) as mark,
        ):
            ok = await _send_text_to_chat(
                "-4972853041", "hello", "token", automation_delivery=True
            )

        assert ok is False
        mark.assert_not_awaited()


class TestSendSafetyEventVideosRetryConfig:
    def test_retry_backoff_is_sixty_seconds(self):
        from src.workers.tasks.safety_event_video_dispatch import (
            send_safety_event_videos,
        )

        assert send_safety_event_videos.retry_backoff == 60
        assert send_safety_event_videos.max_retries == 3


class TestSafetyVideoS3LinkRechecksGroupDestinations:
    async def test_disconnected_group_does_not_receive_s3_link(
        self,
        db: AsyncSession,
        carrier: Client,
    ):
        """The S3-link fallback re-checks group destinations, as it already
        re-checks each user's role and preference.

        A durable dashcam URL must not go to a group disconnected from the
        carrier after the first resolve.
        """
        from fleetmule_core.models.notification_preferences import (
            NotificationEventType,
        )

        from src.workers.tasks.safety_event_video_dispatch import (
            _deliver_s3_video_links,
        )

        await _connect_group(db, carrier, "-100still_connected")

        mock_tg_instance = MagicMock()
        mock_tg_instance.send_message = AsyncMock(return_value=telegram_send_outcome())
        mock_tg_cls = MagicMock(return_value=mock_tg_instance)

        with patch(
            "fleetmule_core.services.telegram_share_service.TelegramShareService",
            mock_tg_cls,
        ):
            delivered = await _deliver_s3_video_links(
                db=db,
                client_id=carrier.id,
                event_id=99,
                event_type=NotificationEventType.safety_event_created,
                links=[("clip.mp4", "https://s3.example.com/clip.mp4")],
                caption_plain="caption",
                bot_token="token",
                users_by_id={},
                pending_user_ids=[],
                pending_group_chat_ids=[
                    "-100still_connected",
                    "-100disconnected_since",
                ],
                reason="Telegram rate limit",
            )

        assert delivered is True
        assert mock_tg_instance.send_message.await_count == 1
        assert (
            mock_tg_instance.send_message.call_args.kwargs["chat_id"]
            == "-100still_connected"
        )
