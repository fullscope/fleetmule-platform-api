"""Per-role channel access for the inbox WebSocket.

The socket's carrier scope decides which carriers' events a user receives;
this decides, within a carrier, whether an event about a message reaches a
user whose role may not view that message's channel — the same rule the
message list applies over HTTP. Without it a role switched to Telegram only
still got every inbound email's sender and preview pushed to the browser.

Events covered are the ones about a message (:data:`MESSAGE_EVENTS`). Every
publisher of those puts the message's ``inbox_id`` and ``channel_type`` in
the payload; a call status event carries no ``channel_type`` and is the
phone channel's. A call on the shared platform number names the platform
inbox, which has no toggles, and lists the carriers it rings for in
``audience_carrier_ids``; for anyone but platform staff it is judged on those
carriers' inboxes that take the shared number's calls. Any other event is
judged on the payload's ``carrier_id`` and ``inbox_id`` by the rule the HTTP
reads apply (``channel_permissions.ChannelAccess``). The user's channels per
carrier are read once and kept for :data:`REFRESH_SECONDS`, so a toggle
change reaches an open socket within that window without a database read per
event.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import structlog
from fleetmule_core.models.uc_message import ChannelType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission

from src.events.types import UcEventType
from src.services.unifiedchat_service.channel_permissions import (
    ChannelAccess,
    channel_access,
    message_channel_allowed,
)
from src.services.unifiedchat_service.inbox_resolver import (
    find_inbox_ids_routing_through_primary_voice,
)

logger = structlog.get_logger(__name__)

MESSAGE_EVENTS = frozenset(
    {
        UcEventType.MESSAGE_CREATED.value,
        UcEventType.MESSAGE_UPDATED.value,
        UcEventType.CONVERSATION_CREATED.value,
        UcEventType.CALL_STATUS_UPDATED.value,
    }
)

#: How long a user's channels at one carrier are trusted before re-reading.
REFRESH_SECONDS = 60

_MANAGE_PERMISSION = "inboxes.manage"
#: Platform staff see the platform inbox's events as its own (the socket's
#: ``include_null`` scope).
_PLATFORM_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


class ChannelVisibility:
    """One socket's view of which message events its user may receive."""

    def __init__(
        self,
        session_factory: Callable[[], Any],
        user: User,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session_factory = session_factory
        self._user = user
        self._clock = clock
        self._by_carrier: dict[int, tuple[float, ChannelAccess]] = {}
        self._manages: dict[int, tuple[float, bool]] = {}
        self._shared_inboxes: dict[int, tuple[float, list[int]]] = {}

    async def allows(self, channel: str, data: dict) -> bool:
        """Whether the event on ``channel`` with payload ``data`` may be sent.

        Never raises: a failed lookup withholds this one event (the client
        refetches over HTTP on the next) rather than ending the socket's
        reader, which would stop every event after it.
        """
        try:
            return await self._allows(channel, data)
        except Exception:
            logger.error("ws_channel_visibility_failed", channel=channel, exc_info=True)
            return False

    async def _allows(self, channel: str, data: dict) -> bool:
        if channel not in MESSAGE_EVENTS:
            return True
        channel_type = data.get("channel_type")
        if channel_type is None and channel == UcEventType.CALL_STATUS_UPDATED.value:
            channel_type = ChannelType.phone_call
        if message_channel_allowed(set(), channel_type):
            # Allowed with no channels at all: the message is on none (an
            # activity entry), so everyone in scope sees it.
            return True
        audience = data.get("audience_carrier_ids")
        if (
            isinstance(audience, list)
            and data.get("carrier_id") is None
            and self._user.role not in _PLATFORM_ROLES
        ):
            return await self._audience_allows(audience, channel_type)
        inbox_id = data.get("inbox_id")
        carrier_id = data.get("carrier_id")
        if inbox_id is not None:
            allowed = await self._allowed(
                None if carrier_id is None else int(carrier_id), int(inbox_id)
            )
            return message_channel_allowed(allowed, channel_type)
        if carrier_id is None:
            # The platform inbox has no channel toggles; the scope check
            # already limited it to platform staff.
            return True
        # Every publisher names the inbox; if one ever does not, only someone
        # holding every channel at the carrier can be sent the event safely.
        logger.warning("ws_message_event_without_inbox", channel=channel)
        return await self._manages_carrier(int(carrier_id))

    async def _audience_allows(
        self, carrier_ids: list[int], channel_type: str | None
    ) -> bool:
        for carrier_id in carrier_ids:
            inbox_ids = await self._shared_number_inboxes(int(carrier_id))
            if not inbox_ids:
                # No inbox there takes the call; only someone holding every
                # channel at the carrier is sent it, as for an unnamed inbox.
                if await self._manages_carrier(int(carrier_id)):
                    return True
                continue
            for inbox_id in inbox_ids:
                allowed = await self._allowed(int(carrier_id), inbox_id)
                if message_channel_allowed(allowed, channel_type):
                    return True
        return False

    async def _shared_number_inboxes(self, carrier_id: int) -> list[int]:
        cached = self._shared_inboxes.get(carrier_id)
        if cached is not None and self._fresh(cached[0]):
            return cached[1]
        async with self._session_factory() as db:
            inbox_ids = await find_inbox_ids_routing_through_primary_voice(
                db, [carrier_id]
            )
        self._shared_inboxes[carrier_id] = (self._clock(), inbox_ids)
        return inbox_ids

    def _fresh(self, stamp: float) -> bool:
        return self._clock() - stamp < REFRESH_SECONDS

    async def _allowed(self, carrier_id: int | None, inbox_id: int) -> set[str]:
        """Channels held on a conversation of *carrier_id* on *inbox_id*."""
        if carrier_id is None:
            platform = ChannelAccess(platform=self._user.role in _PLATFORM_ROLES)
            return platform.channels(None, inbox_id)
        cached = self._by_carrier.get(carrier_id)
        if cached is not None and self._fresh(cached[0]):
            return cached[1].channels(carrier_id, inbox_id)
        async with self._session_factory() as db:
            access = await channel_access(db, self._user, [carrier_id])
        self._by_carrier[carrier_id] = (self._clock(), access)
        return access.channels(carrier_id, inbox_id)

    async def _manages_carrier(self, carrier_id: int) -> bool:
        cached = self._manages.get(carrier_id)
        if cached is not None and self._fresh(cached[0]):
            return cached[1]
        async with self._session_factory() as db:
            manages = await has_carrier_permission(
                db, self._user, carrier_id, _MANAGE_PERMISSION
            )
        self._manages[carrier_id] = (self._clock(), manages)
        return manages
