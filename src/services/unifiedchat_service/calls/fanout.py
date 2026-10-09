"""Voice call fan-out resolution — shared by /voice (initial ring) and the
in-call switch endpoint.

Both flows answer the same question: "given an inbox the call landed on,
which operator identities are eligible to receive a ``<Client>`` leg right
now?" The rules are identical (allowed inbox set + online + not busy + one
identity per user, with carrier-system-default inboxes preferred) so we
keep them in one place rather than duplicating them across endpoints.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.calls.operator_identity import (
    inbox_id_from_identity,
    user_id_from_identity,
)
from src.services.unifiedchat_service.inbox_resolver import (
    find_carrier_ids_with_contact_phone,
    find_inbox_ids_routing_through_primary_voice,
)

logger = structlog.get_logger(__name__)


async def resolve_call_audience(
    db: AsyncSession,
    *,
    record_inbox: UcInbox,
    from_phone: str | None = None,
    conversation: UcConversation | None = None,
) -> tuple[set[int], list[int], list[int]]:
    """Return ``(allowed_inbox_ids, audience_carrier_ids, audience_inbox_ids)``.

    Mirrors the rule in the inbound /voice handler:

    - Calls to a carrier-owned inbox are confined to that inbox itself.
    - Calls to the platform primary inbox additionally include every
      carrier-owned inbox whose phone transport defaults to the primary
      account AND whose carrier has registered the caller as a contact.

    When the call is already recorded (``conversation`` supplied), the
    audience carrier ids previously stamped on
    ``conversation.additional_attributes.voice_audience_carrier_ids`` are
    reused so a mid-call lookup doesn't drift from the initial fan-out.
    Falls back to ``from_phone``-keyed lookup when no conversation is
    provided (the initial-ring path).
    """
    allowed_inbox_ids: set[int] = {record_inbox.id} if record_inbox.id else set()
    audience_carrier_ids: list[int] = []
    audience_inbox_ids: list[int] = []

    if record_inbox.type != UcInboxType.primary:
        return allowed_inbox_ids, audience_carrier_ids, audience_inbox_ids

    if conversation is not None:
        stored = (conversation.additional_attributes or {}).get(
            "voice_audience_carrier_ids"
        )
        if isinstance(stored, list):
            audience_carrier_ids = [int(c) for c in stored if c is not None]

    if not audience_carrier_ids and from_phone:
        try:
            normalized = BaseSmsService.format_phone_number(from_phone)
        except Exception:  # noqa: BLE001 — defensive against non-E.164 input
            normalized = from_phone
        audience_carrier_ids = await find_carrier_ids_with_contact_phone(db, normalized)

    audience_inbox_ids = await find_inbox_ids_routing_through_primary_voice(
        db, audience_carrier_ids
    )
    allowed_inbox_ids.update(audience_inbox_ids)
    return allowed_inbox_ids, audience_carrier_ids, audience_inbox_ids


async def drop_non_member_identities(
    db: AsyncSession, identities: list[str]
) -> list[str]:
    """Keep the identities whose user may still take calls on their inbox.

    Presence outlives membership by up to an hour of token TTL, so a member
    removed from a carrier (or deactivated) kept ringing on its inbox, and an
    identity naming an inbox its user never belonged to could count towards
    "all operators are busy". Same rule as ``list_voice_inboxes_for_user``:
    an active user with a role on the inbox's carrier, or for the platform
    primary a super_admin/admin. Order is preserved.
    """
    inbox_ids = {inbox_id_from_identity(i) for i in identities} - {None}
    user_ids = {user_id_from_identity(i) for i in identities} - {None}
    if not inbox_ids or not user_ids:
        return []
    inbox_result = await db.exec(
        select(UcInbox.id, UcInbox.carrier_id).where(UcInbox.id.in_(inbox_ids))
    )
    carrier_of_inbox = {row.id: row.carrier_id for row in inbox_result.all()}
    user_result = await db.exec(
        select(User.id, User.role, UserCarrierRole.carrier_id)
        .outerjoin(UserCarrierRole, UserCarrierRole.user_id == User.id)
        .where(User.id.in_(user_ids), User.is_active.is_(True))
    )
    carriers_of_user: dict[int, set[int]] = {}
    platform_users: set[int] = set()
    for row in user_result.all():
        carriers_of_user.setdefault(row.id, set())
        if row.carrier_id is not None:
            carriers_of_user[row.id].add(row.carrier_id)
        if row.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            platform_users.add(row.id)

    kept: list[str] = []
    for identity in identities:
        inbox_id = inbox_id_from_identity(identity)
        user_id = user_id_from_identity(identity)
        if inbox_id not in carrier_of_inbox or user_id not in carriers_of_user:
            continue
        carrier_id = carrier_of_inbox[inbox_id]
        if (carrier_id is None and user_id in platform_users) or (
            carrier_id in carriers_of_user[user_id]
        ):
            kept.append(identity)
    dropped = len(identities) - len(kept)
    if dropped:
        logger.info("voice_fanout_non_members_dropped", count=dropped)
    return kept


def select_fanout_identities(
    *,
    online: list[str],
    busy_user_ids: set[int],
    allowed_inbox_ids: set[int],
    audience_inbox_ids: list[int],
    record_inbox_id: int | None,
    exclude_user_ids: set[int] | None = None,
) -> list[str]:
    """Pick the operator identities to fan out to, one per user.

    Filter steps:
      1. Identity's inbox segment must be in ``allowed_inbox_ids``.
      2. Identity's user must not be currently busy.
      3. Identity's user must not be in ``exclude_user_ids`` (used by
         the switch endpoint to drop the user initiating the transfer).

    Then collapse to one identity per user. When a user holds Devices on
    multiple eligible inboxes, prefer carrier system-default inboxes over
    the primary so the call rings on the same inbox the conversation
    records against (``resolve_record_inbox`` redirects primary → carrier
    when the contact is claimed).
    """
    exclude = exclude_user_ids or set()
    audience_inbox_set = set(audience_inbox_ids)

    available = [
        ident
        for ident in online
        if inbox_id_from_identity(ident) in allowed_inbox_ids
        and user_id_from_identity(ident) not in busy_user_ids
        and user_id_from_identity(ident) not in exclude
    ]

    def _identity_pref(ident: str) -> tuple[int, int]:
        iid = inbox_id_from_identity(ident) or 0
        if iid in audience_inbox_set:
            return (0, iid)
        if record_inbox_id is not None and iid == record_inbox_id:
            return (1, iid)
        return (2, iid)

    deduped: list[str] = []
    seen_users: set[int] = set()
    for ident in sorted(available, key=_identity_pref):
        uid = user_id_from_identity(ident)
        if uid is None or uid in seen_users:
            continue
        seen_users.add(uid)
        deduped.append(ident)
    return deduped


async def count_switch_candidates(
    db: AsyncSession,
    *,
    redis: Any,
    record_inbox: UcInbox,
    conversation: UcConversation | None,
    exclude_user_id: int,
) -> tuple[int, dict[str, Any]]:
    """Count operators that could pick up the call if it were switched.

    Returns ``(count, debug)`` where ``debug`` is the step-by-step
    breakdown of the filter pipeline — the endpoint surfaces it under
    ``?debug=true`` so "count: 0" can be diagnosed without log access.

    Same rules as the initial fan-out, with ``exclude_user_id`` dropped
    from the pool.

    Importing the presence helpers lazily keeps this module from pulling
    in the endpoint layer at import time.
    """
    from src.api.v1.endpoints.uc_twilio_voice import (
        get_busy_user_ids,
        get_online_operators,
    )

    allowed_inbox_ids, _, audience_inbox_ids = await resolve_call_audience(
        db,
        record_inbox=record_inbox,
        conversation=conversation,
    )
    online = await drop_non_member_identities(db, await get_online_operators(redis))
    busy_user_ids = await get_busy_user_ids(redis)
    candidates = select_fanout_identities(
        online=online,
        busy_user_ids=busy_user_ids,
        allowed_inbox_ids=allowed_inbox_ids,
        audience_inbox_ids=audience_inbox_ids,
        record_inbox_id=record_inbox.id,
        exclude_user_ids={exclude_user_id},
    )
    in_allowed_inbox = [
        i for i in online if inbox_id_from_identity(i) in allowed_inbox_ids
    ]
    other_users_in_inbox = {
        user_id_from_identity(i)
        for i in in_allowed_inbox
        if user_id_from_identity(i) is not None
        and user_id_from_identity(i) != exclude_user_id
    }
    other_users_not_busy = other_users_in_inbox - busy_user_ids
    debug = {
        "online_total": len(online),
        "online_in_allowed_inbox": len(in_allowed_inbox),
        "other_users_in_inbox": sorted(uid for uid in other_users_in_inbox if uid),
        "busy_user_ids": sorted(uid for uid in busy_user_ids if uid),
        "other_users_not_busy": sorted(uid for uid in other_users_not_busy if uid),
        "allowed_inbox_ids": sorted(allowed_inbox_ids),
    }
    logger.info(
        "switch_candidates_resolved",
        record_inbox_id=record_inbox.id,
        record_inbox_type=str(record_inbox.type),
        exclude_user_id=exclude_user_id,
        candidate_count=len(candidates),
        **debug,
    )
    return len(candidates), debug
