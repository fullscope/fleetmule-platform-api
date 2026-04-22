"""Resolve, load, and upsert UnifiedChat inboxes.

Request-time routing (``resolve_inbox_for_user``):

- System users (``super_admin``, ``admin``, ``manager``) always use the
  platform's **primary** inbox (``type=UcInboxType.primary``,
  ``carrier_id=NULL``) regardless of any provided ``carrier_id``.
- Carrier users use the **custom** inbox for the specified carrier
  (``type=UcInboxType.custom``, ``carrier_id=<carrier>``). The caller must
  provide ``carrier_id``; the resolver verifies the user has a role in
  that carrier via ``user_carrier_roles``.

Bootstrap-time management (``load_primary_inbox`` / ``upsert_primary_inbox``):
used by ``uc_initialize`` at app startup to create the singleton primary
inbox and later persist the resolved TwiML App SID on it.
"""

from __future__ import annotations

import structlog
from fastapi import HTTPException, status
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)

PRIMARY_INBOX_NAME = "Fleetmule Platform"

_SYSTEM_ROLES = (
    SystemRoleEnum.super_admin,
    SystemRoleEnum.admin,
    SystemRoleEnum.manager,
)


async def resolve_inbox_for_user(
    db: AsyncSession,
    user: User,
    carrier_id: int | None = None,
) -> UcInbox:
    """Return the inbox that ``user`` should transact against.

    Raises:
        HTTPException 400: carrier user called without ``carrier_id``.
        HTTPException 403: carrier user lacks a role in ``carrier_id``.
        HTTPException 503: no matching inbox exists yet (startup failed or
            per-carrier inbox not provisioned).
    """
    if user.role in _SYSTEM_ROLES:
        return await _resolve_primary_inbox(db)
    return await _resolve_carrier_inbox(db, user, carrier_id)


async def _resolve_primary_inbox(db: AsyncSession) -> UcInbox:
    inbox = await load_primary_inbox(db)
    if inbox is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Platform primary inbox has not been initialized yet — "
                "check startup logs for uc_initialize failures."
            ),
        )
    return inbox


async def load_primary_inbox(db: AsyncSession) -> UcInbox | None:
    """Return the platform primary inbox row, or None if not provisioned."""
    result = await db.exec(
        select(UcInbox).where(UcInbox.type == UcInboxType.primary).limit(1)
    )
    return result.first()


async def upsert_primary_inbox(
    db: AsyncSession,
    *,
    phone_number: str | None,
    twiml_app_sid: str | None,
    email: str | None,
) -> UcInbox:
    """Create or update the platform primary inbox from resolved values.

    Only overwrites a field when the incoming value is non-None (aside
    from identity fields ``type`` / ``carrier_id`` which are always
    enforced). This preserves operator edits made in the admin UI across
    restarts — a cleared setting never clobbers a populated column.
    """
    derived = {
        "name": PRIMARY_INBOX_NAME,
        "type": UcInboxType.primary,
        "carrier_id": None,
        "phone_number": phone_number,
        "twiml_app_sid": twiml_app_sid,
        "email": email,
        "telegram_id": None,
    }

    inbox = await load_primary_inbox(db)
    if inbox is None:
        inbox = UcInbox(**{k: v for k, v in derived.items() if v is not None})
        db.add(inbox)
        await db.commit()
        await db.refresh(inbox)
        logger.info(
            "primary_inbox_created",
            inbox_id=inbox.id,
            phone_number=inbox.phone_number,
            twiml_app_sid=inbox.twiml_app_sid,
            email=inbox.email,
            telegram_id=inbox.telegram_id,
        )
        return inbox

    changed: dict[str, object] = {}
    for field, value in derived.items():
        if field in ("type", "carrier_id") or value is not None:
            if getattr(inbox, field) != value:
                setattr(inbox, field, value)
                changed[field] = value

    if not changed:
        logger.info("primary_inbox_unchanged", inbox_id=inbox.id)
        return inbox

    await db.commit()
    await db.refresh(inbox)
    logger.info(
        "primary_inbox_updated",
        inbox_id=inbox.id,
        changed_fields=list(changed.keys()),
    )
    return inbox


async def _resolve_carrier_inbox(
    db: AsyncSession,
    user: User,
    carrier_id: int | None,
) -> UcInbox:
    if carrier_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="carrier_id is required for carrier-tier users",
        )

    role_result = await db.exec(
        select(UserCarrierRole)
        .where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier_id,
        )
        .limit(1)
    )
    if role_result.first() is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this carrier",
        )

    inbox_result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id == carrier_id,
        )
        .limit(1)
    )
    inbox = inbox_result.first()
    if inbox is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No UnifiedChat inbox is provisioned for carrier {carrier_id}",
        )
    return inbox
