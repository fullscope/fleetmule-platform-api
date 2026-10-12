"""A person's own Molly digest: how they want it, and the digest itself.

``preferences_router`` is mounted at ``/users/me/digest-preferences`` and
tagged ``agent:user_prefs``, beside the notification preferences, so Molly can
change when someone hears from her when they ask her to; its write declares
``update_settings``. ``me_router`` serves one digest to the person it was built
for, and is untagged: opening it is the click-through the digest records, and a
tool reading it would record one nobody made.

How often and when are settings of a person rather than of a notification
event, so they are not in the notification preferences. Which channels a
digest arrives on is: that is the ``molly_digest`` event there.

Only mounted once the pinned fleetmule-core carries the digest
(``AGENT_DIGEST_IN_CORE``), which is why core is imported at module level here.
"""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Path, status
from fleetmule_core.models.agent_digest import (
    DEFAULT_DIGEST_HOUR,
    DEFAULT_DIGEST_TIMEZONE,
    AgentDigestStatus,
    UserDigestPreference,
)
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.agent_digest import service as digest_service
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.agent_digest import (
    AgentDigestRead,
    DigestPreferenceRead,
    DigestPreferenceUpdate,
)
from src.settings import get_settings

logger = structlog.get_logger(__name__)

preferences_router = APIRouter()
me_router = APIRouter()

#: The largest id the digest route accepts: past INTEGER, PostgreSQL fails the
#: query rather than finding nothing.
_MAX_DIGEST_ID = 2**31 - 1


def _preference_read(preference: UserDigestPreference | None) -> DigestPreferenceRead:
    """The settings the person's digests are built with: theirs where they chose,
    the defaults elsewhere."""
    chosen_hour = None if preference is None else preference.hour
    chosen_zone = None if preference is None else preference.timezone
    return DigestPreferenceRead(
        frequency=None if preference is None else preference.frequency,
        hour=DEFAULT_DIGEST_HOUR if chosen_hour is None else chosen_hour,
        timezone=DEFAULT_DIGEST_TIMEZONE if chosen_zone is None else chosen_zone,
        saved=preference is not None,
        enabled=get_settings().AGENT_DIGESTS_ENABLED,
    )


@preferences_router.get(
    "",
    response_model=DigestPreferenceRead,
    operation_id="get_digest_preferences",
    openapi_extra=agent_brief(
        "Your OWN Molly digest preference (frequency, hour, timezone), not a carrier-wide setting. Null frequency means the default. Says if digests are enabled.",
    ),
)
async def get_digest_preferences(db: AsyncSessionDep, current_user: CurrentUser) -> Any:
    """The caller's Molly digest settings. A null ``frequency`` is the default:
    daily at carriers where they may approve Molly's requests, and off elsewhere
    and for platform staff. ``saved`` is false until they change anything, and
    ``enabled`` is false while this platform sends no digests at all."""
    return _preference_read(await digest_service.get_preference(db, current_user.id))


@preferences_router.put(
    "",
    response_model=DigestPreferenceRead,
    operation_id="update_digest_preferences",
    openapi_extra=agent_action(
        "update_settings",
        brief="Changes YOUR OWN Molly digest schedule (frequency off/daily/weekly, hour, timezone); not carrier-wide. Sends no digest now. Send only what changes.",
        params={
            "frequency": "How often your digest arrives: off, daily or weekly (Mondays). Null returns to the default.",
            "hour": "Hour of day to send it, 0-23, in your timezone. Null returns to the default (7).",
            "timezone": "Your IANA timezone name, e.g. 'America/Chicago'. Null returns to the default.",
        },
    ),
)
async def update_digest_preferences(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: DigestPreferenceUpdate = DigestPreferenceUpdate(),
) -> Any:
    """Change when the caller gets their Molly digest. Send only what changes:
    ``frequency`` (off, daily, or weekly on Mondays), ``hour`` (0-23) and
    ``timezone`` (an IANA name such as America/Chicago); null returns a field to
    its default. A body naming none, an unknown field or an unknown zone is
    refused with a 422, and nothing is saved."""
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Send at least one of frequency, hour and timezone.",
        )
    try:
        saved = await digest_service.update_preference(
            db, user_id=current_user.id, changes=changes
        )
    except ValueError as exc:
        # The schema refuses these first; this is the service's own refusal of a
        # value that reached it some other way.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    logger.info(
        "digest_preferences.updated", user_id=current_user.id, fields=sorted(changes)
    )
    return _preference_read(saved)


async def _still_at_the_carrier(db: AsyncSession, user: User, carrier_id: int) -> bool:
    """Whether *user* is still one of *carrier_id*'s people, and it still exists.

    Membership, which is the rule core built the digest under — not "holds a
    permission there": a carrier may author a role that grants none, and
    somebody on one is still a member. A soft-deleted carrier is nobody's.
    """
    return (
        await db.exec(
            select(UserCarrierRole.id)
            .join(Carrier, col(Carrier.id) == col(UserCarrierRole.carrier_id))
            .where(
                UserCarrierRole.user_id == user.id,
                UserCarrierRole.carrier_id == carrier_id,
                col(Carrier.deleted_at).is_(None),
            )
            .limit(1)
        )
    ).first() is not None


# Untagged: see the module docstring.
@me_router.get(
    "/{digest_id}",
    response_model=AgentDigestRead,
    operation_id="get_agent_digest",
)
async def get_agent_digest(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    digest_id: int = Path(..., ge=1, le=_MAX_DIGEST_ID),
) -> Any:
    """One of the caller's own Molly digests, each item linking to its record.

    The first open is recorded as the digest's click-through. A digest that is
    someone else's, or from a carrier the caller no longer belongs to, is a 404:
    what it lists was chosen for a member.

    So is one that was never sent. ``sent`` is the only readable status: a
    ``pending`` digest is mid-pass, an ``empty`` one was never worth sending,
    and a ``withheld`` one was deliberately not sent — the reader switched the
    digest off, or it passed its delivery deadline. Serving those by URL would
    hand back a digest nobody delivered and, worse, stamp ``opened_at`` on it,
    so the click-through the column exists to measure would count a digest that
    was never put in front of anyone.
    """
    digest = await digest_service.get_digest(db, digest_id, user_id=current_user.id)
    if (
        digest is None
        or digest.status is not AgentDigestStatus.sent
        or not await _still_at_the_carrier(db, current_user, digest.client_id)
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    digest = await digest_service.open_digest(db, digest_id, user_id=current_user.id)
    if digest is None:  # removed between the two reads
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    carrier = await db.get(Carrier, digest.client_id)
    return AgentDigestRead(
        id=digest_id,
        carrier_id=digest.client_id,
        carrier_name=carrier.name if carrier is not None else None,
        digest_date=digest.digest_date,
        frequency=digest.frequency,
        status=digest.status,
        window_start=digest.window_start,
        window_end=digest.window_end,
        sections=digest.sections,
        notified_at=digest.notified_at,
        opened_at=digest.opened_at,
    )
