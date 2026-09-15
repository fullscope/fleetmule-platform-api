"""The "vs." half of Fetch Inventory: portal snapshot compared to the fleet.

A fetch answers "what does the state portal think this carrier runs".  The
question an operator actually has is the difference between that and the fleet:
which in-service tractors are *not* on the portal, and therefore running without
the permit the state expects.

The comparison itself and the enrollment dispatch both live in
``fleetmule_core.services.permit_enrollment_service``, because the Telegram
button on the alert this module raises runs them from a different service
entirely (``fleetmule-agent-tgbot``). What stays here is the orchestration the
sweep owns: read the carrier's opt-in, enrol or don't, and raise the alert.
"""

from __future__ import annotations

import structlog
from fleetmule_core.integrations.permits.registry import (
    PortalCapability,
    get_portal,
    has_capability,
)
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitType,
)
from fleetmule_core.services.permit_enrollment_service import (
    cap_batch,
    dispatch_enrollments,
    missing_tractor_count,
    missing_tractors,
    summarize_units,
    unit_label,
)
from sqlmodel import select

logger = structlog.get_logger(__name__)

__all__ = [
    "audit_after_fetch",
    "missing_tractor_count",
    "missing_tractors",
    "portal_supports_enrollment",
    "snapshot_is_implausible",
    "summarize_units",
    "unit_label",
]


def portal_supports_enrollment(permit_type: PermitType) -> bool:
    """Whether this portal can be asked to add a vehicle at all."""
    return has_capability(permit_type, PortalCapability.ADD_VEHICLE)


async def snapshot_is_implausible(db, fetch) -> bool:
    """Whether this run's empty result contradicts what the portal showed before.

    The gap is computed by *subtracting* the snapshot from the fleet, and
    ``_persist_portal_inventory`` deletes the previous snapshot before writing
    the new one — so a run that scrapes zero units does not look like a failure,
    it looks like "nothing is enrolled". With auto-enrollment on, a portal that
    renders an empty grid (a drifted selector, a silently expired session, a
    state-side outage) would therefore have the sweep enrol the entire fleet. On
    New Mexico that is ~$10 a truck with no credit for the year it cancels.

    A zero result is only *suspicious*, never wrong on its own: a carrier that
    has just opened a portal account legitimately has nothing on it, and that is
    exactly the case auto-enrollment exists to fix. What distinguishes the two
    is history — a portal that listed units yesterday and lists none today has
    not been emptied, it has failed to be read. So this asks only that question,
    and a carrier with no prior successful fetch is left alone to enrol
    normally.
    """
    if fetch.total_count > 0:
        return False

    result = await db.execute(
        select(PermitInventoryFetch.total_count)
        .where(
            PermitInventoryFetch.client_id == fetch.client_id,
            PermitInventoryFetch.permit_type == fetch.permit_type,
            PermitInventoryFetch.id != fetch.id,
            PermitInventoryFetch.status == PermitFetchStatus.completed,
            PermitInventoryFetch.total_count > 0,
        )
        .limit(1)
    )
    return result.scalars().first() is not None


async def audit_after_fetch(db, *, fetch, portal_label: str) -> dict:
    """Compare the fresh snapshot to the fleet, then enrol or alert.

    Called at the end of a *scheduled* inventory fetch only — a manual fetch is
    someone already looking at the screen this would send them to, and enrolling
    off the back of a click they did not make is not what that button says.

    Auto-enrollment (``carrier.settings["permit_auto_enroll"].enabled``, off by
    default) dispatches one enrollment per missing unit. That spends the
    carrier's money on the portals that charge per vehicle — New Mexico $10/yr,
    New York $1.50 — which is why nothing here infers consent: the flag is the
    consent, and an unreadable settings blob resolves to off.

    With it off the alert carries the Telegram button that enrols on a tap, so
    the carrier still gets one-gesture enrollment; what they do not get is
    enrollment without a gesture. Either way they are told, so nothing the sweep
    spends is silent.
    """
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services.notification_service import (
        notify_permit_units_missing,
    )
    from fleetmule_core.services.permit_auto_enroll import (
        resolve_auto_enroll_settings,
    )

    client_id = fetch.client_id
    permit_type = fetch.permit_type

    missing, fleet_total = await missing_tractors(db, client_id, permit_type)
    if not missing:
        logger.info(
            "permit_audit_no_gap",
            client_id=client_id,
            permit_type=str(permit_type),
            fleet_total=fleet_total,
        )
        return {"missing": 0, "enrolled": 0, "notified": False}

    carrier = await db.get(Client, client_id)
    settings_blob = getattr(carrier, "settings", None) if carrier else None
    cfg = resolve_auto_enroll_settings(settings_blob)
    can_enroll = portal_supports_enrollment(permit_type)

    implausible = await snapshot_is_implausible(db, fetch)
    batch, deferred = cap_batch(missing)

    enrolled = 0
    if cfg.enabled and implausible:
        # Refuse to spend on a reading we do not trust. The alert still fires,
        # so a person sees the gap and can act on it deliberately.
        logger.warning(
            "permit_audit_snapshot_implausible",
            client_id=client_id,
            permit_type=str(permit_type),
            fleet_total=fleet_total,
            missing=len(missing),
        )
    elif cfg.enabled and can_enroll:
        enrolled, _already = await dispatch_enrollments(
            client_id, permit_type, batch, requested_by=None
        )
    elif cfg.enabled:
        # Opted in, but the portal has no ADD_VEHICLE capability. Fall back to
        # the alert rather than reporting enrollments that cannot happen.
        logger.info(
            "permit_audit_enrollment_unsupported",
            client_id=client_id,
            permit_type=str(permit_type),
            portal=get_portal(permit_type).name,
        )

    # ``enrolled_count=None`` is what makes the alert a call to action rather
    # than a receipt, so a carrier whose auto-enrollment was skipped gets the
    # actionable copy (and the Telegram button) instead of a receipt for
    # nothing.
    auto_enrolled = cfg.enabled and not implausible and can_enroll

    notified = False
    if len(missing) >= cfg.min_missing:
        await notify_permit_units_missing(
            db,
            client_id=client_id,
            permit_type=str(permit_type),
            portal_label=portal_label,
            missing_count=len(missing),
            # The alert fans out to Telegram and email, where nothing else on
            # screen says which carrier the count belongs to.
            carrier_name=getattr(carrier, "name", None),
            fetch_id=fetch.id,
            unit_summary=summarize_units(missing),
            enrolled_count=enrolled if auto_enrolled else None,
            can_enroll=can_enroll,
            deferred_count=deferred if auto_enrolled else 0,
            notify_roles=cfg.notify_roles or None,
        )
        notified = True

    logger.info(
        "permit_audit_complete",
        client_id=client_id,
        permit_type=str(permit_type),
        fleet_total=fleet_total,
        missing=len(missing),
        enrolled=enrolled,
        deferred=deferred,
        auto_enroll=cfg.enabled,
        implausible=implausible,
        notified=notified,
    )
    return {
        "missing": len(missing),
        "enrolled": enrolled,
        "deferred": deferred,
        "notified": notified,
    }
