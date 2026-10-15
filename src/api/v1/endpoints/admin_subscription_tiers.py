"""Admin subscription-tier router — super-admin config of the plan catalog.

Mounted at:
- ``GET /api/v1/admin/subscription/tiers``  — read the tier catalog
- ``PUT /api/v1/admin/subscription/tiers``  — bulk-replace the catalog

Requires the ``super_admin`` system role; hidden from the MCP surface.  The
tier/matching logic lives in fleetmule-core's ``subscription_service``.
"""

from typing import Any

import structlog
from fastapi import APIRouter
from fleetmule_core.services import audit_service
from fleetmule_core.services.billing import subscription_service

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.subscription import SubscriptionTierRead, SubscriptionTiersUpdate

log = structlog.get_logger()

router = APIRouter()


def _tier_read(tier: Any) -> SubscriptionTierRead:
    return SubscriptionTierRead(
        id=tier.id,
        position=tier.position,
        name=tier.name,
        max_trucks=tier.max_trucks,
        price_cents=tier.price_cents,
        quarterly_price_cents=tier.quarterly_price_cents,
        annual_price_cents=tier.annual_price_cents,
        is_enterprise=tier.is_enterprise,
        is_active=tier.is_active,
    )


@router.get("/subscription/tiers", response_model=list[SubscriptionTierRead])
async def get_subscription_tiers(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return the subscription tier catalog, seeding defaults on first read."""
    tiers = await subscription_service.get_or_seed_tiers(db)
    log.info("admin_subscription_tiers_read", user_id=current_user.id)
    return [_tier_read(t) for t in tiers]


@router.put("/subscription/tiers", response_model=list[SubscriptionTierRead])
async def update_subscription_tiers(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: SubscriptionTiersUpdate,
) -> Any:
    """Save the tier catalog (super_admin only).

    The list is the whole catalog in display order; positions follow it.  Tiers
    are edited in place: an entry carrying an ``id`` (or, without one, the name
    of an existing tier) updates that tier, so the subscriptions on it stay on
    it.  A tier left out of the list is deleted unless a subscription still
    refers to it, in which case it is kept and switched off.
    """
    tiers = await subscription_service.replace_tiers(
        db, [t.model_dump() for t in body.tiers]
    )

    await audit_service.record(
        db,
        actor=current_user,
        action="subscription.tiers.updated",
        target_type="subscription_tier",
        metadata={"tier_count": len(tiers), "names": [t.name for t in tiers]},
    )

    log.info(
        "admin_subscription_tiers_updated",
        user_id=current_user.id,
        tier_count=len(tiers),
    )
    return [_tier_read(t) for t in tiers]
