"""Celery periodic task: keep RingCentral webhook subscriptions alive.

RingCentral subscriptions max out at a 7-day TTL. Once expired they
silently stop delivering events — carriers would miss inbound SMS and
calls without notice. This task runs every few hours, finds RC-configured
custom inboxes whose subscriptions are nearing expiry, and renews them
via ``POST /subscription/{id}/renew``. If RC reports the subscription as
gone (404 on renew), the task re-creates a fresh subscription and
overwrites the stored id.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlmodel import select

from src.services.unifiedchat_service.inbox_channels import (
    PHONE_PROVIDER_RINGCENTRAL,
    get_phone_provider,
    get_ringcentral_credentials,
    update_ringcentral_subscription_id,
)
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.ringcentral_calls.subscription import (
    provision_ringcentral_subscription,
)
from src.settings import get_settings
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# Renew when the subscription has this much time or less remaining. RC's
# max TTL is 7 days; renewing at <24h left means a single missed beat
# tick can't take an inbox offline. With the default 6-hour cadence, an
# inbox is touched 4× before the deadline — plenty of retry headroom.
_RENEW_THRESHOLD = timedelta(hours=24)


@app.task(
    name="src.workers.tasks.uc_ringcentral_subscriptions.renew_ringcentral_subscriptions"
)
def renew_ringcentral_subscriptions() -> dict:
    """Renew every RC subscription within the threshold; re-create on 404."""
    return run_async(_renew())


def _parse_expires_at(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        # RC returns ISO 8601 with a trailing Z; ``fromisoformat`` accepts
        # offsets after Python 3.11. Replace Z → +00:00 to stay safe.
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


async def _renew() -> dict:
    settings = get_settings()
    base_url = settings.API_BASE_URL or ""
    now = datetime.now(UTC)

    renewed = 0
    recreated = 0
    skipped = 0
    failed = 0

    async with get_async_db() as db:
        stmt = select(UcInbox).where(UcInbox.type == UcInboxType.custom)
        result = await db.exec(stmt)
        inboxes = list(result.all())

        for inbox in inboxes:
            if get_phone_provider(inbox) != PHONE_PROVIDER_RINGCENTRAL:
                continue

            creds = get_ringcentral_credentials(inbox)
            subscription_id = creds.get("ringcentral_subscription_id") or ""
            if not subscription_id:
                # No subscription has been provisioned yet — that happens
                # at inbox-save time, not here. Skip.
                continue

            expires_at = _parse_expires_at(
                creds.get("ringcentral_subscription_expires_at") or ""
            )
            # Renew when we don't know the deadline (legacy rows written
            # before we stored it) or when it's inside the threshold.
            time_left = expires_at - now if expires_at else None
            if time_left is not None and time_left > _RENEW_THRESHOLD:
                skipped += 1
                continue

            service = get_ringcentral_service_for_inbox(inbox)
            if not service.is_configured():
                # Operator removed creds without saving — nothing we can do.
                skipped += 1
                continue

            try:
                resource = await service.renew_subscription(subscription_id)
            except Exception as exc:  # noqa: BLE001 — log and continue with next inbox
                logger.warning(
                    "rc_subscription_renew_failed",
                    inbox_id=inbox.id,
                    subscription_id=subscription_id,
                    error=str(exc),
                )
                failed += 1
                continue

            if resource is None:
                # 404 from renew → subscription is gone. Re-create from scratch
                # so the carrier doesn't sit silent until they re-save the modal.
                new_id = await provision_ringcentral_subscription(
                    db=db,
                    inbox=inbox,
                    settings=settings,
                    base_url=base_url,
                )
                if new_id:
                    recreated += 1
                else:
                    failed += 1
                continue

            new_expires_at = str(resource.get("expirationTime") or "")
            update_ringcentral_subscription_id(
                inbox, subscription_id, expires_at=new_expires_at
            )
            await inbox.save(db)
            renewed += 1
            logger.info(
                "rc_subscription_renewed",
                inbox_id=inbox.id,
                subscription_id=subscription_id,
                expires_at=new_expires_at,
            )

    logger.info(
        "rc_subscription_renewal_complete",
        renewed=renewed,
        recreated=recreated,
        skipped=skipped,
        failed=failed,
    )
    return {
        "renewed": renewed,
        "recreated": recreated,
        "skipped": skipped,
        "failed": failed,
    }
