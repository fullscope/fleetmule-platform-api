"""Auto-register RingCentral webhook subscriptions when the operator saves RC creds.

Called from the inbox CRUD endpoints (parallel to ``provision_voice_for_inbox``
for Twilio). The flow is:
  1. If the inbox already has a subscription id, delete the old one so we
     don't accumulate dangling webhooks after a creds rotation.
  2. POST to ``/restapi/v1.0/subscription`` with the inbox-scoped delivery
     URL ``{base_url}/api/v1/unifiedchat/webhooks/ringcentral/{inbox_id}``.
  3. Persist the new subscription id back onto the phone channel config.

All errors are logged and swallowed so a transient RC outage doesn't block
inbox CRUD; the operator can re-save the form to retry.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.inbox_channels import (
    get_ringcentral_credentials,
    update_ringcentral_subscription_id,
)
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.settings import Settings

logger = structlog.get_logger(__name__)


def _build_delivery_url(base_url: str, inbox: UcInbox) -> str:
    base = (base_url or "").rstrip("/")
    return f"{base}/api/v1/unifiedchat/webhooks/ringcentral/{inbox.id}"


async def provision_ringcentral_subscription(
    *,
    db: AsyncSession,
    inbox: UcInbox,
    settings: Settings,
    base_url: str,
) -> str | None:
    """Idempotent webhook subscription provisioning. Returns the new id."""
    if inbox.type == UcInboxType.primary:
        # Platform-level RC subscriptions are managed out-of-band; the
        # primary inbox doesn't carry per-inbox credentials.
        return None

    service = get_ringcentral_service_for_inbox(inbox)
    if not service.is_configured():
        logger.info("rc_subscription_skipped_unconfigured", inbox_id=inbox.id)
        return None

    delivery_url = _build_delivery_url(base_url, inbox)
    if not delivery_url.startswith("http"):
        logger.warning("rc_subscription_skipped_no_base_url", inbox_id=inbox.id)
        return None

    creds = get_ringcentral_credentials(inbox)
    previous = creds.get("ringcentral_subscription_id")

    if previous:
        try:
            await service.delete_subscription(previous)
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            logger.warning(
                "rc_subscription_delete_failed",
                inbox_id=inbox.id,
                subscription_id=previous,
                error=str(exc),
            )

    try:
        resource = await service.create_subscription(delivery_address=delivery_url)
    except Exception as exc:  # noqa: BLE001 — surface as log, don't 500
        logger.error(
            "rc_subscription_create_failed",
            inbox_id=inbox.id,
            error=str(exc),
        )
        return None

    new_id = str(resource.get("id") or "")
    expires_at = str(resource.get("expirationTime") or "")
    if new_id:
        update_ringcentral_subscription_id(inbox, new_id, expires_at=expires_at)
        await inbox.save(db)
        logger.info(
            "rc_subscription_created",
            inbox_id=inbox.id,
            subscription_id=new_id,
            expires_at=expires_at,
        )
    return new_id or None


async def release_ringcentral_subscription(inbox: UcInbox) -> None:
    """Delete the webhook subscription the platform created for ``inbox``.

    Called when the inbox is deleted. The subscription delivers to this
    inbox's own URL and to nothing else, so removing it touches nothing the
    carrier uses elsewhere — unlike the phone number itself, which stays
    theirs. Best-effort: a failure only means RingCentral keeps posting to a
    URL that now answers 404 until the subscription expires.
    """
    subscription_id = get_ringcentral_credentials(inbox).get(
        "ringcentral_subscription_id"
    )
    if not subscription_id:
        return
    try:
        service = get_ringcentral_service_for_inbox(inbox)
        if not service.is_configured():
            return
        await service.delete_subscription(subscription_id)
    except Exception as exc:  # noqa: BLE001 — best-effort cleanup
        logger.warning(
            "rc_subscription_release_failed",
            inbox_id=inbox.id,
            error_type=type(exc).__name__,
        )
        return
    logger.info("rc_subscription_released", inbox_id=inbox.id)
