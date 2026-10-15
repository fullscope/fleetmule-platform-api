"""Ask RingCentral whether an inbox's saved connection is live.

Saving RingCentral settings only stores them. The webhook subscription is
registered best-effort afterwards and its failures are logged, not raised (see
``subscription.py``), so a saved form says nothing about whether texts and calls
will flow. Two things have to hold, and RC is asked about both:

  1. it accepts the stored client id / secret / JWT (a token is issued), and
  2. the webhook subscription stored on the inbox still exists there and is
     ``Active``. Without it sending works and nothing inbound arrives.

Read-only: nothing is created, renewed or written back. Re-saving the inbox is
what registers a missing subscription or replaces a dead one.

The answer is about the stored RingCentral settings. Whether the phone channel
is routed through them or through the platform default (``use_system_default``)
is the caller's question.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.schemas.uc_inbox import RingCentralConnectionRead, RingCentralConnectionStatus
from src.services.unifiedchat_service.inbox_channels import (
    PHONE_PROVIDER_RINGCENTRAL,
    get_phone_provider,
    get_ringcentral_credentials,
)
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralAuthenticationError,
    RingCentralServiceError,
)

logger = structlog.get_logger(__name__)

# Everything that means "RC could not be asked" rather than "RC said no": its
# own errors (rate limit, 5xx), the network, and a saved server URL that is not
# a RingCentral API at all (unparseable, or answering with something else).
_COULD_NOT_ASK = (
    RingCentralServiceError,
    httpx.HTTPError,
    httpx.InvalidURL,
    ValueError,
)


def _parse_expiration(raw: object) -> datetime | None:
    """RC's ``expirationTime`` (ISO 8601, trailing Z), or None if it isn't one."""
    try:
        return datetime.fromisoformat(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


def _result(
    inbox: UcInbox,
    status: RingCentralConnectionStatus,
    *,
    subscription_id: str | None = None,
    expires_at: datetime | None = None,
) -> RingCentralConnectionRead:
    logger.info("rc_connection_checked", inbox_id=inbox.id, status=status)
    return RingCentralConnectionRead(
        status=status,
        checked_at=datetime.now(UTC),
        subscription_id=subscription_id,
        subscription_expires_at=expires_at,
    )


async def check_ringcentral_connection(inbox: UcInbox) -> RingCentralConnectionRead:
    """Return the live state of ``inbox``'s RingCentral connection.

    A check that cannot be completed (RC erroring, the network, a server URL
    that is not RingCentral) is reported as ``unreachable`` rather than raised.
    """
    if (
        inbox.type == UcInboxType.primary
        or get_phone_provider(inbox) != PHONE_PROVIDER_RINGCENTRAL
    ):
        return _result(inbox, "not_configured")
    service = get_ringcentral_service_for_inbox(inbox)
    if not service.is_configured():
        return _result(inbox, "not_configured")

    subscription_id = get_ringcentral_credentials(inbox)["ringcentral_subscription_id"]

    # Signing in is its own step so a refusal here is known to be about the
    # credentials. The subscription read below reuses the token it leaves.
    try:
        await service.authenticate()
    except RingCentralAuthenticationError:
        return _result(inbox, "auth_failed")
    except _COULD_NOT_ASK as exc:
        logger.warning("rc_connection_check_failed", inbox_id=inbox.id, error=str(exc))
        return _result(inbox, "unreachable")

    if not subscription_id:
        return _result(inbox, "webhook_missing")

    try:
        subscription = await service.get_subscription(subscription_id)
    except _COULD_NOT_ASK as exc:
        logger.warning(
            "rc_connection_check_failed",
            inbox_id=inbox.id,
            subscription_id=subscription_id,
            error=str(exc),
        )
        return _result(inbox, "unreachable")

    if subscription is None:
        # The id on file names nothing at RC any more, so it is not reported.
        return _result(inbox, "webhook_missing")

    return _result(
        inbox,
        "connected" if subscription.get("status") == "Active" else "webhook_inactive",
        subscription_id=subscription_id,
        expires_at=_parse_expiration(subscription.get("expirationTime")),
    )
