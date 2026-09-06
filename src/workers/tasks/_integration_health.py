"""Shared helper: handle permanently-unreadable ``CarrierIntegration`` credentials.

An ``EncryptionError`` raised while decrypting a ``CarrierIntegration``'s
stored API token is never transient — the ciphertext is corrupted or was
encrypted under a different key, and retrying can never help. Every Celery
task that decrypts a Samsara credential (directly, or indirectly through a
``fleetmule_core.services.safety_event_service`` call) should catch
``EncryptionError`` at its task boundary and call
``mark_integration_credentials_unreadable`` instead of retrying, so the
integration is flipped to ``error`` once. ``safety_event_poll`` already
filters ``status == active``, so a flipped row stops being re-dispatched
every 30 minutes.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
)
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)

DEFAULT_UNREADABLE_CREDENTIALS_MESSAGE = (
    "Stored API token cannot be decrypted; reconnect the Samsara "
    "integration in Settings → Integrations."
)


async def mark_integration_credentials_unreadable(
    db: AsyncSession,
    integration: CarrierIntegration,
    *,
    reason: str = DEFAULT_UNREADABLE_CREDENTIALS_MESSAGE,
) -> None:
    """Flip *integration* to ``error`` after a permanent credential failure.

    Leaves ``last_sync_at`` untouched — the integration never actually
    completed a sync. Logs a single structured warning rather than an
    ``exc_info=True`` error, since this condition will not change until a
    human reconnects the integration and repeating a traceback on every
    dispatch just adds noise.
    """
    integration.status = IntegrationStatus.error
    integration.last_sync_error = reason
    await integration.save(db)

    logger.warning(
        "safety_integration_credential_unreadable",
        integration_id=integration.id,
        client_id=integration.client_id,
        provider=str(integration.provider),
    )
