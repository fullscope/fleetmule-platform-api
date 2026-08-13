"""Celery periodic task: poll active integrations and dispatch safety-event syncs.

Runs on the Celery beat schedule (default: every 30 minutes).  Finds all
``CarrierIntegration`` rows with status=active whose sync interval has elapsed,
then dispatches a ``sync_safety_events_for_integration`` task for each one.

Integrations with a registered Samsara webhook (``samsara_webhook_id`` set)
are skipped entirely here — for those, safety events arrive via
``POST /webhooks/samsara/{token}`` -> ``handle_samsara_webhook_event`` instead
of this poll. Driver auto-match and safety-score sync, which have no webhook
equivalent, are NOT part of this task; see
``src.workers.tasks.samsara_maintenance_sync`` for their schedule, which runs
for both webhook and non-webhook integrations.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.safety_event_poll.poll_safety_event_sync")
def poll_safety_event_sync() -> None:
    """Periodic task: find integrations needing sync, dispatch individual tasks."""
    return run_async(_poll())


async def _poll() -> None:
    """Query active integrations and dispatch sync tasks where the interval has elapsed."""
    from datetime import UTC, datetime

    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        IntegrationStatus,
        TelematicsProvider,
    )
    from sqlmodel import select

    async with get_async_db() as db:
        result = await db.exec(
            select(CarrierIntegration).where(
                CarrierIntegration.status == IntegrationStatus.active,
                CarrierIntegration.provider == TelematicsProvider.samsara,
                # Webhook-registered integrations get their events via
                # POST /webhooks/samsara/{token} instead — this poll is only
                # the delivery mechanism for integrations that haven't (or
                # can't) register one.
                CarrierIntegration.samsara_webhook_id.is_(None),  # type: ignore[union-attr]
            )
        )
        integrations = list(result.all())

        dispatched = 0
        skipped = 0
        now = datetime.now(UTC)

        for integration in integrations:
            if integration.last_sync_at is not None:
                last_sync_at = integration.last_sync_at
                # SQLite (used in tests) does not preserve tz-awareness on
                # DateTime(timezone=True) columns the way Postgres does —
                # treat a naive value as UTC (the only timezone ever written
                # here) so the comparison below never raises TypeError.
                if last_sync_at.tzinfo is None:
                    last_sync_at = last_sync_at.replace(tzinfo=UTC)
                elapsed = (now - last_sync_at).total_seconds()
                interval_seconds = integration.sync_interval_minutes * 60
                if elapsed < interval_seconds:
                    skipped += 1
                    continue

            app.send_task(
                "src.workers.tasks.safety_event_sync.sync_safety_events_for_integration",
                args=[integration.id],
            )
            dispatched += 1
            logger.info(
                "safety_event_poll_dispatched",
                integration_id=integration.id,
                carrier_id=integration.client_id,
            )

        logger.info(
            "safety_event_poll_complete",
            dispatched=dispatched,
            skipped=skipped,
            total_integrations=len(integrations),
        )
