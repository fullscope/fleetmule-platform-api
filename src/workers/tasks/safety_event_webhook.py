"""Celery task: process a single Samsara webhook notification.

Triggered by ``POST /api/v1/webhooks/samsara/{token}``. A Samsara AlertIncident
webhook (safety-event triggers 5033 / 5039) carries only vehicle/driver
identity — no behavior labels, video, or coaching state — so this task
re-fetches just that scoped window from the Samsara API (narrow time range,
filtered to the named vehicle/driver) rather than treating the webhook
payload itself as the event data.

If the webhook payload didn't parse into a usable vehicle/driver identity
(the safety-event trigger payload shape is not documented by Samsara — see
``webhooks.py::_extract_samsara_condition_identity``), this task logs and
exits without dispatching a scoped fetch. It does not fall back to a full
sync — the slower reconciliation poll (unchanged, on its existing schedule)
remains the safety net for anything a webhook fails to deliver or parse.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# Widen the fetch window slightly around the webhook's happenedAtTime to
# absorb clock skew between Samsara's alert pipeline and its safety-events
# API, mirroring the +/-5min window SamsaraService.fetch_single_safety_event
# already uses for the same reason.
_WINDOW = timedelta(minutes=5)


@app.task(
    name="src.workers.tasks.safety_event_webhook.handle_samsara_webhook_event",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def handle_samsara_webhook_event(self, webhook_event_id: int) -> dict:
    """Process one stored SamsaraWebhookEvent: scoped fetch + notify."""
    try:
        return run_async(_handle(webhook_event_id))
    except Exception as exc:
        logger.error(
            "safety_event_webhook_task_failed",
            webhook_event_id=webhook_event_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _handle(webhook_event_id: int) -> dict:
    from fleetmule_core.db.encryption import EncryptionError, get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
    from fleetmule_core.models.carrier_integration import CarrierIntegration
    from fleetmule_core.models.samsara_webhook_event import SamsaraWebhookEvent
    from fleetmule_core.services import safety_event_service

    from src.workers.tasks._integration_health import (
        mark_integration_credentials_unreadable,
    )

    async with get_async_db() as db:
        webhook_event = await SamsaraWebhookEvent.find(db, webhook_event_id)
        if webhook_event is None:
            logger.warning(
                "safety_event_webhook_not_found", webhook_event_id=webhook_event_id
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        if webhook_event.parse_error:
            # This is not a soft/expected condition: with interval polling
            # removed for webhook-registered integrations (samsara_webhook_id
            # set), a payload FleetMule can't parse means that event — and
            # potentially every future one, if Samsara's real 5033/5039 shape
            # differs from the assumed one — never reaches safety_events at
            # all. Logged at error level specifically so it trips log-based
            # alerting; this must never fail silently now that there is no
            # polling fallback to quietly cover for it.
            logger.error(
                "safety_event_webhook_unparseable_payload",
                webhook_event_id=webhook_event_id,
                integration_id=webhook_event.integration_id,
                trigger_id=webhook_event.trigger_id,
                parse_error=webhook_event.parse_error,
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        integration = await CarrierIntegration.find(db, webhook_event.integration_id)
        if integration is None:
            logger.warning(
                "safety_event_webhook_integration_not_found",
                webhook_event_id=webhook_event_id,
                integration_id=webhook_event.integration_id,
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        data = webhook_event.raw_payload.get("data") or {}
        condition = (data.get("conditions") or [{}])[0]
        details = condition.get("details") or {}
        inner = next(iter(details.values()), {}) if isinstance(details, dict) else {}
        vehicle = inner.get("vehicle") or {} if isinstance(inner, dict) else {}
        driver = inner.get("driver") or {} if isinstance(inner, dict) else {}

        vehicle_id = vehicle.get("id")
        driver_id = driver.get("id")

        happened_at_raw = data.get("happenedAtTime")
        happened_at = _parse_dt(happened_at_raw) or datetime.now(UTC)

        start_time = (happened_at - _WINDOW).strftime("%Y-%m-%dT%H:%M:%SZ")
        end_time = (happened_at + _WINDOW).strftime("%Y-%m-%dT%H:%M:%SZ")

        samsara_svc = get_samsara_service()
        encryption_svc = get_encryption_service()

        try:
            result = await safety_event_service.sync_safety_events_scoped(
                db,
                integration,
                samsara_svc,
                encryption_svc,
                asset_ids=[str(vehicle_id)] if vehicle_id else None,
                driver_ids=[str(driver_id)] if driver_id else None,
                start_time=start_time,
                end_time=end_time,
            )
        except EncryptionError:
            # Not transient — do not retry. The reconciliation poll would
            # hit the same failure anyway, so it's enough to flip status
            # once here; the poller's status==active filter then skips it.
            await mark_integration_credentials_unreadable(db, integration)
            return {"fetched": 0, "created": 0, "updated": 0, "disabled": True}

        webhook_event.processed_at = datetime.now(UTC)
        await webhook_event.save(db)

        new_events = result.get("new_events", [])
        if new_events:
            try:
                # Reuses the exact per-event message formatting the scheduled
                # sync already sends — deliberately not duplicated here.
                from src.workers.tasks.safety_event_sync import (
                    _dispatch_safety_notifications,
                )

                await _dispatch_safety_notifications(
                    db,
                    integration.client_id,
                    new_events,
                    integration.id,
                )
                # notify_client_users_rbac only flushes UserNotification rows;
                # email/telegram are already enqueued on their own Celery
                # sessions. Commit here so in-app rows are not rolled back when
                # this worker session closes (sync_safety_events_scoped and
                # webhook_event.save already committed earlier).
                await db.commit()
            except Exception:
                logger.exception(
                    "safety_event_webhook_notification_dispatch_failed",
                    webhook_event_id=webhook_event_id,
                    integration_id=integration.id,
                    new_event_count=len(new_events),
                )
                await db.rollback()

        logger.info(
            "safety_event_webhook_processed",
            webhook_event_id=webhook_event_id,
            integration_id=integration.id,
            fetched=result["fetched"],
            created=result["created"],
            updated=result["updated"],
        )

        return {
            "fetched": result["fetched"],
            "created": result["created"],
            "updated": result["updated"],
        }


def _parse_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt
