"""Celery task: process one inbound Motive safety-event webhook.

Runs off the webhook hot path so the HTTP handler stays inside Motive's
3-second budget. Owns idempotency, because Motive supplies no delivery id and
retries at 1 min / 1 h / 6 h.

Flow:
    dedup check -> upsert safety_event -> notify (only on genuine insert)
                -> record ledger row
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

#: Motive behaviour identifiers that warrant a high-priority notification.
#: Mirrors the Samsara severity set in ``safety_event_sync``, translated to
#: Motive's snake_case vocabulary.
_SEVERE_BEHAVIORS: frozenset[str] = frozenset(
    {
        "crash",
        "collision",
        "near_collision",
        "forward_collision_warning",
        "hard_brake",
        "distracted_driving",
        "cell_phone",
        "drowsiness",
        "seatbelt_violation",
        "unsafe_lane_change",
        "lane_swerving_event",
        "stop_sign_violation",
        "traffic_light_violation",
    }
)

#: Human-readable labels for Motive behaviour identifiers. Unknown values
#: fall back to snake_case -> Title Case, so a newly published behaviour is
#: still readable in a notification without a code change.
_BEHAVIOR_LABELS: dict[str, str] = {
    "hard_brake": "Hard Braking",
    "hard_accel": "Hard Acceleration",
    "hard_corner": "Hard Cornering",
    "crash": "Crash",
    "collision": "Collision",
    "near_collision": "Near Collision",
    "forward_collision_warning": "Forward Collision Warning",
    "distracted_driving": "Distracted Driving",
    "cell_phone": "Mobile Phone Usage",
    "drowsiness": "Drowsy Driving",
    "seatbelt_violation": "No Seatbelt",
    "unsafe_lane_change": "Unsafe Lane Change",
    "lane_swerving_event": "Lane Swerving",
    "individual_lane_swerving": "Lane Swerving",
    "stop_sign_violation": "Ran Stop Sign",
    "traffic_light_violation": "Ran Red Light",
    "speeding": "Speeding",
    "posted": "Speeding (Posted Limit)",
    "following_distance": "Following Too Closely",
}


def format_behavior_labels(raw_labels: list[str] | None) -> str:
    """Render Motive behaviour identifiers as a human-readable string."""
    if not raw_labels:
        return "Safety Event"
    formatted: list[str] = []
    for label in raw_labels:
        pretty = _BEHAVIOR_LABELS.get(label) or label.replace("_", " ").title()
        if pretty not in formatted:
            formatted.append(pretty)
    return ", ".join(formatted)


@app.task(
    name="src.workers.tasks.motive_safety_event.process_motive_safety_event",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def process_motive_safety_event(
    self, payload: dict, integration_id: int | None = None
) -> dict:
    """Process one Motive webhook delivery."""
    try:
        return run_async(_process(payload, integration_id))
    except Exception as exc:
        logger.error(
            "motive_safety_event_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise
        return {"status": "retrying"}


async def _process(payload: dict, integration_id: int | None) -> dict:
    from fleetmule_core.models.carrier_integration import CarrierIntegration
    from fleetmule_core.models.motive_webhook_event import (
        MotiveWebhookEvent,
        MotiveWebhookStatus,
    )
    from fleetmule_core.services import motive_safety_event_service
    from sqlmodel import select

    dedup_key = motive_safety_event_service.build_dedup_key(payload)
    action = str(payload.get("action") or "")
    external_event_id = motive_safety_event_service.extract_external_event_id(payload)

    async with get_async_db() as db:
        # ---- Idempotency ------------------------------------------------
        existing_ledger = await db.exec(
            select(MotiveWebhookEvent).where(MotiveWebhookEvent.dedup_key == dedup_key)
        )
        if existing_ledger.first() is not None:
            logger.info(
                "motive_webhook_deduped",
                dedup_key=dedup_key,
                integration_id=integration_id,
            )
            return {"status": "duplicate", "dedup_key": dedup_key}

        integration = (
            await CarrierIntegration.find(db, integration_id)
            if integration_id is not None
            else None
        )
        if integration is None:
            # Record it anyway: an unroutable delivery must leave an audit
            # trail rather than vanishing.
            db.add(
                MotiveWebhookEvent(
                    integration_id=None,
                    dedup_key=dedup_key,
                    action=action,
                    external_event_id=external_event_id,
                    processed_at=datetime.now(UTC),
                    status=MotiveWebhookStatus.skipped.value,
                    error="integration not found",
                )
            )
            await db.commit()
            logger.warning(
                "motive_safety_event_integration_not_found",
                integration_id=integration_id,
            )
            return {"status": "skipped", "reason": "integration_not_found"}

        # ---- Upsert -----------------------------------------------------
        event, created = await motive_safety_event_service.upsert_motive_safety_event(
            db,
            payload,
            integration_id=integration.id,
            client_id=integration.client_id,
        )

        if event is None:
            db.add(
                MotiveWebhookEvent(
                    integration_id=integration.id,
                    dedup_key=dedup_key,
                    action=action,
                    external_event_id=external_event_id,
                    processed_at=datetime.now(UTC),
                    status=MotiveWebhookStatus.skipped.value,
                    error="payload had no usable event id",
                )
            )
            await db.commit()
            return {"status": "skipped", "reason": "no_event_id"}

        # Surface real-time liveness in the existing UI field.
        integration.last_sync_at = datetime.now(UTC)
        integration.last_sync_error = None
        db.add(integration)

        # ---- Notify (only on a genuine insert) --------------------------
        # Motive re-fires ``*_updated`` for the same event id, so notifying
        # on update would spam users for a single incident.
        notified = False
        if created:
            try:
                notified = await _dispatch_motive_notification(
                    db, integration.client_id, event
                )
            except Exception:
                logger.exception(
                    "motive_notification_dispatch_failed",
                    integration_id=integration.id,
                    safety_event_id=event.id,
                )

        db.add(
            MotiveWebhookEvent(
                integration_id=integration.id,
                dedup_key=dedup_key,
                action=action,
                external_event_id=external_event_id,
                processed_at=datetime.now(UTC),
                status=MotiveWebhookStatus.processed.value,
                safety_event_id=event.id,
            )
        )
        await db.commit()

        logger.info(
            "motive_event_processed",
            integration_id=integration.id,
            carrier_id=integration.client_id,
            safety_event_id=event.id,
            created=created,
            notified=notified,
        )
        return {
            "status": "processed",
            "created": created,
            "notified": notified,
            "safety_event_id": event.id,
        }


async def _dispatch_motive_notification(db, client_id: int, event) -> bool:
    """Send the ``motive_event_created`` notification for one safety event.

    Returns True when a notification was dispatched, False when the event was
    filtered out as non-actionable.
    """
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.models.notification import NotificationPriority
    from fleetmule_core.models.notification_preferences import NotificationEventType
    from fleetmule_core.models.safety_event import SafetyEventState
    from fleetmule_core.services.notification_service import notify_client_users_rbac

    # Same actionable-state filter the Samsara path uses, so both providers
    # behave consistently.
    actionable_states = {
        SafetyEventState.needs_review,
        SafetyEventState.needs_coaching,
        SafetyEventState.manual_review,
    }
    if event.event_state not in actionable_states:
        logger.debug(
            "motive_notification_skip_not_actionable",
            client_id=client_id,
            safety_event_id=event.id,
            state=str(event.event_state),
        )
        return False

    labels = format_behavior_labels(event.behavior_labels)

    driver = await Driver.find(db, event.driver_id) if event.driver_id else None

    lines = [f"⚠️ *{labels}*"]
    if event.address:
        lines.append(f"📍 {event.address}")
    if event.speed_mph:
        lines.append(f"🚗 {event.speed_mph} mph over the limit")

    if driver is not None:
        name = " ".join(f"{driver.first_name} {driver.last_name}".split())
        status = (
            driver.status.value.replace("_", " ").title()
            if driver.status
            else "Unknown"
        )
        lines.append(f"👤 {name} | _{status}_")
        contact = [p for p in (driver.phone, driver.email) if p]
        if contact:
            lines.append(" | ".join(contact))
    else:
        # Expected when a webhook arrives before the driver has been synced;
        # the existing backfill links it on the next driver sync.
        lines.append("👤 _Unmatched driver_")

    priority = (
        NotificationPriority.high
        if _SEVERE_BEHAVIORS & set(event.behavior_labels or [])
        else NotificationPriority.normal
    )

    action_url = (
        f"/carriers/{client_id}/drivers/{event.driver_id}"
        if event.driver_id
        else f"/carriers/{client_id}/settings?tab=integrations"
    )

    await notify_client_users_rbac(
        client_id=client_id,
        event_type=NotificationEventType.motive_event_created,
        title=f"🚨 Motive Safety Event: {labels}",
        message="\n".join(lines),
        db=db,
        priority=priority,
        action_url=action_url,
        entity_type="safety_event",
        entity_id=event.id,
        entity_name=labels,
    )
    return True
