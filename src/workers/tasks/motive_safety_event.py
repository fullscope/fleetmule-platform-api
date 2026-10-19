"""Process one Motive webhook: claim → upsert → notify on insert."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

#: High-priority Motive behaviours (snake_case).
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

# Ledger column is a string; pinned core has no MotiveWebhookStatus.processing.
_CLAIM_STATUS = "processing"
#: A claim older than this is assumed abandoned (OOM / SIGKILL) and stealable.
_CLAIM_STALE_AFTER = timedelta(minutes=15)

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


def _is_dedup_conflict(exc: Exception) -> bool:
    """True only for the dedup unique-index collision (SQLite or Postgres)."""
    detail = f"{getattr(exc, 'orig', '')} {exc}".lower()
    return "dedup_key" in detail or "uq_motive_webhook_dedup" in detail


async def _claim_dedup_key(
    db,
    *,
    dedup_key: str,
    action: str,
    external_event_id: str,
    integration_id: int | None,
):
    """Insert the ledger claim, or return None if this delivery is a retry."""
    from fleetmule_core.models.motive_webhook_event import MotiveWebhookEvent
    from sqlalchemy.exc import IntegrityError

    ledger = MotiveWebhookEvent(
        integration_id=integration_id,
        dedup_key=dedup_key,
        action=action,
        external_event_id=external_event_id,
        processed_at=datetime.now(UTC),
        status=_CLAIM_STATUS,
    )
    db.add(ledger)
    try:
        await db.commit()
    except IntegrityError as exc:
        if not _is_dedup_conflict(exc):
            raise
        await db.rollback()
        return await _steal_stale_claim(db, dedup_key)
    await db.refresh(ledger)
    return ledger


async def _steal_stale_claim(db, dedup_key: str):
    """Reuse a processing claim left behind by a killed worker."""
    from fleetmule_core.models.motive_webhook_event import MotiveWebhookEvent
    from sqlmodel import select

    result = await db.exec(
        select(MotiveWebhookEvent).where(MotiveWebhookEvent.dedup_key == dedup_key)
    )
    existing = result.first()
    if existing is None or existing.status != _CLAIM_STATUS:
        return None
    claimed_at = existing.processed_at
    if claimed_at is None:
        return None
    if claimed_at.tzinfo is None:
        claimed_at = claimed_at.replace(tzinfo=UTC)
    if datetime.now(UTC) - claimed_at < _CLAIM_STALE_AFTER:
        return None
    existing.processed_at = datetime.now(UTC)
    db.add(existing)
    await db.commit()
    await db.refresh(existing)
    logger.warning("motive_webhook_claim_stolen", dedup_key=dedup_key)
    return existing


async def _release_claim(db, dedup_key: str) -> None:
    """Delete a failed claim so Celery can retry the same delivery."""
    from fleetmule_core.models.motive_webhook_event import MotiveWebhookEvent
    from sqlmodel import select

    try:
        await db.rollback()
        result = await db.exec(
            select(MotiveWebhookEvent).where(
                MotiveWebhookEvent.dedup_key == dedup_key,
                MotiveWebhookEvent.status == _CLAIM_STATUS,
            )
        )
        row = result.first()
        if row is not None:
            await db.delete(row)
            await db.commit()
    except Exception:
        logger.warning(
            "motive_webhook_claim_release_failed", dedup_key=dedup_key, exc_info=True
        )


def _build_dedup_key(service, payload: dict, integration_id: int | None) -> str:
    """The ledger key for this delivery, scoped to its integration.

    fleetmule-core scopes the key itself from the release whose
    ``build_dedup_key`` takes ``integration_id``; before it the key was global,
    and one carrier's delivery deduped another's. Asked of the signature rather
    than the version, and removed with the pin bump past that release.
    """
    import inspect

    if "integration_id" in inspect.signature(service.build_dedup_key).parameters:
        return service.build_dedup_key(payload, integration_id=integration_id)
    scope = "-" if integration_id is None else str(integration_id)
    return f"{scope}:{service.build_dedup_key(payload)}"


async def _process(payload: dict, integration_id: int | None) -> dict:
    from fleetmule_core.services import motive_safety_event_service

    dedup_key = _build_dedup_key(motive_safety_event_service, payload, integration_id)
    action = str(payload.get("action") or "")
    external_event_id = motive_safety_event_service.extract_external_event_id(payload)

    async with get_async_db() as db:
        ledger = await _claim_dedup_key(
            db,
            dedup_key=dedup_key,
            action=action,
            external_event_id=external_event_id,
            integration_id=integration_id,
        )
        if ledger is None:
            logger.info(
                "motive_webhook_deduped",
                dedup_key=dedup_key,
                integration_id=integration_id,
            )
            return {"status": "duplicate", "dedup_key": dedup_key}

        try:
            return await _process_claimed(db, ledger, payload, integration_id)
        except Exception:
            await _release_claim(db, dedup_key)
            raise


async def _process_claimed(
    db, ledger, payload: dict, integration_id: int | None
) -> dict:
    """Do the actual work, with this delivery's dedup key already claimed."""
    from fleetmule_core.models.carrier_integration import CarrierIntegration
    from fleetmule_core.models.motive_webhook_event import MotiveWebhookStatus
    from fleetmule_core.services import motive_safety_event_service

    def _finish(status: str, *, error: str | None = None, safety_event_id=None) -> None:
        ledger.status = status
        ledger.error = error
        ledger.safety_event_id = safety_event_id
        ledger.processed_at = datetime.now(UTC)
        db.add(ledger)

    integration = (
        await CarrierIntegration.find(db, integration_id)
        if integration_id is not None
        else None
    )
    if integration is None:
        _finish(MotiveWebhookStatus.skipped.value, error="integration not found")
        await db.commit()
        logger.warning(
            "motive_safety_event_integration_not_found",
            integration_id=integration_id,
        )
        return {"status": "skipped", "reason": "integration_not_found"}

    event, created = await motive_safety_event_service.upsert_motive_safety_event(
        db,
        payload,
        integration_id=integration.id,
        client_id=integration.client_id,
    )

    if event is None:
        _finish(
            MotiveWebhookStatus.skipped.value,
            error="payload had no usable event id",
        )
        await db.commit()
        return {"status": "skipped", "reason": "no_event_id"}

    now = datetime.now(UTC)
    integration.last_webhook_at = now
    integration.last_sync_at = now
    integration.last_sync_error = None
    db.add(integration)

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

    _finish(MotiveWebhookStatus.processed.value, safety_event_id=event.id)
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
    """Notify on an actionable new event. Returns whether a notify was sent."""
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.models.notification import NotificationPriority
    from fleetmule_core.models.notification_preferences import NotificationEventType
    from fleetmule_core.models.safety_event import SafetyEventState
    from fleetmule_core.services.notification_service import notify_client_users_rbac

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
        if event.speed_limit_mph:
            lines.append(
                f"🚗 {event.speed_mph} mph (limit {event.speed_limit_mph} mph)"
            )
        else:
            lines.append(f"🚗 {event.speed_mph} mph")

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
        lines.append("👤 _Unmatched driver_")

    priority = (
        NotificationPriority.high
        if _SEVERE_BEHAVIORS & set(event.behavior_labels or [])
        else NotificationPriority.normal
    )

    action_url = (
        f"/carriers/{client_id}/drivers/{event.driver_id}/safety-events"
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
